"""Flexible Main Architecture architecture definitions.

The data pipeline provides ``ray``, ``context``, ``receiver``, ``receiver_mask``,
``obstacle`` and ``obstacle_mask`` tensors.  This module contains architecture
code only; training, evaluation, metrics and plotting live elsewhere.
"""

from __future__ import annotations

import torch
from torch import nn

FILM_PARAMETERIZATION = "affine_gamma_ln_plus_beta_v2"
ARCHITECTURE_VERSION = "main_architecture_v1"


def _resolved_width(requested: int | None, fallback: int, name: str) -> int:
    value = fallback if requested in (None, 0) else int(requested)
    if value < 1:
        raise ValueError(f"{name} must be positive or 0/None for automatic sizing")
    return value


class BranchEncoder(nn.Module):
    """Two-layer residual encoder for ray or context features."""

    def __init__(self, input_width: int, output_width: int) -> None:
        super().__init__()
        self.input = nn.Linear(input_width, output_width)
        self.norm = nn.LayerNorm(output_width)
        self.refine = nn.Linear(output_width, output_width)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        hidden = nn.functional.silu(self.input(value))
        refinement = nn.functional.silu(self.refine(self.norm(hidden)))
        return hidden + 0.1 * refinement


class ObjectSetEncoder(nn.Module):
    """Permutation-invariant object encoder with masked mean/max pooling."""

    def __init__(self, input_width: int, width: int, output_width: int) -> None:
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(input_width, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
        )
        self.output = nn.Linear(2 * width, output_width)

    def forward(
        self, values: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        hidden = self.shared(values)
        if mask is None:
            pooled_mean = hidden.mean(dim=1)
            pooled_max = hidden.max(dim=1).values
        else:
            weight = mask[..., None]
            total = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
            pooled_mean = (hidden * weight).sum(dim=1) / total
            filled = hidden.masked_fill(weight == 0, torch.finfo(hidden.dtype).min)
            pooled_max = filled.max(dim=1).values
            pooled_max = torch.where(
                mask.any(dim=1, keepdim=True), pooled_max, torch.zeros_like(pooled_max)
            )
        return self.output(torch.cat((pooled_mean, pooled_max), dim=1))


class ResidualBlock(nn.Module):
    """Residual MLP block with optional affine FiLM conditioning."""

    def __init__(
        self,
        width: int,
        context_width: int,
        block_type: str,
        conditioning: str = "film",
    ) -> None:
        super().__init__()
        if conditioning not in {"film", "none"}:
            raise ValueError("conditioning must be 'film' or 'none'")

        self.conditioning = conditioning
        self.norm = nn.LayerNorm(width)
        self.modulation = None

        if conditioning == "film":
            self.modulation = nn.Linear(context_width, 2 * width)
            nn.init.zeros_(self.modulation.weight)
            nn.init.zeros_(self.modulation.bias)
            # Identity-preserving affine FiLM at initialization:
            # gamma * LayerNorm(h) + beta = 1 * LayerNorm(h) + 0.
            with torch.no_grad():
                self.modulation.bias[:width].fill_(1.0)

        if block_type == "mlp":
            self.input = nn.Linear(width, 2 * width)
            self.output = nn.Linear(2 * width, width)
            self.gated = False
        elif block_type == "swiglu":
            inner = max(1, round(4 * width / 3))
            self.input = nn.Linear(width, 2 * inner)
            self.output = nn.Linear(inner, width)
            self.gated = True
        else:
            raise ValueError(f"Unsupported block type: {block_type}")

        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, value: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        conditioned = self.norm(value)
        if self.modulation is not None:
            gamma, beta = self.modulation(context).chunk(2, dim=1)
            conditioned = gamma * conditioned + beta

        projected = self.input(conditioned)
        if self.gated:
            left, gate = projected.chunk(2, dim=1)
            projected = left * nn.functional.silu(gate)
        else:
            projected = nn.functional.silu(projected)
        return value + self.output(projected)


class FastGeometryResMLP(nn.Module):
    """Object-set ResMLP with configurable widths and optional FiLM."""

    def __init__(
        self,
        statistics: dict[str, tuple[torch.Tensor, torch.Tensor]],
        width: int = 32,
        blocks: int = 1,
        block_type: str = "mlp",
        set_width: int = 16,
        context_width: int | None = None,
        pooled_width: int | None = None,
        conditioning: str = "film",
        object_feature_width: int = 22,
    ) -> None:
        super().__init__()
        if width < 1 or set_width < 1 or blocks < 0:
            raise ValueError("width and set_width must be positive; blocks must be non-negative")
        if conditioning not in {"film", "none"}:
            raise ValueError("conditioning must be 'film' or 'none'")

        self.width = int(width)
        self.set_width = int(set_width)
        self.context_width = _resolved_width(context_width, max(1, width // 2), "context_width")
        self.pooled_width = _resolved_width(pooled_width, max(1, set_width // 2), "pooled_width")
        self.conditioning = conditioning

        for key, (mean, std) in statistics.items():
            self.register_buffer(f"mean_{key}", mean.detach().clone())
            self.register_buffer(f"std_{key}", std.detach().clone())

        ray_width = statistics["ray"][0].numel()
        self.receiver_set = ObjectSetEncoder(object_feature_width, self.set_width, self.pooled_width)
        self.obstacle_set = ObjectSetEncoder(object_feature_width, self.set_width, self.pooled_width)

        context_input = statistics["context"][0].numel() + 2 * self.pooled_width
        self.ray_encoder = BranchEncoder(ray_width, self.width)
        self.context_encoder = BranchEncoder(context_input, self.context_width)
        self.fusion = nn.Linear(self.width + self.context_width, self.width)
        self.blocks = nn.ModuleList(
            ResidualBlock(self.width, self.context_width, block_type, conditioning)
            for _ in range(blocks)
        )
        self.output = nn.Linear(self.width, 1)

    def normalize(self, key: str, values: torch.Tensor) -> torch.Tensor:
        return (values - getattr(self, f"mean_{key}")) / getattr(self, f"std_{key}")

    def encode_context(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        obstacle_mask = batch["obstacle_mask"]
        receiver_mask = batch["receiver_mask"]
        parts = [
            self.normalize("context", batch["context"]),
            self.receiver_set(
                self.normalize("receiver", batch["receiver"]) * receiver_mask[..., None],
                receiver_mask,
            ),
            self.obstacle_set(
                self.normalize("obstacle", batch["obstacle"]) * obstacle_mask[..., None],
                obstacle_mask,
            ),
        ]
        return self.context_encoder(torch.cat(parts, dim=1))

    def film_parameters(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return FiLM gamma/beta tensors for diagnostics.

        Raises when FiLM is disabled because no modulation parameters exist.
        """
        if self.conditioning != "film":
            raise RuntimeError("FiLM diagnostics are unavailable when conditioning='none'")
        encoded_context = self.encode_context(batch)
        gamma_values, beta_values = [], []
        for block in self.blocks:
            assert block.modulation is not None
            gamma, beta = block.modulation(encoded_context).chunk(2, dim=1)
            gamma_values.append(gamma)
            beta_values.append(beta)
        return torch.stack(gamma_values, dim=1), torch.stack(beta_values, dim=1)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        ray = self.normalize("ray", batch["ray"])
        encoded_context = self.encode_context(batch)
        encoded_ray = self.ray_encoder(ray)
        hidden = nn.functional.silu(
            self.fusion(torch.cat((encoded_ray, encoded_context), dim=1))
        )
        for block in self.blocks:
            hidden = block(hidden, encoded_context)
        return self.output(hidden).squeeze(1)

    def block_output_norms(self) -> list[float]:
        return [float(block.output.weight.detach().norm()) for block in self.blocks]

    def architecture_summary(self) -> dict:
        return {
            "width": self.width,
            "context_width": self.context_width,
            "set_width": self.set_width,
            "pooled_width": self.pooled_width,
            "blocks": len(self.blocks),
            "conditioning": self.conditioning,
        }


def build_model(
    statistics: dict[str, tuple[torch.Tensor, torch.Tensor]],
    *,
    width: int = 32,
    blocks: int = 1,
    block_type: str = "mlp",
    set_width: int = 16,
    context_width: int | None = None,
    pooled_width: int | None = None,
    conditioning: str = "film",
    object_feature_width: int = 22,
) -> FastGeometryResMLP:
    return FastGeometryResMLP(
        statistics,
        width=width,
        blocks=blocks,
        block_type=block_type,
        set_width=set_width,
        context_width=context_width,
        pooled_width=pooled_width,
        conditioning=conditioning,
        object_feature_width=object_feature_width,
    )
