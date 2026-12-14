# Main Architecture: Neural Photon Termination for UWOC

This repository implements a neural early termination policy for Monte Carlo ray tracing (MCRT) in underwater optical wireless communication (UWOC). The model estimates whether a photon packet in an intermediate state will eventually reach a receiver. A validation-selected threshold controls the trade-off between tracing fewer ray segments and preserving received power and the channel impulse response (CIR).

## Dataset

Download the simulation dataset from [KAUST DataWaha](https://doi.org/10.25781/KAUST-YC37E) (DOI: `10.25781/KAUST-YC37E`). Extract the data and keep the directory structure intact so the loader can match arrival CSVs to their corresponding ray path files and scene geometry. Use the original scenarios for training and the unseen cube scenarios for external evaluation.

## Installation

From the repository root, create a Python environment and install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch numpy scikit-learn matplotlib
```

For GPU runs, install a PyTorch build compatible with your CUDA environment. The examples use `--device cuda`; use `--device cpu` for CPU runs.

## Model and decision schedule

The network encodes ray position with Fourier features and combines ray features with optical context and scene geometry. Shared MLPs encode receivers and obstacles, and masked mean and max pooling summarize each object set. A residual MLP fuses the ray and context representations, with optional feature-wise linear modulation (FiLM).

| Configuration | Ray width | Context width | Object encoder width | Pooled width | Parameters | Dense FLOPs per prediction |
|---|---:|---:|---:|---:|---:|---:|
| Default (w32) | 32 | 16 | 16 | 8 | 11,825 | 22,592 |
| Compact (w12) | 12 | 6 | 6 | 3 | 2,275 | 4,152 |

Both configurations use one residual MLP block, FiLM conditioning, and five Fourier bands. The dense FLOP counts assume one receiver and one obstacle, with a multiply-add counted as two FLOPs. They exclude feature construction, normalization, pooling, nonlinearities, and ray tracing.

By default, the policy evaluates surviving rays at zero-based state indices **4, 12, 20, 28, …**. It terminates a ray at the first scheduled state whose predicted hit probability falls below the threshold. Use the same checkpoint and decision schedule when selecting and applying a threshold.

## Train and evaluate

Replace `/path/to/original_scenarios_bounce20` with the extracted data directory. The following example trains the default model with a 70/15/15 train, validation, and test split:

```bash
python -u train.py \
  --mode train \
  --root /path/to/original_scenarios_bounce20 \
  --out runs/main_architecture_w32_film \
  --cache-dir runs/shared_cache \
  --split-mode mixed \
  --train-fraction .70 \
  --validation-fraction .15 \
  --epochs 20 \
  --batch-size 4096 \
  --width 32 --context-width 16 --set-width 16 --pooled-width 8 \
  --blocks 1 --block-type mlp --conditioning film \
  --fourier-bands 5 --fourier-scale 2.0 \
  --first-decision-state 4 --decision-stride 8 \
  --max-obstacle-objects 8 --max-receiver-objects 8 \
  --limits .001,.005,.01 \
  --divergence js --divergence-limit .001 \
  --cir-bin-ns .05 \
  --seeds 0 \
  --device cuda
```

For w12, set `--width 12 --context-width 6 --set-width 6 --pooled-width 3` and choose a separate output directory. A value of `0` for context width uses half the ray width, rounded down. A value of `0` for pooled width uses half the object encoder width, rounded down. For a FiLM ablation, set `--conditioning none` with the same dimensions.

For each validation power-loss budget (0.1%, 0.5%, and 1.0% in the example), the code selects the threshold that saves the most segments while satisfying the worst-job power-loss budget and the maximum normalized-CIR divergence limit. It then applies that threshold to the test split.

## Replay on an unseen scene

Copy the `threshold` for your chosen operating point from `test_operating_points` in the training run's `results_seed0.json`. Replace `SELECTED_THRESHOLD` below with that number. The example uses the threshold associated with the 1% validation budget. The `--threshold-budget` option labels the source budget.

```bash
python -u inference.py \
  --root /path/to/unseen_cube_bounce256 \
  --checkpoint runs/main_architecture_w32_film/fast_object_resmlp_seed0.pt \
  --threshold SELECTED_THRESHOLD \
  --threshold-budget .01 \
  --out runs/unseen_cube_bounce256 \
  --cache-dir runs/cube_cache \
  --first-decision-state 4 --decision-stride 8 \
  --batch-size 131072 \
  --save-results \
  --device cuda
```

The checkpoint stores the architecture and conditioning. Dataset replay prints aggregate results and, with `--save-results`, writes `dataset_inference_results.json`, including per-scene results. To compute CIR distortion on external data, use `train.py --mode inference` with the same checkpoint and fixed threshold.

## Results

| Output | Contents |
|---|---|
| `fast_object_resmlp_seed0.pt` | Model checkpoint and configuration |
| `results_seed0.json` | Training history, test ROC-AUC, log loss and Brier score at scheduled states, policy operating points, and inference workload |
| `validation_threshold_policy_seed0.csv` | Validation threshold sweep with segment savings, worst-job received-power loss, maximum and mean normalized CIR divergence, and maximum relative CIR L1 error |
| `cir_by_job/` | Baseline and accelerated CIR data for individual jobs and receivers |

Add `--generate-plots` to the training command to render figures. Segment savings measures the reduction in traced segments. Wall-clock speedup requires timing the integrated tracer.

## Citation

If you use the dataset, cite:
Mahmoud, Shaymaa, Purwita, Ardimas, & Alouini, Mohamed-Slim. (2026). Monte Carlo Photon Trajectory Dataset for Underwater Optical Channel Simulation [Dataset]. KAUST Research Repository. https://doi.org/10.25781/KAUST-YC37E

