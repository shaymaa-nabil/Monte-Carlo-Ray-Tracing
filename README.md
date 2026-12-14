# Main Architecture

Main Architecture is a compact neural photon-termination model for OceanPhoton data.

# Dataset 

Dataset is available for use through https://doi.org/10.25781/KAUST-YC37E: 
## Default policy schedule

The default selective policy is now:

- first decision state: **4**
- decision stride: **8**
- scheduled states: **4, 12, 20, 28, 36, ...**

The threshold must be selected using the same schedule that will be used during
inference. Do not reuse a threshold selected with a different stride.

## Default architecture

The default architecture remains the original  Main Architecture size:

- main/ray width: **32**
- context width: **16**
- object-set width: **16**
- pooled receiver/obstacle width: **8**
- residual blocks: **1**
- block type: **MLP**
- conditioning: **FiLM**
- Fourier bands: **5**

With one receiver and one obstacle, this default has approximately **11,825
trainable parameters** and **22,592 dense FLOPs per prediction**. Feature
construction, normalization, pooling, nonlinearities and other tracer work are
not included in the dense-FLOP count.

The receiver and obstacle encoders use shared per-object MLPs followed by masked
mean/max pooling. The context encoder combines physical propagation context with
these pooled scene summaries. The ray and context representations are fused.
The residual block can either use affine FiLM conditioning or operate as an
ordinary normalized residual MLP.

## Flexible architecture controls

`train.py` now exposes:

```text
--width N            main/ray hidden width
--set-width N        shared object encoder width
--context-width N    context encoder width; 0 = width//2
--pooled-width N     pooled object width; 0 = set_width//2
--blocks N           number of residual blocks
--block-type mlp|swiglu
--conditioning film|none
```

Using `0` for `--context-width` or `--pooled-width` automatically scales those
branches with the main widths. There are no old minimum clamps of 16 and 8.


## Default manual training command

```bash
python -u train.py \
  --mode train \
  --root /ibex/user/mahmousn/thesis/New_Data \
  --out /ibex/user/mahmousn/thesis/runs/main_architecture_w32_film \
  --cache-dir /ibex/user/mahmousn/thesis/runs/main_architecture_shared_cache \
  --split-mode mixed \
  --train-fraction .70 \
  --validation-fraction .15 \
  --epochs 20 \
  --batch-size 4096 \
  --width 32 \
  --context-width 16 \
  --set-width 16 \
  --pooled-width 8 \
  --blocks 1 \
  --block-type mlp \
  --conditioning film \
  --first-decision-state 4 \
  --decision-stride 8 \
  --max-obstacle-objects 8 \
  --max-receiver-objects 8 \
  --fourier-bands 5 \
  --fourier-scale 2.0 \
  --limits .001,.005,.01 \
  --divergence js \
  --divergence-limit .001 \
  --bootstrap-replicates 1000 \
  --cir-bin-ns .05 \
  --seeds 0 \
  --device cuda
```

## Inference

Architecture dimensions and conditioning are stored in the checkpoint and are
reconstructed automatically. Use the threshold selected for that checkpoint and
keep the same decision schedule:

```bash
python -u inference.py \
  --root /path/to/test/data \
  --checkpoint /path/to/fast_object_resmlp_seed0.pt \
  --threshold SELECTED_THRESHOLD \
  --threshold-budget .01 \
  --out /path/to/results \
  --cache-dir /path/to/cache \
  --first-decision-state 4 \
  --decision-stride 8 \
  --batch-size 131072 \
  --device cuda
```
