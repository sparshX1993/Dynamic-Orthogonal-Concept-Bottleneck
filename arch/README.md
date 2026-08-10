# `arch/` — Core D-OCB architecture

This folder contains the method itself: the Dynamic Orthogonal Concept Bottleneck
perception module (Stage 1 of the two-stage pipeline).

## Files

- **`dynamic_abstract_1_patched.py`** — the complete, self-contained D-OCB model and
  training loop. It defines:
  - `DynamicOCB_SlotVAE` — the object-centric slot-VAE with a block-diagonal latent
    space partitioned per concept (size / shape / color / material).
  - The composite objective `L_total = L_recon + λ₁·L_concept + λ₂·L_orth`, with λ₁, λ₂
    updated per epoch from gradient-variance moving averages.
  - The **calibrated fixed noise floor** (`σ_c`) that prevents posterior collapse.
  - **Dynamic Dimensionality Allocation (DDA)** — `DynamicDimensionAllocator`,
    Hungarian-matched concept assignment, and LDA / JL-based capacity transfer.
  - `ExperimentConfig`, `GammaSchedule`, rung presets, plotting, and evaluation
    utilities that the `training/` drivers import and reuse.

## Run it directly (CLEVR)

```bash
python dynamic_abstract_1_patched.py \
    --data_dir    /path/to/CLEVR_v1.0/images/train \
    --scenes_file /path/to/CLEVR_v1.0/scenes/CLEVR_train_scenes.json \
    --Result_dir  ./runs/clevr_docb \
    --backbone    cnn
```

See the module docstring at the top of the file for the full 4-phase training schedule
and every CLI flag. Other folders import this file's classes and functions rather than
duplicating them — see the root `README.md` note on the `dynamic_abstract_1` module
name.
