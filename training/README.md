# `training/` — Dataset-specific training drivers

Thin wrappers around the core architecture in `arch/`. Each driver reuses the
`DynamicOCB_SlotVAE` model, losses, DDA, and evaluation code, and only adds the
dataset-specific loading, concept mapping, and split logic. Nothing about the method
is re-implemented here.

## Files

- **`Clevr_HANS.py`** — CLEVR-Hans3 training driver. Handles the per-scene `class_id`
  field, the `CLEVR_HANS_scenes_<split>.json` layout, and the fixed train/val/test
  directories. Produces the checkpoints consumed by the RQ3 confounder experiments.

- **`Train_Clevr_HANS7.py`** — CLEVR-Hans7 training driver. Near-identical to the Hans3
  driver but for the 7-class confounded release, with an extended supervision sweep
  (`--label_ratios 0.01 0.05 0.15 0.25 0.50 0.75`).

- **`HAM_OCB.py`** — HAM10000 (melanoma) training driver. Adapts D-OCB to
  single-lesion images (`max_objects = 1`), maps clinical metadata onto the CLEVR-style
  concept schema (sex → size, dx_type → shape, diagnosis → color, localization →
  material), and reads labels from `HAM10000_metadata.csv` instead of scene JSONs.

## Typical usage

```bash
# CLEVR-Hans3, single run
python Clevr_HANS.py --data_root /path/to/CLEVR-Hans3 --Result_dir ./runs/hans3 \
    --backbone cnn --label_ratio 0.05 --rung R9

# CLEVR-Hans7, full sweep
python Train_Clevr_HANS7.py --data_root /path/to/CLEVR-Hans7 --Result_dir ./runs/hans7 \
    --sweep --backbones cnn dino --label_ratios 0.01 0.05 0.15

# HAM10000
python HAM_OCB.py --help
```

Each file's top-of-module docstring documents the exact dataset layout expected and the
full set of CLI flags.
