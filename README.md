# D-OCB: Dynamic Orthogonal Concept Bottleneck

Reference implementation for the paper **"Weakly Supervised Concept Bottleneck
Learning for Robust Two-Stage Object-Centric Visual Reasoning"**
(Tiwari, Schwalbe & Finzel — Conference on Neurosymbolic Learning and Reasoning, 2026).

D-OCB is an object-centric slot-VAE framework that grounds human-aligned symbolic
predicates under extremely weak supervision (1%–15% concept labels). It is designed
as the **perception (Stage 1)** module of a two-stage neuro-symbolic pipeline: it
produces per-slot soft predicate distributions that are then frozen and consumed by
any off-the-shelf **symbolic reasoner (Stage 2)** — DILP, Decision Tree, Bayesian
Network, or NS-CL.

Three mechanisms make weak supervision work:

1. **Calibrated fixed noise floor** — a per-concept variance frozen after a one-shot
   calibration phase, preventing representation / posterior collapse.
2. **Block-diagonal orthogonality loss** — an explicit cross-correlation penalty that
   keeps concept subspaces (size / shape / color / material) disentangled.
3. **Dynamic Dimensionality Allocation (DDA)** — latent capacity is redistributed
   during training from well-represented concepts to struggling ones, removing the
   need for manual latent-capacity tuning.

---

## Repository layout

```
D-OCB/
├── arch/                         Core D-OCB architecture (the method itself)
│   └── dynamic_abstract_1_patched.py
│
├── training/                     Dataset-specific training drivers built on the core arch
│   ├── Clevr_HANS.py                 CLEVR-Hans3 training driver
│   ├── Train_Clevr_HANS7.py          CLEVR-Hans7 training driver
│   └── HAM_OCB.py                    HAM10000 (melanoma) training driver
│
├── baselines/                    Competing concept-extraction methods (Table 1)
│   ├── cem_baseline.py               Concept Embedding Model (CEM)
│   ├── pobcbm_baseline.py            Probabilistic Concept Bottleneck (ProbCBM)
│   ├── slotformer_baseline.py        SlotFormer
│   ├── Train_Vanilla_with_SA.py      Vanilla backbone + Slot Attention
│   └── Train_slotvae_no_vae_loss.py  SlotVAE ablation without the VAE loss (NoVAE)
│
├── reasoning/                    Stage-2 predicate extraction + symbolic reasoning
│   └── Predicate_reasoning.py        DILP / DT / BN / NS-CL evaluation over predicates
│
├── experiments/                  Per-research-question evaluation scripts
│   ├── rq1_concept_extraction/       RQ1 — concept-extraction accuracy vs baselines
│   │   └── rq1_clevr_evaluation.py
│   ├── rq2_reasoning_agnostic/       RQ2 — framework-agnostic reasoning eval
│   │   └── HAM_EVAL.py
│   └── rq3_confounder_resistance/    RQ3 — confounder resistance / OOD generalization
│       ├── Rq3_eval.py                   CLEVR-Hans3 confounder experiment
│       ├── Rq3_Ext.py                    Extended: CLEVR-Hans7 + Kandinsky
│       ├── rq3_dim_sweep_hans7.py        DDA latent-dimension sweep
│       └── CLEVR_HANS7_EVAL.py           Checkpoint evaluation for the sweep
│
├── requirements.txt
├── .gitignore
└── README.md
```

The mapping to the paper is:

| Paper section | Folder |
|---|---|
| Sec. 3 — Approach (D-OCB architecture) | `arch/` |
| Sec. 4 — training on CLEVR / CLEVR-Hans / HAM10000 | `training/` |
| Sec. 4 — Baselines (Table 1) | `baselines/` |
| Sec. 4.2 — Stage-2 reasoners | `reasoning/` |
| RQ1 (Sec. 4.1) | `experiments/rq1_concept_extraction/` |
| RQ2 (Sec. 4.2) | `experiments/rq2_reasoning_agnostic/` |
| RQ3 (Sec. 4.3) | `experiments/rq3_confounder_resistance/` |

---

## Installation

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The code targets Python ≥ 3.9 and PyTorch ≥ 2.0 with CUDA. A GPU is strongly
recommended for training; evaluation scripts can run on CPU but slowly.

---

## Datasets

| Dataset | Used by | Notes |
|---|---|---|
| **CLEVR v1.0** | `arch/`, RQ1, RQ2 | 70k images + scene JSONs. |
| **CLEVR-Hans3** | `training/Clevr_HANS.py`, RQ3 | 3-class confounded split. |
| **CLEVR-Hans7** | `training/Train_Clevr_HANS7.py`, RQ3 | 7-class confounded split. |
| **HAM10000** | `training/HAM_OCB.py`, RQ2 | Dermatoscopy images + `HAM10000_metadata.csv`. |

Download links and the exact split layout the scripts expect are described in the
technical supplementary of the paper. Point each script at your local copy through its
`--data_dir` / `--data_root` / `--scenes_file` arguments (see each file's top-of-module
docstring for the precise CLI).

---

## Quick start

### 1. Train the D-OCB perception module (Stage 1) on CLEVR

```bash
python arch/dynamic_abstract_1_patched.py \
    --data_dir    /path/to/CLEVR_v1.0/images/train \
    --scenes_file /path/to/CLEVR_v1.0/scenes/CLEVR_train_scenes.json \
    --Result_dir  ./runs/clevr_docb \
    --backbone    cnn            # cnn | dino
```

This writes trained checkpoints (with the DDA-adjusted latent dimensions restored on
load) plus diagnostic plots into `--Result_dir`.

### 2. Reason over the frozen predicates (Stage 2)

```bash
python reasoning/Predicate_reasoning.py \
    --models_root    ./runs/clevr_docb \
    --clevr_data_dir /path/to/CLEVR_v1.0/images/val \
    --output_dir     ./results/reasoning
```

### 3. Reproduce a research question

```bash
# RQ1 — concept extraction accuracy vs baselines
python experiments/rq1_concept_extraction/rq1_clevr_evaluation.py --help

# RQ3 — confounder resistance on CLEVR-Hans3
python experiments/rq3_confounder_resistance/Rq3_eval.py --help
```

Every script prints its full argument list via `--help`, and each file begins with a
detailed docstring documenting inputs, outputs, and the exact figures/tables it
reproduces.

---

## How the pieces fit together

```
        raw scene
           │
   arch/dynamic_abstract_1_patched.py         ← Stage 1: perception
   (Encoder → Slot Attention → block-diagonal
    latent z → per-concept heads → soft predicates)
           │  frozen per-slot predicate tensors
           ▼
   reasoning/Predicate_reasoning.py            ← Stage 2: symbolic reasoning
   (DILP · Decision Tree · Bayesian Net · NS-CL)
           │
           ▼
     downstream task answer
```

The `training/` drivers are thin, dataset-specialised wrappers around the core
architecture in `arch/` — they reuse the model, losses, DDA, and evaluation code rather
than duplicating it. The `experiments/` scripts orchestrate training + reasoning to
produce the tables and figures for each research question.

---

## Important note on cross-file imports

To keep the review artifact faithful to the exact code used for the paper, **the source
files in this repository are unmodified**. They were originally developed in a single
flat working directory, so their internal `import` statements assume all modules sit on
the same `PYTHONPATH` and refer to the core architecture by the module name
`dynamic_abstract_1` (the working filename), whereas the file shipped here is
`dynamic_abstract_1_patched.py`.

To run scripts across the reorganised folders without editing any source, make the
architecture importable under the name the other files expect. The simplest options:

**Option A — expose it on the path under the expected name (recommended):**

```bash
# from the repository root
export PYTHONPATH="$PWD/arch:$PWD/training:$PWD/reasoning:$PWD/baselines:$PYTHONPATH"
# make the expected module name resolve to the shipped file:
ln -s dynamic_abstract_1_patched.py arch/dynamic_abstract_1.py     # symlink, no code change
```

On Windows (PowerShell), copy instead of symlinking:

```powershell
Copy-Item arch\dynamic_abstract_1_patched.py arch\dynamic_abstract_1.py
```

**Option B — run each script from a directory where its imports resolve**, using the
`--src_dir` / `--arch_module` arguments that several evaluation scripts already expose
(e.g. `HAM_EVAL.py --src_dir ...`, `CLEVR_HANS7_EVAL.py --arch_module ...`).

### External modules referenced but distributed separately

A few helper modules are imported by name and are provided with the full code release
rather than this trimmed artifact. If you obtain the complete release, place them on the
`PYTHONPATH` alongside `arch/`:

| Module | Imported by | Provides |
|---|---|---|
| `geometry_preserving_compression` | `arch/`, `training/Train_Clevr_HANS7.py` | JL / LDA / Whitney compression used by DDA |
| `slot_vae_Kl_loss` | RQ1 eval, `reasoning/` | `ConceptualMixtureVAE` (SlotVAE-KL baseline) |
| `Ham10000_adapter` | `reasoning/` | `HAM10000Dataset` loader |

These imports are performed lazily (inside functions / `try` blocks) in most scripts, so
the modules that do not touch them run without these files present.

---

## Citation

```bibtex
@inproceedings{tiwari2026docb,
  title     = {Weakly Supervised Concept Bottleneck Learning for Robust
               Two-Stage Object-Centric Visual Reasoning},
  author    = {Tiwari, Sparsh and Schwalbe, Gesina and Finzel, Bettina},
  booktitle = {Conference on Neurosymbolic Learning and Reasoning (NeSy)},
  year      = {2026}
}
```

## Acknowledgments

G.S. and S.T. acknowledge support through the project "chAI" funded by the German
Federal Ministry of Research, Technology and Space (BMFTR), grant no. 16IS24058.
