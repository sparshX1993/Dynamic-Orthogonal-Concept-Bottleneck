# `experiments/` — Per-research-question evaluation

Each subfolder reproduces the tables and figures for one research question from the
paper. These scripts orchestrate the trained perception module (`arch/` + `training/`)
and the Stage-2 reasoners (`reasoning/`); they do not redefine the method.

## `rq1_concept_extraction/` — RQ1

*Can D-OCB extract accurate, well-grounded predicates under extreme weak supervision
(1%–15%)?*

- **`rq1_clevr_evaluation.py`** — aggregates per-concept accuracy across D-OCB and six
  baselines, two backbones (CNN, DINO), and six supervision levels; emits the RQ1
  figures and the CSV/LaTeX tables (Table 1).

## `rq2_reasoning_agnostic/` — RQ2

*Are the predicates stable enough to drive off-the-shelf symbolic reasoners without
end-to-end logic backprop?*

- **`HAM_EVAL.py`** — HAM10000 predicate-evaluation pipeline: discovers trained OCB
  checkpoints, extracts predicates, computes concept accuracy vs ground truth, and
  evaluates the three clinical rules across DILP / DT / BN / NS-CL (Table 5). The
  CLEVR-side RQ2 numbers come from `reasoning/Predicate_reasoning.py`.

## `rq3_confounder_resistance/` — RQ3

*Does decoupling perception from reasoning prevent shortcut learning and yield robust
out-of-distribution generalization?*

- **`Rq3_eval.py`** — the core confounder experiment on CLEVR-Hans3 (train vs OOD test
  accuracy, OOD gap, concept-entanglement heatmaps; Table 6).
- **`Rq3_Ext.py`** — extended version covering CLEVR-Hans7 and Kandinsky patterns, plus
  the reasoning-framework ablation and a lightweight DeepProbLog baseline.
- **`rq3_dim_sweep_hans7.py`** — the DDA latent-dimension sweep (DDA on vs off across
  a grid of initial dimensions and supervision ratios) that produces the correlation-
  matrix visualisations (Figure 2).
- **`CLEVR_HANS7_EVAL.py`** — standalone evaluator for the sweep checkpoints; restores
  DDA-adjusted dimensions and reports train/test concept accuracy.

Run any script with `--help` for its full argument list; each begins with a docstring
describing its inputs and the exact outputs it writes.
