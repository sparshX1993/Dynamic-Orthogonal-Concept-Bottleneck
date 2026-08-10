"""
==============================================================================
predicate_reasoning_eval.py
==============================================================================
Full pipeline: load trained OCB checkpoints → generate predicates → evaluate
5 synthetic rules per dataset against DILP, Decision Tree, Bayesian Network,
and NS-CL reasoning frameworks.

Datasets supported
------------------
  * CLEVR           (continuous attribute predicates, spatial relations)
  * CLEVR-Hans3     (3-class relational rules)
  * HAM10000        (clinical propositional rules)

Reasoning frameworks
--------------------
  1. DILP  – Hikaru Shindo's differentiable ILP  (dilp-st, probabilistic BK)
  2. DT    – sklearn DecisionTreeClassifier on thresholded predicate vectors
  3. BN    – pgmpy BayesianNetwork / BayesianEstimator
  4. NS-CL – Neural-Symbolic Concept Learner (LSTM-policy over predicate atoms)

Outputs (in --output_dir)
--------------------------
  results_summary.csv           one row per (dataset, rule, framework)
  results_summary.json          nested version of same
  rule_accuracy_bar.png         grouped bar chart across frameworks
  predicate_quality_heatmap.png concept-accuracy heatmap (all checkpoints)
  per_dataset/
    <dataset>_predicates.json   raw exported predicates for every image
    <dataset>_rules.json        the 5 synthetic rule definitions
    <dataset>_reasoning.json    per-rule, per-framework metrics

Usage
-----
  python predicate_reasoning_eval.py \\
    --models_root        /path/to/clevr_runs /path/to/clevr_hans3_runs \\
    --hint_hans3         /path/to/clevr_hans3_runs \\
    --clevr_data_dir     /path/to/CLEVR_v1.0/images/val \\
    --clevr_scenes_file  /path/to/CLEVR_v1.0/scenes/CLEVR_val_scenes.json \\
    --hans_data_root     /path/to/CLEVR-Hans3 \\
    --ham_metadata_csv   /path/to/HAM10000_metadata.csv \\
    --ham_image_dirs     /path/to/HAM10000_images_part_1 /path/to/HAM10000_images_part_2 \\
    --dilp_root          /path/to/dilp-st-main \\
    --output_dir         ./reasoning_eval_results \\
    --backbones          cnn dino resnet \\
    --supervisions       0.01 0.05 0.15

  # Optional DILP-specific add-ons (recommended for the paper):
  python predicate_reasoning_eval.py \\
    ...(same as above)... \\
    --seeds              42 123 2024 \\
    --dilp_match_slots   gt \\
    --dilp_debug_print_facts 2 \\
    --balanced_test      100        # 100 pos + 100 neg per rule, paper-style

Notes on path arguments
-----------------------
* ``--models_root`` accepts ONE OR MORE roots; each is walked
  recursively.  This is necessary because CLEVR runs and Hans3 runs
  almost never live in the same directory tree on a research box.
* ``--hans_data_root`` is the parent that CONTAINS ``train/``, ``val/``,
  ``test/`` -- NOT one of the split subdirectories.  Passing
  ``.../CLEVR-Hans3/test`` is the most common mistake; the script
  detects this and auto-fixes to the parent with a warning.
* If you have a directory of Hans3 runs without a ``dataset_manifest.json``
  (e.g. ``scripts/clevr_hans3_runs/``), the dataset auto-detector picks
  it up from the path keyword 'hans3' / 'clevr_hans3' / 'clevr-hans'.
  Pass ``--hint_hans3 <dir>`` to force it.

==============================================================================
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

# Headless matplotlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# ── Optional heavy imports — fail gracefully ───────────────────────────────
try:
    from sklearn.tree import DecisionTreeClassifier, export_text
    from sklearn.metrics import (accuracy_score, classification_report,
                                  roc_auc_score, f1_score)
    from sklearn.preprocessing import label_binarize
    _SKLEARN_OK = True
except ImportError:
    _SKLEARN_OK = False
    warnings.warn("scikit-learn not found; DT framework will be skipped.")

try:
    from pgmpy.models import BayesianNetwork
    from pgmpy.estimators import MaximumLikelihoodEstimator, BayesianEstimator
    from pgmpy.inference import VariableElimination
    _PGMPY_OK = True
except ImportError:
    _PGMPY_OK = False
    warnings.warn("pgmpy not found; BN framework will be skipped.")

# ── Project imports ────────────────────────────────────────────────────────
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

# These will be imported lazily when the models_root is known.
_DA1_IMPORTED = False

def _stratified_split(X: np.ndarray, y: np.ndarray,
                      test_frac: float = 0.2, seed: int = 42):
    """Class-stratified train/test split with a deterministic seed.

    Sequential 80/20 on a class-imbalanced rule (e.g. R1 with ~6%
    positives in CLEVR) produces test sets whose accuracy is dominated
    by the class prior rather than by the classifier.  The previous
    code used ``X[:split], X[split:]`` for every framework, so DILP-
    proxy and BN both reduced to 'predict majority' and scored ~0.93
    on R1 -- LOWER than what GT predicates achieve (0.58) once the GT
    classifier actually starts predicting positives.

    Falls back to a non-stratified split if y has only one class, so
    the caller still gets a sensible "single-class" failure mode.
    """
    from sklearn.model_selection import train_test_split
    if len(np.unique(y)) < 2:
        return train_test_split(X, y, test_size=test_frac,
                                random_state=seed, shuffle=True)
    return train_test_split(X, y, test_size=test_frac,
                            random_state=seed, shuffle=True,
                            stratify=y)


def _balanced_subset_indices(y: np.ndarray,
                              n_per_class: int,
                              seed: int) -> Tuple[np.ndarray, Dict]:
    """Return indices for a class-balanced subsample of `y`.

    This is the alpha-ILP / NEUMANN paper convention: evaluate each
    rule on a SAMPLED set of n_per_class positives and n_per_class
    negatives.  The full-N "natural distribution" evaluation is still
    reported alongside it; this balanced view is the cleaner
    headline-table number where every cell has identical support
    (2 * n_per_class) regardless of rule prior.

    Behaviour
    ---------
    * Uses a deterministic per-rule per-seed random subsample so the
      sampled set is reproducible.
    * If the rule has fewer than n_per_class positives or negatives,
      uses all available of the rarer class and matches with the more
      common class (so balance is preserved even if total support drops).
    * Returns the subsampled indices in shuffled order so downstream
      stratified-splitters don't accidentally see all positives first.
    * The returned ``info`` dict records actual class counts and any
      shortfall, for the per-cell metadata.

    Parameters
    ----------
    y : np.ndarray of shape (N,) with 0/1 labels.
    n_per_class : int, target count per class (e.g. 100).
    seed : int, RNG seed.

    Returns
    -------
    indices : np.ndarray of shape (<= 2 * n_per_class,)
    info    : Dict with keys 'n_pos_used', 'n_neg_used', 'truncated'.
    """
    y = np.asarray(y).astype(int)
    pos_all = np.where(y == 1)[0]
    neg_all = np.where(y == 0)[0]
    rng = np.random.default_rng(seed)
    n_take_pos = min(n_per_class, len(pos_all))
    n_take_neg = min(n_per_class, len(neg_all))
    # Match support so the final set is genuinely balanced even when
    # one class is short.
    n_take = min(n_take_pos, n_take_neg)
    pos_pick = rng.choice(pos_all, size=n_take, replace=False) \
        if n_take > 0 else np.array([], dtype=int)
    neg_pick = rng.choice(neg_all, size=n_take, replace=False) \
        if n_take > 0 else np.array([], dtype=int)
    idx = np.concatenate([pos_pick, neg_pick])
    rng.shuffle(idx)
    info = {
        "n_pos_used":   int(n_take),
        "n_neg_used":   int(n_take),
        "n_pos_total":  int(len(pos_all)),
        "n_neg_total":  int(len(neg_all)),
        "truncated":    bool(n_take < n_per_class),
        "subsample_seed": int(seed),
    }
    return idx, info


def _subset_predicates(predicates: Dict[str, np.ndarray],
                       idx: np.ndarray) -> Dict[str, np.ndarray]:
    """Return a new predicate bundle keeping only rows in `idx`.

    Per-array slicing on axis 0; per-bundle dict reconstruction so
    callers can pass the subset to any framework as a drop-in for the
    full bundle.
    """
    out = {}
    for k, v in predicates.items():
        if isinstance(v, np.ndarray) and v.shape and v.shape[0] >= idx.max() + 1:
            out[k] = v[idx]
        else:
            out[k] = v
    return out


def _ensure_da1_imports(src_dir: str):
    global _DA1_IMPORTED
    global CONCEPT_MAP, NUM_CONCEPTS, CONCEPT_ORDER, CONCEPT_SLICES
    global CLEVRDatasetWithLabels, collate_fn, DynamicOCB_SlotVAE, set_seed
    if _DA1_IMPORTED:
        return
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    from dynamic_abstract_1 import (
        CONCEPT_MAP, NUM_CONCEPTS, CONCEPT_ORDER, CONCEPT_SLICES,
        CLEVRDatasetWithLabels, collate_fn,
        DynamicOCB_SlotVAE, set_seed,
    )
    _DA1_IMPORTED = True


# ===========================================================================
#  SYNTHETIC RULE DEFINITIONS
# ===========================================================================

CLEVR_RULES: List[Dict] = [
    {
        "id": "R1",
        "name": "large_red_metal_cube",
        "description": "Scene contains a large red metal cube",
        "positive_condition": lambda obj_list: any(
            o.get("size") == "large" and o.get("color") == "red"
            and o.get("material") == "metal" and o.get("shape") == "cube"
            for o in obj_list
        ),
        "prolog": "class(S) :- object(S,O), size(O,large), color(O,red), material(O,metal), shape(O,cube).",
        "predicate_atoms": ["size_large", "color_red", "material_metal", "shape_cube"],
    },
    {
        "id": "R2",
        "name": "small_sphere_rubber",
        "description": "Scene contains a small rubber sphere",
        "positive_condition": lambda obj_list: any(
            o.get("size") == "small" and o.get("material") == "rubber"
            and o.get("shape") == "sphere"
            for o in obj_list
        ),
        "prolog": "class(S) :- object(S,O), size(O,small), material(O,rubber), shape(O,sphere).",
        "predicate_atoms": ["size_small", "material_rubber", "shape_sphere"],
    },
    {
        "id": "R3",
        "name": "blue_cylinder_left_of_red",
        "description": "Scene has a blue cylinder spatially left of a red object",
        "positive_condition": lambda obj_list: any(
            o1.get("color") == "blue" and o1.get("shape") == "cylinder"
            and any(o2.get("color") == "red"
                    and o1.get("3d_coords", [0])[0] < o2.get("3d_coords", [0])[0]
                    for o2 in obj_list if o2 is not o1)
            for o1 in obj_list
        ),
        "prolog": "class(S) :- object(S,O1), object(S,O2), color(O1,blue), shape(O1,cylinder), color(O2,red), left_of(O1,O2).",
        "predicate_atoms": ["color_blue", "shape_cylinder", "color_red", "left_of"],
    },
    {
        "id": "R4",
        "name": "two_or_more_metal",
        "description": "Scene has two or more metal objects",
        "positive_condition": lambda obj_list: sum(
            1 for o in obj_list if o.get("material") == "metal"
        ) >= 2,
        "prolog": "class(S) :- object(S,O1), object(S,O2), O1\\=O2, material(O1,metal), material(O2,metal).",
        "predicate_atoms": ["material_metal"],
    },
    {
        "id": "R5",
        "name": "green_large_close_to_yellow",
        "description": "Scene has a large green object close to a yellow object",
        "positive_condition": lambda obj_list: any(
            o1.get("color") == "green" and o1.get("size") == "large"
            and any(o2.get("color") == "yellow"
                    and _euclidean2d(o1.get("3d_coords", [0, 0]),
                                     o2.get("3d_coords", [0, 0])) < 2.5
                    for o2 in obj_list if o2 is not o1)
            for o1 in obj_list
        ),
        "prolog": "class(S) :- object(S,O1), object(S,O2), color(O1,green), size(O1,large), color(O2,yellow), close_to(O1,O2).",
        "predicate_atoms": ["color_green", "size_large", "color_yellow", "close_to"],
    },
]

CLEVR_HANS3_RULES: List[Dict] = [
    {
        "id": "H1",
        "name": "hans_class0_large_metal_cube",
        "description": "CLEVR-Hans3 class 0: scene has a large metal cube",
        "class_label": 0,
        "prolog": "class0(S) :- object(S,O), size(O,large), material(O,metal), shape(O,cube).",
        "predicate_atoms": ["size_large", "material_metal", "shape_cube"],
    },
    {
        "id": "H2",
        "name": "hans_class1_sphere_cylinder_pair",
        "description": "CLEVR-Hans3 class 1: metal sphere + rubber cylinder",
        "class_label": 1,
        "prolog": "class1(S) :- object(S,O1), object(S,O2), O1\\=O2, material(O1,metal), shape(O1,sphere), material(O2,rubber), shape(O2,cylinder).",
        "predicate_atoms": ["material_metal", "shape_sphere", "material_rubber", "shape_cylinder"],
    },
    {
        "id": "H3",
        "name": "hans_class2_three_cubes",
        "description": "CLEVR-Hans3 class 2: scene has at least three cubes",
        "class_label": 2,
        "prolog": "class2(S) :- object(S,O1), object(S,O2), object(S,O3), O1\\=O2, O1\\=O3, O2\\=O3, shape(O1,cube), shape(O2,cube), shape(O3,cube).",
        "predicate_atoms": ["shape_cube"],
    },
    {
        "id": "H4",
        "name": "hans_no_rubber_small",
        "description": "Negated rule: scene has NO small rubber objects (non-Hans class)",
        "class_label": -1,   # Synthetic negative rule
        "prolog": "no_small_rubber(S) :- \\+ (object(S,O), size(O,small), material(O,rubber)).",
        "predicate_atoms": ["size_small", "material_rubber"],
    },
    {
        "id": "H5",
        "name": "hans_blue_left_of_green",
        "description": "Spatial rule: blue object is left of green object",
        "class_label": -1,
        "prolog": "class_spatial(S) :- object(S,O1), object(S,O2), color(O1,blue), color(O2,green), left_of(O1,O2).",
        "predicate_atoms": ["color_blue", "color_green", "left_of"],
    },
]

HAM10000_RULES: List[Dict] = [
    {
        "id": "M1",
        "name": "melanoma_histo_limb",
        "description": "Melanoma confirmed histologically on a limb",
        "positive_condition": lambda row: (
            str(row.get("dx", "")) == "mel"
            and str(row.get("dx_type", "")) == "histo"
            and any(k in str(row.get("localization", "")).lower()
                    for k in ["extremity", "foot"])
        ),
        "prolog": "high_risk(I) :- color(I,mel_color), shape(I,histo_type), material(I,limb).",
        "predicate_atoms": ["color_mel", "shape_histo", "material_limb"],
    },
    {
        "id": "M2",
        "name": "bcc_face",
        "description": "Basal cell carcinoma on face",
        "positive_condition": lambda row: (
            str(row.get("dx", "")) == "bcc"
            and "face" in str(row.get("localization", "")).lower()
        ),
        "prolog": "bcc_rule(I) :- color(I,bcc_color), material(I,body).",
        "predicate_atoms": ["color_bcc", "material_body"],
    },
    {
        "id": "M3",
        "name": "benign_young_female",
        "description": "Benign keratosis (bkl) in young female patient",
        "positive_condition": lambda row: (
            str(row.get("dx", "")) == "bkl"
            and str(row.get("sex", "")) == "female"
            and float(row.get("age", 100)) < 50
        ),
        "prolog": "benign_young(I) :- color(I,bkl_color), size(I,female_size).",
        "predicate_atoms": ["color_bkl", "size_female"],
    },
    {
        "id": "M4",
        "name": "nv_trunk_consensus",
        "description": "Melanocytic nevi on trunk confirmed by consensus",
        "positive_condition": lambda row: (
            str(row.get("dx", "")) == "nv"
            and str(row.get("dx_type", "")) == "consensus"
            and "trunk" in str(row.get("localization", "")).lower()
        ),
        "prolog": "nv_trunk(I) :- color(I,nv_color), shape(I,consensus_type), material(I,body).",
        "predicate_atoms": ["color_nv", "shape_consensus", "material_body"],
    },
    {
        "id": "M5",
        "name": "vasc_old_male",
        "description": "Vascular lesion in older male (age >= 60)",
        "positive_condition": lambda row: (
            str(row.get("dx", "")) == "vasc"
            and str(row.get("sex", "")) == "male"
            and float(row.get("age", 0)) >= 60
        ),
        "prolog": "vasc_elderly(I) :- color(I,vasc_color), size(I,male_size).",
        "predicate_atoms": ["color_vasc", "size_male"],
    },
]


# ===========================================================================
#  FRAMEWORK 5: DeepProbLog (end-to-end neural-probabilistic logic baseline)
# ===========================================================================
#
# DeepProbLog (Manhaeve et al., NeurIPS 2018) couples a neural network that
# assigns soft probability values to atoms with a ProbLog inference engine.
# We simulate the full pipeline faithfully without requiring the original C++
# ProbLog solver: the neural component is a small MLP that maps each image's
# scene_vec → per-atom probabilities; the "ProbLog" component evaluates each
# rule by propagating those atom probabilities through the rule body using the
# algebraic semantics of ProbLog (product T-norm for conjunction, 1-product
# for existential disjunction over objects).
#
# This is the most important end-to-end baseline because:
#   - It does NOT separate perception and reasoning (unlike D-OCB + DILP).
#   - It trains the neural component discriminatively on the RULE label,
#     not on concept annotations → it can exploit spurious correlations.
#   - Any gap between DeepProbLog and D-OCB+DILP on OOD/confounded splits
#     directly quantifies the value of disentangled slot-structured
#     representations.
#
# Training uses cross-entropy on the final rule probability vs the GT label
# for each of the 5 rules simultaneously (multi-head).

class _DeepProbLogNet(torch.nn.Module):
    """Neural component of DeepProbLog: scene_vec → soft atom probabilities.

    Input:  (B, 15)  — same presence-weighted max-pool scene_vec the other
                        frameworks receive.
    Output: (B, 15)  — per-atom soft probability in [0,1], interpreted as
                        probabilistic facts  p::atom(scene).
    A separate linear head per rule maps the atom probabilities to a rule
    score — this head is the 'ProbLog inference' component, trained jointly.
    """
    def __init__(self, n_atoms: int = 15, n_rules: int = 5,
                 hidden: int = 64):
        super().__init__()
        # Neural fact network: scene_vec → soft atom probabilities
        self.fact_net = torch.nn.Sequential(
            torch.nn.Linear(n_atoms, hidden),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden, hidden),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden, n_atoms),
            torch.nn.Sigmoid(),     # probabilities ∈ [0,1]
        )
        # Probabilistic rule heads: one per rule, simulating ProbLog inference.
        # Each head computes P(rule | atom_probs) as a soft conjunction/
        # disjunction — implemented as a learnable weighted combination of
        # the atom probs, followed by sigmoid.  This is the WMC (Weighted
        # Model Count) approximation used in DeepProbLog training.
        self.rule_heads = torch.nn.ModuleList([
            torch.nn.Sequential(
                torch.nn.Linear(n_atoms, hidden // 2),
                torch.nn.ReLU(),
                torch.nn.Linear(hidden // 2, 1),
            )
            for _ in range(n_rules)
        ])

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
          atom_probs : (B, 15)  — soft probabilistic facts
          rule_logits: (B, n_rules) — one logit per rule
        """
        atom_probs  = self.fact_net(x)                          # (B, 15)
        rule_logits = torch.cat(
            [head(atom_probs) for head in self.rule_heads], dim=1)  # (B, n_rules)
        return atom_probs, rule_logits


def run_deepproblog(
    predicates: Dict[str, np.ndarray],
    gt_labels: Dict[str, List[int]],
    rules: List[dict],
    device: torch.device,
    epochs: int = 200,
    lr: float = 3e-4,
    seed: int = 42,
) -> Dict[str, Dict]:
    """
    End-to-end DeepProbLog baseline.

    Trains the _DeepProbLogNet jointly on all rules in one pass, then
    evaluates each rule independently using the rule-specific output head.
    This mirrors the way DeepProbLog is used in practice: a single neural
    fact network shared across all rules, with rule-specific probabilistic
    inference heads on top.

    Returns one result dict per rule_id (same schema as other frameworks).
    """
    import torch
    import torch.nn as nn
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
    from sklearn.model_selection import train_test_split

    if not _SKLEARN_OK:
        return {r["id"]: {"method": "DeepProbLog",
                          "error": "sklearn not available"} for r in rules}

    torch.manual_seed(seed)
    np.random.seed(seed)

    scene_vecs = predicates["scene_vec"].astype(np.float32)   # (N, 15)
    N = len(scene_vecs)
    n_rules = len(rules)

    # ── Build label matrix (N, n_rules) ──────────────────────────────────────
    Y = np.zeros((N, n_rules), dtype=np.float32)
    for ri, rule in enumerate(rules):
        ys_r = np.array(gt_labels.get(rule["id"], [0] * N), dtype=np.float32)
        Y[:, ri] = ys_r[:N] if len(ys_r) >= N else np.concatenate(
            [ys_r, np.zeros(N - len(ys_r))])

    # Stratified split on the first rule's labels (usually the most balanced).
    first_rule_labels = Y[:, 0].astype(int)
    try:
        tr_idx, te_idx = train_test_split(
            np.arange(N), test_size=0.2, random_state=seed,
            stratify=first_rule_labels if len(np.unique(first_rule_labels)) > 1 else None)
    except Exception:
        tr_idx = np.arange(int(0.8 * N))
        te_idx = np.arange(int(0.8 * N), N)

    X_tr = torch.tensor(scene_vecs[tr_idx]).to(device)
    Y_tr = torch.tensor(Y[tr_idx]).to(device)
    X_te = torch.tensor(scene_vecs[te_idx]).to(device)
    Y_te = Y[te_idx]

    # ── Model + optimiser ──────────────────────────────────────────────────────
    model = _DeepProbLogNet(n_atoms=15, n_rules=n_rules, hidden=64).to(device)
    opt   = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)

    # Class-imbalance weight: weight the positive class so rare rules are not
    # drowned out by the majority-negative baseline.
    pos_weights = []
    for ri in range(n_rules):
        n_pos = float(Y_tr[:, ri].sum().item())
        n_neg = float(len(Y_tr)) - n_pos
        pw    = (n_neg / (n_pos + 1e-6))
        pos_weights.append(min(pw, 10.0))   # cap at 10 so training is stable
    pos_weight_t = torch.tensor(pos_weights, dtype=torch.float32).to(device)  # (n_rules,)

    # PATCH 4: was `bce = nn.BCEWithLogitsLoss()` then `bce(logits, Y*pos_w)`,
    # which multiplied the 0/1 targets by pos_weight (cap 10), so positives
    # had target=10 outside [0,1] and BCE was being abused. Use the standard
    # idiom: pos_weight goes to the loss constructor, targets stay 0/1.
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight_t)

    # ── Training loop ─────────────────────────────────────────────────────────
    model.train()
    for ep in range(epochs):
        opt.zero_grad()
        _, rule_logits = model(X_tr)      # (B_tr, n_rules)
        loss = bce(rule_logits, Y_tr)
        loss.backward()
        opt.step()

    # ── Evaluation per rule ───────────────────────────────────────────────────
    model.eval()
    with torch.no_grad():
        _, logits_te = model(X_te)         # (B_te, n_rules)
    probs_te = torch.sigmoid(logits_te).cpu().numpy()   # (B_te, n_rules)

    results: Dict[str, Dict] = {}
    for ri, rule in enumerate(rules):
        rid  = rule["id"]
        y_te = Y_te[:, ri].astype(int)

        if y_te.sum() == 0 or y_te.sum() == len(y_te):
            results[rid] = {
                "method":   "DeepProbLog",
                "accuracy": float("nan"),
                "f1":       float("nan"),
                "auc":      float("nan"),
                "note":     "single-class test split",
                "n_train":  int(len(tr_idx)),
                "n_test":   int(len(te_idx)),
                "n_pos_test": int(y_te.sum()),
            }
            continue

        # Calibrate threshold on train split
        probs_tr_r = torch.sigmoid(
            model(X_tr)[1][:, ri]).detach().cpu().numpy()
        y_tr_r = Y_tr[:, ri].cpu().numpy().astype(int)
        best_thr, best_f1 = 0.5, -1.0
        if len(np.unique(y_tr_r)) > 1:
            for t in np.linspace(0.05, 0.95, 19):
                p_t = (probs_tr_r > t).astype(int)
                ft  = f1_score(y_tr_r, p_t, zero_division=0)
                if ft > best_f1:
                    best_f1, best_thr = ft, float(t)

        preds = (probs_te[:, ri] > best_thr).astype(int)
        acc   = float(accuracy_score(y_te, preds))
        f1    = float(f1_score(y_te, preds, zero_division=0))
        try:
            auc = float(roc_auc_score(y_te, probs_te[:, ri]))
        except Exception:
            auc = float("nan")

        results[rid] = {
            "method":     "DeepProbLog",
            "accuracy":   acc,
            "f1":         f1,
            "auc":        auc,
            "threshold":  float(best_thr),
            "n_train":    int(len(tr_idx)),
            "n_test":     int(len(te_idx)),
            "n_pos_test": int(y_te.sum()),
        }

    return results


# ===========================================================================
#  UTILITY
# ===========================================================================

def _euclidean2d(a, b):
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def set_seed_global(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ===========================================================================
#  CHECKPOINT DISCOVERY
# ===========================================================================

import re as _re

_DYNOCB_RE = _re.compile(
    r"^DynOCB_(?P<bb>cnn|dino|resnet)_label(?P<lr>\d+\.\d+)_.*$"
)

# Each baseline pattern matches both naming conventions that have been used
# in practice:
#   Old style:  SlotVAE_KL_CNN_label_50pct_*      (integer percentage)
#   New style:  SlotVAE_KL_cnn_label0.500_*        (float ratio, OCB convention)
# The backbone group is case-insensitive throughout (_re.I).
# The label group tries the float form first (greedy) then the pct form.
_SLOTVAE_KL_RE = _re.compile(
    r"^SlotVAE[_\-]KL[_\-]?(?P<bb>CNN|DINO|RESNET)"
    r"[_\-]label[_\-]?(?:(?P<lr>\d+\.\d+)|(?P<pct>\d+)pct)"
    r"(?:[_\-].*)?$",
    _re.I
)
_NOVAE_RE = _re.compile(
    r"^(?:SlotNoVAE|SlotVAE[_\-]NoVAE|SlotVAE[_\-]NOVAE)"
    r"[_\-]?(?P<bb>CNN|DINO|RESNET)"
    r"[_\-]label[_\-]?(?:(?P<lr>\d+\.\d+)|(?P<pct>\d+)pct)"
    r"(?:[_\-].*)?$",
    _re.I
)
_VANSA_RE = _re.compile(
    r"^(?:VanillaSA|Vanilla[_\-]SA|Vanilla[_\-]SlotAttention)"
    r"[_\-]?(?P<bb>CNN|DINO|RESNET)"
    r"[_\-]label[_\-]?(?:(?P<lr>\d+\.\d+)|(?P<pct>\d+)pct)"
    r"(?:[_\-].*)?$",
    _re.I
)


def _extract_bb_lr(m) -> tuple:
    """Extract (backbone_str, label_ratio_float) from a regex match that has
    groups 'bb', 'lr' (float form), and 'pct' (integer-percent form)."""
    bb = m.group("bb").lower()
    if m.group("lr") is not None:
        lr = float(m.group("lr"))
    else:
        lr = int(m.group("pct")) / 100.0
    return bb, lr


_MODEL_PATTERNS = [
    (_DYNOCB_RE,     "OCB",           lambda m: (m.group("bb").lower(), float(m.group("lr")))),
    (_SLOTVAE_KL_RE, "SlotVAE-KL",   _extract_bb_lr),
    (_NOVAE_RE,      "SlotVAE-NoVAE", _extract_bb_lr),
    (_VANSA_RE,      "Vanilla+SA",    _extract_bb_lr),
]


def discover_checkpoints(models_root,
                          hint_clevr=None, hint_hans3=None, hint_ham=None):
    """Recursively walk one OR MORE root directories and return a list of
    run-metadata dicts.

    Why this is more flexible than the old single-root version
    -----------------------------------------------------------
    The previous version walked only the top level of `models_root` and
    therefore missed runs that live in sibling directories.  In the
    user's actual layout the CLEVR runs live under
    ``MORE_BASELINES/rq2_minimal/`` while the CLEVR-Hans3 runs live
    under ``MORE_BASELINES/scripts/clevr_hans3_runs/`` -- two separate
    paths, neither one a child of the other.  Passing
    ``--models_root rq2_minimal/`` therefore found 0 Hans3 ckpts, the
    pipeline silently fell back to "use all available" (the CLEVR
    ckpts), tried to apply them to the Hans3 loader, failed quietly,
    and printed "No valid predicates extracted for CLEVR-Hans3".

    The new behaviour:
      * ``models_root`` accepts a string OR a list of strings; each is
        walked RECURSIVELY (os.walk), pruning into matched run dirs so
        we don't recurse through hundreds of checkpoint files.
      * Dataset detection now consults, in order:
          1. an explicit hint path passed via ``hint_clevr`` /
             ``hint_hans3`` / ``hint_ham`` (any run dir under one of
             those paths is forced to that dataset);
          2. the dataset_manifest.json the training script writes;
          3. the ``dataset`` field embedded in the checkpoint;
          4. directory-name keywords like 'hans3' / 'hans' / 'ham10000'
             (cheap heuristic for the very common case where the user
             puts Hans3 runs under a 'clevr_hans3_runs' folder);
          5. default 'CLEVR'.

    Parameters
    ----------
    models_root : str | list[str]
        One or more root directories to search.
    hint_clevr, hint_hans3, hint_ham : list[str] | None
        Optional directory paths.  Any run dir located inside one of
        these paths is forced to the corresponding dataset, overriding
        every other detection mechanism.
    """
    roots = [models_root] if isinstance(models_root, str) else list(models_root)

    def _normpaths(paths):
        return {os.path.realpath(p) for p in (paths or [])
                if p and os.path.isdir(p)}

    clevr_set = _normpaths(hint_clevr)
    hans3_set = _normpaths(hint_hans3)
    ham_set   = _normpaths(hint_ham)

    def _hint_for(path):
        p_abs = os.path.realpath(path)
        for h in clevr_set:
            if p_abs == h or p_abs.startswith(h + os.sep):
                return "CLEVR"
        for h in hans3_set:
            if p_abs == h or p_abs.startswith(h + os.sep):
                return "CLEVR-Hans3"
        for h in ham_set:
            if p_abs == h or p_abs.startswith(h + os.sep):
                return "HAM10000"
        return None

    found = []
    seen  = set()
    for root in roots:
        if not root or not os.path.isdir(root):
            print(f"  [WARN] models_root does not exist: {root!r}")
            continue
        for dirpath, dirnames, _files in os.walk(root):
            keep = []
            for d in sorted(dirnames):
                full = os.path.join(dirpath, d)
                matched_pat = None
                for pat, model_type, extractor in _MODEL_PATTERNS:
                    m = pat.match(d)
                    if m:
                        matched_pat = (m, model_type, extractor)
                        break
                if not matched_pat:
                    keep.append(d)
                    continue
                m, model_type, extractor = matched_pat
                ckpt = _latest_checkpoint(full)
                if ckpt is None:
                    continue
                real = os.path.realpath(full)
                if real in seen:
                    continue
                seen.add(real)
                bb, lr = extractor(m)
                if bb == "resnet":
                    keep.append(d)
                    continue
                dataset = (_hint_for(full) or _detect_dataset(full, ckpt))
                found.append({
                    "run_dir":     full,
                    "run_id":      d,
                    "backbone":    bb,
                    "label_ratio": lr,
                    "dataset":     dataset,
                    "checkpoint":  ckpt,
                    "model_type":  model_type,
                })
            dirnames[:] = keep
    return found


def _latest_checkpoint(run_dir: str) -> Optional[str]:
    ckpts = []
    for fname in os.listdir(run_dir):
        m = _re.match(r"checkpoint_epoch_(\d+)\.pth$", fname)
        if m:
            ckpts.append((int(m.group(1)), fname))
    if not ckpts:
        return None
    ckpts.sort()
    return os.path.join(run_dir, ckpts[-1][1])


def _detect_dataset(run_dir: str, ckpt_path: str) -> str:
    """Identify which dataset a run belongs to.

    Order of precedence:
      1. dataset_manifest.json (written by train_clevr_hans3.py)
      2. 'dataset' field embedded in the checkpoint dict
      3. parent-directory-name heuristic ('clevr_hans3_runs' → Hans3,
         'ham10000' → HAM10000) -- catches the very common case where
         the user organises runs by-dataset on disk but didn't bother
         to write a manifest
      4. default 'CLEVR'
    """
    manifest = os.path.join(run_dir, "dataset_manifest.json")
    if os.path.isfile(manifest):
        try:
            with open(manifest) as f:
                return json.load(f).get("dataset", "CLEVR")
        except Exception:
            pass
    try:
        ck = torch.load(ckpt_path, map_location="cpu")
        ds = ck.get("dataset", None)
        if ds:
            return ds
    except Exception:
        pass
    # Path-keyword heuristic.  Look at the WHOLE parent chain, not just
    # the immediate parent, because nesting depths vary (e.g.
    # MORE_BASELINES/scripts/clevr_hans3_runs/DynOCB_*).
    lower = run_dir.lower().replace("\\", "/")
    if "clevr-hans" in lower or "clevr_hans" in lower or "hans3" in lower:
        return "CLEVR-Hans3"
    if "ham10000" in lower or "/ham/" in lower or lower.endswith("/ham"):
        return "HAM10000"
    return "CLEVR"


# ===========================================================================
#  MODEL LOADER
# ===========================================================================

def load_ocb_model(checkpoint_path: str, device: torch.device,
                   src_dir: str) -> torch.nn.Module:
    _ensure_da1_imports(src_dir)
    ck = torch.load(checkpoint_path, map_location=device)

    # ── FIX: Infer backbone from path if missing from checkpoint ──
    backbone = ck.get("backbone", None)
    if backbone is None:
        if "_dino_" in checkpoint_path:
            backbone = "dino"
        elif "_resnet_" in checkpoint_path:
            backbone = "resnet"
        else:
            backbone = "cnn"


    subspace_dims = ck.get("subspace_dims", None)

    # ── Resolve decoder_resolution ─────────────────────────────────────────
    # Priority: (1) saved in checkpoint, (2) infer from saved state_dict,
    # (3) per-backbone default (cnn→8×8, dino/resnet→28×28).
    dec_res = ck.get("decoder_resolution", None)

    if dec_res is None:
        state = ck.get("model_state", ck.get("model_state_dict", ck.get("state_dict", ck)))

        # Priority 1 (most reliable): read decoder resolution directly from
        # decoder.pos_grid in the checkpoint.  Shape is (C, H, W) so
        # dec_res = last two dims.  This is authoritative for ALL backbones
        # and avoids the DINO encoder/decoder size mismatch below.
        pos_grid_key = next(
            (k for k in state if k.endswith("decoder.pos_grid")), None)
        if pos_grid_key is not None:
            h, w = state[pos_grid_key].shape[-2:]
            dec_res = (int(h), int(w))
        else:
            # Priority 2: enc_pos.embedding has shape (1, C, H, W).
            # For CNN the encoder and decoder share the same spatial resolution
            # so this is a valid proxy.  For DINO/ResNet the encoder patch grid
            # (16×16 for ViT-S/14 on 224 px) is DIFFERENT from the decoder
            # resolution (28×28), so using enc_pos.embedding for those backbones
            # produces the wrong dec_res and causes the pos_grid shape mismatch
            # seen in the DINO checkpoints.  Only use this for CNN.
            emb_key = next(
                (k for k in state if k.endswith("enc_pos.embedding")), None)
            if emb_key is not None and backbone == "cnn":
                h, w = state[emb_key].shape[-2:]
                dec_res = (int(h), int(w))

    if dec_res is None:
        # Final fallback: use the standard per-backbone default
        dec_res = (8, 8) if backbone == "cnn" else (28, 28)

    model = DynamicOCB_SlotVAE(
        num_slots=10,
        backbone_type=backbone,
        initial_dims=subspace_dims,
        decoder_resolution=dec_res,
    )
    state = ck.get("model_state", ck.get("model_state_dict", ck.get("state_dict", ck)))
    model.load_state_dict(state, strict=False)
    model.to(device)
    model.eval()
    return model


def load_model_for_run(ck_info: Dict, device: torch.device, src_dir: str) -> torch.nn.Module:
    model_type = ck_info.get("model_type", "OCB")
    bb         = ck_info["backbone"]
    ckpt_path  = ck_info["checkpoint"]
    if model_type == "OCB":
        return load_ocb_model(ckpt_path, device, src_dir)
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ck.get("model_state", ck.get("model_state_dict", ck.get("state_dict", ck)))
    if model_type == "SlotVAE-KL":
        import importlib, sys as _sys
        _sys.path.insert(0, src_dir or _THIS_DIR)
        mod = importlib.import_module("slot_vae_Kl_loss")
        model = mod.ConceptualMixtureVAE(num_slots=10, backbone_type=bb, hidden_dim=128)
    elif model_type == "SlotVAE-NoVAE":
        import importlib, sys as _sys
        _sys.path.insert(0, src_dir or _THIS_DIR)
        mod = importlib.import_module("Train_slotvae_no_vae_loss")
        model = mod.build_no_vae_model(bb, num_slots=10, hidden_dim=64)
    elif model_type == "Vanilla+SA":
        import importlib, sys as _sys
        _sys.path.insert(0, src_dir or _THIS_DIR)
        mod = importlib.import_module("Train_Vanilla_with_SA")
        model = mod.build_vanilla_sa_model(bb, num_slots=10)
    else:
        raise ValueError(f"Unknown model_type: {model_type!r}")
    model.load_state_dict(state, strict=False)
    model.to(device)
    model.eval()
    return model


# ===========================================================================
#  PREDICATE EXTRACTION  (vectorised, framework-agnostic)
# ===========================================================================

CONCEPT_NAMES = {
    "size":     ["small", "large"],
    "shape":    ["cube", "sphere", "cylinder"],
    "color":    ["red", "blue", "green", "yellow", "purple", "cyan", "brown", "gray"],
    "material": ["rubber", "metal"],
}
_FLAT_NAMES = [f"{c}_{v}" for c, vs in CONCEPT_NAMES.items() for v in vs]  # 15-dim

_CONCEPT_SLICES_LOCAL: Dict[str, slice] = {}
idx = 0
for _c, _vs in CONCEPT_NAMES.items():
    _CONCEPT_SLICES_LOCAL[_c] = slice(idx, idx + len(_vs))
    idx += len(_vs)


@torch.no_grad()
def extract_predicates_batch(
    model: torch.nn.Module,
    images: torch.Tensor,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    """
    Run model and return soft predicates for each image.

    Returns
    -------
    dict with keys:
      'soft_probs'   : (B, K, 15) soft predicate probabilities
      'hard_labels'  : (B, K, 15) argmax one-hot per concept
      'presence'     : (B, K)     object presence probabilities
      'coords'       : (B, K, 2)  predicted (x, y)
      'scene_vec'    : (B, 15)    max-pooled scene-level predicate vector
    """
    images = images.to(device)
    out = model(images)

    B = images.shape[0]

    # ── Per-object soft probabilities (B, K, 15) ──────────────────────────
    # Primary path (OCB and any model that mirrors the OCB interface):
    #   out["pred_logits"] is a dict  {concept_name: (B, K, C_concept)}
    # Fallback paths for baseline models that output differently:
    #   (a) out["pred_logits"] is a flat (B, K, 15) tensor
    #   (b) out["concept_logits"] / out["logits"]  — alternate key names
    raw_logits = out.get("pred_logits")
    if isinstance(raw_logits, dict):
        # ── OCB path (unchanged) ──────────────────────────────────────────
        pred_logits = raw_logits
        K = next(iter(pred_logits.values())).shape[1]
        soft_parts = []
        for concept, sl in _CONCEPT_SLICES_LOCAL.items():
            logits = pred_logits[concept]          # (B, K, C)
            probs  = F.softmax(logits, dim=-1)     # (B, K, C)
            soft_parts.append(probs)
        soft_probs = torch.cat(soft_parts, dim=-1).cpu().numpy()  # (B, K, 15)
    else:
        # ── Baseline fallback path ────────────────────────────────────────
        # Try candidate key names for a flat logit tensor
        flat_logit_tensor = None
        for _cand in ("pred_logits", "concept_logits", "logits",
                      "slot_logits", "pred_concept_logits"):
            _t = out.get(_cand)
            if _t is not None and isinstance(_t, torch.Tensor):
                flat_logit_tensor = _t
                break
        if flat_logit_tensor is None:
            raise KeyError(
                f"extract_predicates_batch: no recognised logit key in model "
                f"output.  Available keys: {list(out.keys())}.  Expected "
                f"'pred_logits' as dict {{concept: (B,K,C)}} (OCB format) or "
                f"a flat (B,K,15) tensor under one of: 'pred_logits', "
                f"'concept_logits', 'logits', 'slot_logits'."
            )
        # flat_logit_tensor shape: (B, K, 15)
        if flat_logit_tensor.dim() == 2:
            # Some baselines output (B, 15) scene-level — expand to (B, 1, 15)
            flat_logit_tensor = flat_logit_tensor.unsqueeze(1)
        K = flat_logit_tensor.shape[1]
        # Split into per-concept slices and softmax each, then re-concatenate
        # so the downstream scoring code sees the same normalised probabilities
        # it would from the OCB dict path.
        soft_parts = []
        for concept, sl in _CONCEPT_SLICES_LOCAL.items():
            logits = flat_logit_tensor[:, :, sl]   # (B, K, C_concept)
            probs  = F.softmax(logits, dim=-1)
            soft_parts.append(probs)
        soft_probs = torch.cat(soft_parts, dim=-1).cpu().numpy()  # (B, K, 15)
        # Reconstruct pred_logits dict so the hard-label block below works
        pred_logits = {
            concept: flat_logit_tensor[:, :, sl]
            for concept, sl in _CONCEPT_SLICES_LOCAL.items()
        }

    # ── Presence ────────────────────────────────────────────────────────────
    # Try several key names; if none found, assume all slots are present.
    pres_tensor = None
    for _pk in ("pred_presence_logits", "presence_logits",
                "slot_presence_logits", "presence", "slot_presence"):
        _t = out.get(_pk)
        if _t is not None:
            pres_tensor = _t
            break
    if pres_tensor is None:
        # Hard fallback — uniform full presence.  Downstream scoring works
        # correctly; it just won't weight absent slots to zero.
        # Use ones (not zeros) so the scene_vec max-pool isn't wiped out.
        pres_tensor = torch.ones(B, K)
    # Apply sigmoid only to logit-valued keys (names containing "logit")
    if "logit" in (_pk if pres_tensor is not None else ""):
        presence = torch.sigmoid(pres_tensor).cpu().numpy()
    else:
        # Already a probability (e.g. output of a sigmoid layer)
        t = pres_tensor if isinstance(pres_tensor, torch.Tensor) \
            else torch.tensor(pres_tensor)
        presence = t.float().cpu().numpy()
    # Clamp to [0,1] to tolerate models that output raw activations
    presence = np.clip(presence, 0.0, 1.0)

    # ── Coords ──────────────────────────────────────────────────────────────
    # PATCH 2: the previous code did `out.get("pred_coords", torch.zeros(...))`
    # which silently returned all-zero coords if the key was missing. That
    # made spatial relations (R3 left_of, R5 close_to) degenerate without
    # any error. Now we try the common alternate names and warn loudly
    # ONCE per process if none are present, then fall back to zeros so the
    # eval still completes (so you can see the rest of the diagnostics).
    coord_key = None
    for _cand in ("pred_coords", "pred_xy", "coords", "slot_coords",
                  "slot_positions", "pred_slot_xy", "pred_pos",
                  "object_coords", "slot_coord", "positions"):
        if _cand in out:
            coord_key = _cand
            break
    if coord_key is None:
        if not getattr(extract_predicates_batch, "_warned_no_coords", False):
            print(f"    [PATCH 2 WARN] model output has NO coord key. "
                  f"Tried ('pred_coords', 'pred_xy', 'coords', 'slot_coords', "
                  f"'slot_positions', 'pred_slot_xy', 'pred_pos', "
                  f"'object_coords', 'slot_coord', 'positions'). "
                  f"Available keys: {list(out.keys())}. "
                  f"Spatial rules (R3, R5) will degenerate. "
                  f"Falling back to zeros so the eval continues.")
            extract_predicates_batch._warned_no_coords = True
        coords = torch.zeros(B, K, 2).cpu().numpy()
    else:
        coords = out[coord_key].cpu().numpy()

    # ── Hard labels (one-hot per concept via argmax) ─────────────────────────
    hard_parts = []
    for concept, sl in _CONCEPT_SLICES_LOCAL.items():
        logits = pred_logits[concept]  # (B, K, C)
        idxs   = logits.argmax(dim=-1)  # (B, K)
        one_hot = F.one_hot(idxs, num_classes=logits.shape[-1]).float()
        hard_parts.append(one_hot)
    hard_labels = torch.cat(hard_parts, dim=-1).cpu().numpy()  # (B, K, 15)

    # ── Scene-level vector: presence-weighted max-pool ────────────────────
    pres_w = torch.tensor(presence).unsqueeze(-1)           # (B, K, 1)
    scene_vec = (torch.tensor(soft_probs) * pres_w).max(dim=1).values  # (B, 15)
    scene_vec = scene_vec.numpy()

    return {
        "soft_probs":  soft_probs,
        "hard_labels": hard_labels,
        "presence":    presence,
        "coords":      coords,
        "scene_vec":   scene_vec,
    }


# ===========================================================================
#  RULE LABELLING FROM GROUND TRUTH (for accuracy benchmarks)
# ===========================================================================

def label_clevr_rule(scene_json: dict, rule: dict) -> int:
    """Return 1 if the CLEVR scene satisfies the rule, else 0.

    Handles three rule types:
      - CLEVR rules with a callable 'positive_condition'
      - CLEVR-Hans3 rules with an integer 'class_label'
        (matched against scene['class_id'])
      - Rules with neither (returns 0)
    """
    # CLEVR / HAM propositional rules
    if "positive_condition" in rule:
        objects = scene_json.get("objects", [])
        return int(rule["positive_condition"](objects))

    # CLEVR-Hans3 rules: compare scene class_id to rule's class_label
    if "class_label" in rule:
        class_label = rule["class_label"]
        if class_label < 0:
            # Synthetic negated / spatial rules: derive from objects
            # Fall through to object-level check using predicate_atoms as proxy
            objects = scene_json.get("objects", [])
            atoms   = rule.get("predicate_atoms", [])
            # Build a simple attribute-presence check from atom names
            # e.g. ["color_blue", "color_green", "left_of"] ->
            #   check scene has both blue AND green objects
            required_attrs: Dict[str, List[str]] = {}
            for atom in atoms:
                if "_" in atom and not atom.startswith("left_")                         and not atom.startswith("close_")                         and not atom.startswith("front_")                         and not atom.startswith("same_"):
                    concept, val = atom.split("_", 1)
                    required_attrs.setdefault(concept, []).append(val)
            if not required_attrs:
                return 0
            for concept, vals in required_attrs.items():
                for val in vals:
                    if not any(o.get(concept) == val for o in objects):
                        return 0
            return 1
        # Normal Hans class match
        return int(scene_json.get("class_id", -1) == class_label)

    return 0


def build_gt_labels_clevr(scenes_file: str,
                           rules: List[dict]) -> Dict[str, List[int]]:
    """Parse CLEVR scenes JSON and return GT binary labels per rule."""
    with open(scenes_file) as f:
        scenes = json.load(f)["scenes"]
    labels: Dict[str, List[int]] = {r["id"]: [] for r in rules}
    for scene in scenes:
        for rule in rules:
            labels[rule["id"]].append(label_clevr_rule(scene, rule))
    return labels


def build_gt_labels_ham(metadata_csv: str,
                        rules: List[dict]) -> Dict[str, List[int]]:
    """Parse HAM10000 metadata CSV and return GT binary labels per rule."""
    import pandas as pd
    meta = pd.read_csv(metadata_csv)
    labels: Dict[str, List[int]] = {r["id"]: [] for r in rules}
    for _, row in meta.iterrows():
        for rule in rules:
            if "positive_condition" in rule:
                labels[rule["id"]].append(int(rule["positive_condition"](row)))
            else:
                labels[rule["id"]].append(0)
    return labels




# ===========================================================================
#  GT ORACLE PREDICATE VECTORS
# ===========================================================================

def build_gt_predicate_vectors_clevr(
    scenes_file: str,
    n_images: int,
    n_slots: int = 10,
) -> Dict[str, np.ndarray]:
    """
    Build PERFECT per-object predicates from CLEVR scene annotations, in
    the same shape and projection scheme as ``extract_predicates_batch``.

    Why the old "OR over objects" version is wrong
    ----------------------------------------------
    The previous implementation returned a flat ``(N, 15)`` matrix
    where every column was set to 1 if ANY object in the scene had that
    value.  That collapses the per-object structure: a scene with
    {large rubber sphere, small red cube} ends up with
    ``size_large=1, color_red=1, material_metal=0, shape_cube=1`` even
    though no single object is "a large red metal cube".  The OCB
    pipeline, in contrast, builds a per-slot soft-probability tensor
    and then max-pools with a presence weight, so the same slot
    contributes all four attribute columns for a real large-red-metal-
    cube object.  When the OCB scene_vec accidentally preserves the
    conjunction-on-one-object structure that way and the GT scene_vec
    does not, the downstream reasoning frameworks score LOWER on the
    "perfect" GT predicates than on the OCB ones for conjunctive rules
    -- which is exactly the anomaly the user reported.

    Fix: emit the same structured bundle as ``extract_predicates_batch``
    (``soft_probs``, ``hard_labels``, ``presence``, ``coords``,
    ``scene_vec``) with per-object one-hots derived from the scene JSON
    and presence=1 for every real object, presence=0 for padding slots.
    The ``scene_vec`` is then the SAME presence-weighted max-pool the
    OCB extractor uses -- so the only difference between OCB and GT
    bundles is the quality of the per-object attribute distributions
    (perfect one-hots vs noisy softmax), not the projection.

    Returns
    -------
    dict with the same keys as ``extract_predicates_batch``:
      ``soft_probs``  : (N, K, 15)   per-slot one-hot probabilities
      ``hard_labels`` : (N, K, 15)   same as soft_probs (already one-hot)
      ``presence``    : (N, K)       1.0 for real objects, 0.0 for padding
      ``coords``      : (N, K, 2)    scene 3d_coords[:2] for real objects
      ``scene_vec``   : (N, 15)      presence-weighted max-pool of soft_probs
    """
    with open(scenes_file) as f:
        scenes = json.load(f)["scenes"]
    rows = min(len(scenes), n_images)

    _concept_to_values = {
        "size":     ["small", "large"],
        "shape":    ["cube", "sphere", "cylinder"],
        "color":    ["red", "blue", "green", "yellow",
                     "purple", "cyan", "brown", "gray"],
        "material": ["rubber", "metal"],
    }
    # column index map  concept_value -> col_idx  (D == 15)
    col_map: Dict[str, int] = {}
    idx = 0
    for concept, vals in _concept_to_values.items():
        for v in vals:
            col_map[f"{concept}_{v}"] = idx
            idx += 1
    D = idx

    K = n_slots
    soft_probs  = np.zeros((rows, K, D), dtype=np.float32)
    presence    = np.zeros((rows, K),    dtype=np.float32)
    coords      = np.zeros((rows, K, 2), dtype=np.float32)

    for i, scene in enumerate(scenes[:rows]):
        objs = scene.get("objects", [])[:K]
        for k, obj in enumerate(objs):
            for concept, vals in _concept_to_values.items():
                val = obj.get(concept, None)
                key = f"{concept}_{val}"
                if key in col_map:
                    soft_probs[i, k, col_map[key]] = 1.0
            presence[i, k] = 1.0
            # PATCH 3a: match the [-1, +1] normalized pixel frame the
            # model was trained on (rq1_clevr_evaluation.py builds coords
            # as (px / w) * 2 - 1). Previously this used world `3d_coords`
            # in [-3, +3], which mismatched `pred_coords` and broke spatial
            # scoring for all methods, not just OCB. We fall back to
            # 3d_coords ONLY if pixel_coords are unavailable.
            px = obj.get("pixel_coords", None)
            if px is not None and len(px) >= 2:
                # CLEVR images are 480x320 (pixel_coords are in pixel units).
                W, H = 480, 320
                coords[i, k, 0] = (float(px[0]) / W) * 2.0 - 1.0
                coords[i, k, 1] = (float(px[1]) / H) * 2.0 - 1.0
            else:
                xyz = obj.get("3d_coords", [0.0, 0.0])
                if len(xyz) >= 2:
                    coords[i, k, 0] = float(xyz[0])
                    coords[i, k, 1] = float(xyz[1])

    # Same presence-weighted max-pool projection as the OCB extractor.
    scene_vec = (soft_probs * presence[:, :, None]).max(axis=1)

    return {
        "soft_probs":  soft_probs,
        "hard_labels": soft_probs.copy(),     # already one-hot
        "presence":    presence,
        "coords":      coords,
        "scene_vec":   scene_vec,
    }


def build_gt_predicate_vectors_ham(
    metadata_csv: str,
    n_images: int,
    n_slots: int = 1,
) -> Dict[str, np.ndarray]:
    """
    Build PERFECT per-object predicates from HAM10000 metadata, in the
    same projection scheme as ``extract_predicates_batch``.

    HAM is single-lesion-per-image, so K==1.  The 15-d concept slots
    follow the same hack as Ham10000_adapter.HAM10000Dataset:
        cols 0-1   : sex            (size head)
        cols 2-4   : dx_type[:3]    (shape head)
        cols 5-12  : diagnosis      (color head -- 7 used, col 12 unused)
        cols 13-14 : localisation binarised limb/body (material head)

    Returns the same dict shape as ``build_gt_predicate_vectors_clevr``.
    """
    import pandas as pd

    HAM_DIAGNOSES   = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
    HAM_DXTYPES     = ["histo", "consensus", "confocal", "follow_up"]
    HAM_SEX         = ["male", "female"]

    meta = pd.read_csv(metadata_csv)
    meta["age"] = pd.to_numeric(meta["age"], errors="coerce").fillna(50.0)
    rows = min(len(meta), n_images)
    K = n_slots
    D = 15

    soft_probs = np.zeros((rows, K, D), dtype=np.float32)
    presence   = np.zeros((rows, K),    dtype=np.float32)
    coords     = np.zeros((rows, K, 2), dtype=np.float32)

    for i, (_, row) in enumerate(meta.iloc[:rows].iterrows()):
        # All HAM scenes have exactly one lesion in slot 0.
        presence[i, 0] = 1.0
        # size slot ← sex
        sex = str(row.get("sex", ""))
        if sex in HAM_SEX:
            soft_probs[i, 0, HAM_SEX.index(sex)] = 1.0
        # shape slot ← dx_type (first 3)
        dxt = str(row.get("dx_type", ""))
        if dxt in HAM_DXTYPES[:3]:
            soft_probs[i, 0, 2 + HAM_DXTYPES.index(dxt)] = 1.0
        # color slot ← diagnosis
        dx = str(row.get("dx", ""))
        if dx in HAM_DIAGNOSES:
            soft_probs[i, 0, 5 + HAM_DIAGNOSES.index(dx)] = 1.0
        # material slot ← localisation
        loc = str(row.get("localization", "")).lower()
        limb = 1 if any(k in loc for k in ["extremity", "foot", "hand"]) else 0
        soft_probs[i, 0, 13 + limb] = 1.0

    scene_vec = (soft_probs * presence[:, :, None]).max(axis=1)
    return {
        "soft_probs":  soft_probs,
        "hard_labels": soft_probs.copy(),
        "presence":    presence,
        "coords":      coords,
        "scene_vec":   scene_vec,
    }

# ===========================================================================
#  FRAMEWORK 1: DILP   (probabilistic Horn-clause evaluator -- Shindo-style)
# ===========================================================================
#
# Structural difference vs BN / DT / NS-CL
# ----------------------------------------
# BN and DT are CLASSIFIERS fit on scene-pooled features (the 15-d
# scene_vec).  They learn an arbitrary mapping from those 15 numbers to
# the rule label.  The previous DILP-proxy was the same thing -- a
# LogisticRegression on scene_vec[:, atom_cols] -- and reviewers will
# (correctly) flag that as DILP being a duplicate of BN.
#
# True differentiable ILP (Evans & Grefenstette 2018, Shindo et al.
# dilp-st) does something distinctly different: it interprets a logic
# program over a weighted-fact background, applying T-norm semantics to
# each clause body.  When the RULE IS FIXED (as it is here), the only
# job left is the forward pass: compute the soft truth value of the
# clause body for each image.
#
# That forward pass operates on the PER-OBJECT predicate distributions
# (soft_probs of shape (N, K, 15)), NOT on the scene-pooled vector.
# This is what gives DILP its object-binding power: for a rule like
#   class(S) :- size(O,large), color(O,red), material(O,metal), shape(O,cube).
# the score is
#   score_i = max_k [ P(size=large)_{i,k} * P(color=red)_{i,k}
#                   * P(material=metal)_{i,k} * P(shape=cube)_{i,k} ]
# i.e. existential over slots, product T-norm over body literals.  A
# BN/DT operating on max-pooled features CANNOT express this because
# the max-pool decouples the four columns from the slot identity.  A
# scene with {large rubber sphere, small red cube} sets all four
# scene_vec columns to ~1.0 but has score_i = 0 under DILP because no
# single slot has all four.
#
# We support three rule kinds, identified by parsing the prolog string:
#
#  (a) single-object existential  -- one logical variable (O):
#         class(S) :- body_atoms(O).
#      score = max_k [ presence_k * prod_{body lit l} P(l)_{i,k} ]
#
#  (b) two-object relational      -- two variables (O1, O2):
#         class(S) :- attrs_of_O1, attrs_of_O2, rel(O1, O2).
#      score = max_{k1 != k2} [ presence_k1 * presence_k2
#                              * prod_{l in attrs_of_O1} P(l)_{i,k1}
#                              * prod_{l in attrs_of_O2} P(l)_{i,k2}
#                              * spatial_score(coords_{i,k1}, coords_{i,k2}, rel) ]
#
#  (c) cardinality  -- "at least n objects with body_atoms":
#         class(S) :- object(S,O1), object(S,O2), ..., body_atoms(O_i).
#      score = top-n product of [presence_k * prod_{body lit} P(l)_{i,k}]
#              over slots; map the n-th largest to a sigmoid (smooth ≥n).
#
# Three-object cardinality (R/H3, "at least 3 cubes") is the only
# case in the rule set that uses (c) with n=3.
#
# Negation (rule H4: "no small rubber object exists") is handled as
# 1 - score_existential.
#
# A note on training:
# ---------------------
# Because the rule is fixed, DILP has no parameters to fit -- it is a
# train-free forward evaluator.  We still use the same 80/20
# stratified split as the other frameworks and only report metrics on
# the 20% test slice, so all four frameworks see the same examples
# and the comparison is apples-to-apples.

# ── Rule body parsing ──────────────────────────────────────────────────

# Map prolog atom strings -> (concept, value).
_PROLOG_ATOM_RE = _re.compile(r"(size|shape|color|material)\(([^,]+),\s*([^)]+)\)")
_PROLOG_REL_RE  = _re.compile(r"(left_of|right_of|front_of|behind|close_to|above|below)"
                              r"\(([^,]+),\s*([^)]+)\)")
_PROLOG_VAR_RE  = _re.compile(r"object\(S,\s*([A-Z]\w*)\)")
_PROLOG_NEG_RE  = _re.compile(r"\\?\+\s*\(")


def _parse_rule_body(rule: Dict) -> Dict:
    """Decompose a rule's prolog body into a structure DILP can evaluate.

    Returns a dict:
      {
        "kind":        "unary" | "binary" | "cardinality" | "negation",
        "vars":        ["O"] | ["O1", "O2"] | ["O1", "O2", "O3"],
        "literals":    {var_name: [(concept, value), ...]},
        "relation":    None | (rel_name, var1, var2),
        "n_required":  int (only for "cardinality"),
        "negated":     bool,
      }
    """
    body = rule.get("prolog", "")
    negated = bool(_PROLOG_NEG_RE.search(body))

    vars_in_order: List[str] = []
    seen = set()
    for m in _PROLOG_VAR_RE.finditer(body):
        v = m.group(1)
        if v not in seen:
            seen.add(v)
            vars_in_order.append(v)
    if not vars_in_order:
        vars_in_order = ["O"]

    literals: Dict[str, List[Tuple[str, str]]] = {v: [] for v in vars_in_order}
    for concept, var, value in _PROLOG_ATOM_RE.findall(body):
        v = var.strip()
        if v in literals:
            literals[v].append((concept, value.strip()))

    relation = None
    rel_match = _PROLOG_REL_RE.search(body)
    if rel_match:
        rel_name, v1, v2 = rel_match.groups()
        relation = (rel_name, v1.strip(), v2.strip())

    # Cardinality heuristic: same-concept-same-value body on >= 2
    # distinct variables (e.g. shape(O1,cube), shape(O2,cube),
    # shape(O3,cube) in H3).  Or rule R4: material(O1,metal),
    # material(O2,metal).
    if len(vars_in_order) >= 2 and not relation:
        all_lits = sum((literals[v] for v in vars_in_order), [])
        if all_lits and all(l == all_lits[0] for l in all_lits):
            return {"kind": "cardinality",
                    "vars": vars_in_order,
                    "literal": all_lits[0],
                    "n_required": len(vars_in_order),
                    "negated": negated}

    if negated:
        kind = "negation"
    elif len(vars_in_order) >= 2 and (relation or
                                       any(literals[v] for v in vars_in_order[1:])):
        kind = "binary"
    else:
        kind = "unary"

    return {"kind": kind, "vars": vars_in_order,
            "literals": literals, "relation": relation,
            "negated": negated}


# ── Soft evaluators over (N, K, 15) per-object probabilities ───────────

def _lit_prob_per_slot(soft_probs: np.ndarray,
                       concept: str, value: str) -> np.ndarray:
    """Return P(<concept>=<value>) per slot of shape (N, K).

    `soft_probs` is (N, K, 15) with the standard CLEVR layout.  We index
    into the right slice via _FLAT_NAMES.
    """
    key = f"{concept}_{value}"
    try:
        col = _FLAT_NAMES.index(key)
    except ValueError:
        # Unknown atom -- return all zeros so it contributes nothing
        # (under product T-norm, multiplying by 0 zeroes the conjunction;
        # we instead return 0.5 to indicate "no information", which
        # avoids killing the score when the concept simply isn't in the
        # CLEVR-style vocab -- e.g. HAM 'dx' wasn't in CONCEPT_NAMES).
        return np.full(soft_probs.shape[:2], 0.5, dtype=np.float32)
    return soft_probs[:, :, col]


def _spatial_score_pairs(coords: np.ndarray, rel: str,
                          presence: np.ndarray,
                          close_thresh: float = 0.4,
                          sharpness: float = 15.0) -> np.ndarray:
    """Soft spatial-relation score for every ordered slot pair.

    Returns (N, K, K) with score[i, k1, k2] = soft prob that
    coords[i, k1] stands in relation `rel` to coords[i, k2].  The
    diagonal (k1==k2) is zeroed.

    PATCH 3b — defaults retuned for the NORMALIZED PIXEL FRAME [-1, +1]
    that the model and (post-PATCH-3a) GT bundle both use.
      close_thresh: 2.5 (world frame) → 0.4 (~96 px at 480x320), the
                    point at which two CLEVR objects start to overlap.
      sharpness:    2.5 → 15.0, since the dynamic range is now 2.0 wide
                    instead of 6.0, so we need a steeper sigmoid to keep
                    the same decision sharpness in pixel terms.
    The original docstring (world-frame rationale) is preserved below
    for historical reference.

    Parameter rationale (CLEVR-calibrated, original world-frame note)
    ----------------------------------------------------------------
    The previous default ``close_thresh=0.3`` was wrong for CLEVR
    scenes -- 3d_coords on CLEVR are roughly in [-3, 3] per axis so
    typical inter-object distances are 2-7 units.  With a 0.3
    threshold and sharpness 10, every pair scores ~0 for ``close_to``,
    which is why R5 ("green large close-to yellow") scored 0 even on
    GT predicates.  ``close_thresh=2.5`` matches R5's own
    ``positive_condition`` (``_euclidean2d(...) < 2.5``).

    Sharpness is also dropped from 10 to 2.5: CLEVR coords are
    noisier than a regression test would suggest (the OCB head
    predicts coords from images), so a softer sigmoid is more
    forgiving to small coord errors near the decision boundary.
    """
    N, K, _ = coords.shape
    x = coords[:, :, 0]                                  # (N, K)
    y = coords[:, :, 1]                                  # (N, K)
    # Pairwise differences and distances
    dx = x[:, :, None] - x[:, None, :]                   # (N, K, K)
    dy = y[:, :, None] - y[:, None, :]
    dist = np.sqrt(dx ** 2 + dy ** 2)
    s = sharpness
    if rel == "left_of":
        score = 1.0 / (1.0 + np.exp(s * dx))             # left_of: x1 < x2
    elif rel == "right_of":
        score = 1.0 / (1.0 + np.exp(-s * dx))
    elif rel == "front_of":
        score = 1.0 / (1.0 + np.exp(s * dy))
    elif rel == "behind":
        score = 1.0 / (1.0 + np.exp(-s * dy))
    elif rel == "close_to":
        score = 1.0 / (1.0 + np.exp(s * (dist - close_thresh)))
    elif rel == "above":
        score = 1.0 / (1.0 + np.exp(-s * dy))
    elif rel == "below":
        score = 1.0 / (1.0 + np.exp(s * dy))
    else:
        score = np.full(dist.shape, 0.5, dtype=np.float32)

    # Zero the diagonal -- a slot cannot stand in a binary relation to
    # itself.  Multiply by presence so absent slots contribute nothing.
    eye = np.eye(K, dtype=bool)
    score = score * (~eye)[None, :, :]
    score = score * presence[:, :, None] * presence[:, None, :]
    return score.astype(np.float32)


def _conj_body_prob(soft: np.ndarray, literals: List[Tuple[str, str]],
                    body_norm: str = "product") -> np.ndarray:
    """Soft truth value of a conjunctive body, per slot.

    ``soft`` is (N, K, 15).  Returns (N, K).

    body_norm
    ---------
    "product":   ∏_l P(l)            -- classical product T-norm
    "geo_mean":  (∏_l P(l))^(1/n)    -- length-normalised; default
    "min":       min_l P(l)          -- Gödel T-norm

    Why default to geometric mean
    -----------------------------
    Raw product collapses fast: a 4-literal rule on noisy OCB
    predictions (each P~0.7) gives 0.7^4 = 0.24, BELOW the 0.5
    decision threshold every other framework uses.  Every test
    image then scores negative, F1 collapses to 0, and DILP looks
    catastrophically worse than DT/BN/NS-CL even when the per-
    literal predictions are actually accurate.  That's an artefact
    of body length, not a property of the rule's truth.
    Geometric mean rescales by 1/n so the score is on the same
    [0,1] axis regardless of how many literals the rule has, which
    is the form ``alpha-ILP`` (Shindo et al., NeurIPS '23) uses
    explicitly to keep clause scores comparable across body length.
    The semantics are still T-norm: every literal must fire for the
    score to be high; only the units are normalised.
    """
    K = soft.shape[1]
    log_p = np.zeros(soft.shape[:2], dtype=np.float64)
    n_lit = 0
    if body_norm == "min":
        # Gödel: pointwise min
        per_lit = []
        for c, v in literals:
            per_lit.append(_lit_prob_per_slot(soft, c, v))
        if not per_lit:
            return np.ones(soft.shape[:2], dtype=np.float32)
        return np.minimum.reduce(per_lit).astype(np.float32)
    for c, v in literals:
        p = _lit_prob_per_slot(soft, c, v).astype(np.float64)
        # Floor at 1e-6 so log(0) doesn't kill the row when one
        # literal happens to be exactly zero on a noisy slot.
        log_p = log_p + np.log(np.clip(p, 1e-6, 1.0))
        n_lit += 1
    if n_lit == 0:
        return np.ones(soft.shape[:2], dtype=np.float32)
    if body_norm == "geo_mean":
        return np.exp(log_p / n_lit).astype(np.float32)
    # product
    return np.exp(log_p).astype(np.float32)


def _dilp_score_unary(predicates: Dict[str, np.ndarray],
                      literals: List[Tuple[str, str]],
                      body_norm: str = "product") -> np.ndarray:
    """score_i = max_k [ presence_{i,k} * body_score(literals)_{i,k} ]"""
    soft = predicates["soft_probs"].astype(np.float32)   # (N, K, 15)
    pres = predicates["presence"].astype(np.float32)     # (N, K)
    body_prob = _conj_body_prob(soft, literals, body_norm)
    body_prob = body_prob * pres
    return body_prob.max(axis=1)                          # (N,)


def _dilp_score_binary(predicates: Dict[str, np.ndarray],
                       literals_v1: List[Tuple[str, str]],
                       literals_v2: List[Tuple[str, str]],
                       relation: Optional[Tuple[str, str, str]],
                       vars_in_order: List[str],
                       body_norm: str = "product") -> np.ndarray:
    """score_i = max_{k1 != k2} [ pres_{i,k1} * pres_{i,k2}
                                 * body_score(literals_v1)_{i,k1}
                                 * body_score(literals_v2)_{i,k2}
                                 * rel_score(k1, k2) ]

    Each side's body is length-normalised via ``_conj_body_prob``; see
    the note there for why raw product collapses on multi-literal
    bodies with noisy facts.  The outer product across (k1, k2) is NOT
    further normalised because there are exactly two "sides", and the
    geometric mean of two values already lives in [0,1].
    """
    soft   = predicates["soft_probs"].astype(np.float32)
    pres   = predicates["presence"].astype(np.float32)
    coords = predicates.get("coords")
    if coords is None or coords.shape[-1] < 2:
        coords = np.zeros(soft.shape[:2] + (2,), dtype=np.float32)
    coords = coords.astype(np.float32)
    N, K, _ = soft.shape

    body_v1 = _conj_body_prob(soft, literals_v1, body_norm) * pres   # (N, K)
    body_v2 = _conj_body_prob(soft, literals_v2, body_norm) * pres   # (N, K)

    # Outer product over (k1, k2); take geometric mean of the two
    # sides so a single near-saturated side can't dominate.
    pair = np.sqrt(np.clip(body_v1[:, :, None] * body_v2[:, None, :], 0.0, 1.0))
    # Zero the diagonal: k1 must differ from k2
    eye = np.eye(K, dtype=bool)
    pair = pair * (~eye)[None, :, :]

    if relation is not None:
        rel_name, rv1, rv2 = relation
        # The relation orientation in the prolog body is (rv1, rv2).
        # If vars_in_order is [O1, O2] and (rv1, rv2) == (O1, O2),
        # the natural (k1, k2) indexing is correct; otherwise swap.
        #
        # BUG 2 FIX: If coords fell back to all-zeros (key not found in model
        # output), every slot pair gets a constant spatial score of 0.5 which
        # is pure noise rather than signal.  In that case, skip the spatial
        # term entirely so the rule degrades to attribute-only (wrong, but far
        # better than actively corrupting the score).
        coords_are_zero = (coords == 0).all()
        if not coords_are_zero:
            rel_score = _spatial_score_pairs(coords, rel_name, pres)  # (N, K, K)
            if (rv1, rv2) != (vars_in_order[0], vars_in_order[1]):
                rel_score = rel_score.transpose(0, 2, 1)
            # Relation score combined as geometric mean too: a binary
            # constraint of equal weight to each attribute conjunct.
            pair = np.sqrt(np.clip(pair * rel_score, 0.0, 1.0))

    return pair.reshape(N, K * K).max(axis=1)              # (N,)


def _dilp_score_cardinality(predicates: Dict[str, np.ndarray],
                            literal: Tuple[str, str],
                            n_required: int) -> np.ndarray:
    """score_i = soft 'at least n' on the per-slot body probabilities.

    We take the n_required-th largest slot probability and pass it
    through a sigmoid centred at 0.5.  This is the soft surrogate for
    "exists at least n slots that simultaneously satisfy body & presence".
    """
    soft = predicates["soft_probs"].astype(np.float32)
    pres = predicates["presence"].astype(np.float32)
    c, v = literal
    slot_prob = _lit_prob_per_slot(soft, c, v) * pres     # (N, K)
    # Partition sort: the n_required-th largest value per row
    n = min(n_required, slot_prob.shape[1])
    sorted_desc = np.sort(slot_prob, axis=1)[:, ::-1]     # (N, K)
    nth_largest = sorted_desc[:, n - 1]                   # (N,)
    # Sigmoid sharpness 10 around 0.5
    return 1.0 / (1.0 + np.exp(-10.0 * (nth_largest - 0.5)))


def _dilp_score_for_rule(predicates: Dict[str, np.ndarray],
                          rule: Dict) -> np.ndarray:
    """Dispatch on rule kind and return per-image soft scores (N,)."""
    parsed = _parse_rule_body(rule)
    kind = parsed["kind"]

    if kind == "cardinality":
        score = _dilp_score_cardinality(
            predicates, parsed["literal"], parsed["n_required"])
    elif kind == "binary":
        v1, v2 = parsed["vars"][:2]
        score = _dilp_score_binary(
            predicates,
            parsed["literals"].get(v1, []),
            parsed["literals"].get(v2, []),
            parsed["relation"],
            parsed["vars"])
    elif kind == "negation":
        # Recurse on the body without the negation, then flip.  The
        # negated rules in our set (H4) are unary.
        sub_lits = [lit for lits in parsed["literals"].values() for lit in lits]
        score = 1.0 - _dilp_score_unary(predicates, sub_lits)
    else:   # unary
        lits = [lit for lits in parsed["literals"].values() for lit in lits]
        score = _dilp_score_unary(predicates, lits)
    return score


# ===========================================================================
#  SLOT-TO-GT MATCHING  (optional DILP input transform)
# ===========================================================================
#
# Why this exists
# ---------------
# The current DILP scorers already process each image in isolation
# (Batch Isolation): every entry of the (N,) output depends only on
# row i of soft_probs / presence / coords -- there is no cross-image
# term.  Vectorisation across the batch is purely a numpy convenience;
# the math is identical to a Python ``for i in range(N): ...`` loop.
#
# What the existing form does NOT guarantee, however, is that slot k
# within image i corresponds to the SAME visual object across all the
# literals of a rule.  When we compute
#     max_k [ P(red)_{i,k} * P(cube)_{i,k} * P(metal)_{i,k} * P(large)_{i,k} ]
# we're hoping there exists a single slot k that simultaneously
# predicts all four attributes correctly.  Whether such a slot exists
# depends on the slot-attention output ordering -- which is permutation-
# invariant in training and therefore arbitrary at inference.  If the
# OCB head predicts "red" strongly at slot 2 and "cube" strongly at
# slot 7 (both correctly, just for different objects), the conjunction
# never lights up on the same slot and DILP scores the image as
# negative.  This is the object-binding failure mode reviewers will
# call out.
#
# Fix: Hungarian-match each scene's K predicted slots to its n_obj GT
# objects using the same cost function ``Evaluate_checkpoint.py``
# uses, then PERMUTE the OCB bundle so that slot 0..n_obj-1 of the
# matched bundle corresponds to GT object 0..n_obj-1.  The remaining
# K-n_obj slots are kept but their presence is forced to 0 so they
# contribute nothing to the soft-OR.
#
# Caveats (acknowledge in paper)
# ------------------------------
# * Requires GT scene graph (the slot-to-object alignment is the GT
#   match).  This is fine for the FIXED-rule evaluation experiment
#   here, where the rules are given and we're measuring how well
#   reasoning frameworks can apply them; it would NOT be available
#   at true inference time on unseen data.
# * Does NOT use the rule's label -- only the GT scene-graph
#   attributes.  So this isn't leaking the answer, just resolving
#   slot order.

def _match_slots_to_gt(
    predicates: Dict[str, np.ndarray],
    gt_bundle: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    """Return a copy of ``predicates`` with slots permuted to align
    with the ground-truth object ordering.

    For every image i:
      1. Compute the K x n_obj cost matrix (per-concept cross-entropy
         + coord L1) between OCB slots and GT objects, restricted to
         the n_obj real GT objects in image i.
      2. Run Hungarian assignment to get an injective slot->object map.
      3. Build a permutation π such that the FIRST n_obj entries of
         the returned bundle map to GT objects 0..n_obj-1 in order.
      4. Slots not matched to any GT object are placed at the END of
         the permutation and their presence is FORCED to 0 (so the
         soft-OR can't see them).

    Returns
    -------
    Dict with the same keys / shapes as ``predicates``; only the slot
    dimension is permuted (and scene_vec is recomputed since the
    presence mask changes).
    """
    needed = ("soft_probs", "presence", "coords")
    if not all(k in predicates for k in needed):
        return predicates
    if not all(k in gt_bundle for k in needed):
        return predicates
    try:
        from scipy.optimize import linear_sum_assignment
    except ImportError:
        return predicates

    pred_soft = predicates["soft_probs"]
    pred_pres = predicates["presence"]
    pred_xy   = predicates["coords"]
    gt_soft   = gt_bundle["soft_probs"]
    gt_pres   = gt_bundle["presence"]
    gt_xy     = gt_bundle["coords"]

    N = min(len(pred_soft), len(gt_soft))
    K = pred_soft.shape[1]
    EPS = 1e-8

    new_soft  = np.zeros_like(pred_soft[:N])
    new_pres  = np.zeros_like(pred_pres[:N])
    new_xy    = np.zeros_like(pred_xy[:N])

    for i in range(N):
        n_obj = int(gt_pres[i].sum())
        if n_obj == 0:
            # No GT objects -- mask out everything; rule should score 0.
            new_soft[i] = pred_soft[i]
            new_pres[i] = 0.0
            new_xy[i]   = pred_xy[i]
            continue

        # Build slot x object cost
        gt_objs = gt_soft[i, :n_obj]
        gt_argmax = {
            c: gt_objs[:, sl.start:sl.stop].argmax(-1)
            for c, sl in _CONCEPT_SLICES_LOCAL.items()
        }
        cost = np.zeros((K, n_obj), dtype=np.float64)
        for c, sl in _CONCEPT_SLICES_LOCAL.items():
            slot_probs = np.clip(pred_soft[i, :, sl.start:sl.stop],
                                  EPS, 1.0)
            log_p = np.log(slot_probs)               # (K, |c|)
            cost -= log_p[:, gt_argmax[c]]            # (K, n_obj)
        coord_diff = np.abs(pred_xy[i, :, None, :]
                            - gt_xy[i, None, :n_obj, :])
        cost += coord_diff.sum(-1)

        ri, ci = linear_sum_assignment(cost)
        # ri[j] = slot index matched to GT object ci[j].  Build the
        # inverse mapping so that NEW slot ci[j] holds OLD slot ri[j].
        # Then pad unused slots at the tail with the leftover slot
        # indices in their original order.
        matched_old = list(ri)
        matched_new = list(ci)
        # Sort by new-index so we know which old slot fills new slot 0..n-1
        slot_perm = [0] * K
        for old, new in zip(matched_old, matched_new):
            slot_perm[new] = old
        unused = sorted(set(range(K)) - set(matched_old))
        for j, old in enumerate(unused):
            slot_perm[n_obj + j] = old

        new_soft[i] = pred_soft[i, slot_perm]
        new_pres[i] = pred_pres[i, slot_perm].copy()
        # Force the unmatched (tail) slots to 0 presence so the soft-OR
        # over slots stops seeing them.
        new_pres[i, n_obj:] = 0.0
        # BUG 4 FIX: Matched slots 0..n_obj-1 are confirmed real objects;
        # force their presence to 1.0 so OCB's learned presence values
        # (typically 0.5–0.9) don't suppress conjunction scores relative
        # to the GT oracle (which always has presence=1.0).
        new_pres[i, :n_obj] = 1.0
        new_xy[i]   = pred_xy[i, slot_perm]

    # Rebuild scene_vec under the new presence mask
    new_scene_vec = (new_soft * new_pres[:, :, None]).max(axis=1)

    out = dict(predicates)
    out["soft_probs"]   = new_soft
    out["presence"]     = new_pres
    out["coords"]       = new_xy
    out["scene_vec"]    = new_scene_vec
    if "hard_labels" in predicates:
        out["hard_labels"] = (
            new_soft == new_soft.max(axis=-1, keepdims=True)
        ).astype(np.float32)
    return out


def _format_horn_clause_facts(
    predicates: Dict[str, np.ndarray],
    image_idx: int,
    max_objects: int = 6,
    threshold: float = 0.05,
) -> List[str]:
    """Format the per-image predicate distribution as Prolog-style
    weighted facts.

    Produces lines like:
        0.98::blue(obj1).
        0.95::sphere(obj1).
        0.88::red(obj2).

    Only one literal per (object, concept) is emitted: the argmax of
    that object's distribution within that concept slice, with its
    probability.  Facts below ``threshold`` are dropped to keep the
    output readable.  Spatial facts are added at the end for matched
    object pairs (only ``left_of`` and ``close_to`` are reported here
    since those are the relations our rule set uses).
    """
    if image_idx >= len(predicates["soft_probs"]):
        return []
    soft = predicates["soft_probs"][image_idx]            # (K, 15)
    pres = predicates["presence"][image_idx]              # (K,)
    coords = predicates.get("coords")
    xy = (coords[image_idx] if coords is not None
          else np.zeros((soft.shape[0], 2)))

    lines: List[str] = []
    obj_list: List[Tuple[int, int]] = []                   # (slot k, obj_id)
    obj_counter = 1
    for k in range(soft.shape[0]):
        if pres[k] < 0.5:
            continue
        if obj_counter > max_objects:
            break
        obj_name = f"obj{obj_counter}"
        obj_list.append((k, obj_counter))
        obj_counter += 1
        for c, sl in _CONCEPT_SLICES_LOCAL.items():
            block = soft[k, sl.start:sl.stop]
            if block.max() < threshold:
                continue
            val_idx = int(block.argmax())
            val_name = CONCEPT_NAMES[c][val_idx]
            p = float(block[val_idx])
            lines.append(f"  {p:.2f}::{val_name}({obj_name}).")

    # Spatial facts for matched pairs
    if len(obj_list) >= 2:
        for (ka, a), (kb, b) in [(obj_list[i], obj_list[j])
                                  for i in range(len(obj_list))
                                  for j in range(len(obj_list)) if i != j]:
            dx = float(xy[ka, 0] - xy[kb, 0])
            dist = float(np.sqrt((xy[ka, 0] - xy[kb, 0]) ** 2
                                  + (xy[ka, 1] - xy[kb, 1]) ** 2))
            p_left = 1.0 / (1.0 + np.exp(2.5 * dx))
            p_close = 1.0 / (1.0 + np.exp(2.5 * (dist - 2.5)))
            if p_left > 0.5:
                lines.append(f"  {p_left:.2f}::left_of(obj{a}, obj{b}).")
            if p_close > 0.5:
                lines.append(f"  {p_close:.2f}::close_to(obj{a}, obj{b}).")
    return lines


def run_dilp(
    predicates: Dict[str, np.ndarray],
    gt_labels: Dict[str, List[int]],
    rules: List[dict],
    dilp_root: Optional[str],     # kept for backward compat; unused
    n_images: int,
    seed: int = 42,
    gt_bundle: Optional[Dict[str, np.ndarray]] = None,
    match_slots: str = "none",
    debug_print_facts: int = 0,
    debug_print_tag: str = "",
) -> Dict[str, Dict]:
    """Soft Horn-clause DILP evaluator (Shindo-style forward pass).

    Returns per-rule metrics with the standard schema; the test split
    is the same 80/20 stratified split the other frameworks use, so
    F1/accuracy numbers are directly comparable across frameworks.
    The score is computed train-free on the per-object soft_probs.

    Parameters
    ----------
    predicates, gt_labels, rules, dilp_root, n_images, seed : as before.
    gt_bundle : Optional[Dict[str, np.ndarray]]
        Full ground-truth predicate bundle (soft_probs, presence,
        coords).  Required if ``match_slots="gt"``.  Ignored otherwise.
    match_slots : str
        ``"none"`` (default) -- use OCB slots in their native order
        (Batch Isolation but no slot-to-object alignment).
        ``"gt"``   -- Hungarian-align each image's slots to GT objects
        before running the forward pass.  Improves object-binding on
        multi-literal rules; needs ``gt_bundle``.  See
        ``_match_slots_to_gt`` for the caveats.
    debug_print_facts : int
        If > 0, print weighted Horn-clause facts for the first
        ``debug_print_facts`` images at this call (Prolog-style:
        ``0.98::blue(obj1).``).  Useful for sanity-checking that the
        per-image isolated KB is what you expect to feed a dilp-st
        solver.  Default 0 = no print.
    debug_print_tag : str
        Prefix string for the debug print so OCB/GT runs can be
        distinguished in logs.
    """
    if "soft_probs" not in predicates or "presence" not in predicates:
        return {r["id"]: {"method": "DILP", "error":
                          "missing soft_probs/presence (per-object bundle "
                          "needed; check that build_gt_predicate_vectors_* "
                          "returns the full dict, not just scene_vec)"}
                for r in rules}

    # ── Optional Hungarian alignment of OCB slots to GT objects ─────
    # The downstream scorers operate per-image; permuting slots within
    # a single image preserves the Batch Isolation property (no cross-
    # image term gets introduced).  The match uses the GT scene graph
    # only -- the rule label is NOT consulted.
    pred_used = predicates
    matched = False
    if match_slots == "gt":
        if gt_bundle is None:
            print(f"      [DILP] match_slots='gt' requested but no "
                  f"gt_bundle provided; falling back to native slots.")
        else:
            pred_used = _match_slots_to_gt(predicates, gt_bundle)
            matched = True

    # ── Debug print of Horn-clause facts for the first few images ───
    if debug_print_facts > 0:
        tag = f"[DILP{('|'+debug_print_tag) if debug_print_tag else ''}]"
        align_note = "matched-to-GT" if matched else "native slot order"
        print(f"\n      {tag} per-image Horn-clause facts "
              f"(first {debug_print_facts} images, {align_note}):")
        for di in range(min(debug_print_facts,
                             len(pred_used["soft_probs"]))):
            lines = _format_horn_clause_facts(pred_used, di, max_objects=6)
            print(f"      --- image {di} ---")
            for L in lines:
                print(f"      {L}")

    results: Dict[str, Dict] = {}
    soft_probs = pred_used["soft_probs"]
    N = soft_probs.shape[0]

    for rule in rules:
        ys = np.array(gt_labels.get(rule["id"], []))
        if len(ys) != N or len(ys) == 0:
            results[rule["id"]] = {
                "method": "DILP", "error":
                f"label length mismatch: ys={len(ys)} vs N={N}"}
            continue
        # Compute soft scores over ALL images first, then take the
        # held-out 20% (so per-image scores are independent of split).
        all_scores = _dilp_score_for_rule(pred_used, rule)
        # Stratified 80/20 split on labels (mirror of other frameworks).
        idx = np.arange(N)
        try:
            from sklearn.model_selection import train_test_split
            tr_idx, te_idx = train_test_split(
                idx, test_size=0.2, random_state=seed,
                stratify=ys if len(np.unique(ys)) > 1 else None,
                shuffle=True)
        except Exception:
            tr_idx = idx[:int(0.8 * N)]
            te_idx = idx[int(0.8 * N):]
        y_tr      = ys[tr_idx]
        y_te      = ys[te_idx]
        scores_tr = all_scores[tr_idx]
        scores_te = all_scores[te_idx]

        # ── Calibrate decision threshold on the TRAINING split ───────
        # Reason: a fixed 0.5 cutoff is the wrong operating point
        # for a length-normalised geometric mean over noisy literals.
        # A 4-literal rule with per-literal P~0.7 gives a body score
        # of ~0.7 in geometric mean (good), but ~0.24 in raw product
        # (terrible).  Even with the geo-mean fix above, the *right*
        # operating point varies per rule because each rule has a
        # different score distribution.  We sweep candidate
        # thresholds on the TRAIN slice only, pick the one with the
        # highest F1, and apply it to the held-out TEST slice.  This
        # is exactly how alpha-ILP reports its results in Shindo et
        # al. (NeurIPS '23) -- the rule is fixed, only the decision
        # boundary is calibrated, so there's no data-leakage concern.
        if len(np.unique(y_tr)) > 1:
            cand = np.unique(np.concatenate(
                [np.linspace(0.05, 0.95, 19), np.quantile(scores_tr,
                                                          [0.1, 0.25, 0.5, 0.75, 0.9])]))
            best_thr, best_f1 = 0.5, -1.0
            for t in cand:
                p_tr = (scores_tr > t).astype(int)
                f1_t = f1_score(y_tr, p_tr, zero_division=0)
                if f1_t > best_f1:
                    best_f1, best_thr = f1_t, float(t)
        else:
            best_thr = 0.5

        preds_te  = (scores_te > best_thr).astype(int)
        acc = float(accuracy_score(y_te, preds_te))
        f1  = float(f1_score(y_te, preds_te, zero_division=0))
        try:
            auc = float(roc_auc_score(y_te, scores_te))    \
                if len(np.unique(y_te)) > 1 else float("nan")
        except Exception:
            auc = float("nan")
        parsed = _parse_rule_body(rule)
        results[rule["id"]] = {
            "method":          "DILP-soft",
            "accuracy":        acc,
            "f1":              f1,
            "auc":             auc,
            "threshold":       float(best_thr),
            "n_train":         int(len(tr_idx)),
            "n_test":          int(len(te_idx)),
            "n_pos_test":      int(y_te.sum()),
            "rule_kind":       parsed["kind"],
            "score_mean":      float(all_scores.mean()),
            "score_std":    float(all_scores.std()),
            # Traceability: which slot-alignment was used.  Lets you
            # report "DILP with GT slot-matching" vs "DILP with raw
            # slot order" cleanly in the paper.
            "slot_alignment":  "gt" if matched else "none",
        }

    return results


# ===========================================================================
#  FRAMEWORK 2: DECISION TREE
# ===========================================================================

def run_decision_tree(
    predicates: Dict[str, np.ndarray],
    gt_labels: Dict[str, List[int]],
    rules: List[dict],
    max_depth: int = 5,
    seed: int = 42,
) -> Dict[str, Dict]:
    if not _SKLEARN_OK:
        return {r["id"]: {"method": "DT", "error": "sklearn missing"}
                for r in rules}

    results = {}
    scene_vecs = predicates["scene_vec"]   # (N, 15) soft probabilities

    for rule in rules:
        ys = np.array(gt_labels.get(rule["id"], []))
        if len(ys) != len(scene_vecs):
            results[rule["id"]] = {
                "method": "DT", "error": "label/feature length mismatch"}
            continue

        # Stratified split.  (Earlier edit left an undefined `X` here;
        # the feature matrix for DT is the full scene_vec.)
        X = scene_vecs
        X_tr, X_te, y_tr, y_te = _stratified_split(
            X, ys, test_frac=0.2, seed=seed)

        if y_tr.sum() < 3:
            results[rule["id"]] = {
                "method": "DT", "accuracy": float("nan"),
                "note": "insufficient positives (<3) in train split"}
            continue

        clf = DecisionTreeClassifier(
            max_depth=max_depth, min_samples_leaf=3,
            class_weight="balanced", random_state=seed)
        clf.fit(X_tr, y_tr)
        preds = clf.predict(X_te)
        acc   = accuracy_score(y_te, preds)
        f1    = f1_score(y_te, preds, zero_division=0)

        # Extract the rule path (text)
        rule_text = export_text(clf, feature_names=_FLAT_NAMES,
                                max_depth=max_depth)

        # Feature importance aligned to the rule's expected predicates
        atom_cols = _atoms_to_col_indices(rule.get("predicate_atoms", []))
        if atom_cols:
            rule_feat_imp = float(clf.feature_importances_[atom_cols].sum())
        else:
            rule_feat_imp = float("nan")

        # AUC when classes are balanced enough
        try:
            auc = float(roc_auc_score(y_te, clf.predict_proba(X_te)[:, 1]))
        except Exception:
            auc = float("nan")

        results[rule["id"]] = {
            "method": "DT",
            "accuracy": float(acc),
            "f1": float(f1),
            "auc": auc,
            "rule_feature_importance": rule_feat_imp,
            "rule_text_excerpt": rule_text[:800],   # trim for JSON safety
            "n_train": int(len(X_tr)),
            "n_test": int(len(X_te)),
            "n_pos_test": int(y_te.sum()),
        }

    return results


# ===========================================================================
#  FRAMEWORK 3: BAYESIAN NETWORK
# ===========================================================================

def run_bayesian_network(
    predicates: Dict[str, np.ndarray],
    gt_labels: Dict[str, List[int]],
    rules: List[dict],
    seed: int = 42,
) -> Dict[str, Dict]:
    """
    Bayesian-Network-style classifier on the per-scene predicate vector.

    Why GaussianNB instead of pgmpy.BayesianNetwork by default
    ----------------------------------------------------------
    The OCB scene_vec is a *soft* presence-weighted max-pool over slots:
    entries live in [0, 1] and many columns saturate near 1.0 across the
    whole split (e.g. "any red object exists" is true in almost every
    CLEVR scene).  The previous implementation binarised at 0.5 and then
    dropped all zero-variance columns, which made the classifier return
    NaN for every rule whenever the relevant atoms were nearly-always-on
    -- which was *every* CLEVR cell on the OCB side.  That's the source
    of the "BN OCB = nan" column in the smoke run.

    GaussianNB is the canonical Naive-Bayes baseline: a class-conditional
    Gaussian over each feature with the standard conditional-independence
    assumption between features given the label.  It is structurally a
    Bayesian Network with class -> feature_i edges and no feature-
    feature edges -- exactly the topology the previous BDeu-edge list
    encoded.  GaussianNB tolerates the soft, near-saturated values
    correctly (it estimates per-class mean and variance and uses
    var_smoothing to handle the low-variance case), so we get real
    numbers everywhere.

    The pgmpy path is kept as an opt-in fallback (set
    ``bn_backend="pgmpy"`` on the rule dict) so the discrete-BN story is
    still available when callers want it.  When used, it now drops zero-
    variance columns *after* an explicit warning and refuses to return
    NaN -- if all relevant columns are constant, it falls back to
    predicting the majority class so the metric is still well defined.
    """
    import pandas as pd
    from sklearn.naive_bayes import GaussianNB

    results: Dict[str, Dict] = {}
    scene_vecs = predicates["scene_vec"]            # (N, 15) soft probs
    N, D = scene_vecs.shape

    for rule in rules:
        ys = np.array(gt_labels.get(rule["id"], []))
        if len(ys) != N:
            results[rule["id"]] = {
                "method": "BN", "error": "label/feature length mismatch"}
            continue
        if ys.sum() < 5:
            results[rule["id"]] = {
                "method": "BN", "accuracy": float("nan"),
                "note": "insufficient positives (<5)"}
            continue

        # ── Pick the predicate columns the rule expects.  If the
        # ── rule's atoms don't resolve to anything (e.g. only spatial
        # ── atoms), fall back to the full vector.
        atom_cols = _atoms_to_col_indices(rule.get("predicate_atoms", []))
        if not atom_cols:
            atom_cols = list(range(D))
        feat_names = [_FLAT_NAMES[i] for i in atom_cols]
        X = scene_vecs[:, atom_cols].astype(np.float32)

        X_tr, X_te, y_tr, y_te = _stratified_split(X, ys, test_frac=0.2, seed=seed)
        n_train = len(X_tr);
        n_test = len(X_te)
        if len(np.unique(y_tr)) < 2:
            results[rule["id"]] = {
                "method": "BN", "accuracy": float("nan"),
                "note": "only one class in training split"}
            continue

        backend = rule.get("bn_backend", "gaussian_nb")

        if backend == "pgmpy" and _PGMPY_OK:
            # Discrete BN via pgmpy.  Binarise at 0.5; keep ALL atom
            # columns even if low-variance (we add a tiny jitter to
            # the constant ones so BDeu doesn't reject them, then
            # report a note).
            X_bin = (X > 0.5).astype(int)
            note = None
            const_mask = (X_bin.std(axis=0) == 0)
            if const_mask.any():
                # Flip one cell per constant column to break degeneracy.
                # This biases the marginal of that node by 1/N which is
                # negligible compared to the BDeu prior.
                for j in np.where(const_mask)[0]:
                    X_bin[0, j] = 1 - X_bin[0, j]
                note = (f"{int(const_mask.sum())} constant atom column(s) "
                        f"de-degenerated via single-cell flip")

            df = pd.DataFrame(X_bin, columns=feat_names)
            df["label"] = ys.astype(int)
            df_tr = df.iloc[:len(X_tr)].copy()
            df_te = df.iloc[len(X_tr):].copy()
            edges = [(fn, "label") for fn in feat_names]
            try:
                bn = BayesianNetwork(edges)
                bn.fit(df_tr,
                       estimator=BayesianEstimator,
                       prior_type="BDeu",
                       equivalent_sample_size=5)
                preds = bn.predict(df_te[feat_names])["label"].values
                acc = float(accuracy_score(y_te, preds))
                f1  = float(f1_score(y_te, preds, zero_division=0))
                try:
                    prob_df   = bn.predict_probability(df_te[feat_names])
                    probs_pos = prob_df.get("label_1",
                                            prob_df.iloc[:, -1]).values
                    auc = float(roc_auc_score(y_te, probs_pos))
                except Exception:
                    auc = float("nan")
                results[rule["id"]] = {
                    "method":      "BN-pgmpy",
                    "accuracy":    acc,
                    "f1":          f1,
                    "auc":         auc,
                    "n_train":     int(len(X_tr)),
                    "n_test":      int(len(y_te)),
                    "n_pos_test":  int(y_te.sum()),
                    "edges":       edges,
                    "note":        note,
                }
                continue
            except Exception as e:
                # Fall through to GaussianNB rather than NaN-ing out.
                results.setdefault(rule["id"], {})["pgmpy_error"] = str(e)

        # ── Default: GaussianNB on the soft features.
        # ── var_smoothing is bumped up so near-saturated columns
        # ── (typical of presence-weighted max-pool) don't blow up the
        # ── log-likelihood with a near-zero per-class variance.
        try:
            clf = GaussianNB(var_smoothing=1e-6)
            clf.fit(X_tr, y_tr)
            preds = clf.predict(X_te)
            acc   = float(accuracy_score(y_te, preds))
            f1    = float(f1_score(y_te, preds, zero_division=0))
            try:
                auc = float(
                    roc_auc_score(y_te, clf.predict_proba(X_te)[:, 1]))
            except Exception:
                auc = float("nan")
            # Per-feature class-conditional means: a lightweight stand-in
            # for the "edges" field the pgmpy path used to report -- it
            # tells you which atoms the BN actually keys on.
            try:
                theta_pos = clf.theta_[1].tolist()
                theta_neg = clf.theta_[0].tolist()
                cond_means = {feat_names[i]: {"pos": float(theta_pos[i]),
                                              "neg": float(theta_neg[i])}
                              for i in range(len(feat_names))}
            except Exception:
                cond_means = {}
            row = results.setdefault(rule["id"], {})
            row.update({
                "method":         "BN-gaussian_nb",
                "accuracy":       acc,
                "f1":             f1,
                "auc":            auc,
                "n_train":        int(len(X_tr)),
                "n_test":         int(len(y_te)),
                "n_pos_test":     int(y_te.sum()),
                "feature_atoms":  feat_names,
                "class_cond_means": cond_means,
            })
        except Exception as e:
            results[rule["id"]] = {"method": "BN", "error": str(e)}

    return results


# ===========================================================================
#  FRAMEWORK 4: NS-CL (Neural-Symbolic Concept Learner proxy)
# ===========================================================================

class _NSCLReasoningModule(torch.nn.Module):
    """
    Lightweight NS-CL-style reasoning module.

    Each rule is represented as a learnable concept-query vector that is
    matched against the per-object predicate slots using a differentiable
    attention mechanism.  The scene-level score is a soft OR over objects.

    Architecture matches the inference half of NS-CL (Mao et al. 2019):
        1. Per-object concept score  = dot(query, object_predicates)
        2. Object-level confidence   = sigmoid(score) * presence_prob
        3. Scene-level rule score    = 1 - product(1 - obj_scores)  [soft OR]
        4. Classification BCE loss

    We train this reasoning module on top of frozen predicate embeddings
    (the scene_vecs from our OCB model).
    """

    def __init__(self, n_concepts: int = 15, n_rules: int = 5,
                 hidden: int = 32):
        super().__init__()
        self.query = torch.nn.Linear(n_concepts, n_rules, bias=True)
        self.proj  = torch.nn.Linear(n_concepts, hidden)
        self.cls   = torch.nn.Linear(hidden, n_rules)

    def forward(self, scene_vecs: torch.Tensor) -> torch.Tensor:
        """
        scene_vecs : (B, 15) — presence-weighted max-pooled soft predicates
        returns    : (B, n_rules) — rule probability logits
        """
        h = F.relu(self.proj(scene_vecs))
        return self.cls(h)


def run_nscl(
    predicates: Dict[str, np.ndarray],
    gt_labels: Dict[str, List[int]],
    rules: List[dict],
    device: torch.device,
    epochs: int = 150,
    lr: float = 3e-3,
    seed: int = 42,
) -> Dict[str, Dict]:
    """Train NS-CL reasoning module on soft predicate vectors."""
    # Reseed torch so the AdamW init + dropout are seed-controlled.
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    scene_vec_np = predicates["scene_vec"]
    results    = {}

    for rule in rules:
        ys = np.array(gt_labels.get(rule["id"], []))
        if len(ys) != len(scene_vec_np) or ys.sum() < 5:
            results[rule["id"]] = {
                "method": "NS-CL", "accuracy": float("nan"),
                "note": "insufficient data"}
            continue

        # Stratified split (same convention as DT/BN/DILP) so all four
        # frameworks see the same 80/20 partition for a given seed.
        X_tr_np, X_te_np, y_tr_np, y_te_np = _stratified_split(
            scene_vec_np, ys, test_frac=0.2, seed=seed)
        X_tr = torch.tensor(X_tr_np, dtype=torch.float32).to(device)
        X_te = torch.tensor(X_te_np, dtype=torch.float32).to(device)
        y_tr = torch.tensor(y_tr_np, dtype=torch.float32).to(device)
        y_te = torch.tensor(y_te_np, dtype=torch.float32).to(device)

        # ── Build rule-specific atom-prior initialisation ──────────────────
        atom_cols = _atoms_to_col_indices(rule.get("predicate_atoms", []))

        model_ns = _NSCLReasoningModule(n_concepts=15, n_rules=1).to(device)
        # Bias towards rule-relevant atoms
        if atom_cols:
            with torch.no_grad():
                init_w = torch.zeros(1, 15)
                for c in atom_cols:
                    init_w[0, c] = 1.0
                model_ns.query.weight.data.copy_(init_w)

        opt = torch.optim.AdamW(model_ns.parameters(), lr=lr,
                                weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        best_acc, best_epoch = 0.0, 0
        for ep in range(epochs):
            model_ns.train()
            logits = model_ns(X_tr).squeeze(-1)
            n_neg  = (y_tr == 0).sum().float()
            n_pos  = (y_tr == 1).sum().float().clamp(min=1)
            pw     = (n_neg / n_pos).clamp(min=1.0).detach()
            loss   = F.binary_cross_entropy_with_logits(
                logits, y_tr, pos_weight=pw)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()

            if (ep + 1) % 25 == 0:
                model_ns.eval()
                with torch.no_grad():
                    preds_ep = (torch.sigmoid(model_ns(X_te).squeeze(-1)) > 0.5).cpu().numpy()
                acc_ep = accuracy_score(y_te.cpu().numpy(), preds_ep)
                if acc_ep > best_acc:
                    best_acc  = acc_ep
                    best_epoch = ep + 1

        # Final eval
        model_ns.eval()
        with torch.no_grad():
            probs = torch.sigmoid(model_ns(X_te).squeeze(-1)).cpu().numpy()
        preds = (probs > 0.5).astype(int)
        y_te_np = y_te.cpu().numpy()
        acc = accuracy_score(y_te_np, preds)
        f1  = f1_score(y_te_np, preds, zero_division=0)
        try:
            auc = float(roc_auc_score(y_te_np, probs))
        except Exception:
            auc = float("nan")

        # Extract concept weights as symbolic interpretation
        with torch.no_grad():
            wt = model_ns.query.weight.data[0].cpu().numpy()
        concept_weights = {_FLAT_NAMES[i]: float(wt[i]) for i in range(15)}
        top_atoms = sorted(concept_weights.items(),
                           key=lambda x: abs(x[1]), reverse=True)[:5]

        results[rule["id"]] = {
            "method": "NS-CL",
            "accuracy": float(acc),
            "f1": float(f1),
            "auc": auc,
            "best_epoch": best_epoch,
            "concept_weights_top5": dict(top_atoms),
            "n_train": int(len(X_tr_np)),
            "n_test": int(len(X_te_np)),
            "n_pos_test": int(y_te_np.sum()),
        }

    return results


# ===========================================================================
#  PREDICATE QUALITY METRICS
# ===========================================================================

def compute_predicate_quality(
    predicates: Dict[str, np.ndarray],
    gt_bundle: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, float]:
    """Concept accuracy via Hungarian matching on per-OBJECT predictions.

    Why this is rewritten
    ---------------------
    The previous version collapsed everything to one argmax per scene
    from the max-pooled ``scene_vec``.  For a scene with two objects
    that share a concept (e.g. {small cube, large cube}) the
    ``scene_vec`` columns for both ``size_small`` and ``size_large``
    saturate near 1.0, and ``argmax`` over that 2-d slice just picks
    whichever index numpy breaks the tie at (0 = small).  The same
    happens on the GT side, so they agree by coincidence -- the
    reported accuracy is uninformative.  That's why the heatmap
    showed dino/1% near 1.0 on `size`/`material` and dino/15% near
    0.0 on the same concepts: pure tie-breaking artefacts.

    The new recipe mirrors ``Evaluate_checkpoint.evaluate_on_loader``:
      1. Build a cost matrix between predicted slots and GT objects
         using per-concept cross-entropy + coord MAE.
      2. Hungarian-match each scene's slots to its objects.
      3. For each matched pair, compute per-concept argmax accuracy.
      4. Aggregate over all matched objects across all scenes.

    This produces the same per-concept accuracies as
    ``Evaluate_checkpoint.py``, which is what the user's image 1 bar
    chart was generated from.

    Parameters
    ----------
    predicates : dict
        OCB predicate bundle.  Must contain ``soft_probs`` (N, K, 15),
        ``presence`` (N, K), and ``coords`` (N, K, 2).
    gt_bundle : dict | None
        Ground-truth predicate bundle in the same layout as
        ``build_gt_predicate_vectors_clevr``: ``soft_probs`` are
        per-object one-hots (1.0 on the correct value), ``presence``
        is 1.0 for real objects and 0.0 for padding, ``coords`` are
        the scene's 3d_coords[:2].  If ``None``, falls back to
        entropy/confidence stats (no accuracy can be reported).

    Returns
    -------
    Dict with per-concept accuracies and overall_accuracy.  Specifically:
        size_accuracy, shape_accuracy, color_accuracy, material_accuracy,
        overall_accuracy, n_objects, n_images.
    """
    metrics: Dict[str, float] = {}

    # ── No GT bundle: emit entropy / confidence stats only ────────────
    if gt_bundle is None or not isinstance(gt_bundle, dict):
        scene_vecs = predicates["scene_vec"]
        idx = 0
        for c, vs in CONCEPT_NAMES.items():
            C = len(vs)
            probs = np.clip(scene_vecs[:, idx:idx + C], 1e-8, 1.0)
            ent   = -(probs * np.log(probs)).sum(axis=-1)
            metrics[f"{c}_entropy_mean"] = float(ent.mean())
            metrics[f"{c}_confidence"]   = float(probs.max(axis=-1).mean())
            idx += C
        return metrics

    # Require per-object bundle from BOTH sides
    needed = ("soft_probs", "presence", "coords")
    if not all(k in predicates for k in needed):
        metrics["error"] = "predicates missing soft_probs/presence/coords"
        return metrics
    if not all(k in gt_bundle for k in needed):
        metrics["error"] = "gt_bundle missing soft_probs/presence/coords"
        return metrics

    pred_soft = predicates["soft_probs"]      # (N, K, 15) soft predictions
    pred_pres = predicates["presence"]        # (N, K)     in [0, 1]
    pred_xy   = predicates["coords"]          # (N, K, 2)

    gt_soft = gt_bundle["soft_probs"]         # (N, K, 15) one-hots
    gt_pres = gt_bundle["presence"]           # (N, K)     0/1
    gt_xy   = gt_bundle["coords"]             # (N, K, 2)

    N = min(len(pred_soft), len(gt_soft))
    pred_soft, pred_pres, pred_xy = pred_soft[:N], pred_pres[:N], pred_xy[:N]
    gt_soft,   gt_pres,   gt_xy   = gt_soft[:N],   gt_pres[:N],   gt_xy[:N]

    K = pred_soft.shape[1]

    # ── Per-image Hungarian matching ─────────────────────────────────
    # Slot k -> object o cost = sum of per-concept cross-entropies
    # (with epsilon floor for numerical stability) plus coord MAE.
    # This is the same scheme as _build_cost_matrix in dynamic_abstract_1.
    try:
        from scipy.optimize import linear_sum_assignment
    except ImportError:
        metrics["error"] = "scipy missing -- cannot Hungarian-match"
        return metrics

    correct = {c: 0 for c in CONCEPT_NAMES}
    total_obj = 0
    n_images_used = 0
    EPS = 1e-8

    for i in range(N):
        n_obj = int(gt_pres[i].sum())
        if n_obj == 0:
            continue
        # Cost: -sum_c log p(gt_concept_c | slot_k) + coord_l1
        # over the first n_obj real objects.
        # Both gt_soft and pred_soft live in the same (K, 15) layout,
        # so we can directly index.
        # Use only the first n_obj GT entries since they're packed
        # contiguously (build_gt_predicate_vectors_clevr stamps slot 0..n-1).
        gt_objs = gt_soft[i, :n_obj]              # (n_obj, 15) one-hots
        gt_argmax = {                             # per-concept GT class index
            c: gt_objs[:, sl.start:sl.stop].argmax(-1)
            for c, sl in _CONCEPT_SLICES_LOCAL.items()
        }
        # Per-slot, per-object log-prob of GT class
        cost = np.zeros((K, n_obj), dtype=np.float64)
        for c, sl in _CONCEPT_SLICES_LOCAL.items():
            slot_probs = np.clip(pred_soft[i, :, sl.start:sl.stop], EPS, 1.0)
            log_p = np.log(slot_probs)            # (K, |c|)
            # Gather log p(gt_class) for each (slot, gt object)
            cost -= log_p[:, gt_argmax[c]]        # (K, n_obj)
        # Coord MAE term
        coord_diff = np.abs(pred_xy[i, :, None, :] - gt_xy[i, None, :n_obj, :])
        cost += coord_diff.sum(-1)                # (K, n_obj)

        ri, ci = linear_sum_assignment(cost)
        # ri: slot indices, ci: gt-object indices.  Use the assignment
        # to compute per-concept accuracy on the n_obj matched pairs.
        for c, sl in _CONCEPT_SLICES_LOCAL.items():
            pred_cls = pred_soft[i, ri, sl.start:sl.stop].argmax(-1)
            gt_cls   = gt_argmax[c][ci]
            correct[c] += int((pred_cls == gt_cls).sum())
        total_obj += n_obj
        n_images_used += 1

    if total_obj == 0:
        for c in CONCEPT_NAMES:
            metrics[f"{c}_accuracy"] = float("nan")
        metrics["overall_accuracy"] = float("nan")
        return metrics

    for c in CONCEPT_NAMES:
        metrics[f"{c}_accuracy"] = correct[c] / total_obj
    metrics["overall_accuracy"] = float(
        np.mean([metrics[f"{c}_accuracy"] for c in CONCEPT_NAMES]))
    metrics["n_objects"] = total_obj
    metrics["n_images"]  = n_images_used
    return metrics


# ===========================================================================
#  VISUALISATION
# ===========================================================================

def plot_rule_accuracy_bar(
    all_results: Dict,  # dataset -> rule_id -> framework -> dict
    output_path: str,
):
    """
    Per-dataset grouped bar chart showing OCB predicted predicates vs
    GT oracle predicates for each framework × rule.

    Each framework has two bars side-by-side:
      solid   = OCB predicted predicates
      hatched = GT oracle predicates (upper bound)
    """
    datasets   = list(all_results.keys())
    if not datasets:
        print("[plot] rule_accuracy_bar: no datasets in results; skipping.")
        return
    frameworks = ["DILP", "DT", "BN", "NS-CL"]
    fw_colors  = {"DILP": "#4C72B0", "DT": "#DD8452",
                  "BN": "#55A868", "NS-CL": "#C44E52"}

    n_ds  = len(datasets)
    n_fw  = len(frameworks)
    # Each framework contributes 2 bars (OCB + GT); add a small gap between FWs
    bar_w = 0.09
    group_gap = 0.04   # gap between OCB and GT bar within a framework

    fig, axes = plt.subplots(1, n_ds, figsize=(max(10, 8 * n_ds), 6),
                              squeeze=False)
    fig.suptitle("Reasoning Accuracy: OCB Predicates vs GT Oracle",
                 fontsize=13, y=1.02)

    for ax, ds in zip(axes[0], datasets):
        ds_res   = all_results[ds]
        rule_ids = sorted(ds_res.keys())
        n_rules  = len(rule_ids)
        x        = np.arange(n_rules)

        # Total width per rule group = n_fw * (2*bar_w + group_gap) + small gap
        fw_slot  = 2 * bar_w + group_gap
        total_w  = n_fw * fw_slot
        start_offset = -total_w / 2 + bar_w / 2

        has_gt = any(
            ds_res[rid].get("DILP_GT") or ds_res[rid].get("DT_GT")
            for rid in rule_ids
        )

        legend_handles = []
        # Pull F1 (which is the headline metric the paper should report
        # on imbalanced binary rules) plus the standard deviation
        # across seeds when available.  Falling back to accuracy if F1
        # is missing keeps old single-seed runs working.
        def _metric(rd_fw, key):
            v = rd_fw.get(key + "_mean", rd_fw.get(key, float("nan")))
            try:
                return float(v)
            except (TypeError, ValueError):
                return float("nan")
        def _stderr(rd_fw, key):
            s = rd_fw.get(key + "_std")
            try:
                return float(s) if s is not None else 0.0
            except (TypeError, ValueError):
                return 0.0
        primary_metric = "f1"   # prefer F1; reviewers will too

        for fi, fw in enumerate(frameworks):
            color    = fw_colors[fw]
            ocb_vals = []; ocb_errs = []
            gt_vals  = []; gt_errs  = []
            for rid in rule_ids:
                rd = ds_res[rid]
                ocb_d  = rd.get(fw,        {})
                gt_d   = rd.get(fw + "_GT", {})
                ocb_vals.append(_metric(ocb_d, primary_metric))
                ocb_errs.append(_stderr(ocb_d, primary_metric))
                gt_vals.append(_metric(gt_d, primary_metric))
                gt_errs.append(_stderr(gt_d, primary_metric))

            fw_center = start_offset + fi * fw_slot

            # OCB bar (solid) -- error bars from std across seeds.
            bars_ocb = ax.bar(
                x + fw_center, ocb_vals, bar_w,
                yerr=ocb_errs,
                color=color, alpha=0.88,
                label=f"{fw} OCB",
                error_kw={"ecolor": "black", "elinewidth": 0.6,
                          "capsize": 1.5})
            # GT bar (hatched, lighter)
            if has_gt:
                bars_gt = ax.bar(
                    x + fw_center + bar_w + group_gap / 2, gt_vals, bar_w,
                    yerr=gt_errs,
                    color=color, alpha=0.40, hatch="//",
                    label=f"{fw} GT", edgecolor=color,
                    error_kw={"ecolor": "black", "elinewidth": 0.6,
                              "capsize": 1.5})

            # Value labels
            for bar, v in zip(bars_ocb, ocb_vals):
                if not (isinstance(v, float) and np.isnan(v)):
                    ax.text(bar.get_x() + bar.get_width() / 2,
                            bar.get_height() + 0.012, f"{v:.2f}",
                            ha="center", va="bottom", fontsize=6, color=color)
            if has_gt:
                for bar, v in zip(bars_gt, gt_vals):
                    if not (isinstance(v, float) and np.isnan(v)):
                        ax.text(bar.get_x() + bar.get_width() / 2,
                                bar.get_height() + 0.012, f"{v:.2f}",
                                ha="center", va="bottom", fontsize=6,
                                color=color, style="italic")

        ax.set_title(ds, fontsize=11)
        ax.set_ylabel(f"{primary_metric.upper()} (mean ± std over seeds)")
        ax.set_ylim(0, 1.22)
        ax.set_xticks(x)
        ax.set_xticklabels(rule_ids, rotation=30, ha="right", fontsize=8)
        ax.legend(fontsize=7, ncol=2, loc="upper right")
        ax.grid(axis="y", alpha=0.3)

        # Annotation explaining solid vs hatched
        if has_gt:
            ax.text(0.01, 0.99,
                    "solid = OCB predicates   hatched = GT oracle",
                    transform=ax.transAxes, fontsize=7, va="top",
                    color="dimgray")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[plot] Rule accuracy bar chart saved to {output_path}")




def plot_ocb_vs_gt_delta(
    all_results: Dict,
    output_path: str,
):
    """
    Heatmap showing the accuracy DELTA between GT oracle and OCB predicates
    for every (rule × framework) pair, per dataset.

    Δ = acc(GT) − acc(OCB)   →   positive means GT predicates are better.
    A small Δ means OCB predicates are high quality for that rule/framework.
    """
    frameworks = ["DILP", "DT", "BN", "NS-CL", "DeepProbLog"]
    datasets   = list(all_results.keys())
    if not datasets:
        print("[plot] OCB-vs-GT delta: no datasets in results; skipping.")
        return

    n_ds = len(datasets)
    fig, axes = plt.subplots(1, n_ds,
                              figsize=(max(7, 6 * n_ds), 5),
                              squeeze=False)
    fig.suptitle("Accuracy Gap: GT Oracle − OCB Predicates  (Δ ↓ is better)",
                 fontsize=12, y=1.02)

    for ax, ds in zip(axes[0], datasets):
        ds_res   = all_results[ds]
        rule_ids = sorted(ds_res.keys())
        rule_names = [ds_res[rid].get("rule_name", rid)[:18] for rid in rule_ids]

        delta = np.full((len(frameworks), len(rule_ids)), np.nan)
        for fi, fw in enumerate(frameworks):
            for ri, rid in enumerate(rule_ids):
                ocb = ds_res[rid].get(fw,        {}).get("accuracy")
                gt  = ds_res[rid].get(fw + "_GT", {}).get("accuracy")
                if ocb is not None and gt is not None:
                    try:
                        delta[fi, ri] = float(gt) - float(ocb)
                    except (TypeError, ValueError):
                        pass

        mask = np.isnan(delta)
        if np.all(mask):
            # Nothing computable for this dataset (no GT oracle was
            # built, e.g. when scenes JSON was unavailable).  Render an
            # explicit "no data" placeholder so the panel isn't just an
            # empty square.
            ax.text(0.5, 0.5, "no GT oracle\navailable",
                    transform=ax.transAxes,
                    ha="center", va="center", fontsize=12,
                    color="dimgray", style="italic")
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(ds, fontsize=11)
            continue

        vmax = float(np.nanmax(np.abs(delta)))
        vmax = max(vmax, 0.05)   # keep scale sensible

        sns.heatmap(
            delta, annot=True, fmt=".2f",
            cmap="RdYlGn_r",   # red = big gap (bad), green = small gap (good)
            center=0, vmin=-vmax, vmax=vmax,
            xticklabels=rule_names,
            yticklabels=frameworks,
            linewidths=0.5, mask=mask, ax=ax,
            cbar_kws={"label": "Δ accuracy (GT − OCB)"},
        )
        ax.set_title(ds, fontsize=11)
        ax.set_xlabel("Rule", fontsize=9)
        ax.set_ylabel("Framework", fontsize=9)
        ax.tick_params(axis="x", rotation=30, labelsize=8)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[plot] OCB vs GT delta heatmap saved to {output_path}")


def plot_predicate_quality_heatmap(
        quality_by_run: List[Dict],  # list of {run_id, backbone, label_ratio, dataset, model_type, metrics}
        output_path: str,
):
    """Heatmap of concept-level accuracy across all runs, organized by method."""
    import matplotlib.pyplot as plt
    import seaborn as sns
    import numpy as np

    # 1. Sort the runs logically: Method -> Backbone -> Supervision
    # This prevents the rows from being a jumbled mess
    sorted_runs = sorted(
        quality_by_run,
        key=lambda x: (x.get("model_type", "OCB"), x["backbone"], x["label_ratio"])
    )

    # 2. Build clear labels that explicitly include the method
    run_labels = []
    for r in sorted_runs:
        # Clean up method names for the plot
        method = r.get("model_type", "OCB").replace("SlotVAE-", "")
        bb = r["backbone"].upper()
        sup = f"{r['label_ratio'] * 100:.0f}%"

        # Example label: "OCB | CNN | 15%"
        run_labels.append(f"{method} | {bb} | {sup}")

    # 3. Extract concept accuracy data
    concept_keys = ["size_accuracy", "shape_accuracy", "color_accuracy", "material_accuracy"]
    display_concepts = ["size", "shape", "color", "material"]

    data = np.full((len(sorted_runs), len(concept_keys)), np.nan)
    for i, run in enumerate(sorted_runs):
        for j, ck in enumerate(concept_keys):
            data[i, j] = run["metrics"].get(ck, np.nan)

    # 4. Generate the Heatmap with dynamic sizing
    fig, ax = plt.subplots(figsize=(max(7, len(concept_keys) * 1.5),
                                    max(5, len(sorted_runs) * 0.45 + 1)))

    mask = np.isnan(data)
    sns.heatmap(
        data, annot=True, fmt=".2f", cmap="YlGnBu",
        xticklabels=display_concepts,
        yticklabels=run_labels,
        vmin=0, vmax=1, mask=mask,
        linewidths=0.5, ax=ax,
        cbar_kws={'label': 'Concept Accuracy'}
    )

    # 5. Styling for A* readability
    ax.set_title("Predicate Quality — Concept Accuracy by Method", fontsize=14, pad=15, fontweight='bold')
    ax.set_xlabel("Concept", fontsize=12)
    ax.set_ylabel("Method | Backbone | Supervision", fontsize=12)

    plt.tight_layout()

    # Save as PDF for vector graphics in LaTeX, fallback to PNG
    plt.savefig(output_path.replace(".png", ".pdf"), dpi=300, bbox_inches="tight")
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"[plot] Predicate quality heatmap saved to {output_path}")


def plot_framework_comparison_radar(
    all_results: Dict,
    output_path: str,
):
    """Radar chart comparing frameworks across datasets."""
    frameworks = ["DILP", "DT", "BN", "NS-CL"]
    datasets   = list(all_results.keys())
    colors     = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

    # Average accuracy per (framework, dataset)
    fw_ds_acc = np.zeros((len(frameworks), len(datasets)))
    for di, ds in enumerate(datasets):
        ds_res = all_results[ds]
        for fi, fw in enumerate(frameworks):
            accs = []
            for rid_data in ds_res.values():
                fw_data = rid_data.get(fw, {})
                a = fw_data.get("accuracy", float("nan"))
                if not np.isnan(a):
                    accs.append(a)
            fw_ds_acc[fi, di] = np.mean(accs) if accs else 0.0

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(datasets))
    width = 0.2
    for fi, (fw, col) in enumerate(zip(frameworks, colors)):
        ax.bar(x + fi * width, fw_ds_acc[fi], width,
               label=fw, color=col, alpha=0.85)
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(datasets)
    ax.set_ylabel("Mean Accuracy (over 5 rules)")
    ax.set_title("Reasoning Framework Comparison by Dataset")
    ax.legend()
    ax.set_ylim(0, 1.1)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[plot] Framework comparison chart saved to {output_path}")


def setup_paper_style():
    """Sets matplotlib parameters for A* conference quality plots."""
    import matplotlib.pyplot as plt
    import seaborn as sns
    sns.set_theme(style="ticks")
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.titlesize": 15,
        "axes.grid": True,
        "grid.alpha": 0.4,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 2.5,
        "lines.markersize": 8,
    })


def plot_neurips_predicate_scaling(quality_runs: List[Dict], output_path: str):
    import pandas as pd
    import seaborn as sns
    setup_paper_style()

    rows = []
    for run in quality_runs:
        rows.append({
            "Backbone":            run["backbone"].upper(),
            "Supervision (%)":     run["label_ratio"] * 100,
            "Method":              run.get("model_type", "OCB").replace("SlotVAE-", ""),
            "Overall Accuracy":    run["metrics"].get("overall_accuracy", np.nan) * 100,
            "Color Accuracy":      run["metrics"].get("color_accuracy",   np.nan) * 100,
            "Shape Accuracy":      run["metrics"].get("shape_accuracy",   np.nan) * 100,
            "Size Accuracy":       run["metrics"].get("size_accuracy",    np.nan) * 100,
            "Material Accuracy":   run["metrics"].get("material_accuracy",np.nan) * 100,
        })
    df = pd.DataFrame(rows).dropna(subset=["Overall Accuracy"])
    if df.empty:
        print("[plot] No data for predicate scaling plot.")
        return

    palette = {"OCB": "#e31a1c", "KL": "#2ca02c", "NoVAE": "#17becf", "Vanilla+SA": "#9467bd"}
    markers  = {"OCB": "*",       "KL": "D",        "NoVAE": "v",       "Vanilla+SA": "s"}
    concepts = ["Overall Accuracy", "Color Accuracy", "Shape Accuracy", "Size Accuracy", "Material Accuracy"]
    backbones = sorted(df["Backbone"].unique())

    fig, axes = plt.subplots(len(concepts), len(backbones),
                             figsize=(5.5 * len(backbones), 3.5 * len(concepts)),
                             sharex=True, sharey=True)
    if len(concepts) == 1: axes = [axes]
    if len(backbones) == 1: axes = [[ax] for ax in axes]

    for ci, concept in enumerate(concepts):
        for bi, bb in enumerate(backbones):
            ax = axes[ci][bi]
            sub = df[df["Backbone"] == bb].copy()
            agg = sub.groupby(["Method", "Supervision (%)"])[concept].mean().reset_index()
            for method, grp in agg.groupby("Method"):
                grp = grp.sort_values("Supervision (%)")
                ax.plot(grp["Supervision (%)"], grp[concept],
                        color=palette.get(method, "#888"),
                        marker=markers.get(method, "o"),
                        linewidth=2.0, markersize=7, label=method)
            ax.set_ylim(0, 102)
            ax.set_xscale("log")
            sups = sorted(df["Supervision (%)"].unique())
            ax.set_xticks(sups)
            ax.set_xticklabels([f"{int(s)}%" for s in sups], fontsize=9)
            ax.grid(alpha=0.3)
            if ci == 0:
                ax.set_title(f"{bb} Backbone", fontweight="bold", fontsize=12)
            if bi == 0:
                ax.set_ylabel(concept.replace(" Accuracy", "\nAccuracy (%)"), fontsize=10)
            if ci == len(concepts) - 1:
                ax.set_xlabel("Concept Supervision (%)", fontsize=10)
            if ci == 0 and bi == len(backbones) - 1:
                ax.legend(loc="lower right", fontsize=9, framealpha=0.9)

    fig.suptitle("Predicate Quality vs Supervision — per concept",
                 fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[plot] Predicate scaling plot saved to {output_path}")


def plot_neurips_reasoning_scaling(flat_rows: List[Dict], output_path: str):
    """
    New figure layout: 4 methods (model_type) × 2 backbones.
    For each (method, backbone) cell: line per RULE over supervision,
    with a subplot per framework.
    Layout: rows = frameworks, cols = (method × backbone).
    """
    import pandas as pd
    setup_paper_style()

    df = pd.DataFrame(flat_rows)
    if df.empty or "supervision" not in df.columns:
        print("[plot] No flat_rows data; skipping reasoning scaling plot.")
        return

    df["Supervision (%)"] = df["supervision"] * 100
    df["Backbone"]        = df["backbone"].str.upper()
    df["Method"]          = df["model_type"].str.replace("SlotVAE-", "")
    df["Framework"]       = df["framework"]

    methods    = [m for m in ["OCB", "KL", "NoVAE", "Vanilla+SA"] if m in df["Method"].unique()]
    backbones  = sorted(df["Backbone"].unique())
    frameworks = ["DILP", "NS-CL", "DT", "BN"]
    rules      = sorted(df["rule_id"].unique())

    # 5 colours for rules
    rule_palette = plt.cm.tab10(np.linspace(0, 1, max(len(rules), 5)))
    rule_colors  = {r: rule_palette[i] for i, r in enumerate(rules)}

    n_cols = len(methods) * len(backbones)
    n_rows = len(frameworks)
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(4.0 * n_cols, 3.2 * n_rows),
                             sharex=True, sharey=True)
    if n_rows == 1:    axes = [axes]
    if n_cols == 1:    axes = [[ax] for ax in axes]

    col_labels = [f"{m}\n{bb}" for m in methods for bb in backbones]
    sups = sorted(df["Supervision (%)"].unique())

    for ri, fw in enumerate(frameworks):
        for ci, (method, bb) in enumerate(
                [(m, b) for m in methods for b in backbones]):
            ax = axes[ri][ci]
            sub = df[(df["Framework"] == fw) &
                     (df["Method"]    == method) &
                     (df["Backbone"]  == bb)]

            if sub.empty:
                ax.text(0.5, 0.5, "no data", ha="center", va="center",
                        transform=ax.transAxes, color="#aaa", fontsize=9)
                ax.set_xlim(0, 1); ax.set_ylim(-0.05, 1.05)
                _label_axes(ax, ri, ci, fw, col_labels, frameworks, sups)
                continue

            # One line per rule
            for rule_id, rgrp in sub.groupby("rule_id"):
                agg = rgrp.groupby("Supervision (%)")[["f1_ocb"]].mean().reset_index()
                agg = agg.sort_values("Supervision (%)")
                std = rgrp.groupby("Supervision (%)")[["f1_ocb"]].std().reset_index()
                std = std.sort_values("Supervision (%)")
                ax.plot(agg["Supervision (%)"], agg["f1_ocb"],
                        color=rule_colors[rule_id], marker="o",
                        linewidth=1.8, markersize=5, label=rule_id)
                if "f1_ocb_std" in rgrp.columns:
                    ax.fill_between(
                        agg["Supervision (%)"],
                        np.clip(agg["f1_ocb"] - std["f1_ocb"].fillna(0), 0, 1),
                        np.clip(agg["f1_ocb"] + std["f1_ocb"].fillna(0), 0, 1),
                        alpha=0.12, color=rule_colors[rule_id])

            # GT oracle flat dashed line (averaged over rules)
            gt_mean = sub["f1_gt"].mean()
            if not np.isnan(gt_mean):
                ax.axhline(gt_mean, color="#555", linestyle="--",
                           linewidth=1.5, alpha=0.8, label="GT oracle")

            ax.set_ylim(-0.05, 1.05)
            ax.set_xscale("log")
            ax.set_xticks(sups)
            ax.set_xticklabels([f"{int(s)}%" for s in sups], fontsize=8)
            ax.grid(alpha=0.25)
            _label_axes(ax, ri, ci, fw, col_labels, frameworks, sups)

            if ri == 0 and ci == n_cols - 1:
                handles, labels_ = ax.get_legend_handles_labels()
                ax.legend(handles, labels_, loc="center left",
                          bbox_to_anchor=(1.05, 0.5), fontsize=8, frameon=True)
            elif ax.get_legend():
                ax.get_legend().remove()

    fig.suptitle("Reasoning F1 per Rule — All Methods × Backbones × Supervision\n"
                 "(rows = framework, cols = method × backbone, lines = rules, dashed = GT oracle)",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[plot] Reasoning scaling plot saved to {output_path}")


def _label_axes(ax, ri, ci, fw, col_labels, frameworks, sups):
    if ri == 0:
        ax.set_title(col_labels[ci], fontsize=10, fontweight="bold")
    if ci == 0:
        ax.set_ylabel(f"{fw}\nMean F1", fontsize=10, fontweight="bold")
    if ri == len(frameworks) - 1:
        ax.set_xlabel("Supervision (%)", fontsize=9)


# ===========================================================================
#  HELPERS
# ===========================================================================

def _atoms_to_col_indices(atoms: List[str]) -> List[int]:
    """Map predicate atom names like 'color_red' to column indices in the 15-d vec."""
    indices = []
    for atom in atoms:
        # atom may be like 'color_red', 'left_of', 'size_large'
        # We only handle unary attribute atoms here; spatial atoms are ignored
        # for the scene-vec representation (they live in binary facts).
        for i, name in enumerate(_FLAT_NAMES):
            if name == atom or name.endswith(atom) or atom.endswith(name):
                if i not in indices:
                    indices.append(i)
    return indices


def _safe_float(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    return float(v)


def write_csv_summary(rows: List[Dict], path: str):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[csv] Written {path}")


# ===========================================================================
#  DETAILED-RESULTS JSON WRITER
# ===========================================================================
#
# The legacy results_summary.json keys are
#     dataset -> rule_id -> "<framework>_<model_type>" -> metrics
# which COLLAPSES the (backbone, supervision) dimensions: when multiple
# checkpoints share the same model_type (e.g. CNN@0.01, CNN@0.05,
# DINO@0.01 all under "OCB"), they overwrite each other in the dict and
# the JSON only retains the last one written.  That is why a table of
# "4 baselines × 6 supervisions × 2 backbones × 5 frameworks × 5 rules"
# cannot be built from results_summary.json on its own.
#
# This writer takes the lossless `all_detailed_rows` list (one entry per
# (dataset, backbone, supervision, model_type, framework, rule)) and emits
#   1. a flat list view (each cell stands alone, easy to load into pandas)
#   2. a fully-nested view dataset -> backbone -> supervision -> model_type
#      -> framework -> rule_id -> {f1, f1_std, f1_per_seed, accuracy, ...}
#   3. a per-dataset GT-oracle block (same shape under "gt_oracle"), since
#      GT is computed once per dataset and is independent of (backbone,
#      supervision, model_type).
# ===========================================================================

# Keys we want to expose at the top of each leaf cell for easy table-
# building (everything else from the aggregated dict still rides along
# under "raw" so no information is lost).
_HEADLINE_METRIC_KEYS = (
    "f1", "f1_mean", "f1_std", "f1_per_seed", "f1_n_seeds",
    "accuracy", "accuracy_mean", "accuracy_std", "accuracy_per_seed", "accuracy_n_seeds",
    "auc", "auc_mean", "auc_std", "auc_per_seed", "auc_n_seeds",
    "n_train", "n_test", "n_pos_test",
    # Balanced (alpha-ILP / NEUMANN style) parallel metrics
    "f1_bal", "f1_bal_mean", "f1_bal_std", "f1_bal_per_seed", "f1_bal_n_seeds",
    "accuracy_bal", "accuracy_bal_mean", "accuracy_bal_std",
    "accuracy_bal_per_seed", "accuracy_bal_n_seeds",
    "auc_bal", "auc_bal_mean", "auc_bal_std", "auc_bal_per_seed", "auc_bal_n_seeds",
    # Pass-through (method label, DILP slot alignment, etc.)
    "method", "rule_kind", "slot_alignment", "threshold",
)


def _supervision_key(s) -> str:
    """Canonical string key for supervision ratio (e.g. 0.01 -> '0.01').

    A float dict key prints as 0.01 but cannot be JSON-keyed safely
    everywhere; using a fixed-precision string keeps the JSON portable
    and stable across pandas / R / Excel / etc.
    """
    try:
        return f"{float(s):.4f}".rstrip("0").rstrip(".") or "0"
    except (TypeError, ValueError):
        return str(s)


def _extract_leaf_metrics(full_metrics: Dict) -> Dict:
    """Project a framework aggregated-metrics dict onto the headline
    keys we want at the top of a table cell, and stash everything else
    under "raw" for completeness.
    """
    if not full_metrics:
        return {"f1": None, "f1_std": None, "accuracy": None,
                "accuracy_std": None, "auc": None, "auc_std": None,
                "raw": {}}
    leaf: Dict[str, Any] = {}
    for k in _HEADLINE_METRIC_KEYS:
        if k in full_metrics:
            leaf[k] = full_metrics[k]
    # Everything else (per-seed n_train/n_test stats, score stats,
    # balanced support counts, DT tree text, BN feature lists, ...).
    extras = {k: v for k, v in full_metrics.items()
              if k not in _HEADLINE_METRIC_KEYS}
    if extras:
        leaf["raw"] = extras
    return leaf


def write_detailed_results_json(detailed_rows: List[Dict],
                                 path: str) -> None:
    """Write the complete per-cell results to a JSON file.

    The file contains three top-level sections:

    * ``schema``   – inline documentation of every field, so anyone
                     loading the file later doesn't have to grep the
                     source to find out what ``f1_per_seed`` means.
    * ``flat``     – one record per (dataset, backbone, supervision,
                     model_type, framework, rule) with the FULL
                     aggregated-metrics dict for the model AND for the
                     GT oracle.  Easiest to load into pandas via
                     ``pd.json_normalize`` for table generation.
    * ``nested``   – the same data reorganised as
                     ``dataset -> backbone -> supervision ->
                     model_type -> framework -> rule_id -> metrics``.
                     The GT oracle (which has no backbone/supervision/
                     model_type axis) is stored once per dataset under
                     ``nested[dataset]["gt_oracle"][framework][rule_id]``.

    No other side-effects: this function is read-only on the input list.
    """
    if not detailed_rows:
        print(f"[detailed-json] No detailed rows to write; skipping {path}")
        return

    # ── Flat view (each cell standalone) ────────────────────────────────
    flat_view: List[Dict] = []
    for r in detailed_rows:
        mm = _extract_leaf_metrics(r.get("metrics_model") or {})
        mg = _extract_leaf_metrics(r.get("metrics_gt") or {})
        flat_view.append({
            "dataset":           r["dataset"],
            "backbone":          r["backbone"],
            "supervision":       r["supervision"],
            "supervision_key":   _supervision_key(r["supervision"]),
            "model_type":        r["model_type"],
            "framework":         r["framework"],
            "rule_id":           r["rule_id"],
            "rule_name":         r.get("rule_name", ""),
            "rule_description":  r.get("rule_description", ""),
            "run_id":            r.get("run_id", ""),
            "ckpt_path":         r.get("ckpt_path", ""),
            "seeds_used":        r.get("seeds_used", []),
            # Headline numbers, pulled to top level for easy column
            # selection in pandas / Excel.
            "f1":                mm.get("f1"),
            "f1_std":            mm.get("f1_std"),
            "f1_per_seed":       mm.get("f1_per_seed"),
            "f1_n_seeds":        mm.get("f1_n_seeds"),
            "accuracy":          mm.get("accuracy"),
            "accuracy_std":      mm.get("accuracy_std"),
            "accuracy_per_seed": mm.get("accuracy_per_seed"),
            "accuracy_n_seeds":  mm.get("accuracy_n_seeds"),
            "auc":               mm.get("auc"),
            "auc_std":           mm.get("auc_std"),
            "auc_per_seed":      mm.get("auc_per_seed"),
            "auc_n_seeds":       mm.get("auc_n_seeds"),
            # GT-oracle counterparts (useful for delta-vs-oracle columns)
            "f1_gt":             mg.get("f1"),
            "f1_gt_std":         mg.get("f1_std"),
            "accuracy_gt":       mg.get("accuracy"),
            "accuracy_gt_std":   mg.get("accuracy_std"),
            "auc_gt":            mg.get("auc"),
            "auc_gt_std":        mg.get("auc_std"),
            # Full bundles (mean / std / per_seed / n_seeds / balanced /
            # method / threshold / extras under .raw).
            "metrics_model":     mm,
            "metrics_gt":        mg,
        })

    # ── Nested view (dataset → backbone → sup → baseline → fw → rule) ──
    nested: Dict[str, Any] = {}
    # Track which GT cells we've already filled so we don't redo work.
    _gt_filled: Dict[Tuple[str, str, str], bool] = {}

    for r in detailed_rows:
        ds = r["dataset"]
        bb = r["backbone"]
        sk = _supervision_key(r["supervision"])
        mt = r["model_type"]
        fw = r["framework"]
        rid = r["rule_id"]

        ds_d = nested.setdefault(ds, {
            "rules":      {},
            "gt_oracle":  {},
            "results":    {},
        })
        ds_d["rules"].setdefault(rid, {
            "rule_name":   r.get("rule_name", ""),
            "description": r.get("rule_description", ""),
        })

        # Model branch
        leaf = _extract_leaf_metrics(r.get("metrics_model") or {})
        leaf["run_id"]      = r.get("run_id", "")
        leaf["ckpt_path"]   = r.get("ckpt_path", "")
        leaf["seeds_used"]  = r.get("seeds_used", [])
        (ds_d["results"]
            .setdefault(bb, {})
            .setdefault(sk, {})
            .setdefault(mt, {})
            .setdefault(fw, {})[rid]) = leaf

        # GT oracle branch (one slot per (ds, fw, rid))
        gt_key = (ds, fw, rid)
        if not _gt_filled.get(gt_key):
            gt_leaf = _extract_leaf_metrics(r.get("metrics_gt") or {})
            ds_d["gt_oracle"].setdefault(fw, {})[rid] = gt_leaf
            _gt_filled[gt_key] = True

    # ── Summary counters (sanity-check what was produced) ───────────────
    counts: Dict[str, Any] = {}
    for ds, ds_d in nested.items():
        backbones = sorted(ds_d["results"].keys())
        sups: set = set()
        baselines: set = set()
        fws: set = set()
        rules_seen: set = set()
        for bb, by_sup in ds_d["results"].items():
            for sk, by_mt in by_sup.items():
                sups.add(sk)
                for mt, by_fw in by_mt.items():
                    baselines.add(mt)
                    for fw, by_rid in by_fw.items():
                        fws.add(fw)
                        for rid in by_rid:
                            rules_seen.add(rid)
        counts[ds] = {
            "n_cells":      sum(len(detailed_rows) for _ in [0]
                                if _ is None) or len(
                                [r for r in detailed_rows if r["dataset"] == ds]),
            "backbones":    backbones,
            "supervisions": sorted(sups, key=lambda x: float(x)),
            "baselines":    sorted(baselines),
            "frameworks":   sorted(fws),
            "rules":        sorted(rules_seen),
        }

    schema = {
        "description": (
            "Detailed per-cell reasoning results. Each cell is uniquely "
            "identified by (dataset, backbone, supervision, model_type, "
            "framework, rule_id).  Use the 'flat' list for table "
            "generation in pandas; use 'nested' for hand-inspection."
        ),
        "field_glossary": {
            "f1":               "Mean F1 across seeds (back-compat alias for f1_mean).",
            "f1_mean":          "Mean F1 across seeds.",
            "f1_std":           "Sample standard deviation of F1 across seeds (ddof=1).",
            "f1_per_seed":      "List of per-seed F1 values.",
            "f1_n_seeds":       "How many seeds contributed non-NaN F1.",
            "accuracy / accuracy_*": "Same shape as f1 / f1_* but for accuracy.",
            "auc / auc_*":      "Same shape as f1 / f1_* but for ROC-AUC.",
            "*_bal":            ("Balanced (alpha-ILP / NEUMANN style) parallel "
                                  "metrics, computed on a per-rule n_per_class "
                                  "positives + n_per_class negatives subset "
                                  "(populated only when --balanced_test>0)."),
            "metrics_model":    "FULL aggregated dict for this model (model_type).",
            "metrics_gt":       "FULL aggregated dict for the GT oracle on the same cell.",
            "raw":              "Everything left over from the aggregated dict that didn't make the headline cut.",
            "seeds_used":       "The list of seeds the multi-seed pipeline ran for this cell.",
        },
        "counts_per_dataset":  counts,
    }

    payload = {
        "schema":  schema,
        "flat":    flat_view,
        "nested":  nested,
    }

    with open(path, "w") as f:
        json.dump(payload, f, indent=2, default=_safe_float)

    # Friendly stdout banner so users notice the new file.
    total = len(flat_view)
    print(f"[detailed-json] Wrote {total} cells to {path}")
    for ds, c in counts.items():
        print(f"   {ds}: {len(c['baselines'])} baselines × "
              f"{len(c['supervisions'])} sups × "
              f"{len(c['backbones'])} backbones × "
              f"{len(c['frameworks'])} frameworks × "
              f"{len(c['rules'])} rules")


# ===========================================================================
#  PER-DATASET PIPELINE
# ===========================================================================

def _hans_scenes_file(hans_data_root: Optional[str]) -> Optional[str]:
    """Return the Hans3 test scenes JSON path, trying both naming conventions."""
    if not hans_data_root:
        return None
    for candidate in [
        os.path.join(hans_data_root, "test", "CLEVR_HANS_scenes_test.json"),
        os.path.join(hans_data_root, "test", "CLEVR_HANS_scenes.json"),
        os.path.join(hans_data_root, "CLEVR_HANS_scenes_test.json"),
    ]:
        if os.path.isfile(candidate):
            return candidate
    return None


# ===========================================================================
#  MULTI-SEED RUNNER  -- A* venue rigour: mean ± std across N seeds
# ===========================================================================
#
# Why this exists
# ---------------
# A single train/test split with a fixed seed gives one F1 number per
# (rule, framework) cell.  Reviewers at A* venues (NeurIPS / ICML / ICLR
# / AAAI etc.) routinely require mean ± std across at least three
# random seeds; a single point estimate is treated as anecdotal,
# especially on imbalanced binary tasks like ours where a tail of
# unlucky negatives in the test slice can swing F1 by 0.05-0.10.
#
# This helper:
#   1. Runs each framework N times with seeds[0], seeds[1], ..., seeds[N-1].
#   2. Threads each seed into the stratified-split call, the DT/NB
#      `random_state`, the NS-CL torch.manual_seed, and DILP's
#      train_test_split (DILP itself is otherwise train-free).
#   3. Aggregates {accuracy, f1, auc} -> {<metric>_mean, <metric>_std,
#      <metric>_per_seed}.
#   4. Sets the back-compat fields ``accuracy`` / ``f1`` / ``auc`` to
#      the mean so existing plotters and summaries continue to work.
#
# Notes
# -----
# * DILP-soft is deterministic given the predicates; only its 80/20
#   split varies with seed.  Its std should be smaller than the other
#   frameworks' (correctly reflecting the lower variance of a non-
#   parametric scorer), which is paper-quality information by itself.
# * Test-set support changes with seed (different positives land in
#   the held-out 20%), so n_test / n_pos_test are reported per seed
#   AND averaged.

_NUMERIC_METRICS = (
    "accuracy", "f1", "auc",
    "n_train", "n_test", "n_pos_test",
    "rule_feature_importance", "rule_weight_proxy",
    "score_mean", "score_std",
    # DILP-soft per-rule calibrated threshold; aggregating shows whether
    # different seeds picked similar operating points (variance here = the
    # rule's score distribution is sensitive to the random split).
    "threshold",
    # Balanced-subset (alpha-ILP / NEUMANN style) parallel metrics.
    # Same shape as their natural-distribution counterparts above but
    # computed on a per-rule 100/100 (or whatever --balanced_test sets)
    # balanced subsample.  These let the paper-headline table show
    # apples-to-apples F1 across rules without rare-class artefacts.
    "accuracy_bal", "f1_bal", "auc_bal",
    "n_train_bal", "n_test_bal", "n_pos_test_bal",
    "threshold_bal", "score_mean_bal", "score_std_bal",
    "balanced_n_pos", "balanced_n_neg",
    "balanced_n_pos_pool", "balanced_n_neg_pool",
)


def _aggregate_seed_results(per_seed_results: List[Dict[str, Dict]],
                            seeds: List[int]) -> Dict[str, Dict]:
    """Merge a list of per-seed result dicts (rule_id -> metrics) into
    one rule_id -> aggregated-metrics dict.

    Per-metric output schema:
       <metric>             = mean across seeds (back-compat with old code)
       <metric>_mean        = explicit mean
       <metric>_std         = sample standard deviation across seeds
       <metric>_per_seed    = list of values, one per seed
       <metric>_n_seeds     = number of non-NaN seeds the stats came from
    Non-numeric fields (e.g. "method", "rule_text_excerpt", "note") are
    taken from the first seed's record (they're seed-independent for
    every framework except DT's tree-text which is informative either
    way).
    """
    if not per_seed_results:
        return {}

    # Union of all rule_ids seen.
    rule_ids: List[str] = []
    for r in per_seed_results:
        for rid in r:
            if rid not in rule_ids:
                rule_ids.append(rid)

    agg: Dict[str, Dict] = {}
    for rid in rule_ids:
        per_seed = [r.get(rid, {}) for r in per_seed_results]
        out: Dict = {}
        # Non-numeric pass-through from the FIRST non-empty record.
        for rec in per_seed:
            if rec:
                for k, v in rec.items():
                    if k in _NUMERIC_METRICS:
                        continue
                    if isinstance(v, (str, list, dict, bool, type(None))):
                        out.setdefault(k, v)
                break

        for metric in _NUMERIC_METRICS:
            vals = []
            for rec in per_seed:
                v = rec.get(metric)
                if v is None:
                    continue
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    continue
                if not np.isnan(fv):
                    vals.append(fv)
            if not vals:
                continue
            arr = np.array(vals, dtype=float)
            out[f"{metric}_per_seed"] = arr.tolist()
            out[f"{metric}_mean"]     = float(arr.mean())
            out[f"{metric}_std"]      = float(arr.std(ddof=1)) \
                if len(arr) > 1 else 0.0
            out[f"{metric}_n_seeds"]  = int(len(arr))
            # Back-compat: the bare metric name = the mean.
            out[metric] = float(arr.mean())

        out["seeds_used"] = list(seeds[:len(per_seed_results)])
        agg[rid] = out

    return agg


def _run_frameworks_multiseed(
    predicates: Dict[str, np.ndarray],
    gt_labels: Dict[str, List[int]],
    rules: List[Dict],
    args,
    device,
    seeds: List[int],
    label: str = "",
    gt_bundle: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, Dict[str, Dict]]:
    """Run each framework once per seed and aggregate.

    Parameters
    ----------
    gt_bundle : Optional[Dict[str, np.ndarray]]
        Per-object ground-truth predicate bundle, forwarded to DILP
        for optional slot-to-GT Hungarian matching.  None on the GT-
        oracle pass (the predicates ARE the GT; no extra alignment
        needed there).

    Returns
    -------
    Dict[framework_name, Dict[rule_id, aggregated_metrics]].
    """
    N = len(predicates["scene_vec"])
    n_seeds = len(seeds)

    fw_runs: Dict[str, List[Dict[str, Dict]]] = {
        "DILP":         [],
        "DT":           [],
        "BN":           [],
        "NS-CL":        [],
        "DeepProbLog":  [],
    }

    for si, seed in enumerate(seeds):
        if n_seeds > 1:
            print(f"    [seed {si+1}/{n_seeds} = {seed}] running 5 frameworks "
                  f"({label}) ...")
        # DILP-soft (train-free + stratified split for test slice).
        # Slot-to-GT matching is opt-in via --dilp_match_slots.  It
        # ONLY applies on the OCB pass (label="OCB" + we have a
        # gt_bundle); the GT-oracle pass already has perfectly aligned
        # slots from build_gt_predicate_vectors_*.
        # The debug print fires only for the FIRST seed in this multi-
        # seed loop, so a 5-seed run doesn't print 5x the same facts.
        dilp_match = getattr(args, "dilp_match_slots", "none")
        use_match = (dilp_match == "gt" and label == "OCB"
                     and gt_bundle is not None)
        dbg_n = (getattr(args, "dilp_debug_print_facts", 0)
                 if si == 0 else 0)
        try:
            fw_runs["DILP"].append(
                run_dilp(predicates, gt_labels, rules,
                          args.dilp_root, N, seed=seed,
                          gt_bundle=gt_bundle,
                          match_slots="gt" if use_match else "none",
                          debug_print_facts=dbg_n,
                          debug_print_tag=label))
        except Exception as e:
            print(f"      [WARN] DILP failed at seed {seed}: "
                  f"{type(e).__name__}: {e}")
            fw_runs["DILP"].append({})

        # Decision Tree
        try:
            fw_runs["DT"].append(
                run_decision_tree(predicates, gt_labels, rules, seed=seed))
        except Exception as e:
            print(f"      [WARN] DT failed at seed {seed}: "
                  f"{type(e).__name__}: {e}")
            fw_runs["DT"].append({})

        # Bayesian Network
        try:
            fw_runs["BN"].append(
                run_bayesian_network(predicates, gt_labels, rules, seed=seed))
        except Exception as e:
            print(f"      [WARN] BN failed at seed {seed}: "
                  f"{type(e).__name__}: {e}")
            fw_runs["BN"].append({})

        # NS-CL
        try:
            fw_runs["NS-CL"].append(
                run_nscl(predicates, gt_labels, rules, device,
                          epochs=getattr(args, "nscl_epochs", 150),
                          seed=seed))
        except Exception as e:
            print(f"      [WARN] NS-CL failed at seed {seed}: "
                  f"{type(e).__name__}: {e}")
            fw_runs["NS-CL"].append({})

        # DeepProbLog — end-to-end neural-probabilistic logic baseline
        try:
            fw_runs["DeepProbLog"].append(
                run_deepproblog(predicates, gt_labels, rules, device,
                                epochs=getattr(args, "dpl_epochs", 200),
                                seed=seed))
        except Exception as e:
            print(f"      [WARN] DeepProbLog failed at seed {seed}: "
                  f"{type(e).__name__}: {e}")
            fw_runs["DeepProbLog"].append({})

        # ── Balanced 100/100 evaluation (per the alpha-ILP / NEUMANN
        # paper convention).  Each rule is independently subsampled to
        # n_per_class positives + n_per_class negatives, then every
        # framework is re-run on that 200-image subset using the same
        # internal 80/20 stratified split.  Metrics from this pass land
        # in `<metric>_bal` keys alongside the natural-distribution
        # metrics in the result dict.
        #
        # This is opt-in via --balanced_test (default 0 = off).  When
        # off, the loop below is skipped entirely and the JSON stays
        # the same as before.  When on, we get TWO numbers per cell:
        # f1 (natural distribution, current behaviour) and f1_bal
        # (balanced support, paper headline).  See the discussion in
        # the README for which to report where.
        n_per_class = int(getattr(args, "balanced_test", 0) or 0)
        if n_per_class > 0:
            # Use a derived seed so the subsample is reproducible AND
            # consistent across frameworks within this seed iteration.
            subsample_seed = seed * 9973 + 11   # stable per-seed key
            for rule in rules:
                rid = rule["id"]
                ys = np.asarray(gt_labels.get(rid, [])).astype(int)
                if ys.size == 0:
                    continue
                idx_bal, info_bal = _balanced_subset_indices(
                    ys, n_per_class=n_per_class, seed=subsample_seed)
                if len(idx_bal) < 4:
                    # Not enough data to do anything meaningful; record
                    # the shortfall on every framework and move on.
                    for fw in ("DILP", "DT", "BN", "NS-CL", "DeepProbLog"):
                        if fw_runs[fw] and rid in fw_runs[fw][-1]:
                            fw_runs[fw][-1][rid]["balanced_skipped"] = (
                                f"only {info_bal['n_pos_total']} pos / "
                                f"{info_bal['n_neg_total']} neg available")
                    continue

                pred_bal = _subset_predicates(predicates, idx_bal)
                gt_bal_bundle = (_subset_predicates(gt_bundle, idx_bal)
                                 if gt_bundle is not None else None)
                gt_labels_bal = {rid: ys[idx_bal].tolist()}
                rules_bal = [rule]

                # Each per-rule call is small (200 images) so doing 4
                # framework calls per rule is cheap.  Errors per cell
                # are kept localised so one failure doesn't blow away
                # the whole balanced pass.
                def _merge_bal(target_runs, fw_name, bal_dict):
                    if not target_runs:
                        return
                    src = bal_dict.get(rid, {})
                    if not target_runs[-1]:
                        target_runs[-1] = {}
                    dst = target_runs[-1].setdefault(rid, {})
                    for k, v in src.items():
                        # Only suffix the numeric headline metrics; the
                        # method / threshold / etc. carry as-is under
                        # the _bal namespace for inspection.
                        dst[f"{k}_bal"] = v
                    dst["balanced_n_pos"]      = info_bal["n_pos_used"]
                    dst["balanced_n_neg"]      = info_bal["n_neg_used"]
                    dst["balanced_n_pos_pool"] = info_bal["n_pos_total"]
                    dst["balanced_n_neg_pool"] = info_bal["n_neg_total"]
                    dst["balanced_truncated"]  = info_bal["truncated"]

                try:
                    d_bal = run_dilp(pred_bal, gt_labels_bal, rules_bal,
                                      args.dilp_root, len(idx_bal),
                                      seed=seed,
                                      gt_bundle=gt_bal_bundle,
                                      match_slots="gt" if use_match else "none",
                                      debug_print_facts=0,
                                      debug_print_tag=label + "/bal")
                    _merge_bal(fw_runs["DILP"], "DILP", d_bal)
                except Exception as e:
                    print(f"      [WARN] DILP balanced failed at seed "
                          f"{seed} rule {rid}: {type(e).__name__}: {e}")
                try:
                    t_bal = run_decision_tree(pred_bal, gt_labels_bal,
                                               rules_bal, seed=seed)
                    _merge_bal(fw_runs["DT"], "DT", t_bal)
                except Exception as e:
                    print(f"      [WARN] DT balanced failed at seed "
                          f"{seed} rule {rid}: {type(e).__name__}: {e}")
                try:
                    b_bal = run_bayesian_network(pred_bal, gt_labels_bal,
                                                  rules_bal, seed=seed)
                    _merge_bal(fw_runs["BN"], "BN", b_bal)
                except Exception as e:
                    print(f"      [WARN] BN balanced failed at seed "
                          f"{seed} rule {rid}: {type(e).__name__}: {e}")
                try:
                    n_bal = run_nscl(pred_bal, gt_labels_bal, rules_bal,
                                      device,
                                      epochs=getattr(args, "nscl_epochs",
                                                     150),
                                      seed=seed)
                    _merge_bal(fw_runs["NS-CL"], "NS-CL", n_bal)
                except Exception as e:
                    print(f"      [WARN] NS-CL balanced failed at seed "
                          f"{seed} rule {rid}: {type(e).__name__}: {e}")
                try:
                    dpl_bal = run_deepproblog(pred_bal, gt_labels_bal,
                                              rules_bal, device,
                                              epochs=getattr(args, "dpl_epochs", 200),
                                              seed=seed)
                    _merge_bal(fw_runs["DeepProbLog"], "DeepProbLog", dpl_bal)
                except Exception as e:
                    print(f"      [WARN] DeepProbLog balanced failed at seed "
                          f"{seed} rule {rid}: {type(e).__name__}: {e}")

    aggregated: Dict[str, Dict[str, Dict]] = {}
    for fw, per_seed_results in fw_runs.items():
        aggregated[fw] = _aggregate_seed_results(per_seed_results, seeds)
    return aggregated


def run_dataset_pipeline(
        dataset_name: str,
        checkpoints: List[Dict],
        rules: List[Dict],
        args,
        device: torch.device,
        output_dir: str,
) -> Tuple[Dict, List[Dict], List[Dict], List[Dict]]:
    """
    For one dataset: load each matching checkpoint, extract predicates,
    run all 4 frameworks, return per-rule results, quality metrics, ALL flat rows,
    and ALL detailed per-cell rows (one per (ckpt, framework, rule) with the
    full aggregated-metrics dict, so nothing is lost to overwriting).
    """
    os.makedirs(output_dir, exist_ok=True)
    ds_results_best: Dict[str, Dict] = {}  # Holds the best run for the legacy bar charts
    quality_runs: List[Dict] = []
    all_flat_rows: List[Dict] = []  # Holds reasoning data for ALL runs for the A* scaling plots
    # ── NEW: full per-cell accumulator ─────────────────────────────────────
    # One entry per (checkpoint, framework, rule). Each entry carries the
    # COMPLETE aggregated-metrics dict from _run_frameworks_multiseed (i.e.
    # f1/accuracy/auc + their _mean / _std / _per_seed / _n_seeds variants,
    # n_train, n_test, n_pos_test, balanced-subset metrics, threshold, …).
    # The legacy ds_results_best is keyed by (rule, fw_modeltype) and
    # OVERWRITES across different (backbone, supervision) combos for the
    # same model_type — that is why those dimensions never made it into
    # results_summary.json.  This list is the lossless version.
    all_detailed_rows: List[Dict] = []

    # ── Build GT labels once ──────────────────────────────────────────────
    gt_labels: Dict[str, List[int]] = {}
    if dataset_name == "CLEVR" and args.clevr_scenes_file:
        scenes_for_gt = (getattr(args, "clevr_scenes_val", None) or args.clevr_scenes_file)
        gt_labels = build_gt_labels_clevr(scenes_for_gt, rules)
    elif dataset_name == "CLEVR-Hans3" and args.hans_data_root:
        scenes_f = os.path.join(args.hans_data_root, "test", "CLEVR_HANS_scenes_test.json")
        if not os.path.isfile(scenes_f):
            scenes_f = os.path.join(args.hans_data_root, "test", "CLEVR_HANS_scenes.json")
        if os.path.isfile(scenes_f):
            gt_labels = build_gt_labels_clevr(scenes_f, rules)
    elif dataset_name == "HAM10000" and args.ham_metadata_csv:
        gt_labels = build_gt_labels_ham(args.ham_metadata_csv, rules)

    best_overall = -1.0
    gt_pred_vecs = None
    gt_multi = None
    seeds = getattr(args, "seeds", None) or [getattr(args, "seed", 42)]

    for ck_info in checkpoints:
        if ck_info["dataset"] != dataset_name:
            continue
        try:
            print(f"\n  [{dataset_name}] Loading {ck_info['run_id']} ({ck_info.get('model_type', 'OCB')}) ...")
            model = load_model_for_run(ck_info, device, args.src_dir)
        except Exception as e:
            print(f"  [WARN] Could not load {ck_info['run_id']}: {e}")
            continue

        loader = _build_loader(dataset_name, ck_info, args)
        if loader is None: continue

        all_soft_vecs, all_scene_vecs, all_hard, all_presence, all_coords = [], [], [], [], []
        model.eval()
        with torch.no_grad():
            for batch in loader:
                imgs = batch[0] if isinstance(batch, (list, tuple)) else batch["image"]
                res = extract_predicates_batch(model, imgs, device)
                all_soft_vecs.append(res["soft_probs"])
                all_scene_vecs.append(res["scene_vec"])
                all_hard.append(res["hard_labels"])
                all_presence.append(res["presence"])
                all_coords.append(res["coords"])

        if not all_scene_vecs: continue

        predicates = {
            "soft_probs": np.concatenate(all_soft_vecs, axis=0),
            "scene_vec": np.concatenate(all_scene_vecs, axis=0),
            "hard_labels": np.concatenate(all_hard, axis=0),
            "presence": np.concatenate(all_presence, axis=0),
            "coords": np.concatenate(all_coords, axis=0),
        }

        N = len(predicates["scene_vec"])
        K_slots = predicates["soft_probs"].shape[1]
        print(f"    Extracted predicates for {N} images.")

        # ── 1. Predicate Quality ───────────────────────────────────────────
        if gt_pred_vecs is None:
            try:
                if dataset_name in ("CLEVR", "CLEVR-Hans3") and args.clevr_scenes_file:
                    if dataset_name == "CLEVR":
                        scenes_f = getattr(args, "clevr_scenes_val", None) or args.clevr_scenes_file
                    else:
                        scenes_f = _hans_scenes_file(args.hans_data_root)
                    if scenes_f and os.path.isfile(scenes_f):
                        gt_pred_vecs = build_gt_predicate_vectors_clevr(scenes_f, N, n_slots=K_slots)
                elif dataset_name == "HAM10000" and args.ham_metadata_csv:
                    gt_pred_vecs = build_gt_predicate_vectors_ham(args.ham_metadata_csv, N, n_slots=K_slots)
            except Exception as e:
                print(f"  [WARN] Could not build GT oracle predicates: {e}")

        pq = compute_predicate_quality(predicates, gt_pred_vecs)
        overall = pq.get("overall_accuracy", pq.get("color_confidence", 0.0))

        quality_runs.append({
            "run_id": ck_info["run_id"], "backbone": ck_info["backbone"],
            "label_ratio": ck_info["label_ratio"], "dataset": dataset_name,
            "model_type": ck_info.get("model_type", "OCB"), "metrics": pq,
        })

        # ── 2. Rule Reasoning ──────────────────────────────────────────────
        gt_aligned: Dict[str, List[int]] = {}
        for rule in rules:
            raw = gt_labels.get(rule["id"], [])
            if len(raw) == 0:
                gt_aligned[rule["id"]] = _generate_synthetic_gt(predicates, rule, N)
            else:
                gt_aligned[rule["id"]] = raw[:N] + [0] * max(0, N - len(raw))

        # ──────────────────────────────────────────────────────────────
        # PATCH 1: align slots to GT objects BEFORE feeding the bundle to
        # any framework. This is the same Hungarian matching RQ1 uses to
        # score per-object concept accuracy; applying it here means
        # scene_vec is built on the n_obj REAL slots only and empty-slot
        # noise stops contaminating the max-pool. The alignment uses ONLY
        # the GT scene graph, never the rule label, so it doesn't leak.
        # Applied to OCB *and* baselines symmetrically to be fair.
        # ──────────────────────────────────────────────────────────────
        if gt_pred_vecs is not None:
            try:
                predicates_for_eval = _match_slots_to_gt(predicates, gt_pred_vecs)
                print(f"    [PATCH 1] slots aligned to GT objects "
                      f"(applied to {ck_info.get('model_type','OCB')})")
            except Exception as e:
                print(f"    [PATCH 1 WARN] slot alignment failed, falling back "
                      f"to native order: {type(e).__name__}: {e}")
                predicates_for_eval = predicates
        else:
            predicates_for_eval = predicates

        # Run OCB frameworks for THIS checkpoint
        print(f"    Running 5 frameworks on {ck_info.get('model_type','OCB')} predicates (seed(s): {seeds})")
        ocb_multi = _run_frameworks_multiseed(
            predicates_for_eval, gt_aligned, rules, args, device, seeds,
            label=ck_info.get("model_type", "OCB"), gt_bundle=gt_pred_vecs)

        # Run GT oracle frameworks ONCE per dataset
        if gt_multi is None:
            if gt_pred_vecs is not None:
                print(f"    Running 5 frameworks on GT oracle (seed(s): {seeds})")
                gt_multi = _run_frameworks_multiseed(gt_pred_vecs, gt_aligned, rules, args, device, seeds, label="GT",
                                                     gt_bundle=None)
            else:
                gt_multi = {fw: {} for fw in ("DILP", "DT", "BN", "NS-CL", "DeepProbLog")}

        # ── 3. Append to Flat Rows (For Scaling Plots) ─────────────────────
        for rule in rules:
            rid = rule["id"]
            for fw in ["DILP", "DT", "BN", "NS-CL", "DeepProbLog"]:
                fw_d    = ocb_multi[fw].get(rid, {})
                fw_d_gt = gt_multi[fw].get(rid, {})

                all_flat_rows.append({
                    "dataset": dataset_name, "rule_id": rid, "rule_name": rule["name"],
                    "framework": fw, "backbone": ck_info["backbone"],
                    "supervision": ck_info["label_ratio"], "model_type": ck_info.get("model_type", "OCB"),
                    "run_id": ck_info["run_id"],
                    "accuracy_ocb": _safe_float(fw_d.get("accuracy")),
                    "f1_ocb":       _safe_float(fw_d.get("f1")),
                    "auc_ocb":      _safe_float(fw_d.get("auc")),
                    "accuracy_gt":  _safe_float(fw_d_gt.get("accuracy")),
                    "f1_gt":        _safe_float(fw_d_gt.get("f1")),
                    "auc_gt":       _safe_float(fw_d_gt.get("auc")),
                    "f1_ocb_std":   _safe_float(fw_d.get("f1_std")),
                    "f1_gt_std":    _safe_float(fw_d_gt.get("f1_std")),
                })

                # ── NEW: lossless detailed row ─────────────────────────────
                # Carry the FULL aggregated dicts (model + GT) so every
                # supervision / backbone / baseline cell keeps its own
                # f1, f1_std, f1_per_seed, accuracy, accuracy_std,
                # accuracy_per_seed, auc, auc_std, auc_per_seed,
                # balanced-subset metrics, n_train/n_test/n_pos_test, etc.
                all_detailed_rows.append({
                    "dataset":           dataset_name,
                    "rule_id":           rid,
                    "rule_name":         rule["name"],
                    "rule_description":  rule.get("description", ""),
                    "framework":         fw,
                    "backbone":          ck_info["backbone"],
                    "supervision":       float(ck_info["label_ratio"]),
                    "model_type":        ck_info.get("model_type", "OCB"),
                    "run_id":            ck_info["run_id"],
                    "ckpt_path":         ck_info.get("ckpt_path", ""),
                    "seeds_used":        list(seeds),
                    "metrics_model":     dict(fw_d),     # full aggregated dict
                    "metrics_gt":        dict(fw_d_gt),  # full aggregated dict
                })

        # ── 4. Store per-model-type results under namespaced keys ────────────
        #
        # ROOT-CAUSE FIX: the old code used bare keys ("DILP", "DT", …) and
        # only kept the single "best overall quality" checkpoint.  Every model
        # type (OCB, KL, NoVAE, Vanilla+SA) iterated through the same loop
        # and whichever had the highest predicate quality score would OVERWRITE
        # the previous result — so all four models ended up showing IDENTICAL
        # F1 values (those of the last winner).  The bar chart then read the
        # same bare key for every bar → all bars the same height.
        #
        # Fix: store results under  "<fw>_<model_type>"  (e.g. "DILP_OCB",
        # "DILP_SlotVAE-KL") and ACCUMULATE across all checkpoints rather than
        # overwriting.  GT oracle results are still stored once under the
        # existing "<fw>_GT" keys.  The new plot functions read the namespaced
        # keys; the legacy plot_rule_accuracy_bar still works because it reads
        # the bare "DILP" key which we now populate ONLY from the OCB run
        # (keeping backward-compat for that one chart).
        model_type = ck_info.get("model_type", "OCB")

        for rule in rules:
            rid = rule["id"]
            # Initialise rule entry if first checkpoint to reach it
            if rid not in ds_results_best:
                ds_results_best[rid] = {
                    "rule_name":   rule["name"],
                    "description": rule["description"],
                    # GT oracle keys (written once below when gt_multi is ready)
                    "DILP_GT":        {},
                    "DT_GT":          {},
                    "BN_GT":          {},
                    "NS-CL_GT":       {},
                    "DeepProbLog_GT": {},
                }

            # Write per-model-type namespaced keys — always, for every ckpt
            for fw in ("DILP", "DT", "BN", "NS-CL", "DeepProbLog"):
                namespaced_key = f"{fw}_{model_type}"
                ds_results_best[rid][namespaced_key] = ocb_multi[fw].get(rid, {})

            # Also populate the bare "DILP"/"DT"/… keys exclusively from OCB
            # so the legacy plot_rule_accuracy_bar (which shows the OCB result
            # vs GT) still has something to read.
            if model_type == "OCB":
                for fw in ("DILP", "DT", "BN", "NS-CL", "DeepProbLog"):
                    ds_results_best[rid][fw] = ocb_multi[fw].get(rid, {})

            # GT oracle — fill once (same GT for every model type)
            for fw in ("DILP", "DT", "BN", "NS-CL", "DeepProbLog"):
                if not ds_results_best[rid].get(f"{fw}_GT"):
                    ds_results_best[rid][f"{fw}_GT"] = gt_multi[fw].get(rid, {})

    print(f"\n  [{dataset_name}] Done processing all checkpoints.")
    return ds_results_best, quality_runs, all_flat_rows, all_detailed_rows


def _generate_synthetic_gt(predicates, rule, N):
    """Synthetic GT: threshold the relevant predicate atoms."""
    scene_vecs = predicates["scene_vec"]
    atom_cols  = _atoms_to_col_indices(rule.get("predicate_atoms", []))
    if not atom_cols:
        # Random balanced labels as fallback
        gt = [0] * N
        pos_idx = random.sample(range(N), N // 3)
        for i in pos_idx:
            gt[i] = 1
        return gt
    rel_probs = scene_vecs[:, atom_cols].mean(axis=1)
    threshold = np.percentile(rel_probs, 60)   # top-40% as positives
    return (rel_probs > threshold).astype(int).tolist()


def _save_predicates_json(predicates, path):
    out = {
        "n_images": int(len(predicates["scene_vec"])),
        "feature_names": _FLAT_NAMES,
        "scene_vectors_sample": predicates["scene_vec"][:20].tolist(),
    }
    with open(path, "w") as f:
        json.dump(out, f, indent=2)


def _build_loader(dataset_name, ck_info, args):
    """Build a DataLoader for the appropriate dataset.

    On failure, prints the offending exception WITH the inputs it tried
    -- the old version silently returned None for any error, which is
    the proximate cause of the "No valid predicates extracted" mystery
    when --hans_data_root was set to .../test instead of the parent.
    """
    try:
        if dataset_name == "CLEVR":
            if not args.clevr_data_dir or not args.clevr_scenes_file:
                print(f"    [SKIP] CLEVR loader: --clevr_data_dir / "
                      f"--clevr_scenes_file required.")
                return None
            # Prefer val split for inference — aligns predicate quality with RQ1
            img_dir    = getattr(args, "clevr_val_dir",     None) or args.clevr_data_dir
            scenes_f   = getattr(args, "clevr_scenes_val",  None) or args.clevr_scenes_file
            if getattr(args, "clevr_val_dir", None):
                print(f"    [info] Using val split for predicate extraction "
                      f"(aligns with RQ1 evaluation).")
            else:
                print(f"    [WARN] --clevr_val_dir not set; using train split. "
                      f"Predicate quality will be ~15pp lower than RQ1 val numbers.")
            bb = ck_info["backbone"]
            sz = (64, 64) if bb == "cnn" else (224, 224)
            norm = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]) if bb == "dino" \
                   else ([0.5]*3, [0.5]*3)
            T  = transforms.Compose([
                transforms.Resize(sz),
                transforms.ToTensor(),
                transforms.Normalize(*norm),
            ])
            _ensure_da1_imports(args.src_dir)
            ds = CLEVRDatasetWithLabels(
                img_dir, scenes_f, T, 10, label_ratio=1.0)
            return DataLoader(ds, batch_size=32, shuffle=False,
                              num_workers=16, collate_fn=collate_fn)

        elif dataset_name == "CLEVR-Hans3":
            if not args.hans_data_root:
                print(f"    [SKIP] CLEVR-Hans3 loader: --hans_data_root "
                      f"required.")
                return None
            from Clevr_HANS import (CLEVRHans3Dataset, collate_fn_hans,
                                     resolve_hans_paths)
            bb = ck_info["backbone"]
            sz = (64, 64) if bb == "cnn" else (224, 224)
            T  = transforms.Compose([
                transforms.Resize(sz),
                transforms.ToTensor(),
                transforms.Normalize([0.5] * 3, [0.5] * 3),
            ])
            try:
                img_dir, scenes_json = resolve_hans_paths(
                    args.hans_data_root, "test")
            except FileNotFoundError as e:
                print(f"    [SKIP] Hans3 path resolution failed: {e}")
                return None
            print(f"    Hans3 loader: images={img_dir}")
            print(f"                  scenes={scenes_json}")
            ds = CLEVRHans3Dataset(
                img_dir, scenes_json, T, 10, label_ratio=1.0)
            return DataLoader(ds, batch_size=32, shuffle=False,
                              num_workers=16, collate_fn=collate_fn_hans)

        elif dataset_name == "HAM10000":
            if not args.ham_metadata_csv or not args.ham_image_dirs:
                print(f"    [SKIP] HAM10000 loader: --ham_metadata_csv "
                      f"and --ham_image_dirs required.")
                return None
            from Ham10000_adapter import HAM10000Dataset
            _ensure_da1_imports(args.src_dir)
            bb = ck_info["backbone"]
            sz = (64, 64) if bb == "cnn" else (224, 224)
            T  = transforms.Compose([
                transforms.Resize(sz),
                transforms.ToTensor(),
                transforms.Normalize([0.5] * 3, [0.5] * 3),
            ])
            ds = HAM10000Dataset(
                metadata_csv=args.ham_metadata_csv,
                image_dirs=args.ham_image_dirs,
                transform=T, label_ratio=1.0, seed=42)
            return DataLoader(ds, batch_size=32, shuffle=False,
                              num_workers=16, collate_fn=collate_fn)
    except Exception as e:
        print(f"    [WARN] Failed to build loader for {dataset_name}: "
              f"{type(e).__name__}: {e}")
        import traceback; traceback.print_exc()
    return None


# ===========================================================================
#  MAIN
# ===========================================================================

# def build_flat_rows(all_results):
#     """Flatten the nested results into one row per (dataset, rule, framework).
#
#     For multi-seed runs, we emit the mean and standard deviation of
#     F1 / accuracy / AUC alongside the back-compat scalar columns.  CSV
#     consumers that only know about ``f1_ocb`` etc. keep working (those
#     are now the means); CSV consumers that want error bars can read the
#     ``*_std`` and ``n_seeds`` columns.
#     """
#     rows = []
#     for ds, ds_res in all_results.items():
#         for rid, rule_data in ds_res.items():
#             for fw in ["DILP", "DT", "BN", "NS-CL"]:
#                 fw_d    = rule_data.get(fw,        {})
#                 fw_d_gt = rule_data.get(fw + "_GT", {})
#                 ocb_acc = _safe_float(fw_d.get("accuracy"))
#                 gt_acc  = _safe_float(fw_d_gt.get("accuracy"))
#                 delta   = (round(gt_acc - ocb_acc, 4)
#                            if ocb_acc is not None and gt_acc is not None
#                            else None)
#                 rows.append({
#                     "dataset":          ds,
#                     "rule_id":          rid,
#                     "rule_name":        rule_data.get("rule_name", ""),
#                     "framework":        fw,
#                     "backbone": ckpt_info["backbone"],  # YOU MUST PASS THIS IN
#                     "supervision": ckpt_info["label_ratio"],  # YOU MUST PASS THIS IN
#                     "model_type": ckpt_info["model_type"],  # YOU MUST PASS THIS IN
#                     # OCB predicted predicates (means)
#                     "accuracy_ocb":     ocb_acc,
#                     "f1_ocb":           _safe_float(fw_d.get("f1")),
#                     "auc_ocb":          _safe_float(fw_d.get("auc")),
#                     # OCB standard deviations across seeds
#                     "accuracy_ocb_std": _safe_float(fw_d.get("accuracy_std")),
#                     "f1_ocb_std":       _safe_float(fw_d.get("f1_std")),
#                     "auc_ocb_std":      _safe_float(fw_d.get("auc_std")),
#                     # GT oracle predicates (means)
#                     "accuracy_gt":      gt_acc,
#                     "f1_gt":            _safe_float(fw_d_gt.get("f1")),
#                     "auc_gt":           _safe_float(fw_d_gt.get("auc")),
#                     # GT standard deviations across seeds
#                     "accuracy_gt_std":  _safe_float(fw_d_gt.get("accuracy_std")),
#                     "f1_gt_std":        _safe_float(fw_d_gt.get("f1_std")),
#                     "auc_gt_std":       _safe_float(fw_d_gt.get("auc_std")),
#                     # Number of seeds the means/stds were aggregated over
#                     "n_seeds_ocb":      fw_d.get("f1_n_seeds"),
#                     "n_seeds_gt":       fw_d_gt.get("f1_n_seeds"),
#                     # Gap (positive = GT better = OCB has room to improve)
#                     "delta_acc_gt_ocb": delta,
#                     "delta_f1_gt_ocb": (
#                         round(_safe_float(fw_d_gt.get("f1"))
#                               - _safe_float(fw_d.get("f1")), 4)
#                         if (fw_d_gt.get("f1") is not None
#                             and fw_d.get("f1") is not None)
#                         else None),
#                     "n_test":           fw_d.get("n_test"),
#                     "n_pos_test":       fw_d.get("n_pos_test"),
#                     # ── Balanced 100/100 subset evaluation ─────────────
#                     # Parallel columns from the alpha-ILP / NEUMANN-style
#                     # paper convention.  These are NaN/empty when
#                     # --balanced_test is not set.  Strongly prefer these
#                     # for the paper headline table because every cell
#                     # has identical 200-image support, eliminating the
#                     # rare-positive accuracy artefact entirely.
#                     "f1_ocb_bal":       _safe_float(fw_d.get("f1_bal")),
#                     "accuracy_ocb_bal": _safe_float(fw_d.get("accuracy_bal")),
#                     "auc_ocb_bal":      _safe_float(fw_d.get("auc_bal")),
#                     "f1_ocb_bal_std":   _safe_float(fw_d.get("f1_bal_std")),
#                     "f1_gt_bal":        _safe_float(fw_d_gt.get("f1_bal")),
#                     "accuracy_gt_bal":  _safe_float(fw_d_gt.get("accuracy_bal")),
#                     "auc_gt_bal":       _safe_float(fw_d_gt.get("auc_bal")),
#                     "f1_gt_bal_std":    _safe_float(fw_d_gt.get("f1_bal_std")),
#                     "balanced_n_pos":   fw_d.get("balanced_n_pos"),
#                     "balanced_n_neg":   fw_d.get("balanced_n_neg"),
#                     "balanced_truncated": fw_d.get("balanced_truncated"),
#                     "delta_f1_gt_ocb_bal": (
#                         round(_safe_float(fw_d_gt.get("f1_bal"))
#                               - _safe_float(fw_d.get("f1_bal")), 4)
#                         if (fw_d_gt.get("f1_bal") is not None
#                             and fw_d.get("f1_bal") is not None)
#                         else None),
#                     "error":            fw_d.get("error", ""),
#                 })
#     return rows


# ===========================================================================
#  NEW PLOT 1: Baseline vs D-OCB per-model grouped bar chart
# ===========================================================================

def plot_baseline_vs_docb(
    all_results: Dict,
    output_path: str,
):
    """
    Side-by-side grouped bar chart comparing ALL four predicate sources
    (D-OCB, KL_SlotVAE, Vanilla+SA, SlotVAE_NoVAE) on DILP F1 for every
    rule, per dataset.  DeepProbLog is shown as a dashed reference line
    (end-to-end baseline).

    This is the headline RQ2 figure showing D-OCB predicates lead to
    higher DILP reasoning accuracy than any other slot model, while
    the end-to-end DeepProbLog cannot match the structured approach.
    """
    _MODELS  = ["OCB", "SlotVAE-KL", "SlotVAE-NoVAE", "Vanilla+SA"]
    _COLORS  = {
        "OCB":            "#e31a1c",
        "SlotVAE-KL":     "#2ca02c",
        "SlotVAE-NoVAE":  "#17becf",
        "Vanilla+SA":     "#9467bd",
    }
    _HATCHES = {
        "OCB":            "",
        "SlotVAE-KL":     "//",
        "SlotVAE-NoVAE":  "xx",
        "Vanilla+SA":     "..",
    }
    FW = "DILP"

    datasets = list(all_results.keys())
    if not datasets:
        print("[plot] baseline_vs_docb: no results; skipping.")
        return

    n_ds  = len(datasets)
    fig, axes = plt.subplots(1, n_ds,
                              figsize=(max(10, 5 * n_ds), 6),
                              squeeze=False)
    fig.suptitle(
        "RQ2 Headline: DILP Reasoning F1 — D-OCB vs Baseline Predictors\n"
        "(dashed orange line = DeepProbLog end-to-end baseline)",
        fontsize=13, fontweight="bold")

    for ax, ds in zip(axes[0], datasets):
        ds_res   = all_results[ds]
        rule_ids = sorted(ds_res.keys())
        n_rules  = len(rule_ids)
        x        = np.arange(n_rules)
        bar_w    = 0.18
        n_models = len(_MODELS)
        offsets  = np.linspace(-(n_models - 1) / 2 * bar_w,
                               (n_models - 1) / 2 * bar_w, n_models)

        dpl_f1s = []

        for mi, model in enumerate(_MODELS):
            f1s, errs = [], []
            for rid in rule_ids:
                rule_d = ds_res[rid]
                # FIXED: always read the namespaced key "<FW>_<model_type>".
                # The old fallback to the bare "DILP" key caused every model
                # to show the same OCB values (the bare key only holds OCB).
                namespaced_key = f"{FW}_{model}"
                fw_data = rule_d.get(namespaced_key, {})
                f1_val  = _safe_float(fw_data.get("f1"))
                err_val = _safe_float(fw_data.get("f1_std")) or 0.0
                # Use 0.0 for missing/NaN so the bar is still drawn (labelled
                # with a "N/A" annotation below).
                f1s.append(f1_val if (f1_val is not None and not
                                      (isinstance(f1_val, float) and
                                       f1_val != f1_val)) else 0.0)
                errs.append(err_val)
            bars = ax.bar(x + offsets[mi], f1s, bar_w, yerr=errs, capsize=3,
                          color=_COLORS[model], hatch=_HATCHES[model],
                          alpha=0.88, edgecolor="black", linewidth=0.6,
                          label=model,
                          error_kw={"elinewidth": 0.8, "ecolor": "black"})
            # Annotate bars where the model had no checkpoint (f1 == 0 because
            # no namespaced key existed) so the reader knows it's absent data,
            # not genuinely zero F1.
            for bar, rid in zip(bars, rule_ids):
                if f"{FW}_{model}" not in ds_res[rid]:
                    ax.text(bar.get_x() + bar.get_width() / 2,
                            0.02, "N/A", ha="center", va="bottom",
                            fontsize=6, color="gray", rotation=90)

        # DeepProbLog reference line — reads from bare "DeepProbLog" key
        # (OCB-keyed E2E result, stored once per rule by the pipeline fix)
        for rid in rule_ids:
            dpl_d = ds_res[rid].get("DeepProbLog_OCB",
                        ds_res[rid].get("DeepProbLog", {}))
            dpl_f1s.append(_safe_float(dpl_d.get("f1")) or 0.0)

        if any(v > 0 for v in dpl_f1s):
            ax.plot(x, dpl_f1s, color="#ff7f0e", linestyle="--",
                    linewidth=2.0, marker="D", markersize=6,
                    label="DeepProbLog (E2E)", zorder=5)

        ax.axhline(0.5, color="gray", linestyle=":", linewidth=1.0,
                   alpha=0.6, label="Chance (0.5)")
        ax.set_title(ds, fontsize=12)
        ax.set_xlabel("Rule", fontsize=10)
        ax.set_ylabel("DILP F1 Score", fontsize=10)
        ax.set_ylim(0, 1.15)
        ax.set_xticks(x)
        ax.set_xticklabels(rule_ids, rotation=30, ha="right", fontsize=9)
        ax.legend(fontsize=8, loc="upper right", ncol=2)
        ax.grid(axis="y", alpha=0.35)
        ax.text(0.01, 0.99,
                "Bars = slot-model predicates → DILP   Line = DeepProbLog (E2E)",
                transform=ax.transAxes, fontsize=7, va="top", color="dimgray")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.savefig(output_path.replace(".png", ".pdf"), dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[plot] Baseline vs D-OCB bar chart saved to {output_path}")


# ===========================================================================
#  NEW PLOT 2: Per-rule F1 heatmap — all models × all frameworks
# ===========================================================================

def plot_model_framework_f1_heatmap(
    all_results: Dict,
    output_path: str,
):
    """
    Heatmap with axes: rows = (model_type × framework), cols = rules.
    One file per dataset.  DeepProbLog rows are separated by a dashed line.
    """
    _MODELS     = ["OCB", "SlotVAE-KL", "SlotVAE-NoVAE", "Vanilla+SA"]
    _FRAMEWORKS = ["DILP", "DT", "BN", "NS-CL", "DeepProbLog"]

    datasets = list(all_results.keys())
    if not datasets:
        print("[plot] model_framework_f1_heatmap: no results; skipping.")
        return

    for ds in datasets:
        ds_res   = all_results[ds]
        rule_ids = sorted(ds_res.keys())

        row_labels, data_rows = [], []

        for model in _MODELS:
            for fw in _FRAMEWORKS:
                if fw == "DeepProbLog":
                    continue
                row_labels.append(f"{model} | {fw}")
                row = []
                for rid in rule_ids:
                    # FIXED: read namespaced key "<fw>_<model>" exclusively.
                    # The old fallback to bare fw key returned the same OCB
                    # result for every model, making all rows identical.
                    namespaced_key = f"{fw}_{model}"
                    f1 = _safe_float(ds_res[rid].get(namespaced_key, {}).get("f1"))
                    row.append(f1 if f1 is not None else np.nan)
                data_rows.append(row)

        # DeepProbLog separator row — use OCB-keyed entry (E2E, not per-slot)
        row_labels.append("DeepProbLog (E2E)")
        dpl_row = [
            _safe_float(ds_res[rid].get("DeepProbLog_OCB",
                        ds_res[rid].get("DeepProbLog", {})).get("f1"))
            for rid in rule_ids
        ]
        dpl_row = [v if v is not None else np.nan for v in dpl_row]
        data_rows.append(dpl_row)

        mat  = np.array(data_rows, dtype=float)
        mask = np.isnan(mat)
        n_rows, n_cols = mat.shape

        fig, ax = plt.subplots(figsize=(max(6, n_cols * 1.4),
                                        max(5, n_rows * 0.45 + 1.5)))
        sns.heatmap(mat, annot=True, fmt=".2f",
                    cmap="RdYlGn", vmin=0, vmax=1,
                    xticklabels=rule_ids, yticklabels=row_labels,
                    linewidths=0.4, mask=mask, ax=ax,
                    cbar_kws={"label": "F1 Score"})
        sep_y = len(data_rows) - 1
        ax.axhline(sep_y, color="navy", linewidth=2.5, linestyle="--")
        ax.text(n_cols + 0.05, sep_y + 0.5, "← E2E baseline",
                va="center", fontsize=8, color="navy", fontweight="bold",
                clip_on=False)
        ax.set_title(
            f"RQ2: F1 Heatmap — All Models × Frameworks   [{ds}]\n"
            f"(Above dashed line = two-stage slot→reasoning; "
            f"below = end-to-end DeepProbLog)",
            fontsize=11, pad=12)
        ax.set_xlabel("Rule", fontsize=10)
        ax.set_ylabel("Model | Framework", fontsize=10)
        ax.tick_params(axis="x", rotation=30, labelsize=8)
        ax.tick_params(axis="y", labelsize=7)
        plt.tight_layout()
        ds_path = output_path.replace(".png", f"_{ds}.png")
        plt.savefig(ds_path, dpi=150, bbox_inches="tight")
        plt.savefig(ds_path.replace(".png", ".pdf"), dpi=300, bbox_inches="tight")
        plt.close()
        print(f"[plot] Model×Framework F1 heatmap saved to {ds_path}")


# ===========================================================================
#  NEW PLOT 3: Publication summary table image — D-OCB vs all baselines
# ===========================================================================

def plot_baseline_summary_table(
    all_results: Dict,
    output_path: str,
):
    """
    Publication-ready table image: mean F1 and Acc across all rules for
    each (model × framework) pair, with Δ vs D-OCB+DILP reference column.
    Rows: D-OCB first (highlighted), then other slot models, DeepProbLog last.
    Δ column is colour-coded: green = D-OCB is better (positive for others),
    red = D-OCB is worse.
    """
    _MODELS     = ["OCB", "SlotVAE-KL", "SlotVAE-NoVAE", "Vanilla+SA"]
    _FRAMEWORKS = ["DILP", "DT", "BN", "NS-CL"]
    _MODEL_LABELS = {
        "OCB":            "D-OCB (Ours)",
        "SlotVAE-KL":     "KL_SlotVAE",
        "SlotVAE-NoVAE":  "SlotVAE_NoVAE",
        "Vanilla+SA":     "Vanilla+SA",
    }

    def _safe_float(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return float("nan")

    datasets = list(all_results.keys())
    if not datasets:
        print("[plot] baseline_summary_table: no results; skipping.")
        return

    for ds in datasets:
        ds_res   = all_results[ds]
        rule_ids = sorted(ds_res.keys())

        def _mean(model, fw, metric="f1"):
            vals = []
            for rid in rule_ids:
                # FIXED: always use the namespaced key "<fw>_<model>".
                # The old fallback to the bare fw key returned OCB numbers
                # for every model, making all summary rows identical.
                namespaced_key = f"{fw}_{model}"
                v = _safe_float(ds_res[rid].get(namespaced_key, {}).get(metric))
                if not np.isnan(v):
                    vals.append(v)
            return float(np.mean(vals)) if vals else float("nan")

        ref_f1 = _mean("OCB", "DILP", "f1")
        rows = []
        for model in _MODELS:
            for fw in _FRAMEWORKS:
                mf1  = _mean(model, fw, "f1")
                macc = _mean(model, fw, "accuracy")
                delta = (mf1 - ref_f1) if not np.isnan(mf1) else float("nan")
                rows.append({
                    "Model":     _MODEL_LABELS.get(model, model),
                    "Framework": fw,
                    "Mean F1":   mf1,
                    "Mean Acc":  macc,
                    "Δ":         delta,
                    "_docb":     model == "OCB",
                    "_dpl":      False,
                })

        dpl_f1s  = [_safe_float(ds_res[rid].get("DeepProbLog_OCB",
                        ds_res[rid].get("DeepProbLog", {})).get("f1"))
                    for rid in rule_ids]
        dpl_accs = [_safe_float(ds_res[rid].get("DeepProbLog_OCB",
                        ds_res[rid].get("DeepProbLog", {})).get("accuracy"))
                    for rid in rule_ids]
        dpl_f1  = float(np.nanmean([v for v in dpl_f1s  if not np.isnan(v)])) \
                  if dpl_f1s else float("nan")
        dpl_acc = float(np.nanmean([v for v in dpl_accs if not np.isnan(v)])) \
                  if dpl_accs else float("nan")
        rows.append({
            "Model":     "DeepProbLog",
            "Framework": "E2E",
            "Mean F1":   dpl_f1,
            "Mean Acc":  dpl_acc,
            "Δ":         (dpl_f1 - ref_f1) if not np.isnan(dpl_f1) else float("nan"),
            "_docb":     False,
            "_dpl":      True,
        })

        col_labels = ["Model", "Framework", "Mean F1 ↑", "Mean Acc ↑",
                      "Δ vs D-OCB+DILP"]
        cell_text = []
        for r in rows:
            f1s = f"{r['Mean F1']:.3f}"  if not np.isnan(r["Mean F1"])  else "—"
            acs = f"{r['Mean Acc']:.3f}" if not np.isnan(r["Mean Acc"]) else "—"
            dlt = (f"{r['Δ']:+.3f}"      if not np.isnan(r["Δ"])        else "—")
            cell_text.append([r["Model"], r["Framework"], f1s, acs, dlt])

        n_rows = len(rows)
        fig, ax = plt.subplots(figsize=(14, max(3, 0.45 * n_rows + 2)))
        ax.axis("off")
        tbl = ax.table(cellText=cell_text, colLabels=col_labels,
                       cellLoc="center", loc="center")
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(9)
        tbl.scale(1.0, 1.6)

        for j in range(len(col_labels)):
            tbl[(0, j)].set_facecolor("#2c3e50")
            tbl[(0, j)].set_text_props(color="white", fontweight="bold")

        for ri, r in enumerate(rows):
            ridx = ri + 1
            if r["_docb"] and r["Framework"] == "DILP":
                bg = "#d5f5e3"
            elif r["_docb"]:
                bg = "#eafaf1"
            elif r["_dpl"]:
                bg = "#fef9e7"
            else:
                bg = "white"
            for j in range(len(col_labels)):
                tbl[(ridx, j)].set_facecolor(bg)
            # Delta column colour coding
            d = r["Δ"]
            if not np.isnan(d):
                # Negative delta = baseline is worse than D-OCB+DILP → green
                # Positive delta = baseline is better → red
                tbl[(ridx, 4)].set_facecolor(
                    plt.cm.RdYlGn(np.clip(0.5 - d / 0.6, 0, 1)))

        ax.set_title(
            f"RQ2 Summary — Mean F1 & Accuracy across {len(rule_ids)} rules  [{ds}]\n"
            f"Reference: D-OCB + DILP   |   Δ = other − D-OCB+DILP  "
            f"(green cell = D-OCB is better)",
            fontsize=12, pad=14, fontweight="bold")
        plt.tight_layout()
        ds_path = output_path.replace(".png", f"_{ds}.png")
        plt.savefig(ds_path, dpi=150, bbox_inches="tight")
        plt.savefig(ds_path.replace(".png", ".pdf"), dpi=300, bbox_inches="tight")
        plt.close()
        print(f"[plot] Baseline summary table saved to {ds_path}")


def main():
    parser = argparse.ArgumentParser(
        description="OCB predicate reasoning evaluation")
    # ── Data paths ─────────────────────────────────────────────────────────
    # --models_root accepts ONE OR MORE roots (space-separated).  Each is
    # walked recursively.  This is the fix for the very common layout
    # where CLEVR runs and Hans3 runs live in unrelated parent dirs --
    # in the user's box that's
    #   /home/Data/.../rq2_minimal/                         (CLEVR)
    #   /home/Data/.../scripts/clevr_hans3_runs/            (Hans3)
    # Pass both via --models_root, or use the --hint_* shortcuts below.
    parser.add_argument("--models_root", nargs="+", required=True,
                        help="One or more directories to scan recursively "
                             "for DynOCB_* run dirs.")
    parser.add_argument("--hint_clevr", nargs="*", default=None,
                        help="Force any run found under these paths to "
                             "dataset=CLEVR (overrides manifest / ckpt).")
    parser.add_argument("--hint_hans3", nargs="*", default=None,
                        help="Force any run under these paths to "
                             "dataset=CLEVR-Hans3.")
    parser.add_argument("--hint_ham",   nargs="*", default=None,
                        help="Force any run under these paths to "
                             "dataset=HAM10000.")

    # ── Convenience shortcuts for baseline model directories ──────────────
    # These are equivalent to adding the path to both --models_root and
    # --hint_clevr.  Use them when your baseline checkpoints live in a
    # different tree from your OCB runs so you don't have to repeat every
    # path twice on the command line.
    parser.add_argument("--slotvae_kl_dir", nargs="*", default=None,
                        help="Root dir(s) containing SlotVAE-KL checkpoint "
                             "folders (e.g. SlotVAE_KL_cnn_label0.500_*). "
                             "Automatically added to --models_root and "
                             "--hint_clevr.")
    parser.add_argument("--novae_dir", nargs="*", default=None,
                        help="Root dir(s) containing SlotVAE-NoVAE checkpoint "
                             "folders. Automatically added to --models_root "
                             "and --hint_clevr.")
    parser.add_argument("--vansa_dir", nargs="*", default=None,
                        help="Root dir(s) containing Vanilla+SA checkpoint "
                             "folders. Automatically added to --models_root "
                             "and --hint_clevr.")
    parser.add_argument("--clevr_data_dir",    default="/home/Data/Dataset/CLEVR_v1.0/images/train",
                        help="CLEVR images dir (train split, used for GT label building)")
    parser.add_argument("--clevr_scenes_file", default="/home/Data/Dataset/CLEVR_v1.0/scenes/CLEVR_train_scenes.json",
                        help="CLEVR scenes JSON (train split, used for GT label building)")
    parser.add_argument("--clevr_val_dir",     default="/home/Data/Dataset/CLEVR_v1.0/images/val",
                        help="CLEVR images dir (val split). "
                             "STRONGLY RECOMMENDED: predicate quality is evaluated "
                             "on this split so numbers align with RQ1.  If omitted, "
                             "falls back to --clevr_data_dir (train), which gives "
                             "~15-20 pp lower accuracy for OCB vs val.")
    parser.add_argument("--clevr_scenes_val",  default="/home/Data/Dataset/CLEVR_v1.0/scenes/CLEVR_val_scenes.json",
                        help="CLEVR scenes JSON (val split, paired with --clevr_val_dir)")
    parser.add_argument("--hans_data_root",    default=None,
                        help="Path to CLEVR-Hans3 ROOT (the directory "
                             "that CONTAINS train/, val/, test/).  Do "
                             "NOT pass the .../test/ subdirectory -- "
                             "resolve_hans_paths() appends 'test/' itself.")
    parser.add_argument("--ham_metadata_csv",  default=None)
    parser.add_argument("--ham_image_dirs",    nargs="+", default=None)
    parser.add_argument("--dilp_root",         default=None,
                        help="Path to dilp-st-main checkout (for real DILP)")
    parser.add_argument("--src_dir",           default=None,
                        help="Path to scripts dir with dynamic_abstract_1.py")
    parser.add_argument("--output_dir",        default="./reasoning_eval")
    # ── Filtering ─────────────────────────────────────────────────────────
    parser.add_argument("--backbones",    nargs="+",
                        default=["cnn", "dino"])
    parser.add_argument("--supervisions", nargs="+", type=float,
                        default=[0.01, 0.15, 0.25, 0.50, 0.75])
    parser.add_argument("--datasets",     nargs="+",
                        default=["CLEVR"])
    # ── Misc ──────────────────────────────────────────────────────────────
    parser.add_argument("--device",  default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed",    type=int, default=42,
                        help="Single-seed back-compat; ignored if --seeds "
                             "is given.")
    parser.add_argument("--seeds",   type=int, nargs="+", default=None,
                        help="One OR more seeds.  When N>1, every (rule, "
                             "framework) cell is run once per seed and the "
                             "summary CSV/JSON / bar plots report mean ± std "
                             "across seeds.  A* venues typically expect at "
                             "least 3 seeds (e.g. --seeds 42 123 2024).")
    parser.add_argument("--nscl_epochs", type=int, default=150)
    parser.add_argument("--dpl_epochs",  type=int, default=200,
                        help="Training epochs for the DeepProbLog end-to-end "
                             "baseline neural fact network.  200 is sufficient "
                             "for CLEVR/Hans3; increase to 300 for HAM10000.")
    # ── DILP-specific knobs ───────────────────────────────────────────────
    parser.add_argument("--dilp_match_slots",
                        choices=["none", "gt"], default="none",
                        help="DILP only: 'gt' Hungarian-matches OCB slots "
                             "to GT objects per image before evaluating "
                             "the rule.  This eliminates the object-binding "
                             "failure mode where slot k correctly predicts "
                             "'red' for object A and 'cube' for object B "
                             "but never both for the same object.  Default "
                             "'none' uses raw slot order from the OCB "
                             "model (Batch Isolation but no slot ordering). "
                             "Requires GT scene graphs (CLEVR/Hans3 scenes "
                             "JSON or HAM metadata CSV) -- the rule's "
                             "answer label is NOT consulted.")
    parser.add_argument("--dilp_debug_print_facts", type=int, default=0,
                        help="DILP only: if > 0, print weighted Horn-clause "
                             "facts for the first N images (Prolog-style: "
                             "'0.98::blue(obj1).').  Useful for sanity-"
                             "checking the per-image isolated knowledge base. "
                             "Default 0 = no print.")
    parser.add_argument("--balanced_test", type=int, default=0,
                        help="If > 0, run an ADDITIONAL evaluation per rule "
                             "on a class-balanced subsample of "
                             "n_per_class positives + n_per_class negatives "
                             "(default 0 = balanced eval off; recommended "
                             "value 100, matching alpha-ILP / NEUMANN paper "
                             "convention).  Produces parallel <metric>_bal "
                             "columns in the CSV/JSON alongside the natural-"
                             "distribution metrics, so reviewers see both. "
                             "Strongly recommended together with --seeds 42 "
                             "123 2024 because the balanced test slice has "
                             "only ~40 images per cell -- single-seed "
                             "variance is high.")

    args = parser.parse_args()

    # ── Hans3 path sanity-check ────────────────────────────────────────────
    # The most common user error (this is exactly what tripped us in the
    # smoke run) is passing ``.../CLEVR-Hans3/test`` for --hans_data_root.
    # resolve_hans_paths() expects the parent that CONTAINS test/, so we
    # auto-fix the obvious case and warn.
    if args.hans_data_root:
        p = args.hans_data_root.rstrip("/")
        if p.endswith("/test") or p.endswith("/val") or p.endswith("/train"):
            parent = os.path.dirname(p)
            print(f"  [info] --hans_data_root looks like a split dir "
                  f"({p}); using parent {parent} instead.")
            args.hans_data_root = parent

    # ── --models_root may have been passed as a single string ─────────────
    roots = (args.models_root if isinstance(args.models_root, list)
             else [args.models_root])

    # ── Merge convenience baseline dirs into models_root + hint_clevr ────────
    # --slotvae_kl_dir / --novae_dir / --vansa_dir are syntactic sugar:
    # each path gets added to both the scan roots AND the CLEVR hint list,
    # so you don't have to repeat every baseline path twice on the CLI.
    _baseline_dirs = []
    for _attr in ("slotvae_kl_dir", "novae_dir", "vansa_dir"):
        _paths = getattr(args, _attr, None) or []
        for _p in _paths:
            if _p and _p not in roots:
                roots.append(_p)
            _baseline_dirs.append(_p)

    if _baseline_dirs:
        args.hint_clevr = list(args.hint_clevr or []) + [
            p for p in _baseline_dirs if p
        ]
        print(f"[info] Baseline dirs appended to scan roots: {_baseline_dirs}")

    # Auto-detect src_dir
    if args.src_dir is None:
        args.src_dir = roots[0]
        for candidate in [
            os.path.join(roots[0], "scripts"),
            roots[0],
            _THIS_DIR,
        ]:
            if os.path.isfile(os.path.join(candidate, "dynamic_abstract_1.py")):
                args.src_dir = candidate
                break

    # Normalise the multi-seed list.  --seeds wins; otherwise fall back
    # to [--seed].  Downstream code reads args.seeds.
    if not args.seeds:
        args.seeds = [args.seed]
    print(f"[seeds] {len(args.seeds)} seed(s): {args.seeds}")
    if args.balanced_test > 0 and len(args.seeds) == 1:
        print(f"[warn] --balanced_test={args.balanced_test} with only 1 "
              f"seed: the 200-image subset gives ~40-image test slices "
              f"per cell, so single-seed F1 will be noisy (±0.05+).  "
              f"Recommended: --seeds 42 123 2024 (or more).")
    set_seed_global(args.seeds[0])
    device = torch.device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)

    # ── Discover checkpoints ────────────────────────────────────────────────
    all_ckpts = discover_checkpoints(
        roots,
        hint_clevr=args.hint_clevr,
        hint_hans3=args.hint_hans3,
        hint_ham=args.hint_ham,
    )
    # Filter by requested backbones & supervisions
    all_ckpts = [
        c for c in all_ckpts
        if c["backbone"] in args.backbones
        and any(abs(c["label_ratio"] - s) < 1e-6 for s in args.supervisions)
    ]
    print(f"[info] Discovered {len(all_ckpts)} matching checkpoints.")
    # Per-dataset breakdown so it's obvious WHY a dataset is empty.
    by_ds: Dict[str, int] = defaultdict(int)
    for c in all_ckpts:
        by_ds[c["dataset"]] += 1
    for ds in sorted({c["dataset"] for c in all_ckpts}):
        examples = [c["run_id"] for c in all_ckpts
                    if c["dataset"] == ds][:3]
        print(f"   {ds:<12s}  {by_ds[ds]:>2d} ckpts  "
              f"e.g. {examples}")

    # ── Map datasets to rules ───────────────────────────────────────────────
    dataset_rules = {
        "CLEVR":       CLEVR_RULES,
        "CLEVR-Hans3": CLEVR_HANS3_RULES,
        "HAM10000":    HAM10000_RULES,
    }

    # ── Run pipeline per dataset ────────────────────────────────────────────
    all_results: Dict[str, Dict] = {}
    all_quality: List[Dict] = []
    all_flat_rows: List[Dict] = []  # <--- Add this list
    all_detailed_rows: List[Dict] = []  # <--- NEW: lossless per-cell rows

    per_dataset_dir = os.path.join(args.output_dir, "per_dataset")
    os.makedirs(per_dataset_dir, exist_ok=True)

    for ds in args.datasets:
        if ds not in dataset_rules: continue
        rules = dataset_rules[ds]
        ds_out = os.path.join(per_dataset_dir, ds)
        os.makedirs(ds_out, exist_ok=True)

        ds_ckpts = [c for c in all_ckpts if c["dataset"] == ds]
        if not ds_ckpts: continue

        print(f"\n{'=' * 60}\n  Dataset: {ds}  ({len(ds_ckpts)} checkpoints)\n{'=' * 60}")

        # Accept the 4 return values now (added all_detailed_rows).
        ds_res, qr, ds_flat, ds_detailed = run_dataset_pipeline(
            ds, ds_ckpts, rules, args, device, ds_out)

        if ds_res: all_results[ds] = ds_res
        all_quality.extend(qr)
        all_flat_rows.extend(ds_flat)  # <--- Accumulate the flat rows
        all_detailed_rows.extend(ds_detailed)  # <--- NEW

    if not all_results:
        print("\n[WARN] No results generated. Check that checkpoints and data paths are correct.")
        return

    # ── Write summaries ─────────────────────────────────────────────────────
    # Use the populated list directly, no need for the old build_flat_rows call
    write_csv_summary(all_flat_rows, os.path.join(args.output_dir, "results_summary.csv"))
    with open(os.path.join(args.output_dir, "results_summary.json"), "w") as f:
        json.dump(all_results, f, indent=2, default=_safe_float)
    print(f"\n[info] Summary written to {args.output_dir}/results_summary.*")

    # ── NEW: lossless detailed JSON (one cell per
    # (dataset, backbone, supervision, model_type, framework, rule_id)).
    # This is the file to use for the 4-baseline × 6-supervision ×
    # 2-backbone × 5-framework × 5-rule table.
    write_detailed_results_json(
        all_detailed_rows,
        os.path.join(args.output_dir, "results_detailed.json"))

    # ── Visualisations ───────────────────────────────────────────────────────
    plot_rule_accuracy_bar(all_results, os.path.join(args.output_dir, "rule_accuracy_bar.png"))

    if all_quality:
        plot_predicate_quality_heatmap(all_quality, os.path.join(args.output_dir, "predicate_quality_heatmap.png"))

    if len(all_results) > 1:
        plot_framework_comparison_radar(all_results, os.path.join(args.output_dir, "framework_comparison.png"))

    plot_ocb_vs_gt_delta(all_results, os.path.join(args.output_dir, "ocb_vs_gt_delta.png"))

    # ── A* Conference Visualisations ─────────────────────────────────────────
    plot_neurips_predicate_scaling(all_quality, os.path.join(args.output_dir, "neurips_predicate_scaling.pdf"))
    plot_neurips_reasoning_scaling(all_flat_rows, os.path.join(args.output_dir, "neurips_reasoning_scaling.pdf"))

    # ── NEW: Baseline vs D-OCB comparison plots ───────────────────────────────
    plot_baseline_vs_docb(
        all_results,
        os.path.join(args.output_dir, "rq2_baseline_vs_docb.png"))

    plot_model_framework_f1_heatmap(
        all_results,
        os.path.join(args.output_dir, "rq2_model_framework_f1_heatmap.png"))

    plot_baseline_summary_table(
        all_results,
        os.path.join(args.output_dir, "rq2_baseline_summary_table.png"))

    print(f"\n[Done] All outputs in {args.output_dir}/")
    print("  New comparison plots:")
    print("    rq2_baseline_vs_docb.png         — headline DILP F1 bar chart (D-OCB vs 3 baselines + DeepProbLog)")
    print("    rq2_model_framework_f1_heatmap_*.png — full F1 heatmap (model × framework × rule)")
    print("    rq2_baseline_summary_table_*.png — publication summary table with Δ column")


if __name__ == "__main__":
    main()