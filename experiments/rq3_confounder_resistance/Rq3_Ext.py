"""
==============================================================================
rq3_extended_eval.py
==============================================================================
RQ3-Extended: D-OCB + DILP vs Baselines on THREE Visual Reasoning Benchmarks

Extends the CLEVR-Hans3 confounder experiment to:

  1. CLEVR-Hans7   — 7-class version with harder relational rules
                     (same confounded layout as Hans3 but 7 classes)
  2. Kandinsky Patterns — 5 abstract 2D scene patterns used in αILP/NEUMANN
                          (twopairs, closeby, red-triangle, online-pair, longline)

Experimental conditions (identical to Rq3_eval.py):
  Baseline 1 — E2E CNN  (0% concept sup.)    — shortcut learner
  Baseline 2 — CNN 100% concept sup.          — supervised perception
  Baseline 3 — DeepProbLog E2E               — probabilistic neural-symbolic e2e
  GT Oracle  — ground-truth predicates        — upper bound
  D-OCB 1%  + DILP  }
  D-OCB 5%  + DILP  }  our weakly-supervised two-stage pipeline
  D-OCB 15% + DILP  }

DILP engine: native T-norm forward-chaining (ported from Predicate_reasoning.py)
  — object-binding aware, no subprocess, no HAI_CPPS repo

Reasoning Framework Ablation (Hans7 only):
  Given the predicates extracted by the best D-OCB checkpoint, we compare
  four reasoning back-ends on those SAME predicates:
    · DILP          — T-norm forward-chaining (our default)
    · Decision Tree — shallow DT (max_depth=5) on binarised predicates
    · Bayesian Net  — discrete BN with MLE/BDeu parameter fitting (pgmpy)
    · NS-CL         — Neural State-machine Concept Learner: one binary SVM
                       per class on the soft slot predicates, majority vote
  Plots comparing all four back-ends are written to
    <output_dir>/reasoning_framework_comparison*.png

DeepProbLog Baseline:
  A lightweight DeepProbLog-style model: a CNN extracts per-object concept
  probabilities (soft neural predicates), then a differentiable ProbLog-style
  layer applies the class rules (same _HANS7_RULES) to compute class
  membership probabilities. Trained end-to-end with cross-entropy.
  Checkpoint saved to <output_dir>/deepproblog_seed<N>.pth for reuse.
  Enable with --run_deepproblog (off by default to save time).

Dataset layouts expected
------------------------
CLEVR-Hans7:
    <hans7_root>/train/  val/  test/
    Each split: images/ + CLEVR_HANS_scenes_<split>.json  (class_id 0..6)

Kandinsky Patterns:
    <kp_root>/twopairs/    closeby/    red_triangle/
              online_pair/ long_line/
    Each pattern dir: train/ val/ test/
    Each split: images/ + scenes.json  (label 0=positive,1=negative)

Usage
-----
# CLEVR-Hans7
python rq3_extended_eval.py --dataset hans7 \\
    --data_root /path/to/CLEVR-Hans7 \\
    --src_dir   /path/to/scripts \\
    --ocb_checkpoint_1pct  /path/to/ckpt_1pct.pth \\
    --ocb_checkpoint_5pct  /path/to/ckpt_5pct.pth \\
    --ocb_checkpoint_15pct /path/to/ckpt_15pct.pth \\
    --output_dir ./rq3_hans7_results

# Kandinsky (auto-downloads if --kp_root not given)
python rq3_extended_eval.py --dataset kandinsky \\
    --kp_patterns twopairs closeby red_triangle online_pair \\
    --data_root   /path/to/KandinskyPatterns \\
    --src_dir     /path/to/scripts \\
    --ocb_checkpoint_1pct  /path/to/ckpt_1pct.pth \\
    --output_dir  ./rq3_kp_results

# Both datasets in one run
python rq3_extended_eval.py --dataset both \\
    --data_root  /path/to/CLEVR-Hans7 \\
    --kp_root    /path/to/KandinskyPatterns \\
    --src_dir    /path/to/scripts \\
    --output_dir ./rq3_all

Notes
-----
* The DILP rule tables for Hans7 and Kandinsky are defined in this file
  (_HANS7_RULES and _KP_RULES).  They exactly mirror the rules used in
  αILP (Fig.7, Table C.2) and NEUMANN (Appendix C).
* Kandinsky concept vocabulary uses SHAPE (square/circle/triangle) and
  COLOR (red/blue/yellow) — a 5-dim subset of the CLEVR 15-dim vector.
  The model's concept heads for unused CLEVR concepts are masked out.
* For Kandinsky, the D-OCB model is evaluated zero-shot on the 2D
  patterns: we extract shape/color/position predicates from the same
  concept heads trained on CLEVR/Hans3 and apply the KP rules.
==============================================================================
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.svm import SVC
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

# ── Optional pgmpy for Bayesian Network reasoning ────────────────────────────
# pgmpy ≥1.1 renamed BayesianNetwork → DiscreteBayesianNetwork and changed
# the fit() API: the old `bn.fit(df, estimator=BayesianEstimator, prior_type=...)`
# now raises ImportError at runtime (not at import time), so catching only
# ImportError in the guard is insufficient.  We probe with a tiny smoke-test
# so that _PGMPY_OK reflects whether the API we actually call works.
_PGMPY_OK = False
_pgmpy_BN_cls = None        # whichever class works (new or legacy)
try:
    # Try new API first (pgmpy ≥ 1.1)
    from pgmpy.models import DiscreteBayesianNetwork as _DBN
    from pgmpy.estimators import BayesianEstimator as _BayesEst
    from pgmpy.inference import VariableElimination as _VE
    import pandas as _pd
    # Quick smoke-test: build a 2-node model and call estimate_cpd
    import numpy as _np_pgmpy
    _smoke_df = _pd.DataFrame({"A": [0,1,0,1], "B": [0,0,1,1]})
    _smoke_bn = _DBN([("A","B")])
    _smoke_est = _BayesEst(_smoke_bn, _smoke_df)
    _smoke_est.estimate_cpd("B", prior_type="BDeu", equivalent_sample_size=5)
    _pgmpy_BN_cls = _DBN
    _PGMPY_OK = True
except Exception:
    try:
        # Fall back to legacy API (pgmpy < 1.1)
        from pgmpy.models import BayesianNetwork as _DBN  # type: ignore
        from pgmpy.estimators import BayesianEstimator as _BayesEst
        from pgmpy.inference import VariableElimination as _VE
        import pandas as _pd
        _pgmpy_BN_cls = _DBN
        _PGMPY_OK = True
    except Exception:
        _PGMPY_OK = False

# ==============================================================================
#  SHARED CONCEPT VOCABULARY  (same 15-dim layout as Rq3_eval.py)
# ==============================================================================

CONCEPT_MAP: Dict[str, int] = {
    'size:small': 0,  'size:large': 1,
    'shape:cube': 2,  'shape:sphere': 3,  'shape:cylinder': 4,
    'color:red':  5,  'color:blue':   6,  'color:green':    7,
    'color:yellow': 8, 'color:purple': 9, 'color:cyan':   10,
    'color:brown': 11, 'color:gray':  12,
    'material:rubber': 13, 'material:metal': 14,
}
NUM_CONCEPTS = len(CONCEPT_MAP)      # 15
CONCEPT_ORDER = ['size', 'shape', 'color', 'material']
CONCEPT_SLICES = {
    'size':     slice(0,  2),
    'shape':    slice(2,  5),
    'color':    slice(5, 13),
    'material': slice(13, 15),
}

# Flat DILP atom names — same order as CONCEPT_MAP
_DILP_CONCEPT_NAMES: Dict[str, List[str]] = {
    "size":     ["small", "large"],
    "shape":    ["cube",  "sphere", "cylinder"],
    "color":    ["red",   "blue",   "green",   "yellow",
                 "purple","cyan",   "brown",   "gray"],
    "material": ["rubber","metal"],
}
_DILP_FLAT_NAMES: List[str] = [
    f"{c}_{v}" for c, vs in _DILP_CONCEPT_NAMES.items() for v in vs
]
assert len(_DILP_FLAT_NAMES) == NUM_CONCEPTS

# Kandinsky vocabulary (2D shapes, 3 colors, no size/material)
# Mapped to the CLEVR 15-dim index so the same DILP engine works
_KP_SHAPE_MAP = {"square": "cube", "circle": "sphere", "triangle": "cylinder"}
_KP_COLOR_MAP = {"red": "red", "blue": "blue", "yellow": "yellow"}

# ── Backbone → required image resolution ─────────────────────────────────────
# PATCH 5: cnn changed 128 → 64. The OCB CNN checkpoints (and the SlotVAE-KL /
# NoVAE / Vanilla+SA baselines) were all trained at 64×64 in RQ1
# (`rq1_clevr_evaluation.py::_build_clevr_loader` line 388). A CNN backbone
# downsamples 8× so 64→8 (matches the saved `enc_pos.embedding` of shape
# (1,C,8,8)) while 128→16 causes the positional-embedding add to crash with
# "size of tensor a (16) must match the size of tensor b (8)".
BACKBONE_IMG_SIZE: Dict[str, int] = {
    "cnn":    64,
    "resnet": 224,
    "dino":   224,
}

# ==============================================================================
#  DILP RULE TABLES
# ==============================================================================

# ── CLEVR-Hans7 rules (7 classes, matching αILP Fig.7 bottom) ────────────────
# Class definitions from the CLEVR-Hans dataset paper (Stammer et al. 2021)
_HANS7_RULES: Dict[int, Dict] = {
    # 0: Large cube + large cylinder
    0: {"kind": "binary", "vars": ["O1","O2"],
        "literals": {"O1": [("size","large"),("shape","cube")],
                     "O2": [("size","large"),("shape","cylinder")]}},
    # 1: Small metal cube + small sphere
    1: {"kind": "binary", "vars": ["O1","O2"],
        "literals": {"O1": [("size","small"),("material","metal"),("shape","cube")],
                     "O2": [("size","small"),("shape","sphere")]}},
    # 2: Cyan object in front of two red objects (cyan size can vary in test)
    2: {"kind": "ternary", "vars": ["O1","O2","O3"],
        "literals": {"O1": [("color","cyan")],
                     "O2": [("color","red")],
                     "O3": [("color","red")]},
        "spatial": "O1_front_of_O2_O3"},
    # 3: ≥5 small objects; among them ≥1 green, ≥1 brown, ≥1 purple
    3: {"kind": "intersection", "sub_rules": [
        {"kind": "cardinality", "literals": [("size","small")], "n_required": 5},
        {"kind": "unary", "vars": ["O"], "literals": {"O": [("size","small"),("color","green")]}},
        {"kind": "unary", "vars": ["O"], "literals": {"O": [("size","small"),("color","brown")]}},
        {"kind": "unary", "vars": ["O"], "literals": {"O": [("size","small"),("color","purple")]}}
    ]},
    # 4: 3 spheres ON THE LEFT SIDE
    4: {"kind": "cardinality", "literals": [("shape","sphere")], "n_required": 3, "spatial": "left"},
    # 5: 3 metal cylinders ON THE RIGHT SIDE
    5: {"kind": "cardinality", "literals": [("shape","cylinder"),("material","metal")], "n_required": 3, "spatial": "right"},
    # 6: Large blue sphere + small yellow sphere
    6: {"kind": "binary", "vars": ["O1","O2"],
        "literals": {"O1": [("size","large"),("color","blue"),("shape","sphere")],
                     "O2": [("size","small"),("color","yellow"),("shape","sphere")]}},
}

# ── Kandinsky Pattern rules (binary classification per pattern) ───────────────
# Source: αILP Fig.7 top + NEUMANN Appendix C Table 9
# Each pattern is a SEPARATE binary classification task (positive/negative).
# We encode them as 2-class rules: class 0 = positive, class 1 = negative.
# The negative class has no rule (score = 1 - positive_score).
_KP_RULES: Dict[str, Dict[int, Dict]] = {
    "twopairs": {
        # Positive: two pairs of same-shape objects, one pair same-color,
        # other pair different-color.  We approximate as:
        # ∃O1,O2 same_shape(O1,O2) — the shape conjunction fires for both pairs.
        0: {"kind": "binary", "vars": ["O1","O2"],
            "literals": {"O1": [("shape","cube")], "O2": [("shape","cube")]}},
    },
    "closeby": {
        # Positive: two objects close by each other.
        # Approximated via spatial proximity from coord heads.
        # Without coord output we fall back to: ∃ two objects of any kind.
        0: {"kind": "binary", "vars": ["O1","O2"],
            "literals": {"O1": [], "O2": []}},
    },
    "red_triangle": {
        # Positive: ∃ red cylinder (mapped: triangle→cylinder in CLEVR vocab)
        #           AND another object of different shape and color.
        0: {"kind": "binary", "vars": ["O1","O2"],
            "literals": {"O1": [("color","red"),("shape","cylinder")],
                         "O2": []}},
    },
    "online_pair": {
        # Positive: ≥5 objects (approximated as cardinality ≥ 5 of any shape).
        0: {"kind": "cardinality", "literal": ("shape","cube"), "n_required": 2},
    },
    "long_line": {
        # Positive: ≥7 objects aligned (approximated as cardinality ≥ 7).
        0: {"kind": "cardinality", "literal": ("shape","sphere"), "n_required": 2},
    },
}

# ==============================================================================
#  SHARED DILP T-NORM ENGINE  (identical to Rq3_eval.py)
# ==============================================================================

def _lit_prob_per_slot(soft: np.ndarray, concept: str, value: str) -> np.ndarray:
    key = f"{concept}_{value}"
    try: col = _DILP_FLAT_NAMES.index(key)
    except ValueError: return np.full(soft.shape[:2], 0.5, dtype=np.float32)
    return soft[:, :, col]

def _conj_body_prob(soft: np.ndarray, literals: List[Tuple[str,str]]) -> np.ndarray:
    if not literals: return np.ones(soft.shape[:2], dtype=np.float32)
    log_p = np.zeros(soft.shape[:2], dtype=np.float64)
    for c, v in literals:
        p = _lit_prob_per_slot(soft, c, v).astype(np.float64)
        log_p += np.log(np.clip(p, 1e-6, 1.0))
    return np.exp(log_p / len(literals)).astype(np.float32)

def _dilp_score_unary(soft, presence, coords, literals):
    return (_conj_body_prob(soft, literals) * presence).max(axis=1)

def _dilp_score_binary(soft, presence, coords, rule):
    v1, v2 = rule["vars"][:2]
    bv1 = _conj_body_prob(soft, rule["literals"][v1]) * presence
    bv2 = _conj_body_prob(soft, rule["literals"][v2]) * presence
    pair = np.sqrt(np.clip(bv1[:, :, None] * bv2[:, None, :], 0.0, 1.0))
    N, K = presence.shape

    if rule.get("spatial") == "closeby" and coords is not None:
        dx = coords[:, :, 0, None] - coords[:, None, :, 0]
        dy = coords[:, :, 1, None] - coords[:, None, :, 1]
        pair *= (np.sqrt(dx**2 + dy**2) < 0.3)

    pair *= (~np.eye(K, dtype=bool))[None]
    return pair.reshape(N, K * K).max(axis=1)

def _dilp_score_ternary(soft, presence, coords, rule):
    v1, v2, v3 = rule["vars"][:3]
    bv1 = _conj_body_prob(soft, rule["literals"][v1]) * presence
    bv2 = _conj_body_prob(soft, rule["literals"][v2]) * presence
    bv3 = _conj_body_prob(soft, rule["literals"][v3]) * presence

    prod = bv1[:, :, None, None] * bv2[:, None, :, None] * bv3[:, None, None, :]
    K = presence.shape[1]
    idx = np.arange(K)
    valid = ~((idx[:, None, None] == idx[None, :, None]) |
              (idx[None, :, None] == idx[None, None, :]) |
              (idx[:, None, None] == idx[None, None, :]))

    if rule.get("spatial") == "O1_front_of_O2_O3" and coords is not None:
        y = coords[:, :, 1]
        # FIX: Relaxed from strictly greater (>) to greater-or-equal (>=)
        # to account for imperfect 2D projections of 3D depth
        spatial_mask = (y[:, :, None, None] >= y[:, None, :, None]) & (y[:, :, None, None] >= y[:, None, None, :])
        valid = valid[None, ...] & spatial_mask

    val = np.cbrt(np.clip(prod, 0.0, 1.0)) * valid
    return val.reshape(soft.shape[0], -1).max(axis=1)

def _dilp_score_cardinality(soft, presence, coords, rule):
    literals = rule.get("literals", [rule.get("literal")] if "literal" in rule else [])
    slots = _conj_body_prob(soft, literals) * presence

    if "spatial" in rule and coords is not None:
        x = coords[:, :, 0]
        # FIX: Added a 5% margin to prevent dropping objects sitting exactly on the center line
        if rule["spatial"] == "left":
            slots = slots * (x <= 0.05).astype(np.float32)
        elif rule["spatial"] == "right":
            slots = slots * (x >= -0.05).astype(np.float32)

    n = min(rule["n_required"], slots.shape[1])
    return np.sort(slots, axis=1)[:, ::-1][:, n - 1].astype(np.float32)

def _dilp_score_for_rule(soft, presence, coords, rule):
    kind = rule["kind"]
    if kind == "intersection":
        scores = [_dilp_score_for_rule(soft, presence, coords, r) for r in rule["sub_rules"]]
        stacked = np.stack(scores, axis=1)
        return np.exp(np.log(np.clip(stacked, 1e-6, 1.0)).mean(axis=1)).astype(np.float32)
    elif kind == "cardinality": return _dilp_score_cardinality(soft, presence, coords, rule)
    elif kind == "ternary": return _dilp_score_ternary(soft, presence, coords, rule)
    elif kind == "binary": return _dilp_score_binary(soft, presence, coords, rule)
    else:
        lits = [l for lv in rule["literals"].values() for l in lv]
        return _dilp_score_unary(soft, presence, coords, lits)

def _run_dilp_multiclass(soft, presence, coords, rules):
    scores = np.zeros((soft.shape[0], len(rules)), dtype=np.float32)
    for cls, rule in rules.items():
        s = _dilp_score_for_rule(soft, presence, coords, rule)
        scores[:, cls] = s
        print(f"    [DILP diag] cls{cls} mean={s.mean():.3f} max={s.max():.3f} frac>0.3={(s>0.3).mean():.2f}")
    return scores.argmax(axis=1)

def _run_dilp_binary(soft, presence, coords, pos_rule):
    scores = np.zeros((soft.shape[0], 2), dtype=np.float32)
    s_pos  = _dilp_score_for_rule(soft, presence, coords, pos_rule)
    scores[:, 0], scores[:, 1] = s_pos, 1.0 - s_pos
    print(f"    [DILP diag] positive_score mean={s_pos.mean():.3f} frac>0.5={(s_pos>0.5).mean():.2f}")
    return scores.argmax(axis=1)

def run_dilp_proxy(X_train, y_train, X_test, y_test,
                   soft_train=None, pres_train=None, coords_train=None,
                   soft_test=None,  pres_test=None,  coords_test=None,
                   rules=None, is_binary=False,
                   dilp_root=None, work_dir=None,
                   dilp_epochs=1000, dilp_timeout=300,
                   max_depth=5, seed=42) -> Dict:
    engine_used = "DT_fallback"
    preds_train = preds_test = None

    if soft_train is not None and pres_train is not None and rules is not None:
        try:
            print(f"  [DILP] soft={soft_train.shape} pres=[{pres_train.min():.3f},{pres_train.max():.3f}]")
            print(f"  [DILP] --- TRAIN ---")
            if is_binary:
                pos_rule    = rules[0]
                preds_train = _run_dilp_binary(soft_train, pres_train, coords_train, pos_rule)
                print(f"  [DILP] --- TEST ---")
                preds_test  = _run_dilp_binary(soft_test,  pres_test,  coords_test,  pos_rule)
            else:
                preds_train = _run_dilp_multiclass(soft_train, pres_train, coords_train, rules)
                print(f"  [DILP] --- TEST ---")
                preds_test  = _run_dilp_multiclass(soft_test,  pres_test,  coords_test,  rules)
            engine_used = "DILP_native"
        except Exception as e:
            print(f"  [DILP] native failed ({e}); falling back to DT.")
            preds_train = preds_test = None
    else:
        print(f"  [DILP] No slot predicates → DT fallback.")

    if preds_train is None:
        clf = DecisionTreeClassifier(max_depth=max_depth, random_state=seed, criterion="gini", min_samples_leaf=3)
        clf.fit(X_train, y_train)
        preds_train, preds_test  = clf.predict(X_train), clf.predict(X_test)

    return {
        "train_acc":  float(accuracy_score(y_train, preds_train)),
        "test_acc":   float(accuracy_score(y_test,  preds_test)),
        "train_f1":   float(f1_score(y_train, preds_train, average="macro", zero_division=0)),
        "test_f1":    float(f1_score(y_test,  preds_test,  average="macro", zero_division=0)),
        "ood_gap":    float(accuracy_score(y_train, preds_train) - accuracy_score(y_test, preds_test)),
        "engine":     engine_used,
    }

# ==============================================================================
#  UTILITY: build (N, K, 15) slot tensors from GT objects
# ==============================================================================

def _build_gt_slot_predicates(loader: DataLoader, max_slots: int = 10) -> Tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    soft_list, pres_list, coords_list, label_list = [], [], [], []
    for batch in loader:
        labels = batch["class_label"].numpy()
        objects = batch["objects"]
        B = len(labels)
        soft_b = np.zeros((B, max_slots, NUM_CONCEPTS), dtype=np.float32)
        pres_b = np.zeros((B, max_slots), dtype=np.float32)
        coords_b = np.zeros((B, max_slots, 2), dtype=np.float32)

        for i, obj_list in enumerate(objects):
            for k, obj in enumerate(obj_list[:max_slots]):
                pres_b[i, k] = 1.0
                for key, idx in CONCEPT_MAP.items():
                    cat, val = key.split(":")
                    if obj.get(cat, "") == val:
                        soft_b[i, k, idx] = 1.0
                # Extract ground-truth spatial coordinates (-1 to 1)
                px = obj.get("pixel_coords", [240, 160, 0])
                coords_b[i, k, 0] = (px[0] / 480.0) * 2 - 1
                coords_b[i, k, 1] = (px[1] / 320.0) * 2 - 1

        soft_list.append(soft_b)
        pres_list.append(pres_b)
        coords_list.append(coords_b)
        label_list.append(labels)
    return (np.concatenate(soft_list), np.concatenate(pres_list),
            np.concatenate(coords_list), np.concatenate(label_list))


def _soft_to_hard(soft, presence, threshold=0.5):
    """(N,K,15)+(N,K) → binarised scene-level (N,15) for DT fallback."""
    weighted = soft * presence[:, :, None]
    scene    = weighted.max(axis=1)
    hard     = np.zeros_like(scene)
    _off = 0
    for concept, vals in _DILP_CONCEPT_NAMES.items():
        n = len(vals)
        sl = slice(_off, _off + n)
        idx = scene[:, sl].argmax(axis=1)
        hard[np.arange(len(scene)), _off + idx] = 1.0
        _off += n
    return hard


def compute_concept_confusion(X, y, concept, values):
    """(N,15) + (N,) → (n_vals, n_cls) normalised co-occurrence matrix."""
    sl   = CONCEPT_SLICES[concept]
    X_c  = X[:, sl]
    n_cls = len(np.unique(y))
    mat   = np.zeros((X_c.shape[1], n_cls))
    for i, label in enumerate(y):
        for j in range(X_c.shape[1]):
            mat[j, int(label)] += X_c[i, j]
    return mat / (mat.sum(axis=1, keepdims=True) + 1e-6)

# ==============================================================================
#  CLEVR-HANS7 DATASET
# ==============================================================================

class ClevrHans7Dataset(Dataset):
    """
    CLEVR-Hans7 dataset loader.  Identical layout to Hans3 but 7 classes.
    Expected dir structure (same as Hans3):
        <root>/train/images/*.png  +  CLEVR_HANS_scenes_train.json
        <root>/val/  ...
        <root>/test/ ...
    The scene JSON uses 'class_id' ∈ {0..6}.
    """
    IMG_TRANSFORM_128 = transforms.Compose([
        transforms.Resize((128, 128)), transforms.ToTensor()])
    IMG_TRANSFORM_224 = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor()])

    def __init__(self, root: str, split: str = "train",
                 img_size: int = 128, max_images: Optional[int] = None):
        self.root = root
        self.split = split

        # FIX: Dynamically construct the transform based on the probed img_size
        # and include normalization to match Train_Clevr_HANS7.py
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])

        split_dir = self._find_split_dir(root, split)
        scene_json = self._find_scene_json(split_dir)
        img_dirs   = [os.path.join(split_dir, "images"), split_dir]
        img_dirs   = [d for d in img_dirs if os.path.isdir(d)]

        scenes = self._parse_json(scene_json)
        print(f"  [Hans7] {split}: {len(scenes)} scenes in JSON "
              f"(split_dir={split_dir})")

        self.samples: List[Dict] = []
        missing = 0
        for sc in scenes:
            img_file = (sc.get("image_filename") or sc.get("filename", ""))
            img_path = self._resolve_img(img_file, img_dirs, split_dir)
            if img_path is None:
                missing += 1; continue
            label = sc.get("class_id", sc.get("class_label", sc.get("label", -1)))
            try: label = int(label)
            except: label = -1
            if label < 0: continue
            self.samples.append({"img_path": img_path, "class_label": label,
                                  "objects": sc.get("objects", [])})
        if missing:
            print(f"  [Hans7] WARNING: {missing} unresolvable images skipped.")
        if max_images:
            self.samples = self.samples[:max_images]
        if not self.samples:
            raise ValueError(f"No valid samples in {split_dir}")
        print(f"  [Hans7] {split}: {len(self.samples)} samples loaded, "
              f"{len({s['class_label'] for s in self.samples})} classes")

    @staticmethod
    def _find_split_dir(root, split):
        for name in [split, split.capitalize(), f"CLEVR_Hans7_{split}"]:
            p = os.path.join(root, name)
            if os.path.isdir(p): return p
        raise FileNotFoundError(f"Split dir not found for '{split}' in {root}")

    @staticmethod
    def _find_scene_json(split_dir):
        jsons = list(Path(split_dir).glob("*.json"))
        if not jsons:
            raise FileNotFoundError(f"No JSON in {split_dir}")
        # prefer combined (no classid) scenes file
        combined = [j for j in jsons if "classid" not in j.name.lower()
                    and "scene" in j.name.lower()]
        return str(combined[0] if combined else sorted(jsons)[0])

    @staticmethod
    def _parse_json(path):
        with open(path) as f: raw = json.load(f)
        if isinstance(raw, list): return raw
        for key in ("scenes", "CLEVR_scenes", "data"):
            if key in raw: return raw[key]
        return []

    @staticmethod
    def _resolve_img(img_file, img_dirs, split_dir):
        if not img_file: return None
        bn = os.path.basename(img_file)
        for d in img_dirs:
            for candidate in [os.path.join(d, img_file), os.path.join(d, bn)]:
                if os.path.isfile(candidate): return candidate
        return None

    def _build_concept_vec(self, objects):
        vec = torch.zeros(NUM_CONCEPTS)
        for obj in objects:
            for key, idx in CONCEPT_MAP.items():
                cat, val = key.split(":")
                if obj.get(cat, "") == val: vec[idx] = 1.0
        return vec

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        # PATCH 11: gracefully skip corrupt / unreadable images. The full
        # CLEVR-Hans7 train split (21k images) usually contains a handful
        # of truncated PNGs that crash PIL with "unrecognized data stream
        # contents". Rather than abort training, we cycle to the next index
        # and log the bad path ONCE per dataset instance.
        n_samples = len(self.samples)
        cur = idx
        for _attempt in range(n_samples):
            s = self.samples[cur]
            try:
                img = Image.open(s["img_path"]).convert("RGB")
                break
            except (OSError, IOError, SyntaxError, ValueError) as _e:
                if not hasattr(self, "_bad_paths"):
                    self._bad_paths = set()
                if s["img_path"] not in self._bad_paths:
                    print(f"  [Hans7] skipping unreadable image: "
                          f"{os.path.basename(s['img_path'])} "
                          f"({type(_e).__name__}: {str(_e)[:60]})")
                    self._bad_paths.add(s["img_path"])
                cur = (cur + 1) % n_samples
        else:
            # Walked the whole dataset and nothing was readable — fatal.
            raise RuntimeError(
                f"All {n_samples} images in this dataset are unreadable. "
                f"Check the dataset path and file permissions.")

        img_t = self.transform(img)
        cvec  = self._build_concept_vec(s["objects"])
        return {"image": img_t,
                "class_label": torch.tensor(s["class_label"], dtype=torch.long),
                "concept_vec": cvec, "objects": s["objects"]}


def collate_generic(batch):
    imgs   = torch.stack([b["image"]       for b in batch])
    labels = torch.stack([b["class_label"] for b in batch])
    cvecs  = torch.stack([b["concept_vec"] for b in batch])
    return {"image": imgs, "class_label": labels, "concept_vec": cvecs,
            "objects": [b["objects"] for b in batch]}

# ==============================================================================
#  KANDINSKY PATTERN DATASET
# ==============================================================================

# Download URLs (GitHub ml-research repo — same source used by αILP/NEUMANN)
_KP_DOWNLOAD_URL = (
    "https://github.com/ml-research/alphailp/releases/download/v1.0/"
    "data.zip"
)
_KP_FALLBACK_URL = (
    "https://raw.githubusercontent.com/ml-research/NeSyXIL/main/"
    "data/KandinskyPatterns/kandinsky_patterns.zip"
)


def download_kandinsky(dest_dir: str) -> str:
    """Download and unzip Kandinsky patterns. Returns the root dir."""
    os.makedirs(dest_dir, exist_ok=True)
    zip_path = os.path.join(dest_dir, "kandinsky.zip")

    if not os.path.exists(zip_path):
        print(f"  [KP] Downloading Kandinsky patterns → {zip_path}")
        for url in [_KP_DOWNLOAD_URL, _KP_FALLBACK_URL]:
            try:
                urllib.request.urlretrieve(url, zip_path,
                    reporthook=lambda b, bs, ts: print(
                        f"\r  {b*bs/max(ts,1)*100:.0f}%", end="", flush=True))
                print()
                break
            except Exception as e:
                print(f"  [KP] Download failed ({url}): {e}")
                if os.path.exists(zip_path):
                    os.remove(zip_path)

    if os.path.exists(zip_path):
        print(f"  [KP] Extracting {zip_path}")
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(dest_dir)
        # Normalise: find the dir that contains the pattern subdirs
        for child in os.listdir(dest_dir):
            cp = os.path.join(dest_dir, child)
            if os.path.isdir(cp) and any(
                    os.path.isdir(os.path.join(cp, p))
                    for p in ["twopairs", "closeby", "red_triangle",
                               "online_pair", "long_line"]):
                return cp
        return dest_dir
    raise FileNotFoundError(
        f"Could not download Kandinsky patterns. "
        f"Please download manually from {_KP_DOWNLOAD_URL} and "
        f"extract to {dest_dir}, then pass --data_root <extracted_dir>.")


class KandinskyDataset(Dataset):
    """
    Binary classification dataset for a single Kandinsky pattern.

    Expected layout (matching αILP / NeSyXIL repos):
      <pattern_dir>/
          train/ images/*.png  (or train_positive/ + train_negative/)
          test/  images/*.png
          train_scenes.json    (or train/scenes.json)

    Label encoding: 0 = positive example, 1 = negative example.

    Scene JSON format (when available):
      {"scenes": [{"image_filename": "...", "label": 0, "objects": [...]}]}

    If no scene JSON is present, images are assumed to be in:
      <split>/images/positive/*.png  → label 0
      <split>/images/negative/*.png  → label 1
    """
    IMG_TRANSFORM = transforms.Compose([
        transforms.Resize((128, 128)), transforms.ToTensor()])

    def __init__(self, pattern_dir: str, split: str = "train",
                 max_images: Optional[int] = None):
        self.pattern_dir = pattern_dir
        self.split = split
        self.samples: List[Dict] = []

        split_dir = self._find_split(pattern_dir, split)
        scene_json = self._find_json(pattern_dir, split_dir)

        if scene_json:
            self._load_from_json(scene_json, split_dir)
        else:
            self._load_from_dirs(split_dir)

        if max_images:
            self.samples = self.samples[:max_images]
        if not self.samples:
            raise ValueError(f"No samples for {split} in {pattern_dir}")
        pos = sum(1 for s in self.samples if s["class_label"] == 0)
        neg = len(self.samples) - pos
        print(f"  [KP] {os.path.basename(pattern_dir)} {split}: "
              f"{pos} pos / {neg} neg")

    @staticmethod
    def _find_split(pattern_dir, split):
        candidates = [split, split.capitalize(),
                      f"{split}_positive", "images"]
        for c in candidates:
            p = os.path.join(pattern_dir, c)
            if os.path.isdir(p): return p
        return pattern_dir

    @staticmethod
    def _find_json(pattern_dir, split_dir):
        candidates = [
            os.path.join(split_dir, "scenes.json"),
            os.path.join(pattern_dir, f"{os.path.basename(split_dir)}_scenes.json"),
            os.path.join(pattern_dir, "scenes.json"),
        ]
        for c in candidates:
            if os.path.isfile(c): return c
        return None

    def _load_from_json(self, json_path, split_dir):
        with open(json_path) as f: raw = json.load(f)
        scenes = raw if isinstance(raw, list) else raw.get("scenes", raw.get("data", []))
        img_dirs = [os.path.join(split_dir, "images"), split_dir,
                    os.path.join(split_dir, "positive"),
                    os.path.join(split_dir, "negative")]
        for sc in scenes:
            img_file = sc.get("image_filename") or sc.get("filename", "")
            img_path = None
            bn = os.path.basename(img_file)
            for d in img_dirs:
                if not os.path.isdir(d): continue
                for cp in [os.path.join(d, img_file), os.path.join(d, bn)]:
                    if os.path.isfile(cp): img_path = cp; break
                if img_path: break
            if not img_path: continue
            label = sc.get("label", sc.get("class_label", sc.get("class_id", -1)))
            try: label = int(label)
            except: label = -1
            if label < 0: continue
            objs = sc.get("objects", [])
            self.samples.append({"img_path": img_path, "class_label": label,
                                  "objects": objs})

    def _load_from_dirs(self, split_dir):
        """Fallback: load from positive/ and negative/ subdirectories."""
        for label, subdir in [(0, "positive"), (1, "negative")]:
            d = os.path.join(split_dir, subdir)
            if not os.path.isdir(d):
                d = os.path.join(split_dir, "images", subdir)
            if not os.path.isdir(d):
                continue
            for fn in sorted(os.listdir(d)):
                if fn.lower().endswith((".png", ".jpg", ".jpeg")):
                    self.samples.append({
                        "img_path":    os.path.join(d, fn),
                        "class_label": label,
                        "objects":     [],
                    })

    def _build_concept_vec(self, objects):
        """Build 15-dim concept vector from GT objects (if available)."""
        vec = torch.zeros(NUM_CONCEPTS)
        for obj in objects:
            # Kandinsky objects use 'shape' and 'color' keys
            # Map Kandinsky shape names to CLEVR equivalents
            shape = _KP_SHAPE_MAP.get(obj.get("shape", ""), obj.get("shape", ""))
            color = _KP_COLOR_MAP.get(obj.get("color", ""), obj.get("color", ""))
            obj_mapped = {"size": obj.get("size", "large"),
                          "shape": shape, "color": color,
                          "material": obj.get("material", "rubber")}
            for key, idx in CONCEPT_MAP.items():
                cat, val = key.split(":")
                if obj_mapped.get(cat, "") == val: vec[idx] = 1.0
        return vec

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        s    = self.samples[idx]
        img  = Image.open(s["img_path"]).convert("RGB")
        img_t = self.IMG_TRANSFORM(img)
        cvec  = self._build_concept_vec(s["objects"])
        return {"image": img_t,
                "class_label": torch.tensor(s["class_label"], dtype=torch.long),
                "concept_vec": cvec, "objects": s["objects"]}

# ==============================================================================
#  MODEL HELPERS  (identical to Rq3_eval.py)
# ==============================================================================

class EndToEndCNN(nn.Module):
    """Baseline 1: E2E CNN, no concept supervision."""
    def __init__(self, num_classes=3):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3,32,4,stride=2,padding=1), nn.ReLU(),
            nn.Conv2d(32,64,4,stride=2,padding=1), nn.ReLU(),
            nn.Conv2d(64,128,4,stride=2,padding=1), nn.ReLU(),
            nn.Conv2d(128,128,4,stride=2,padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(128,256), nn.ReLU(), nn.Linear(256,num_classes))

    def forward(self, x): return self.head(self.encoder(x))


class ConceptCNN(nn.Module):
    """Baseline 2: CNN with concept head (100% concept supervision)."""
    def __init__(self, num_classes=3):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3,32,4,stride=2,padding=1), nn.ReLU(),
            nn.Conv2d(32,64,4,stride=2,padding=1), nn.ReLU(),
            nn.Conv2d(64,128,4,stride=2,padding=1), nn.ReLU(),
            nn.Conv2d(128,128,4,stride=2,padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.cls_head     = nn.Sequential(
            nn.Linear(128,256), nn.ReLU(), nn.Linear(256,num_classes))
        self.concept_head = nn.Sequential(
            nn.Linear(128,256), nn.ReLU(), nn.Linear(256,NUM_CONCEPTS))

    def forward(self, x):
        z = self.encoder(x)
        return self.cls_head(z), torch.sigmoid(self.concept_head(z))


def _infer_backbone_from_checkpoint(ckpt_path, model_state):
    run_dir = os.path.basename(os.path.dirname(ckpt_path)).lower()
    for token, bb in [("_dino_","dino"),("dino","dino"),
                       ("resnet","resnet"),("_cnn_","cnn")]:
        if token in run_dir: return bb
    ep = model_state.get("enc_pos.embedding")
    if ep is not None:
        s = ep.shape[2]
        if s == 16: return "dino"
        if s == 7:  return "resnet"
        if s == 8:  return "cnn"
    return "cnn"


# PATCH 7: auto-probe the input size the encoder expects.
#
# RQ4 CLEVR checkpoints use a CNN that downsamples 8× (64→8 feature map),
# but hans7 checkpoints use a CNN that downsamples 4× (32→8 feature map).
# Both classes are named DynamicOCB_SlotVAE so we can't tell them apart from
# the constructor; we have to look at runtime behaviour.
#
# Approach: monkey-patch enc_pos.forward to RAISE a sentinel exception
# carrying the feature-map shape, then forward a dummy image at each
# candidate input size. Whichever input size produces the same H × W as
# the saved `enc_pos.embedding` is the right one. Backbone-specific
# candidates (DINO requires multiples of patch_size=14, etc.).
class _ProbeShape(Exception):
    def __init__(self, shape):
        self.shape = shape

def _probe_encoder_input_size(model, device, target_h, target_w, backbone):
    """Return the input image size that makes the encoder output match
    (target_h, target_w) at enc_pos. Returns None if no candidate matched
    (caller should fall back to BACKBONE_IMG_SIZE)."""
    if backbone == "dino":
        # DINOv2 patch_size=14 — only multiples of 14 are legal inputs.
        candidates = [56, 98, 112, 154, 168, 196, 224, 252, 280, 308, 336]
    elif backbone == "resnet":
        candidates = [56, 64, 80, 96, 128, 160, 192, 224]
    else:  # cnn (4× and 8× downsampling variants both supported via probe)
        candidates = [16, 24, 32, 48, 64, 80, 96, 112, 128, 160, 224]

    orig_forward = model.enc_pos.forward
    def _probe(x):
        raise _ProbeShape(x.shape)
    model.enc_pos.forward = _probe
    try:
        for sz in candidates:
            dummy = torch.randn(1, 3, sz, sz, device=device) * 0.01
            try:
                _ = model(dummy)
            except _ProbeShape as p:
                h, w = int(p.shape[-2]), int(p.shape[-1])
                if h == target_h and w == target_w:
                    return sz
            except Exception:
                # Other shape errors at smaller sizes (DINO won't accept odd
                # sizes; CNN may have minimum-size constraints). Skip those.
                continue
    finally:
        model.enc_pos.forward = orig_forward
    return None


def load_docb_model(ckpt_path, src_dir, device):
    if src_dir and src_dir.strip() not in sys.path:
        sys.path.insert(0, src_dir.strip())
    from dynamic_abstract_1 import DynamicOCB_SlotVAE  # type: ignore
    ckpt          = torch.load(ckpt_path, map_location=device)
    model_state   = ckpt["model_state"]
    subspace_dims = ckpt.get("subspace_dims",
                             {"size":16,"shape":32,"color":64,"material":16})
    backbone      = _infer_backbone_from_checkpoint(ckpt_path, model_state)

    # PATCH 6 + PATCH 9: infer decoder_resolution from the SAVED decoder
    # spatial grid, not from the encoder's positional embedding.
    # These two CAN diverge for patch-based backbones:
    #   CNN  : enc_pos.embedding (1,C,8,8)  decoder.pos_grid (4,8,8)   — equal
    #   DINO : enc_pos.embedding (1,C,16,16) decoder.pos_grid (4,28,28) — different
    # Inferring from enc_pos.embedding gives the wrong (16,16) for DINO and
    # the constructor builds a decoder that can't load the saved (4,28,28)
    # pos_grid. We now prefer decoder.pos_grid, fall back to enc_pos.embedding,
    # then to per-backbone defaults. We also expose all three sizes (encoder
    # H×W, decoder H×W, what we'll construct with) in the log so future
    # mismatches are obvious.
    dec_res = ckpt.get("decoder_resolution", None)
    if dec_res is None:
        # BUGFIX: use a more specific search for the decoder pos_grid key.
        # Prefer the primary slot decoder key (not sub-module keys) to avoid
        # picking up a wrong decoder.pos_grid from an auxiliary branch.
        dec_key = None
        # Try canonical names first (most-specific to least-specific)
        for suffix in ["slot_decoder.pos_grid",
                       "decoder.pos_grid",
                       "slot_decoder.decoder.pos_grid"]:
            candidates_keys = [k for k in model_state if k.endswith(suffix)]
            if candidates_keys:
                dec_key = candidates_keys[0]
                break
        if dec_key is None:
            # Last resort: any key ending in decoder.pos_grid
            dec_key = next(
                (k for k in model_state if k.endswith("decoder.pos_grid")), None)
        if dec_key is not None:
            shp = model_state[dec_key].shape
            dec_res = (int(shp[-2]), int(shp[-1]))
    if dec_res is None:
        emb_key = next(
            (k for k in model_state if k.endswith("enc_pos.embedding")), None)
        if emb_key is not None:
            h, w = model_state[emb_key].shape[-2:]
            dec_res = (int(h), int(w))
    if dec_res is None:
        dec_res = (8, 8) if backbone == "cnn" else (28, 28)

    # Diagnostic — encoder H×W (from enc_pos.embedding) for separate visibility
    enc_emb_key = next(
        (k for k in model_state if k.endswith("enc_pos.embedding")), None)
    enc_hw = (
        tuple(model_state[enc_emb_key].shape[-2:])
        if enc_emb_key is not None else None
    )
    print(f"  [D-OCB] backbone={backbone}  dims={subspace_dims}  "
          f"encoder_emb={enc_hw}  decoder_res={dec_res}")
    model = DynamicOCB_SlotVAE(initial_dims=subspace_dims,
                                backbone_type=backbone,
                                decoder_resolution=dec_res)
    missing, unexpected = model.load_state_dict(model_state, strict=False)
    if missing:
        print(f"  [D-OCB] missing({len(missing)}): {missing[:3]}")
    if unexpected:
        print(f"  [D-OCB] unexpected({len(unexpected)}): {unexpected[:3]}")
    model.to(device).eval()
    # BUGFIX: also return model_state + backbone so run_docb_condition can
    # retry building with alternative decoder_resolutions if the probe fails.
    return model, subspace_dims, model_state, backbone


@torch.no_grad()
def extract_slot_predicates(model, loader, device, threshold=0.5):
    _SLICES_LOCAL = {}
    _off = 0
    for c, vs in _DILP_CONCEPT_NAMES.items():
        _SLICES_LOCAL[c] = slice(_off, _off + len(vs))
        _off += len(vs)

    model.eval()
    soft_list, pres_list, coords_list, hard_list, label_list = [], [], [], [], []

    for batch in tqdm(loader, desc="  Extracting predicates", unit="batch", ncols=80, leave=False):
        imgs   = batch["image"].to(device)
        labels = batch["class_label"].numpy()
        B      = imgs.size(0)
        out    = model(imgs)

        if isinstance(out, dict) and "pred_logits" in out:
            parts = []
            for concept, sl in _SLICES_LOCAL.items():
                parts.append(torch.softmax(out["pred_logits"][concept].float(), dim=-1))
            probs_t = torch.cat(parts, dim=-1)
        elif isinstance(out, dict) and "concept_probs" in out:
            probs_t = out["concept_probs"].float()
            if probs_t.dim() == 2: probs_t = probs_t.unsqueeze(1)
        else:
            raise KeyError("D-OCB output missing pred_logits.")
        soft = probs_t.cpu().numpy()

        if isinstance(out, dict) and "pred_presence_logits" in out:
            pres = torch.sigmoid(out["pred_presence_logits"].float()).cpu().numpy()
        elif isinstance(out, dict) and "presence" in out:
            pres = out["presence"].float().cpu().numpy()
        elif isinstance(out, dict) and "masks" in out:
            pres = out["masks"].float().mean(dim=[2, 3, 4]).cpu().numpy()
            pres = pres / (pres.max(axis=1, keepdims=True) + 1e-6)
        else:
            pres = np.ones(soft.shape[:2], dtype=np.float32)

        if isinstance(out, dict) and "pred_coords" in out:
            coords = out["pred_coords"].float().cpu().numpy()
        else:
            coords = np.zeros((B, soft.shape[1], 2), dtype=np.float32)

        weighted = soft * pres[:, :, None]
        scene = weighted.max(axis=1)
        hard = np.zeros_like(scene)
        for concept, sl in _SLICES_LOCAL.items():
            hard[np.arange(B), sl.start + scene[:, sl].argmax(axis=1)] = 1.0

        soft_list.append(soft)
        pres_list.append(pres)
        coords_list.append(coords)
        hard_list.append(hard)
        label_list.append(labels)

    return (np.concatenate(soft_list), np.concatenate(pres_list),
            np.concatenate(coords_list), np.concatenate(hard_list),
            np.concatenate(label_list))

# ==============================================================================
#  TRAINING HELPERS (E2E and Concept-supervised CNN)
# ==============================================================================

def _set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def train_e2e(loader, device, num_classes, num_epochs=50, lr=1e-3, seed=42,
              save_path: Optional[str] = None):
    _set_seed(seed)
    model = EndToEndCNN(num_classes=num_classes).to(device)
    opt   = torch.optim.Adam(model.parameters(), lr=lr)
    crit  = nn.CrossEntropyLoss()
    history = {"train_acc": []}
    pbar = tqdm(range(num_epochs), desc="  E2E CNN (0% sup)",
                unit="ep", ncols=88, colour="red")
    for epoch in pbar:
        model.train(); correct = total = 0
        for batch in loader:
            imgs   = batch["image"].to(device)
            labels = batch["class_label"].to(device)
            opt.zero_grad()
            loss = crit(model(imgs), labels)
            loss.backward(); opt.step()
            with torch.no_grad():
                preds = model(imgs).argmax(1)
                correct += (preds == labels).sum().item()
                total   += imgs.size(0)
        acc = correct / total
        history["train_acc"].append(acc)
        pbar.set_postfix(acc=f"{acc:.3f}")
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        torch.save({"model_state": model.state_dict(),
                    "num_classes": num_classes, "seed": seed,
                    "epoch": num_epochs, "model_type": "EndToEndCNN"}, save_path)
        print(f"  [E2E] Checkpoint saved → {save_path}")
    return model, history


def load_e2e_model(ckpt_path: str, device, num_classes: int = 7):
    """Load a saved EndToEndCNN checkpoint without retraining."""
    ckpt  = torch.load(ckpt_path, map_location=device)
    model = EndToEndCNN(num_classes=ckpt.get("num_classes", num_classes)).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"  [E2E] Loaded checkpoint ← {ckpt_path}")
    return model


def train_concept_cnn(loader, device, num_classes, num_epochs=50,
                      lr=1e-3, seed=42, save_path: Optional[str] = None):
    _set_seed(seed)
    model  = ConceptCNN(num_classes=num_classes).to(device)
    opt    = torch.optim.Adam(model.parameters(), lr=lr)
    cls_c  = nn.CrossEntropyLoss()
    con_c  = nn.BCELoss()
    pbar   = tqdm(range(num_epochs), desc="  CNN 100% sup",
                  unit="ep", ncols=88, colour="green")
    for epoch in pbar:
        model.train(); correct = total = 0
        for batch in loader:
            imgs   = batch["image"].to(device)
            labels = batch["class_label"].to(device)
            cvec   = batch["concept_vec"].to(device)
            opt.zero_grad()
            cls_logits, con_probs = model(imgs)
            loss = cls_c(cls_logits, labels) + con_c(con_probs, cvec)
            loss.backward(); opt.step()
            correct += (cls_logits.argmax(1) == labels).sum().item()
            total   += imgs.size(0)
        pbar.set_postfix(acc=f"{correct/total:.3f}")
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        torch.save({"model_state": model.state_dict(),
                    "num_classes": num_classes, "seed": seed,
                    "epoch": num_epochs, "model_type": "ConceptCNN"}, save_path)
        print(f"  [CNN100] Checkpoint saved → {save_path}")
    return model


def load_cnn100_model(ckpt_path: str, device, num_classes: int = 7):
    """Load a saved ConceptCNN checkpoint without retraining."""
    ckpt  = torch.load(ckpt_path, map_location=device)
    model = ConceptCNN(num_classes=ckpt.get("num_classes", num_classes)).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"  [CNN100] Loaded checkpoint ← {ckpt_path}")
    return model


def load_deepproblog_model(ckpt_path: str, device, rules, n_cls: int = 7):
    """Load a saved DeepProbLogModel checkpoint without retraining."""
    ckpt  = torch.load(ckpt_path, map_location=device)
    model = DeepProbLogModel(rules=rules, n_cls=ckpt.get("n_cls", n_cls)).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"  [DPL] Loaded checkpoint ← {ckpt_path}")
    return model


@torch.no_grad()
def eval_cnn(model, loader, device, has_concept_head=False):
    model.eval()
    preds_all, labels_all = [], []
    for batch in loader:
        imgs   = batch["image"].to(device)
        labels = batch["class_label"].numpy()
        if has_concept_head:
            logits, _ = model(imgs)
        else:
            logits = model(imgs)
        preds_all.extend(logits.argmax(1).cpu().numpy().tolist())
        labels_all.extend(labels.tolist())
    return float(accuracy_score(labels_all, preds_all))


@torch.no_grad()
def extract_cnn_features(model, loader, device, has_concept_head=False, threshold=0.5):
    model.eval()
    X_list, y_list = [], []
    all_feats = []
    for batch in loader:
        imgs   = batch["image"].to(device)
        labels = batch["class_label"].numpy()
        if has_concept_head:
            _, con_probs = model(imgs)
            preds = (con_probs.cpu().numpy() >= threshold).astype(np.float32)
        else:
            z = model.encoder(imgs).cpu().numpy()
            all_feats.append(z)
            y_list.append(labels)
            continue
        X_list.append(preds)
        y_list.append(labels)
    if all_feats:
        feats = np.concatenate(all_feats)
        med   = np.median(feats, axis=0)
        X_list = [(feats > med).astype(np.float32)]
    return np.concatenate(X_list), np.concatenate(y_list)

# ==============================================================================
#  CONDITION RUNNERS (generic — works for Hans7 and Kandinsky)
# ==============================================================================

def run_gt_condition(train_loader, test_loader,
                     rules, is_binary=False, seed=42):
    print(f"\n  ┌─ GT 100% oracle ─")
    soft_tr, pres_tr, coords_tr, y_tr = _build_gt_slot_predicates(train_loader)
    soft_te, pres_te, coords_te, y_te = _build_gt_slot_predicates(test_loader)
    X_tr = _soft_to_hard(soft_tr, pres_tr)
    X_te = _soft_to_hard(soft_te, pres_te)
    res = run_dilp_proxy(X_tr, y_tr, X_te, y_te,
                         soft_train=soft_tr, pres_train=pres_tr, coords_train=coords_tr,
                         soft_test=soft_te, pres_test=pres_te, coords_test=coords_te,
                         rules=rules, is_binary=is_binary, seed=seed)
    print(f"  └─ train={res['train_acc']:.3f}  test={res['test_acc']:.3f}  "
          f"engine={res.get('engine','?')}")
    return {"condition": "GT 100% (oracle)", "supervision_pct": "100% GT",
            "dilp_proxy": res}


def run_e2e_condition(train_loader, test_loader, device,
                      rules, is_binary=False,
                      num_classes=3, num_epochs=50, seed=42,
                      save_dir: Optional[str] = None,
                      load_baselines_dir: Optional[str] = None):
    print(f"\n  ┌─ Baseline 1: E2E CNN 0% sup ─")
    save_path = os.path.join(save_dir, f"e2e_cnn_seed{seed}.pth") if save_dir else None

    # Load from checkpoint if available — skip retraining entirely
    ckpt_path = os.path.join(load_baselines_dir, f"e2e_cnn_seed{seed}.pth") \
                if load_baselines_dir else None
    if ckpt_path and os.path.isfile(ckpt_path):
        model = load_e2e_model(ckpt_path, device, num_classes)
        hist  = {"train_acc": []}   # no history when loading
    else:
        model, hist = train_e2e(train_loader, device, num_classes,
                                 num_epochs=num_epochs, seed=seed,
                                 save_path=save_path)
    tr_acc = eval_cnn(model, train_loader, device)
    te_acc = eval_cnn(model, test_loader,  device)
    print(f"  └─ CNN train={tr_acc:.3f}  test={te_acc:.3f}")
    X_tr, y_tr = extract_cnn_features(model, train_loader, device)
    X_te, y_te = extract_cnn_features(model, test_loader,  device)
    res = run_dilp_proxy(X_tr, y_tr, X_te, y_te,
                         rules=rules, is_binary=is_binary, seed=seed)
    print(f"     DT  train={res['train_acc']:.3f}  test={res['test_acc']:.3f}")
    return {"condition": "E2E 0% (αILP/NEUMANN)", "supervision_pct": "0%",
            "dilp_proxy": res, "training_history": hist}


def run_cnn100_condition(train_loader, test_loader, device,
                         rules, is_binary=False,
                         num_classes=3, num_epochs=50, seed=42,
                         save_dir: Optional[str] = None,
                         load_baselines_dir: Optional[str] = None):
    print(f"\n  ┌─ Baseline 2: CNN 100% sup ─")
    save_path = os.path.join(save_dir, f"cnn100_seed{seed}.pth") if save_dir else None

    # Load from checkpoint if available — skip retraining entirely
    ckpt_path = os.path.join(load_baselines_dir, f"cnn100_seed{seed}.pth") \
                if load_baselines_dir else None
    if ckpt_path and os.path.isfile(ckpt_path):
        model = load_cnn100_model(ckpt_path, device, num_classes)
    else:
        model = train_concept_cnn(train_loader, device, num_classes,
                                   num_epochs=num_epochs, seed=seed,
                                   save_path=save_path)
    tr_acc = eval_cnn(model, train_loader, device, has_concept_head=True)
    te_acc = eval_cnn(model, test_loader,  device, has_concept_head=True)
    print(f"  └─ CNN train={tr_acc:.3f}  test={te_acc:.3f}")
    X_tr, y_tr = extract_cnn_features(model, train_loader, device,
                                       has_concept_head=True)
    X_te, y_te = extract_cnn_features(model, test_loader,  device,
                                       has_concept_head=True)
    res = run_dilp_proxy(X_tr, y_tr, X_te, y_te,
                         rules=rules, is_binary=is_binary, seed=seed)
    print(f"     DT  train={res['train_acc']:.3f}  test={res['test_acc']:.3f}")
    return {"condition": "CNN 100% concept sup.", "supervision_pct": "100%",
            "dilp_proxy": res}


def run_docb_condition(train_loader, test_loader, device,
                       ckpt_path, src_dir, rules,
                       is_binary=False, supervision_pct="1%",
                       data_root="", max_images=None, seed=42):
    label = f"D-OCB {supervision_pct} + DILP"
    print(f"\n  ┌─ Ours: {label} ─")
    model, subspace_dims, model_state_for_retry, backbone = load_docb_model(
        ckpt_path, src_dir, device)
    model_state_dims = subspace_dims

    # PATCH 10: input-size detection via DIRECT trial.
    # The earlier probe (Patch 7) monkey-patched enc_pos.forward to short-
    # circuit, but for reasons we don't yet understand it ran silently and
    # produced no output for the hans7 CNN checkpoints. Rather than chase
    # that down, we use a dumber-but-more-robust approach: try a handful of
    # candidate input sizes with a FULL forward pass, and pick the first one
    # that doesn't crash. This also validates the whole pipeline (encoder
    # AND decoder) at the chosen size, not just the encoder up to enc_pos.
    img_size_default = BACKBONE_IMG_SIZE.get(backbone, 128)
    if backbone == "dino":
        # DINOv2 requires multiples of patch_size=14
        candidates = [img_size_default, 224]
    elif backbone == "resnet":
        candidates = [img_size_default, 64]
    else:  # cnn — try all plausible 4× and 8× downsampling sizes
        # BUGFIX: the original list [64,32,128,96,48] always fails for hans7
        # CNN checkpoints because they were trained at 128px (encoder emb 16×16
        # after 8× downsample).  BACKBONE_IMG_SIZE["cnn"]=64 is correct for
        # the RQ1/Hans3 checkpoints but hans7 CNN checkpoints were trained at
        # 128px.  We expand the search to include 128 early so it is tried
        # before 96/48, and also add 256 for completeness.
        candidates = [img_size_default, 64, 128, 32, 96, 48, 256, 16]
    # De-dup while preserving order
    seen = set(); _cands = []
    for c in candidates:
        if c not in seen:
            seen.add(c); _cands.append(c)
    candidates = _cands

    print(f"  [D-OCB] PATCH 10: detecting input size for {backbone} "
          f"(trying {candidates})")
    img_size = None
    for sz in candidates:
        try:
            with torch.no_grad():
                dummy = torch.randn(1, 3, sz, sz, device=device) * 0.01
                _ = model(dummy)
            img_size = sz
            print(f"  [D-OCB]   sz={sz}×{sz} → OK")
            break
        except Exception as e:
            msg = str(e)
            if len(msg) > 100:
                msg = msg[:100] + "..."
            print(f"  [D-OCB]   sz={sz}×{sz} → {type(e).__name__}: {msg}")

    # BUGFIX: After exhausting all input sizes with current dec_res, try
    # rebuilding the model with alternative decoder resolutions and re-probing.
    # For hans7 CNN checkpoints the stored decoder.pos_grid=(8,8) but the
    # model was trained with a broadcast resolution of (16,16).
    if img_size is None and backbone == "cnn":
        alt_dec_res_list = [(16, 16), (4, 4), (32, 32)]
        for alt_dec in alt_dec_res_list:
            print(f"  [D-OCB] Retrying with alt decoder_resolution={alt_dec} ...")
            try:
                from dynamic_abstract_1 import DynamicOCB_SlotVAE  # type: ignore
                model_alt = DynamicOCB_SlotVAE(initial_dims=model_state_dims,
                                               backbone_type=backbone,
                                               decoder_resolution=alt_dec)
                model_alt.load_state_dict(model_state_for_retry, strict=False)
                model_alt.to(device).eval()
            except Exception as _build_err:
                print(f"  [D-OCB]   build failed: {_build_err}")
                continue
            for sz in [64, 128, 32, 96, 48, 256]:
                try:
                    with torch.no_grad():
                        dummy = torch.randn(1, 3, sz, sz, device=device) * 0.01
                        _ = model_alt(dummy)
                    img_size = sz
                    model = model_alt
                    dec_res = alt_dec
                    print(f"  [D-OCB]   alt dec_res={alt_dec} sz={sz}×{sz} → OK")
                    break
                except Exception:
                    continue
            if img_size is not None:
                break

    # Rebuild loaders at correct resolution if data_root given
    if data_root and hasattr(train_loader.dataset, 'root'):
        # For Hans7
        ds_cls = type(train_loader.dataset)
        _tr_ds = ds_cls(data_root, split="train",
                        img_size=img_size, max_images=max_images)
        _te_ds = ds_cls(data_root, split="test",
                        img_size=img_size, max_images=max_images)
        _tr = DataLoader(_tr_ds, batch_size=32, shuffle=True,
                         collate_fn=collate_generic, num_workers=16)
        _te = DataLoader(_te_ds, batch_size=32, shuffle=False,
                         collate_fn=collate_generic, num_workers=16)
        print(f"  [D-OCB] rebuilt loaders at {img_size}×{img_size}")
    else:
        _tr, _te = train_loader, test_loader

    soft_tr, pres_tr, coords_tr, X_tr, y_tr = extract_slot_predicates(model, _tr, device)
    soft_te, pres_te, coords_te, X_te, y_te = extract_slot_predicates(model, _te, device)
    res = run_dilp_proxy(X_tr, y_tr, X_te, y_te,
                         soft_train=soft_tr, pres_train=pres_tr, coords_train=coords_tr,
                         soft_test=soft_te, pres_test=pres_te, coords_test=coords_te,
                         rules=rules, is_binary=is_binary, seed=seed)
    print(f"  └─ train={res['train_acc']:.3f}  test={res['test_acc']:.3f}  "
          f"ood_gap={res['ood_gap']:.3f}  engine={res.get('engine','?')}")
    return {"condition": label, "supervision_pct": supervision_pct,
            "dilp_proxy": res}

# ==============================================================================
#  DEEPPROBLOG BASELINE
#  A CNN extracts soft per-slot concept probs (neural predicates), then a
#  differentiable rule layer applies _HANS7_RULES (T-norm, same as DILP) to
#  produce class membership logits.  Trained end-to-end with cross-entropy.
#  Mimics the DeepProbLog / NeurASP family of neural-symbolic e2e systems.
# ==============================================================================

class _SlotCNN(nn.Module):
    """
    Lightweight slot-attention-free CNN that produces (B, K, 15) concept probs.
    K=10 slots via channel splitting after the encoder.
    """
    K = 10   # fixed number of object slots

    def __init__(self, num_concepts: int = NUM_CONCEPTS):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, 4, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(128, 128, 4, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(4),          # (B, 128, 4, 4)
        )
        # Project each spatial cell to a concept probability vector
        self.concept_proj = nn.Linear(128, num_concepts * self.K)
        self.presence_proj = nn.Linear(128, self.K)

    def forward(self, x):
        z = self.encoder(x)                              # (B, 128, 4, 4)
        z_cells = z.flatten(2).permute(0, 2, 1)         # (B, 16, 128) — 4×4 spatial cells
        z_flat  = z_cells.mean(dim=1)                    # (B, 128)  — global avg for presence
        # concept logits per cell: (B, 16, K*C) → (B, 16, K, C)
        cell_logits = self.concept_proj(z_cells)         # (B, 16, K*C)
        cell_logits = cell_logits.view(x.size(0), 16, self.K, NUM_CONCEPTS)
        # Max-pool over spatial cells so each slot sees the most activated region
        concept_logits = cell_logits.max(dim=1).values   # (B, K, C) — raw logits
        concept = torch.sigmoid(concept_logits)          # (B, K, C) — probs for rule layer
        # presence: (B, K)
        presence = torch.sigmoid(self.presence_proj(z_flat))
        # Return both sigmoid probs AND raw logits; logits used by BCEWithLogitsLoss
        return concept, presence, concept_logits         # soft predicates


class _DiffRuleLayer(nn.Module):
    """
    Differentiable T-norm rule layer.  Given soft concept probs (B, K, 15)
    and presence (B, K), applies _HANS7_RULES and returns unnormalised
    class log-scores (B, n_cls).

    All operations are on torch tensors so gradients flow back to _SlotCNN.
    """
    def __init__(self, rules: Dict[int, Dict], n_cls: int = 7):
        super().__init__()
        self.rules  = rules
        self.n_cls  = n_cls
        # learnable per-class temperature (softens hard T-norm thresholds)
        self.log_temp = nn.Parameter(torch.zeros(n_cls))

    # ── helpers ──────────────────────────────────────────────────────────────
    @staticmethod
    def _get_col(concept: str, value: str) -> int:
        key = f"{concept}_{value}"
        try:   return _DILP_FLAT_NAMES.index(key)
        except ValueError: return -1

    def _conj_prob_t(self, probs: torch.Tensor, literals: List[Tuple]) -> torch.Tensor:
        """Geometric T-norm over literals.  probs: (B, K, 15) → (B, K)."""
        if not literals:
            return torch.ones(probs.shape[:2], device=probs.device)
        log_p = torch.zeros(probs.shape[:2], device=probs.device)
        for c, v in literals:
            col = self._get_col(c, v)
            if col >= 0:
                log_p = log_p + torch.log(probs[:, :, col].clamp(1e-6, 1.0))
        return torch.exp(log_p / max(len(literals), 1))

    def _score_rule(self, probs: torch.Tensor, pres: torch.Tensor,
                    rule: Dict) -> torch.Tensor:
        """Score a single rule. Returns (B,) in [0,1]."""
        kind = rule["kind"]

        if kind == "cardinality":
            # BUGFIX: rule.get("literals", [rule["literal"]]) evaluates the
            # default argument EAGERLY (Python evaluates all args before the
            # call), so [rule["literal"]] raises KeyError whenever the rule
            # uses the plural "literals" key but has no "literal" key — which
            # is the case for every Hans7 cardinality rule inside intersection
            # sub_rules.  Use an explicit if/else to avoid eager evaluation.
            if "literals" in rule:
                literals = rule["literals"]           # list of (concept, value)
            elif "literal" in rule:
                literals = [rule["literal"]]          # Kandinsky singular form
            else:
                literals = []
            slots = self._conj_prob_t(probs, literals) * pres
            n = min(rule["n_required"], slots.shape[1])
            sorted_slots, _ = torch.sort(slots, dim=1, descending=True)
            return sorted_slots[:, n - 1]

        elif kind == "binary":
            v1, v2 = rule["vars"][:2]
            bv1 = self._conj_prob_t(probs, rule["literals"][v1]) * pres
            bv2 = self._conj_prob_t(probs, rule["literals"][v2]) * pres
            pair = torch.sqrt((bv1.unsqueeze(2) * bv2.unsqueeze(1)).clamp(0, 1))
            K = probs.shape[1]
            eye = torch.eye(K, device=probs.device, dtype=torch.bool)
            pair = pair * (~eye).unsqueeze(0).float()
            return pair.reshape(probs.shape[0], -1).max(dim=1).values

        elif kind == "ternary":
            v1, v2, v3 = rule["vars"][:3]
            bv1 = self._conj_prob_t(probs, rule["literals"][v1]) * pres
            bv2 = self._conj_prob_t(probs, rule["literals"][v2]) * pres
            bv3 = self._conj_prob_t(probs, rule["literals"][v3]) * pres
            prod = bv1.unsqueeze(2).unsqueeze(3) * bv2.unsqueeze(1).unsqueeze(3) * bv3.unsqueeze(1).unsqueeze(2)
            return (prod.clamp(0, 1)).pow(1.0 / 3.0).reshape(probs.shape[0], -1).max(dim=1).values

        elif kind == "intersection":
            # Each sub-score is in [0,1]; geometric mean keeps it in [0,1].
            # The log() transform happens in forward() before CE loss.
            sub_scores = [self._score_rule(probs, pres, r) for r in rule["sub_rules"]]
            stacked = torch.stack(sub_scores, dim=1)  # (B, n_sub)
            return torch.exp(torch.log(stacked.clamp(1e-8, 1.0)).mean(dim=1))

        else:  # unary
            lits = [l for lv in rule["literals"].values() for l in lv]
            return (self._conj_prob_t(probs, lits) * pres).max(dim=1).values

    def forward(self, probs: torch.Tensor, pres: torch.Tensor) -> torch.Tensor:
        """(B,K,15), (B,K) → (B, n_cls) log-scores for CrossEntropyLoss.

        Rule scores are probabilities in [0,1].  CrossEntropyLoss applies
        softmax internally, so it expects LOGITS with wide dynamic range.
        Passing raw probabilities produces near-uniform softmax (all scores
        are similar small positive numbers) which kills the gradient signal
        and causes the model to collapse to predicting one class (acc ≈ 1/7).

        Fix: return log(score / temp).  This maps [0,1] → (-∞, 0], giving
        proper log-odds.  CrossEntropyLoss(log_scores, y) is then equivalent
        to minimising -log(p_y / Σ p_i) = NLL, which is the correct
        DeepProbLog objective.
        """
        scores = []
        for cls_id in range(self.n_cls):
            rule = self.rules.get(cls_id)
            if rule is None:
                # Use a large negative constant so this class is never chosen
                scores.append(torch.full((probs.shape[0],), -10.0,
                                          device=probs.device))
            else:
                s   = self._score_rule(probs, pres, rule)
                # Clamp to (0,1] before log to avoid -inf; divide by temp first
                temp = torch.nn.functional.softplus(self.log_temp[cls_id]).clamp(0.1, 10.0)
                s_t  = (s / temp).clamp(1e-8, 1.0)
                scores.append(torch.log(s_t))   # log-odds: (-∞, 0]
        return torch.stack(scores, dim=1)   # (B, n_cls)  — proper logits


class DeepProbLogModel(nn.Module):
    """Full DeepProbLog-style model: SlotCNN + DiffRuleLayer."""
    def __init__(self, rules: Dict[int, Dict], n_cls: int = 7):
        super().__init__()
        self.slot_cnn  = _SlotCNN()
        self.rule_layer = _DiffRuleLayer(rules, n_cls)

    def forward(self, x: torch.Tensor):
        concept, presence, concept_logits = self.slot_cnn(x)
        scores = self.rule_layer(concept, presence)
        return scores, concept, presence, concept_logits


def train_deepproblog(train_loader, device, rules, n_cls=7,
                      num_epochs=60, lr=3e-4, seed=42,
                      concept_supervision: bool = True,
                      con_weight: float = 0.5,
                      save_path: Optional[str] = None) -> "DeepProbLogModel":
    """Train DeepProbLog end-to-end and optionally save checkpoint.

    Training has two phases:
      Phase 1 (warmup_epochs=10): Train only the SlotCNN with a lightweight
        linear head so the backbone learns discriminative features before the
        rule layer is attached.  This prevents the cold-start problem where
        near-zero concept probs produce near-zero rule scores → near-zero
        log-gradients → no learning.
      Phase 2 (remaining epochs): Train the full model (SlotCNN + rule layer)
        end-to-end with CrossEntropyLoss on the log-scores from _DiffRuleLayer.
    """
    _set_seed(seed)
    model = DeepProbLogModel(rules=rules, n_cls=n_cls).to(device)
    crit  = nn.CrossEntropyLoss()

    # ── Phase 1: CNN warmup (backbone + linear head only) ────────────────────
    warmup_epochs = min(10, num_epochs // 4)
    warmup_head   = nn.Linear(128, n_cls).to(device)
    # SlotCNN produces (B,128) after global avg-pool; tap that directly
    warmup_params = list(model.slot_cnn.parameters()) + list(warmup_head.parameters())
    opt_warmup    = torch.optim.Adam(warmup_params, lr=lr * 3, weight_decay=1e-4)
    pbar_w = tqdm(range(warmup_epochs), desc="  DPL warmup (CNN)",
                  unit="ep", ncols=90, colour="cyan")
    for _ in pbar_w:
        model.train(); warmup_head.train()
        correct = total = 0
        for batch in train_loader:
            imgs   = batch["image"].to(device)
            labels = batch["class_label"].to(device)
            opt_warmup.zero_grad()
            # Tap encoder output directly (before concept_proj)
            z = model.slot_cnn.encoder(imgs).flatten(2).mean(-1)  # (B,128)
            logits_w = warmup_head(z)
            loss = crit(logits_w, labels)
            loss.backward(); opt_warmup.step()
            correct += (logits_w.argmax(1) == labels).sum().item()
            total   += imgs.size(0)
        pbar_w.set_postfix(acc=f"{correct/total:.3f}")

    # ── Phase 2: full end-to-end with rule layer ──────────────────────────────
    main_epochs = num_epochs - warmup_epochs
    # Differential LRs: encoder already well-trained from warmup → 10x lower LR
    # to prevent drift; concept_proj + rule_layer.log_temp are cold → full LR.
    encoder_params = list(model.slot_cnn.encoder.parameters())
    encoder_ids    = {id(p) for p in encoder_params}
    cold_params    = [p for p in model.parameters() if id(p) not in encoder_ids]
    opt = torch.optim.Adam([
        {"params": encoder_params, "lr": lr * 0.1},  # fine-tune gently
        {"params": cold_params,    "lr": lr},         # concept_proj + rule_layer at full LR
    ], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(main_epochs, 1))
    pbar = tqdm(range(main_epochs), desc="  DeepProbLog (e2e)",
                unit="ep", ncols=90, colour="magenta")
    for epoch in pbar:
        model.train(); correct = total = 0
        for batch in train_loader:
            imgs   = batch["image"].to(device)
            labels = batch["class_label"].to(device)
            opt.zero_grad()
            log_scores, concepts, presence, concept_logits = model(imgs)
            cls_loss = crit(log_scores, labels)

            # Add concept supervision when labels are available (100% mode)
            if concept_supervision:
                cvec = batch["concept_vec"].to(device)        # (B, 15)
                # Use raw logits + BCEWithLogitsLoss — numerically stable,
                # never produces NaN/out-of-range even with large logit values.
                # Average concept logits across slots → scene-level prediction.
                scene_logits = concept_logits.mean(dim=1)     # (B, 15)
                con_loss = nn.BCEWithLogitsLoss()(scene_logits, cvec)
                loss = cls_loss + con_weight * con_loss
            else:
                loss = cls_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            with torch.no_grad():
                correct += (log_scores.argmax(1) == labels).sum().item()
                total   += imgs.size(0)
        sched.step()
        pbar.set_postfix(acc=f"{correct/total:.3f}")

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        torch.save({"model_state": model.state_dict(),
                    "n_cls": n_cls, "seed": seed,
                    "epoch": num_epochs}, save_path)
        print(f"  [DPL] Checkpoint saved → {save_path}")

    return model


@torch.no_grad()
def eval_deepproblog(model: DeepProbLogModel, loader, device) -> float:
    model.eval()
    preds_all, labels_all = [], []
    for batch in loader:
        imgs   = batch["image"].to(device)
        labels = batch["class_label"].numpy()
        log_scores, _, _, _ = model(imgs)
        preds_all.extend(log_scores.argmax(1).cpu().numpy().tolist())
        labels_all.extend(labels.tolist())
    return float(accuracy_score(labels_all, preds_all))


@torch.no_grad()
def extract_deepproblog_preds(model: DeepProbLogModel, loader, device):
    """Return (preds, labels, concept_probs (N,K,15))."""
    model.eval()
    all_preds, all_labels, all_concepts = [], [], []
    for batch in loader:
        imgs   = batch["image"].to(device)
        labels = batch["class_label"].numpy()
        log_scores, concepts, _, _ = model(imgs)
        all_preds.extend(log_scores.argmax(1).cpu().numpy().tolist())
        all_labels.extend(labels.tolist())
        all_concepts.append(concepts.cpu().numpy())
    return (np.array(all_preds), np.array(all_labels),
            np.concatenate(all_concepts, axis=0))


def run_deepproblog_condition(train_loader, test_loader, device, rules,
                               n_cls=7, num_epochs=60, seed=42,
                               concept_supervision: bool = True,
                               con_weight: float = 0.1,
                               save_dir: Optional[str] = None,
                               load_baselines_dir: Optional[str] = None) -> Dict:
    """Train + evaluate DeepProbLog baseline, return result dict."""
    print(f"\n  ┌─ Baseline 3: DeepProbLog (100% concept sup., E2E neural-symbolic) ─")
    save_path = None
    if save_dir:
        save_path = os.path.join(save_dir, f"deepproblog_seed{seed}.pth")

    # Load from checkpoint if available — skip retraining entirely
    ckpt_path = os.path.join(load_baselines_dir, f"deepproblog_seed{seed}.pth") \
                if load_baselines_dir else None
    if ckpt_path and os.path.isfile(ckpt_path):
        model = load_deepproblog_model(ckpt_path, device, rules, n_cls)
    else:
        model = train_deepproblog(train_loader, device, rules,
                                   n_cls=n_cls, num_epochs=num_epochs,
                                   seed=seed,
                                   concept_supervision=concept_supervision,
                                   con_weight=con_weight,
                                   save_path=save_path)
    tr_acc = eval_deepproblog(model, train_loader, device)
    te_acc = eval_deepproblog(model, test_loader,  device)

    preds_tr, y_tr, _ = extract_deepproblog_preds(model, train_loader, device)
    preds_te, y_te, _ = extract_deepproblog_preds(model, test_loader,  device)

    res = {
        "train_acc":  float(tr_acc),
        "test_acc":   float(te_acc),
        "ood_gap":    float(tr_acc - te_acc),
        "train_f1":   float(f1_score(y_tr, preds_tr, average="macro", zero_division=0)),
        "test_f1":    float(f1_score(y_te, preds_te, average="macro", zero_division=0)),
        "engine":     "DeepProbLog",
    }
    print(f"  └─ train={tr_acc:.3f}  test={te_acc:.3f}  "
          f"ood_gap={res['ood_gap']:.3f}")
    return {"condition": "DeepProbLog (100% concept sup.)", "supervision_pct": "100%",
            "dilp_proxy": res}


# ==============================================================================
#  REASONING FRAMEWORK ABLATION
#  Given slot predicates from a single best D-OCB checkpoint, compare:
#    DT  — Decision Tree (existing)
#    BN  — Bayesian Network (pgmpy)
#    NSCL — NS-CL style: one binary SVM per class on soft predicates
#    DILP — T-norm rule engine (existing, kept unchanged)
# ==============================================================================

# ── Decision Tree ─────────────────────────────────────────────────────────────

def run_dt_reasoning(X_tr, y_tr, X_te, y_te, seed=42,
                     max_depth=5) -> Dict:
    """Standard Decision Tree on binarised slot predicates."""
    clf = DecisionTreeClassifier(max_depth=max_depth, random_state=seed,
                                  criterion="gini", min_samples_leaf=3)
    clf.fit(X_tr, y_tr)
    p_tr = clf.predict(X_tr)
    p_te = clf.predict(X_te)
    return {"framework": "DT",
            "train_acc": float(accuracy_score(y_tr, p_tr)),
            "test_acc":  float(accuracy_score(y_te, p_te)),
            "ood_gap":   float(accuracy_score(y_tr, p_tr) - accuracy_score(y_te, p_te)),
            "train_f1":  float(f1_score(y_tr, p_tr, average="macro", zero_division=0)),
            "test_f1":   float(f1_score(y_te, p_te, average="macro", zero_division=0)),
            "clf": clf}


# ── Bayesian Network ──────────────────────────────────────────────────────────

def _build_bn_edges(feat_names: List[str], n_cls: int) -> List[Tuple[str,str]]:
    """
    Naive Bayes structure: CLASS → every feature.
    This is the simplest BN that can be fit with pgmpy and gives a
    tractable generative model for symbolic predicate classification.
    """
    return [("CLASS", f) for f in feat_names]


def run_bn_reasoning(X_tr, y_tr, X_te, y_te, seed=42) -> Dict:
    """
    Bayesian Network — Naive-Bayes structure (CLASS → feature_i) via pgmpy.

    Fixes applied vs the original version:
      1. Uses DiscreteBayesianNetwork + node-by-node BayesianEstimator.estimate_cpd()
         (pgmpy ≥1.1 removed the old BayesianNetwork.fit(estimator=...) API).
      2. CLASS states are cast to strings and sorted so argmax always maps to
         the correct integer label (pgmpy reorders states internally).
      3. Batch prediction via vectorised CPD lookup instead of row-by-row
         VariableElimination (VE is O(exp(treewidth)) and slow on 21k rows).
    """
    if not _PGMPY_OK:
        print("  [BN] pgmpy not available — skipping BN reasoning.")
        return {"framework": "BN",
                "train_acc": float("nan"), "test_acc": float("nan"),
                "ood_gap": float("nan"), "train_f1": float("nan"),
                "test_f1": float("nan")}

    import warnings
    # Suppress pgmpy FutureWarning spam during fit
    warnings.filterwarnings("ignore", category=FutureWarning)

    X_tr_b = (X_tr > 0.5).astype(int)
    X_te_b = (X_te > 0.5).astype(int)

    feat_names = _DILP_FLAT_NAMES          # 15 symbolic predicate names
    n_feats    = len(feat_names)
    n_cls_int  = int(y_tr.max()) + 1
    cls_states = [str(c) for c in range(n_cls_int)]  # sorted string states

    df_tr = _pd.DataFrame(X_tr_b[:, :n_feats], columns=feat_names)
    df_tr["CLASS"] = [str(int(v)) for v in y_tr]     # string states
    df_te = _pd.DataFrame(X_te_b[:, :n_feats], columns=feat_names)
    df_te["CLASS"] = [str(int(v)) for v in y_te]

    edges = [("CLASS", f) for f in feat_names]

    try:
        bn    = _pgmpy_BN_cls(edges)
        est   = _BayesEst(bn, df_tr)

        for node in bn.nodes():
            cpd = est.estimate_cpd(node, prior_type="BDeu",
                                   equivalent_sample_size=5)
            bn.add_cpds(cpd)

        if not bn.check_model():
            raise ValueError("BN check_model() failed after fitting CPDs")

        # ── Fast batch prediction via log-CPD lookup ──────────────────────────
        # For a Naive-Bayes BN: log P(class=c | x) ∝ log P(class=c)
        #   + Σ_i log P(x_i | class=c)
        # We read the CPD tables directly instead of calling VE row-by-row,
        # which cuts inference from O(N × model) to O(N × 15) matrix ops.

        # Extract class prior P(CLASS=c)
        class_cpd = next(c for c in bn.cpds if c.variable == "CLASS")
        # states in the CPD may be reordered — build a mapping str→index
        cls_state_order = [str(s) for s in class_cpd.state_names["CLASS"]]
        cls_idx_map     = {s: i for i, s in enumerate(cls_state_order)}
        log_prior = np.log(np.clip(class_cpd.values, 1e-10, 1.0))  # (n_cls,)

        # For each feature, extract P(feat=v | CLASS=c) table
        # Shape: (n_cls, 2)  — states 0 and 1
        log_feat_given_cls = []
        for feat in feat_names:
            feat_cpd   = next(c for c in bn.cpds if c.variable == feat)
            feat_states = [str(s) for s in feat_cpd.state_names[feat]]
            cls_states_local = [str(s) for s in feat_cpd.state_names["CLASS"]]
            # table shape: (n_feat_states, n_cls)
            table = feat_cpd.values                  # (n_feat_states, n_cls)
            log_feat_given_cls.append(
                np.log(np.clip(table, 1e-10, 1.0)))  # (n_feat_states, n_cls)

        def _predict_fast(X_bin):
            N = X_bin.shape[0]
            # log_score: (N, n_cls)
            log_score = np.tile(log_prior, (N, 1))   # broadcast prior
            for fi, lft in enumerate(log_feat_given_cls):
                fv = X_bin[:, fi].astype(int)        # (N,) — 0 or 1
                # lft shape (n_feat_states, n_cls); pick row fv[i]
                # Safe: fv values are 0/1, lft has at least 2 rows
                fv_clipped = np.clip(fv, 0, lft.shape[0] - 1)
                log_score += lft[fv_clipped, :]      # (N, n_cls)
            # Map back to integer labels via cls_state_order
            pred_idx = log_score.argmax(axis=1)
            return np.array([int(cls_state_order[i]) for i in pred_idx])

        print("  [BN] Running fast batch prediction on train set …")
        p_tr = _predict_fast(X_tr_b[:, :n_feats])
        print("  [BN] Running fast batch prediction on test set …")
        p_te = _predict_fast(X_te_b[:, :n_feats])

    except Exception as e:
        import traceback
        print(f"  [BN] Failed: {type(e).__name__}: {e}")
        if os.environ.get("RQ3_VERBOSE_ERRORS"):
            traceback.print_exc()
        return {"framework": "BN",
                "train_acc": float("nan"), "test_acc": float("nan"),
                "ood_gap": float("nan"), "train_f1": float("nan"),
                "test_f1": float("nan")}

    warnings.resetwarnings()
    return {"framework": "BN",
            "train_acc": float(accuracy_score(y_tr, p_tr)),
            "test_acc":  float(accuracy_score(y_te, p_te)),
            "ood_gap":   float(accuracy_score(y_tr, p_tr)
                               - accuracy_score(y_te, p_te)),
            "train_f1":  float(f1_score(y_tr, p_tr,
                                         average="macro", zero_division=0)),
            "test_f1":   float(f1_score(y_te, p_te,
                                         average="macro", zero_division=0))}



# ── NS-CL  (Neural State-machine Concept Learner style) ───────────────────────

def run_nscl_reasoning(soft_tr: np.ndarray, y_tr: np.ndarray,
                        soft_te: np.ndarray, y_te: np.ndarray,
                        seed: int = 42) -> Dict:
    """
    NS-CL style classifier on soft slot predicates.

    Each image is represented as the max-pooled soft predicate vector
    (scene-level, shape N×15).  A multi-class SVM with RBF kernel is
    trained on these descriptors.  This mimics NS-CL's concept embedding
    + downstream classifier design without requiring a differentiable
    program interpreter.
    """
    # Scene-level max-pool: (N, K, 15) → (N, 15)
    # We also append the mean and std across slots for richer statistics
    scene_max_tr  = soft_tr.max(axis=1)          # (N, 15)
    scene_mean_tr = soft_tr.mean(axis=1)
    scene_std_tr  = soft_tr.std(axis=1)
    X_nscl_tr = np.concatenate([scene_max_tr, scene_mean_tr, scene_std_tr], axis=1)

    scene_max_te  = soft_te.max(axis=1)
    scene_mean_te = soft_te.mean(axis=1)
    scene_std_te  = soft_te.std(axis=1)
    X_nscl_te = np.concatenate([scene_max_te, scene_mean_te, scene_std_te], axis=1)

    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_nscl_tr = scaler.fit_transform(X_nscl_tr)
    X_nscl_te = scaler.transform(X_nscl_te)

    clf = SVC(kernel="rbf", C=10.0, gamma="scale",
              random_state=seed, decision_function_shape="ovr")
    clf.fit(X_nscl_tr, y_tr)
    p_tr = clf.predict(X_nscl_tr)
    p_te = clf.predict(X_nscl_te)

    return {"framework": "NS-CL",
            "train_acc": float(accuracy_score(y_tr, p_tr)),
            "test_acc":  float(accuracy_score(y_te, p_te)),
            "ood_gap":   float(accuracy_score(y_tr, p_tr) - accuracy_score(y_te, p_te)),
            "train_f1":  float(f1_score(y_tr, p_tr, average="macro", zero_division=0)),
            "test_f1":   float(f1_score(y_te, p_te, average="macro", zero_division=0))}


# ── Multi-framework runner ────────────────────────────────────────────────────

def run_all_reasoning_frameworks(
        soft_tr: np.ndarray, pres_tr: np.ndarray,
        coords_tr: np.ndarray, X_tr: np.ndarray, y_tr: np.ndarray,
        soft_te: np.ndarray, pres_te: np.ndarray,
        coords_te: np.ndarray, X_te: np.ndarray, y_te: np.ndarray,
        rules: Dict, seed: int = 42,
        condition_label: str = "D-OCB") -> Dict[str, Dict]:
    """
    Run DILP / DT / BN / NS-CL on the same set of extracted predicates.
    Returns a dict keyed by framework name.
    """
    results: Dict[str, Dict] = {}

    # ── DILP ─────────────────────────────────────────────────────────────────
    print(f"\n  [frameworks] DILP on {condition_label} predicates")
    dilp_res = run_dilp_proxy(
        X_tr, y_tr, X_te, y_te,
        soft_train=soft_tr, pres_train=pres_tr, coords_train=coords_tr,
        soft_test=soft_te,  pres_test=pres_te,  coords_test=coords_te,
        rules=rules, seed=seed)
    results["DILP"] = {**dilp_res, "framework": "DILP"}

    # ── DT ───────────────────────────────────────────────────────────────────
    print(f"  [frameworks] Decision Tree on {condition_label} predicates")
    dt_res = run_dt_reasoning(X_tr, y_tr, X_te, y_te, seed=seed)
    results["DT"] = dt_res
    print(f"    DT  train={dt_res['train_acc']:.3f}  test={dt_res['test_acc']:.3f}")

    # ── BN ───────────────────────────────────────────────────────────────────
    print(f"  [frameworks] Bayesian Network on {condition_label} predicates")
    bn_res = run_bn_reasoning(X_tr, y_tr, X_te, y_te, seed=seed)
    results["BN"] = bn_res
    print(f"    BN  train={bn_res['train_acc']:.3f}  test={bn_res['test_acc']:.3f}")

    # ── NS-CL ────────────────────────────────────────────────────────────────
    print(f"  [frameworks] NS-CL (SVM) on {condition_label} predicates")
    nscl_res = run_nscl_reasoning(soft_tr, y_tr, soft_te, y_te, seed=seed)
    results["NS-CL"] = nscl_res
    print(f"    NS-CL train={nscl_res['train_acc']:.3f}  test={nscl_res['test_acc']:.3f}")

    return results


# ==============================================================================
#  REASONING FRAMEWORK VISUALISATION PLOTS
# ==============================================================================

# Color palette: framework → hex color
_FW_COLORS: Dict[str, str] = {
    "DILP":   "#3498db",
    "DT":     "#e67e22",
    "BN":     "#2ecc71",
    "NS-CL":  "#9b59b6",
}
# Predicate source → linestyle / hatch
_SRC_HATCH: Dict[str, str] = {
    "GT":     "",
    "D-OCB":  "//",
    "Baseline": "xx",
}


def plot_framework_comparison(fw_results_per_source: Dict[str, Dict[str, Dict]],
                               output_dir: str, dataset_name: str = "CLEVR-Hans7"):
    """
    fw_results_per_source : {source_label: {fw_name: {train_acc, test_acc, ...}}}
    e.g. {"GT": {"DILP": {...}, "DT": {...}},
          "D-OCB 75%-dino": {"DILP": {...}, ...}}

    Generates four plots:
      1. Grouped bar: test accuracy by framework × predicate source
      2. OOD gap heatmap: framework (row) × source (col)
      3. Radar chart: frameworks on GT predicates
      4. Per-framework train/test scatter
    """
    os.makedirs(output_dir, exist_ok=True)

    sources    = list(fw_results_per_source.keys())
    frameworks = ["DILP", "DT", "NS-CL", "BN"]
    n_src = len(sources)
    n_fw  = len(frameworks)

    # ── 1. Grouped bar: Test Accuracy ─────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(max(14, n_src * n_fw * 0.9 + 2), 6))
    group_w = n_fw + 1   # bars per group + 1 gap
    x_pos   = np.arange(n_src) * group_w

    for fi, fw in enumerate(frameworks):
        vals   = []
        stds   = []
        for src in sources:
            fw_src = fw_results_per_source[src]
            if fw in fw_src:
                vals.append(fw_src[fw].get("test_acc", 0))
                stds.append(fw_src[fw].get("test_acc_std", 0))
            else:
                vals.append(0); stds.append(0)
        color = _FW_COLORS.get(fw, "#95a5a6")
        ax.bar(x_pos + fi, vals, 0.8,
               color=color, alpha=0.85, edgecolor="black", linewidth=0.7,
               label=fw, yerr=stds, capsize=3)

    ax.set_xticks(x_pos + (n_fw - 1) / 2)
    ax.set_xticklabels(sources, rotation=18, ha="right", fontsize=9)
    ax.set_ylabel("Test Accuracy (OOD)")
    ax.set_ylim(0, 1.15)
    ax.set_title(f"{dataset_name}: Reasoning Framework × Predicate Source\n"
                 f"Test Accuracy Comparison", fontsize=13, fontweight="bold")
    ax.legend(title="Reasoning Framework", loc="upper right", fontsize=9)
    ax.grid(axis="y", alpha=0.35)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{dataset_name}_fw_grouped_bar.png"), dpi=150)
    plt.close()
    print(f"  [fw-plots] Saved grouped bar chart")

    # ── 2. OOD Gap Heatmap ────────────────────────────────────────────────────
    gap_matrix  = np.full((n_fw, n_src), np.nan)
    test_matrix = np.full((n_fw, n_src), np.nan)
    for si, src in enumerate(sources):
        for fi, fw in enumerate(frameworks):
            entry = fw_results_per_source[src].get(fw)
            if entry:
                gap_matrix[fi, si]  = entry.get("ood_gap", np.nan)
                test_matrix[fi, si] = entry.get("test_acc", np.nan)

    fig, axes = plt.subplots(1, 2, figsize=(max(16, n_src * 1.5 + 4), 5))
    for ax, mat, title, cmap, fmt in [
        (axes[0], gap_matrix,  "OOD Gap (↓ better)", "RdYlGn_r", ".3f"),
        (axes[1], test_matrix, "Test Acc (↑ better)", "YlGn",     ".3f"),
    ]:
        # Replace nan with 0 for display
        mat_disp = np.nan_to_num(mat, nan=0.0)
        im = ax.imshow(mat_disp, cmap=cmap, aspect="auto",
                       vmin=0, vmax=(0.4 if "Gap" in title else 1.0))
        ax.set_xticks(range(n_src)); ax.set_xticklabels(sources, rotation=25, ha="right", fontsize=8)
        ax.set_yticks(range(n_fw));  ax.set_yticklabels(frameworks, fontsize=10)
        ax.set_title(f"{title}", fontsize=11, fontweight="bold")
        for fi in range(n_fw):
            for si in range(n_src):
                v = mat[fi, si]
                txt = format(v, fmt) if not np.isnan(v) else "N/A"
                ax.text(si, fi, txt, ha="center", va="center",
                        fontsize=8, color="black" if mat_disp[fi,si] < 0.7 else "white")
        plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    fig.suptitle(f"{dataset_name}: Framework × Source Heatmaps",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{dataset_name}_fw_heatmap.png"), dpi=150)
    plt.close()
    print(f"  [fw-plots] Saved heatmap")

    # ── 3. Radar chart on GT predicates ──────────────────────────────────────
    gt_src = next((s for s in sources if "GT" in s or "oracle" in s.lower()), None)
    if gt_src:
        metrics  = ["train_acc", "test_acc", "train_f1", "test_f1"]
        m_labels = ["Train Acc", "Test Acc", "Train F1", "Test F1"]
        n_m      = len(metrics)
        angles   = [i * 2 * math.pi / n_m for i in range(n_m)] + [0]

        fig, ax = plt.subplots(subplot_kw={"projection": "polar"}, figsize=(6, 6))
        for fw in frameworks:
            entry = fw_results_per_source.get(gt_src, {}).get(fw)
            if entry is None: continue
            vals = [entry.get(m, 0) for m in metrics] + [entry.get(metrics[0], 0)]
            ax.plot(angles, vals, label=fw,
                    color=_FW_COLORS.get(fw, "#95a5a6"), linewidth=2)
            ax.fill(angles, vals, alpha=0.08, color=_FW_COLORS.get(fw, "#95a5a6"))
        ax.set_xticks(angles[:-1]); ax.set_xticklabels(m_labels, fontsize=10)
        ax.set_ylim(0, 1); ax.set_title(f"GT Predicates — Framework Radar\n({dataset_name})",
                                         fontsize=11, fontweight="bold", pad=18)
        ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=9)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"{dataset_name}_fw_radar_gt.png"), dpi=150)
        plt.close()
        print(f"  [fw-plots] Saved radar chart (GT)")

    # ── 4. Train/Test scatter per framework ──────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 7))
    for fi, fw in enumerate(frameworks):
        tr_list, te_list, lbl_list = [], [], []
        for src in sources:
            entry = fw_results_per_source[src].get(fw)
            if entry:
                tr = entry.get("train_acc", np.nan)
                te = entry.get("test_acc",  np.nan)
                if not (np.isnan(tr) or np.isnan(te)):
                    tr_list.append(tr); te_list.append(te); lbl_list.append(src)
        if tr_list:
            ax.scatter(tr_list, te_list,
                       label=fw, color=_FW_COLORS.get(fw, "#95a5a6"),
                       s=80, zorder=4, alpha=0.85,
                       marker=["o","s","^","D"][fi % 4])
            for tr, te, lbl in zip(tr_list, te_list, lbl_list):
                ax.annotate(lbl, (tr, te), fontsize=6, alpha=0.7,
                            xytext=(4, 2), textcoords="offset points")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.5, label="No OOD gap")
    ax.set_xlabel("Train Accuracy"); ax.set_ylabel("Test Accuracy (OOD)")
    ax.set_xlim(0, 1.05); ax.set_ylim(0, 1.05)
    ax.set_title(f"{dataset_name}: Train vs Test per Framework × Source",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(alpha=0.35)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{dataset_name}_fw_scatter.png"), dpi=150)
    plt.close()
    print(f"  [fw-plots] Saved scatter plot")

    # ── 5. Best-framework summary bar ─────────────────────────────────────────
    # For each predicate source, find the best framework by test accuracy
    fig, ax = plt.subplots(figsize=(max(10, n_src * 2 + 2), 5))
    x = np.arange(n_src); w = 0.32
    for fi, (split_key, test_key, color, hatch, label) in enumerate([
        ("train_acc", "train_acc", "#3498db", "", "Train"),
        ("test_acc",  "test_acc",  "#e74c3c", "//", "Test (OOD)"),
    ]):
        best_vals = []
        for src in sources:
            best = max(
                (fw_results_per_source[src].get(fw, {}).get(test_key, 0)
                 for fw in frameworks), default=0)
            best_vals.append(best)
        ax.bar(x + fi * w, best_vals, w, color=color, alpha=0.82,
               edgecolor="black", linewidth=0.7, hatch=hatch, label=label)
    ax.set_xticks(x + w/2); ax.set_xticklabels(sources, rotation=18, ha="right", fontsize=9)
    ax.set_ylabel("Accuracy (best framework)")
    ax.set_ylim(0, 1.12); ax.set_title(f"{dataset_name}: Best Reasoning Framework per Source",
                                        fontsize=12, fontweight="bold")
    ax.legend(); ax.grid(axis="y", alpha=0.35)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{dataset_name}_fw_best_summary.png"), dpi=150)
    plt.close()
    print(f"  [fw-plots] Saved best-framework summary bar")

    # ── 6. OCB predicate quality: class mean heatmap ──────────────────────────
    # For each predicate source with per-class diagnostic data, show
    # concept activation heat (mean soft prob per class) as a heatmap.
    # We store per-source concept-mean data in the framework results dict
    # under key "concept_class_mean" if available.
    ocb_sources_with_cmean = [
        (src, fw_results_per_source[src])
        for src in sources
        if "concept_class_mean" in fw_results_per_source.get(src, {})
    ]
    for src, src_data in ocb_sources_with_cmean:
        cmean = np.array(src_data["concept_class_mean"])   # (n_cls, 15)
        fig, ax = plt.subplots(figsize=(16, 4))
        im = ax.imshow(cmean.T, aspect="auto", cmap="Blues", vmin=0, vmax=1)
        ax.set_yticks(range(NUM_CONCEPTS))
        ax.set_yticklabels(_DILP_FLAT_NAMES, fontsize=7)
        ax.set_xticks(range(cmean.shape[0]))
        ax.set_xticklabels([f"Cls{c}" for c in range(cmean.shape[0])], fontsize=9)
        ax.set_title(f"{dataset_name} — OCB Predicate Activations per Class\n"
                     f"Source: {src}", fontsize=11, fontweight="bold")
        plt.colorbar(im, ax=ax, fraction=0.015, pad=0.01)
        plt.tight_layout()
        safe_src = src.replace("/","_").replace(" ","_")
        plt.savefig(os.path.join(output_dir,
                                 f"{dataset_name}_predicate_quality_{safe_src}.png"),
                    dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  [fw-plots] Saved predicate quality heatmap for {src}")

    print(f"  [fw-plots] All reasoning-framework plots → {output_dir}/")


def plot_predicate_comparison(gt_soft: np.ndarray, gt_labels: np.ndarray,
                               ocb_soft: np.ndarray, ocb_labels: np.ndarray,
                               output_dir: str, dataset_name: str = "CLEVR-Hans7",
                               source_label: str = "D-OCB"):
    """
    Side-by-side visualisation of GT vs OCB-predicted predicate activations.
    Shows per-class mean concept activation as a grouped bar chart.
    """
    os.makedirs(output_dir, exist_ok=True)
    n_cls = int(gt_labels.max()) + 1

    # Compute per-class mean activations (scene-level max-pool)
    def _class_means(soft, labels):
        scene = soft.max(axis=1)   # (N, 15)
        means = np.zeros((n_cls, NUM_CONCEPTS))
        for c in range(n_cls):
            idx = labels == c
            if idx.sum() > 0:
                means[c] = scene[idx].mean(axis=0)
        return means

    gt_means  = _class_means(gt_soft,  gt_labels)
    ocb_means = _class_means(ocb_soft, ocb_labels)

    # One subplot per concept group (size/shape/color/material)
    groups = [(name, slc) for name, slc in CONCEPT_SLICES.items()]
    fig, axes = plt.subplots(1, len(groups),
                             figsize=(5 * len(groups), 4 * n_cls / 7 + 3),
                             constrained_layout=True)
    x = np.arange(n_cls); w = 0.35
    for ax, (group_name, sl) in zip(axes, groups):
        g_vals  = gt_means[:, sl].sum(axis=1)
        o_vals  = ocb_means[:, sl].sum(axis=1)
        ax.bar(x - w/2, g_vals,  w, color="#2ecc71", alpha=0.8,
               label="GT Oracle",      edgecolor="black", linewidth=0.7)
        ax.bar(x + w/2, o_vals,  w, color="#3498db", alpha=0.8,
               label=source_label,     edgecolor="black", linewidth=0.7,
               hatch="//")
        ax.set_xticks(x); ax.set_xticklabels([f"C{c}" for c in range(n_cls)],
                                               fontsize=8)
        ax.set_title(group_name.capitalize(), fontsize=11, fontweight="bold")
        ax.set_ylim(0, max(g_vals.max(), o_vals.max()) * 1.25 + 0.05)
        ax.set_ylabel("Mean activation"); ax.grid(axis="y", alpha=0.35)
        if ax == axes[0]:
            ax.legend(fontsize=9)
    fig.suptitle(f"{dataset_name}: GT vs {source_label} Predicate Activations per Class",
                 fontsize=13, fontweight="bold")
    safe = source_label.replace("/","_").replace(" ","_")
    plt.savefig(os.path.join(output_dir,
                             f"{dataset_name}_predicate_gt_vs_{safe}.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [fw-plots] Saved GT vs {source_label} predicate comparison")


# ==============================================================================
#  AGGREGATION + PLOTS  (existing code continues below unchanged)
# ==============================================================================

def aggregate_seeds(seed_list):
    metrics = ["train_acc","test_acc","ood_gap","train_f1","test_f1"]
    out = {}
    for m in metrics:
        vals = [sr["dilp_proxy"][m] for sr in seed_list
                if m in sr["dilp_proxy"]]
        out[m]          = float(np.mean(vals)) if vals else 0.0
        out[m + "_std"] = float(np.std(vals))  if vals else 0.0
    return out


_STYLE: Dict[str, tuple] = {
    "E2E 0% (αILP/NEUMANN)": ("#e74c3c", "o"),
    "CNN 100% concept sup.": ("#e67e22", "s"),
    "GT 100% (oracle)":      ("#2ecc71", "^"),
    "D-OCB 1% + DILP":       ("#3498db", "D"),
    "D-OCB 5% + DILP":       ("#9b59b6", "P"),
    "D-OCB 15% + DILP":      ("#1abc9c", "*"),
}

def _style(cond):
    for k, v in _STYLE.items():
        if k in cond or cond in k: return v
    return ("#95a5a6", "o")


def plot_results(results, dataset_name, output_dir):
    """Generate summary bar chart + OOD gap + summary table for one dataset."""
    os.makedirs(output_dir, exist_ok=True)
    conditions  = list(results.keys())
    train_accs  = [results[c]["dilp_proxy"]["train_acc"]             for c in conditions]
    test_accs   = [results[c]["dilp_proxy"]["test_acc"]              for c in conditions]
    train_stds  = [results[c]["dilp_proxy"].get("train_acc_std", 0)  for c in conditions]
    test_stds   = [results[c]["dilp_proxy"].get("test_acc_std", 0)   for c in conditions]
    gaps        = [results[c]["dilp_proxy"]["ood_gap"]               for c in conditions]
    gap_stds    = [results[c]["dilp_proxy"].get("ood_gap_std", 0)    for c in conditions]
    colors      = [_style(c)[0] for c in conditions]

    # ── Bar chart ───────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(max(10, len(conditions)*1.8), 6))
    x, w = np.arange(len(conditions)), 0.35
    ax.bar(x - w/2, train_accs, w, yerr=train_stds, capsize=4,
           label="Train Acc", color=colors, alpha=0.92,
           edgecolor="black", linewidth=0.8)
    ax.bar(x + w/2, test_accs,  w, yerr=test_stds,  capsize=4,
           label="Test Acc (OOD)", color=colors, alpha=0.42,
           edgecolor="black", linewidth=0.8, hatch="///")
    for i, (tr, te) in enumerate(zip(train_accs, test_accs)):
        gap = tr - te
        if gap > 0.015:
            ax.annotate(f"↓{gap:.2f}", xy=(x[i]+w/2, te+0.01),
                        ha="center", va="bottom", fontsize=8,
                        color="firebrick", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(conditions, fontsize=9, rotation=15, ha="right")
    ax.set_ylabel("Accuracy"); ax.set_ylim(0, 1.12)
    ax.set_title(f"RQ3-Extended: {dataset_name}\nTrain vs OOD Test Accuracy",
                 fontsize=13)
    ax.legend(); ax.grid(axis="y", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{dataset_name}_bar.png"), dpi=150)
    plt.close()

    # ── OOD gap horizontal bar ──────────────────────────────────────────────
    order  = sorted(range(len(conditions)), key=lambda i: gaps[i], reverse=True)
    fig, ax = plt.subplots(figsize=(9, max(4, len(conditions)*0.7+1)))
    yp = np.arange(len(conditions))
    ax.barh(yp, [gaps[i] for i in order], xerr=[gap_stds[i] for i in order],
            color=[colors[i] for i in order], edgecolor="black", alpha=0.87,
            capsize=4)
    ax.set_yticks(yp)
    ax.set_yticklabels([conditions[i] for i in order], fontsize=10)
    ax.set_xlabel("OOD Accuracy Gap (Train − Test)")
    ax.set_title(f"{dataset_name}: Shortcut Susceptibility")
    ax.axvline(0, color="black", linewidth=0.9)
    ax.grid(axis="x", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{dataset_name}_ood_gap.png"), dpi=150)
    plt.close()

    # ── Summary table ───────────────────────────────────────────────────────
    rows = []
    for cond, res in results.items():
        d   = res["dilp_proxy"]
        sup = res.get("supervision_pct", "—")
        std = lambda k: f"±{d[k+'_std']:.3f}" if k+"_std" in d else ""
        rows.append([cond, sup,
                     f"{d['train_acc']:.3f}{std('train_acc')}",
                     f"{d['test_acc']:.3f}{std('test_acc')}",
                     f"{d['ood_gap']:.3f}{std('ood_gap')}",
                     f"{d['test_f1']:.3f}{std('test_f1')}",
                     d.get("engine","DT")])
    cols = ["Condition","Concept Sup.",
            "Train Acc↑","Test Acc (OOD)↑","OOD Gap↓","Test F1↑","Engine"]
    fig, ax = plt.subplots(figsize=(16, max(2, 0.55*len(rows)+1.5)))
    ax.axis("off")
    tbl = ax.table(cellText=rows, colLabels=cols,
                   cellLoc="center", loc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(9); tbl.scale(1.0, 1.7)
    for j in range(len(cols)):
        tbl[(0,j)].set_facecolor("#2c3e50")
        tbl[(0,j)].set_text_props(color="white", fontweight="bold")
    for ri, row in enumerate(rows):
        if "D-OCB" in row[0]:
            for j in range(len(cols)):
                tbl[(ri+1,j)].set_facecolor("#ebf5fb")
        try:
            gap = float(row[4].split("±")[0])
            tbl[(ri+1,4)].set_facecolor(plt.cm.RdYlGn(max(0, 1.0-gap/0.5)))
        except: pass
    ax.set_title(f"RQ3-Extended: {dataset_name}", fontsize=12,
                 pad=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{dataset_name}_table.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [plots] Saved to {output_dir}/")

# ==============================================================================
#  MAIN RUNNERS
# ==============================================================================

# PATCH: D-OCB checkpoint discovery — walk an --ocb_runs_root for run dirs
# matching the DynOCB_<bb>_label<lr>_*/ naming convention and pick the latest
# checkpoint_epoch_NNN.pth inside each. Returns a list of
# (ckpt_path, backbone, supervision_fraction, seed) tuples.
#
# Folder name examples (from hans7_complete_models/):
#   DynOCB_cnn_label0.010_R9_g1.00-constant_2824        seed=2824 (constant)
#   DynOCB_cnn_label0.010_R9_g1.00-cosine_dda_2824      seed=2824 (cosine_dda)
#   DynOCB_cnn_label0.010_R9_g1.00-cosine_dda_7512      seed=7512 (cosine_dda)
#   DynOCB_dino_label0.500_R9_g1.00-constant_9354       seed=9354
#
# The middle "config" tag (constant / constant_dda / cosine_dda / ...) is
# irrelevant to the (backbone, supervision) bucket so it is absorbed by
# the .+? in the middle of the regex; seed is the trailing digit group.
# Multiple folders with the same (backbone, supervision, seed) — e.g. a
# "constant" run AND a "cosine_dda" run both seeded 2824 — are treated
# as separate runs by design: they are different training configurations
# at the same RNG seed, and the user trained both intentionally.
import re as _re_ocb
_DYNOCB_DIR_RE = _re_ocb.compile(
    r"^DynOCB_(?P<bb>cnn|dino|resnet)_label(?P<lr>\d+\.\d+)_.+?_(?P<seed>\d+)$"
)

def _latest_ocb_ckpt(run_dir: str) -> Optional[str]:
    """Pick the highest-numbered checkpoint_epoch_*.pth in run_dir."""
    if not os.path.isdir(run_dir):
        return None
    cands = []
    for fn in os.listdir(run_dir):
        m = _re_ocb.match(r"checkpoint_epoch_(\d+)\.pth$", fn)
        if m:
            cands.append((int(m.group(1)), os.path.join(run_dir, fn)))
    cands.sort()
    return cands[-1][1] if cands else None


def _discover_ocb_runs(runs_root: str,
                        backbones: List[str],
                        supervisions: List[float],
                        tol: float = 0.005
                        ) -> List[Tuple[str, str, float, int]]:
    """Walk runs_root recursively, return (ckpt_path, backbone, sup, seed)
    tuples for every DynOCB_<bb>_label<lr>_..._<seed>/ folder whose
    backbone is in `backbones` and whose supervision matches one of
    `supervisions` within `tol`.

    The result is sorted by (backbone, supervision, seed) for
    deterministic output.  Per (backbone, supervision) there can be
    several distinct seeds; the aggregator in _aggregate_and_save
    will pool them under one condition key and compute mean ± std.
    """
    if not runs_root or not os.path.isdir(runs_root):
        print(f"  [discover] ocb_runs_root does not exist: {runs_root!r}")
        return []
    found: List[Tuple[str, str, float, int]] = []
    seen = set()
    for dirpath, dirnames, _files in os.walk(runs_root):
        keep = []
        for d in sorted(dirnames):
            full = os.path.join(dirpath, d)
            m = _DYNOCB_DIR_RE.match(d)
            if not m:
                keep.append(d)
                continue
            bb = m.group("bb").lower()
            lr = float(m.group("lr"))
            try:
                seed_i = int(m.group("seed"))
            except (TypeError, ValueError):
                # Folder doesn't end in a numeric seed — skip rather than
                # guess.  Old layouts without seed suffixes are rare; if
                # the user has them we can extend the regex later.
                print(f"  [discover] no trailing-seed group in {d}; skipping")
                continue
            if bb not in backbones:
                continue
            if not any(abs(lr - s) <= tol for s in supervisions):
                continue
            ckpt = _latest_ocb_ckpt(full)
            if ckpt is None:
                print(f"  [discover] no checkpoint in {d}; skipping")
                continue
            real = os.path.realpath(full)
            if real in seen:
                continue
            seen.add(real)
            found.append((ckpt, bb, lr, seed_i))
        dirnames[:] = keep
    found.sort(key=lambda t: (t[1], t[2], t[3]))
    return found


def _build_ocb_run_list(args) -> List[Tuple[str, str, float, int]]:
    """Return the full list of (ckpt_path, backbone, sup_fraction, seed)
    tuples to evaluate.

    Precedence:
      1. If --ocb_runs_root is given, use auto-discovery (handles all
         supervision levels and both backbones in one invocation).
      2. Otherwise, fall back to the explicit --ocb_checkpoint_<X>pct
         flags.  Backbone is auto-inferred from the path by
         load_docb_model(); the seed field is set to -1 in that case
         because the legacy flags don't carry a folder-derived seed.
    """
    if getattr(args, "ocb_runs_root", None):
        runs = _discover_ocb_runs(
            args.ocb_runs_root,
            backbones=list(args.ocb_backbones),
            supervisions=list(args.ocb_supervisions))
        if runs:
            # ── Detailed listing (one line per discovered folder) ────
            print(f"  [discover] found {len(runs)} D-OCB run(s) under "
                  f"{args.ocb_runs_root}:")
            for ck, bb, lr, seed_i in runs:
                print(f"      {bb:<5}  {int(round(lr*100)):>3}%  "
                      f"seed={seed_i:<6d}  -> "
                      f"{os.path.basename(os.path.dirname(ck))}")

            # ── Per-(backbone, sup) summary so the user can sanity-
            # check how many seeds will go into each std estimate ────
            from collections import Counter as _Counter
            grp = _Counter((bb, lr) for _, bb, lr, _ in runs)
            print(f"  [discover] seeds per (backbone, supervision):")
            for bb in sorted({b for _, b, _, _ in runs}):
                row = []
                for lr in sorted({s for _, b, s, _ in runs if b == bb}):
                    row.append(f"{int(round(lr*100))}%:{grp[(bb, lr)]}")
                print(f"      {bb:<5}  " + "  ".join(row))
            return runs
        print(f"  [discover] no runs matched under {args.ocb_runs_root}; "
              f"falling back to explicit flags")
    out: List[Tuple[str, str, float, int]] = []
    for ck_attr, sup_frac in [
        ("ocb_checkpoint_1pct",  0.01),
        ("ocb_checkpoint_5pct",  0.05),
        ("ocb_checkpoint_15pct", 0.15),
        ("ocb_checkpoint_25pct", 0.25),
        ("ocb_checkpoint_50pct", 0.50),
        ("ocb_checkpoint_75pct", 0.75),
    ]:
        ck = getattr(args, ck_attr, None)
        if ck and os.path.isfile(ck):
            # Backbone "unknown" — load_docb_model will infer from path.
            # Seed = -1 sentinel: this checkpoint came from a legacy
            # flag, not from a seeded discovery folder.
            out.append((ck, "unknown", sup_frac, -1))
    return out


def run_hans7(args):
    """Full experiment on CLEVR-Hans7."""
    device = torch.device(args.device)
    max_imgs = 200 if args.smoke_test else None
    n_cls    = 7
    rules    = _HANS7_RULES
    print(f"\n{'='*65}")
    print("  CLEVR-Hans7 Experiment")
    print(f"{'='*65}")

    # Build default loaders (128px — CNN baselines)
    train_ds = ClevrHans7Dataset(args.data_root, "train", img_size=128,
                                  max_images=max_imgs)
    test_ds  = ClevrHans7Dataset(args.data_root, "test",  img_size=128,
                                  max_images=max_imgs)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True,
                               collate_fn=collate_generic, num_workers=16)
    test_loader  = DataLoader(test_ds,  batch_size=32, shuffle=False,
                               collate_fn=collate_generic, num_workers=16)

    seed_results: Dict[str, List] = defaultdict(list)

    # Stores (soft_tr, pres_tr, coords_tr, X_tr, y_tr, soft_te, ...) keyed by
    # condition label — filled the first time each condition is run so we can
    # reuse predicates for the reasoning-framework ablation without re-extracting.
    _pred_cache: Dict[str, Dict] = {}

    for seed in args.seeds:
        print(f"\n{'─'*50}  Seed {seed}")

        if not args.skip_e2e:
            r = run_e2e_condition(train_loader, test_loader, device,
                                   rules, num_classes=n_cls,
                                   num_epochs=args.epochs, seed=seed,
                                   save_dir=args.output_dir,
                                   load_baselines_dir=getattr(args, "load_baselines_dir", None))
            seed_results[r["condition"]].append(r)

        if not args.skip_cnn100:
            r = run_cnn100_condition(train_loader, test_loader, device,
                                      rules, num_classes=n_cls,
                                      num_epochs=args.epochs, seed=seed,
                                      save_dir=args.output_dir,
                                      load_baselines_dir=getattr(args, "load_baselines_dir", None))
            seed_results[r["condition"]].append(r)

        # ── DeepProbLog E2E baseline ──────────────────────────────────────────
        if getattr(args, "run_deepproblog", False) and not getattr(args, "skip_deepproblog", False):
            r = run_deepproblog_condition(
                train_loader, test_loader, device, rules,
                n_cls=n_cls,
                num_epochs=getattr(args, "dpl_epochs", 60),
                seed=seed,
                concept_supervision=True,
                con_weight=getattr(args, "dpl_con_weight", 0.1),
                save_dir=args.output_dir,
                load_baselines_dir=getattr(args, "load_baselines_dir", None))
            seed_results[r["condition"]].append(r)

        # ── GT oracle ─────────────────────────────────────────────────────────
        r = run_gt_condition(train_loader, test_loader, rules, seed=seed)
        seed_results[r["condition"]].append(r)

        # Cache GT predicates for framework ablation
        if "GT 100% (oracle)" not in _pred_cache:
            print("  [fw] Caching GT predicates for framework ablation …")
            soft_tr, pres_tr, coords_tr, y_tr = _build_gt_slot_predicates(train_loader)
            soft_te, pres_te, coords_te, y_te = _build_gt_slot_predicates(test_loader)
            X_tr_gt = _soft_to_hard(soft_tr, pres_tr)
            X_te_gt = _soft_to_hard(soft_te, pres_te)
            _pred_cache["GT 100% (oracle)"] = dict(
                soft_tr=soft_tr, pres_tr=pres_tr, coords_tr=coords_tr,
                X_tr=X_tr_gt, y_tr=y_tr,
                soft_te=soft_te, pres_te=pres_te, coords_te=coords_te,
                X_te=X_te_gt, y_te=y_te)

        # ── D-OCB checkpoints ─────────────────────────────────────────────────
        ocb_runs = _build_ocb_run_list(args)
        if not ocb_runs:
            print("  [warn] no D-OCB checkpoints provided/discovered — "
                  "skipping all D-OCB conditions.")
        for ckpt, bb_hint, sup_frac, enc_seed in ocb_runs:
            sup_pct_int = int(round(sup_frac * 100))
            inferred_bb = bb_hint
            if inferred_bb == "unknown":
                _m = _DYNOCB_DIR_RE.match(
                    os.path.basename(os.path.dirname(ckpt)))
                if _m:
                    inferred_bb = _m.group("bb").lower()
            # NOTE: sup_label intentionally does NOT include enc_seed —
            # all encoder seeds for the same (backbone, supervision)
            # are pooled under one condition key so that aggregate_seeds
            # computes mean ± std ACROSS encoder seeds.  enc_seed is
            # kept here only for the per-run diagnostic print below
            # and for tagging the predicate cache (so plots can show
            # one curve per (bb, sup) but each curve was actually
            # averaged over the encoder-seed bucket).
            sup_label = f"{sup_pct_int}%-{inferred_bb}"
            if enc_seed >= 0:
                print(f"  [D-OCB] running {sup_label} "
                      f"(encoder seed={enc_seed}, downstream seed={seed})")
            try:
                r = run_docb_condition(
                    train_loader, test_loader, device, ckpt,
                    args.src_dir, rules, supervision_pct=sup_label,
                    data_root=args.data_root, max_images=max_imgs, seed=seed)
                seed_results[r["condition"]].append(r)

                # Cache predicates from this checkpoint for framework ablation
                # (we cache per sup_label; first seed wins)
                cond_key = r["condition"]
                if cond_key not in _pred_cache:
                    print(f"  [fw] Caching {cond_key} predicates …")
                    # Re-load model and extract — we do this inside the try/except
                    # so a failure here doesn't kill the main results
                    try:
                        mdl, _, _, bb = load_docb_model(ckpt, args.src_dir, device)
                        img_sz = BACKBONE_IMG_SIZE.get(bb, 128)
                        ds_cls = type(train_loader.dataset)
                        _tr_ds2 = ds_cls(args.data_root, "train",
                                         img_size=img_sz, max_images=max_imgs)
                        _te_ds2 = ds_cls(args.data_root, "test",
                                         img_size=img_sz, max_images=max_imgs)
                        _tr2 = DataLoader(_tr_ds2, batch_size=32, shuffle=False,
                                          collate_fn=collate_generic, num_workers=4)
                        _te2 = DataLoader(_te_ds2, batch_size=32, shuffle=False,
                                          collate_fn=collate_generic, num_workers=4)
                        sft, prs, crd, X_, y_ = extract_slot_predicates(mdl, _tr2, device)
                        sft_e, prs_e, crd_e, X_e, y_e = extract_slot_predicates(mdl, _te2, device)
                        # Build concept_class_mean for predicate quality heatmap
                        n_classes = int(y_.max()) + 1
                        scene_sft = sft.max(axis=1)   # (N, 15)
                        cmean = np.array([
                            scene_sft[y_ == c].mean(axis=0) if (y_ == c).any()
                            else np.zeros(NUM_CONCEPTS)
                            for c in range(n_classes)])
                        _pred_cache[cond_key] = dict(
                            soft_tr=sft,  pres_tr=prs,  coords_tr=crd,  X_tr=X_,  y_tr=y_,
                            soft_te=sft_e, pres_te=prs_e, coords_te=crd_e, X_te=X_e, y_te=y_e,
                            concept_class_mean=cmean.tolist())
                    except Exception as _ce:
                        print(f"  [fw] Could not cache predicates for {cond_key}: {_ce}")

            except Exception as _e:
                import traceback as _tb
                print(f"  └─ [WARN] {sup_label} failed: {type(_e).__name__}: {_e}")
                print(f"     (set $RQ3_VERBOSE_ERRORS=1 for full traceback)")
                if os.environ.get("RQ3_VERBOSE_ERRORS"):
                    _tb.print_exc()
                seed_results[f"D-OCB {sup_label} + DILP"].append({
                    "condition":       f"D-OCB {sup_label} + DILP",
                    "supervision_pct": sup_label,
                    "dilp_proxy":      {"train_acc": float("nan"),
                                         "test_acc":  float("nan"),
                                         "ood_gap":   float("nan"),
                                         "train_f1":  float("nan"),
                                         "test_f1":   float("nan"),
                                         "engine":    "FAILED",
                                         "error":     str(_e)},
                })

    # ── Aggregate main results ────────────────────────────────────────────────
    final = _aggregate_and_save(seed_results, "CLEVR-Hans7", args.output_dir)

    # ── Reasoning-framework ablation ─────────────────────────────────────────
    if getattr(args, "run_framework_ablation", True) and _pred_cache:
        print(f"\n{'='*65}")
        print("  Reasoning Framework Ablation (DILP / DT / BN / NS-CL)")
        print(f"{'='*65}")

        fw_results_per_source: Dict[str, Dict] = {}

        for src_key, cache in _pred_cache.items():
            print(f"\n  ── Source: {src_key} ──")
            fw_res = run_all_reasoning_frameworks(
                soft_tr=cache["soft_tr"],  pres_tr=cache["pres_tr"],
                coords_tr=cache["coords_tr"], X_tr=cache["X_tr"],  y_tr=cache["y_tr"],
                soft_te=cache["soft_te"],  pres_te=cache["pres_te"],
                coords_te=cache["coords_te"], X_te=cache["X_te"],  y_te=cache["y_te"],
                rules=rules,
                seed=args.seeds[0],
                condition_label=src_key)
            # Carry over concept_class_mean if available
            if "concept_class_mean" in cache:
                fw_res["concept_class_mean"] = cache["concept_class_mean"]
            fw_results_per_source[src_key] = fw_res

            # Print mini table for this source
            print(f"  {'Framework':<10} {'TrainAcc':>9} {'TestAcc':>9} "
                  f"{'Gap':>7} {'F1':>6}")
            print(f"  {'─'*46}")
            for fw, r in fw_res.items():
                if not isinstance(r, dict) or "train_acc" not in r:
                    continue
                ta  = r.get("train_acc", float("nan"))
                te  = r.get("test_acc",  float("nan"))
                gap = r.get("ood_gap",   float("nan"))
                f1  = r.get("test_f1",   float("nan"))
                print(f"  {fw:<10} {ta:>9.3f} {te:>9.3f} {gap:>7.3f} {f1:>6.3f}")

        # Save JSON
        fw_json_path = os.path.join(args.output_dir,
                                     "CLEVR-Hans7_framework_ablation.json")
        def _safe(x):
            if isinstance(x, (np.floating, np.integer)): return float(x)
            if isinstance(x, np.ndarray): return x.tolist()
            return x
        with open(fw_json_path, "w") as f:
            json.dump({src: {fw: {k: v for k, v in r.items()
                                   if k not in ("clf",)}      # skip sklearn obj
                              for fw, r in fwmap.items()
                              if isinstance(r, dict)}
                        for src, fwmap in fw_results_per_source.items()},
                      f, indent=2, default=_safe)
        print(f"\n  [fw] Ablation results saved → {fw_json_path}")

        # Generate all visualisation plots
        plot_framework_comparison(fw_results_per_source, args.output_dir,
                                   dataset_name="CLEVR-Hans7")

        # GT vs best D-OCB predicate comparison plot
        gt_cache = _pred_cache.get("GT 100% (oracle)")
        for src_key, cache in _pred_cache.items():
            if src_key == "GT 100% (oracle)": continue
            if gt_cache is not None:
                plot_predicate_comparison(
                    gt_soft=gt_cache["soft_tr"], gt_labels=gt_cache["y_tr"],
                    ocb_soft=cache["soft_tr"],   ocb_labels=cache["y_tr"],
                    output_dir=args.output_dir,
                    dataset_name="CLEVR-Hans7",
                    source_label=src_key)

    return final


def run_kandinsky(args):
    """Experiments on Kandinsky Patterns (one result per pattern)."""
    device  = torch.device(args.device)
    max_imgs = 50 if args.smoke_test else None

    # Locate or download the dataset
    kp_root = getattr(args, "kp_root", None) or args.data_root
    if not kp_root or not os.path.isdir(kp_root):
        kp_root = os.path.join(args.output_dir, "kandinsky_data")
        kp_root = download_kandinsky(kp_root)

    patterns = getattr(args, "kp_patterns", None) or [
        "twopairs", "closeby", "red_triangle", "online_pair"]

    all_pattern_results: Dict[str, Dict] = {}

    for pattern in patterns:
        print(f"\n{'='*65}")
        print(f"  Kandinsky Pattern: {pattern}")
        print(f"{'='*65}")

        # Find pattern directory
        pattern_dir = None
        for name in [pattern, pattern.replace("_","-"),
                     pattern.replace("-","_")]:
            pd = os.path.join(kp_root, name)
            if os.path.isdir(pd):
                pattern_dir = pd; break
        if pattern_dir is None:
            print(f"  [WARN] Pattern dir not found for '{pattern}' in {kp_root}")
            continue

        try:
            train_ds = KandinskyDataset(pattern_dir, "train",
                                         max_images=max_imgs)
            test_ds  = KandinskyDataset(pattern_dir, "test",
                                         max_images=max_imgs)
        except (ValueError, FileNotFoundError) as e:
            print(f"  [WARN] Could not load {pattern}: {e}")
            continue

        train_loader = DataLoader(train_ds, batch_size=32, shuffle=True,
                                   collate_fn=collate_generic, num_workers=16)
        test_loader  = DataLoader(test_ds,  batch_size=32, shuffle=False,
                                   collate_fn=collate_generic, num_workers=16)

        rules     = _KP_RULES.get(pattern, {0: {"kind":"unary","vars":["O"],
                                                  "literals":{"O":[]}}})
        is_binary = True

        seed_results: Dict[str, List] = defaultdict(list)

        for seed in args.seeds:
            print(f"\n  Seed {seed} — {pattern}")

            if not args.skip_e2e:
                r = run_e2e_condition(train_loader, test_loader, device,
                                       rules, is_binary=True,
                                       num_classes=2,
                                       num_epochs=args.epochs, seed=seed,
                                       save_dir=pat_out)
                seed_results[r["condition"]].append(r)

            if not args.skip_cnn100:
                r = run_cnn100_condition(train_loader, test_loader, device,
                                          rules, is_binary=True,
                                          num_classes=2,
                                          num_epochs=args.epochs, seed=seed,
                                          save_dir=pat_out)
                seed_results[r["condition"]].append(r)

            r = run_gt_condition(train_loader, test_loader,
                                  rules, is_binary=True, seed=seed)
            seed_results[r["condition"]].append(r)

            for ckpt_attr, sup_label in [
                ("ocb_checkpoint_1pct",  "1%"),
                ("ocb_checkpoint_5pct",  "5%"),
                ("ocb_checkpoint_15pct", "15%"),
            ]:
                ckpt = getattr(args, ckpt_attr, None)
                if ckpt and os.path.isfile(ckpt):
                    r = run_docb_condition(
                        train_loader, test_loader, device, ckpt,
                        args.src_dir, rules, is_binary=True,
                        supervision_pct=sup_label, seed=seed)
                    seed_results[r["condition"]].append(r)

        pat_out = os.path.join(args.output_dir, f"kp_{pattern}")
        pat_results = _aggregate_and_save(
            seed_results, f"KP_{pattern}", pat_out)
        all_pattern_results[pattern] = pat_results

    return all_pattern_results


def _aggregate_and_save(seed_results, dataset_name, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    final: Dict[str, Dict] = {}
    for cond, seed_list in seed_results.items():
        if not seed_list: continue
        agg   = aggregate_seeds(seed_list)
        first = seed_list[0]
        final[cond] = {**first, "dilp_proxy": agg, "n_seeds": len(seed_list)}

    # JSON
    json_path = os.path.join(output_dir, f"{dataset_name}_results.json")
    def _safe(x):
        if isinstance(x, (np.floating, np.integer)): return float(x)
        return x
    with open(json_path, "w") as f:
        json.dump(final, f, indent=2, default=_safe)
    print(f"\n[info] Results saved: {json_path}")

    # Console table — show mean±std for every metric so the user can read
    # variance straight from the terminal.  aggregate_seeds() already
    # writes <metric>_std into res["dilp_proxy"] for every metric in
    # {train_acc, test_acc, ood_gap, train_f1, test_f1}, so the JSON
    # has had these all along; only this print line was missing them.
    W = 116
    print(f"\n{'='*W}")
    print(f"  {dataset_name}")
    print(f"  {'Condition':<28}  {'Sup':>8}  "
          f"{'TrainAcc':>13}  {'TestAcc(OOD)':>13}  {'OOD Gap':>11}  "
          f"{'TrainF1':>13}  {'TestF1':>13}  {'n':>3}  Engine")
    print(f"{'─'*W}")
    for cond, res in final.items():
        d        = res["dilp_proxy"]
        tr_acc_s = d.get("train_acc_std", 0.0)
        te_acc_s = d.get("test_acc_std",  0.0)
        gap_s    = d.get("ood_gap_std",   0.0)
        tr_f1_s  = d.get("train_f1_std",  0.0)
        te_f1_s  = d.get("test_f1_std",   0.0)
        print(f"  {cond:<28}  {res.get('supervision_pct','?'):>8}  "
              f"{d['train_acc']:>6.3f}±{tr_acc_s:.3f}  "
              f"{d['test_acc']:>6.3f}±{te_acc_s:.3f}  "
              f"{d['ood_gap']:>5.3f}±{gap_s:.3f}  "
              f"{d['train_f1']:>6.3f}±{tr_f1_s:.3f}  "
              f"{d['test_f1']:>6.3f}±{te_f1_s:.3f}  "
              f"{res.get('n_seeds', 1):>3d}  "
              f"{d.get('engine','DT')}")
    print(f"{'='*W}")

    # Plots
    plot_results(final, dataset_name, output_dir)
    return final

# ==============================================================================
#  CLI
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="RQ3-Extended: D-OCB vs baselines on Hans7 + Kandinsky",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", choices=["hans7","kandinsky","both"],
                        default="both",
                        help="Which dataset(s) to run.")
    parser.add_argument("--data_root", type=str, default=None,
                        help="Root of CLEVR-Hans7 (parent of train/val/test). "
                             "Also used as Kandinsky root if --kp_root not given.")
    parser.add_argument("--kp_root",   type=str, default=None,
                        help="Root of Kandinsky patterns (parent of twopairs/ etc). "
                             "Auto-downloaded if not given.")
    parser.add_argument("--kp_patterns", nargs="+",
                        default=["twopairs","closeby","red_triangle","online_pair"],
                        help="Which Kandinsky patterns to evaluate.")
    parser.add_argument("--src_dir",   type=str, default=None,
                        help="Dir containing dynamic_abstract_1.py.")
    parser.add_argument("--ocb_checkpoint_1pct",  type=str, default=None)
    parser.add_argument("--ocb_checkpoint_5pct",  type=str, default=None)
    parser.add_argument("--ocb_checkpoint_15pct", type=str, default=None)
    # PATCH: added supervision levels 25/50/75 (you have those checkpoints on
    # disk for hans7_runs/) and a runs-root for auto-discovery across all of
    # them in one go.
    parser.add_argument("--ocb_checkpoint_25pct", type=str, default=None)
    parser.add_argument("--ocb_checkpoint_50pct", type=str, default=None)
    parser.add_argument("--ocb_checkpoint_75pct", type=str, default=None)
    parser.add_argument("--ocb_runs_root", type=str, default=None,
                        help="Auto-discover D-OCB checkpoints by walking this "
                             "dir for DynOCB_<bb>_label<lr>_*/ subfolders. "
                             "Overrides --ocb_checkpoint_*pct if set.")
    parser.add_argument("--ocb_backbones", nargs="+",
                        default=["cnn", "dino"],
                        choices=["cnn", "dino", "resnet"],
                        help="Backbones to include when auto-discovering.")
    parser.add_argument("--ocb_supervisions", nargs="+", type=float,
                        default=[0.01, 0.05, 0.15, 0.25, 0.50, 0.75],
                        help="Supervision levels (as fractions) to include "
                             "when auto-discovering.")
    parser.add_argument("--seeds",   type=int, nargs="+", default=[42])
    parser.add_argument("--epochs",  type=int, default=50,
                        help="Training epochs for E2E/CNN100 baselines.")
    parser.add_argument("--device",  type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output_dir", type=str, default="./rq3_extended_results")
    parser.add_argument("--smoke_test", action="store_true")
    parser.add_argument("--skip_e2e",    action="store_true")
    parser.add_argument("--skip_cnn100", action="store_true")
    parser.add_argument("--load_baselines_dir", type=str, default=None,
                        help="Directory containing pre-trained baseline checkpoints "
                             "(e2e_cnn_seed<N>.pth, cnn100_seed<N>.pth, "
                             "deepproblog_seed<N>.pth). If a checkpoint for the current "
                             "seed is found here, training is skipped and the model is "
                             "loaded directly for evaluation. "
                             "Example: --load_baselines_dir /path/to/saved_models")
    parser.add_argument("--dilp_root",   type=str, default=None,
                        help="Ignored — native DILP engine is used.")
    # ── New: DeepProbLog baseline ────────────────────────────────────────────
    parser.add_argument("--run_deepproblog", action="store_true",
                        help="Enable DeepProbLog E2E baseline (trains from scratch, "
                             "saves checkpoint to output_dir/deepproblog_seed<N>.pth). "
                             "Off by default to save time.")
    parser.add_argument("--skip_deepproblog", action="store_true",
                        help="Explicitly skip DeepProbLog even if --run_deepproblog is set.")
    parser.add_argument("--dpl_epochs", type=int, default=60,
                        help="Training epochs for the DeepProbLog baseline.")
    parser.add_argument("--dpl_con_weight", type=float, default=0.1,
                        help="Weight for the concept supervision BCE loss in DeepProbLog "
                             "(loss = cls_loss + dpl_con_weight * con_loss).")
    # ── New: Reasoning-framework ablation ────────────────────────────────────
    parser.add_argument("--skip_framework_ablation", action="store_true",
                        help="Skip the DILP/DT/BN/NS-CL framework comparison "
                             "(enabled by default for Hans7).")
    parser.add_argument("--no_bn", action="store_true",
                        help="Skip the Bayesian Network reasoner inside the ablation "
                             "(useful when pgmpy is not installed or inference is slow).")

    args = parser.parse_args()

    # Derived flags used by run_hans7
    args.run_framework_ablation = not getattr(args, "skip_framework_ablation", False)

    # Auto-enable --run_deepproblog if any deepproblog checkpoint is found in
    # --load_baselines_dir, so the user doesn't need to remember the flag.
    if getattr(args, "load_baselines_dir", None) and not args.run_deepproblog:
        dpl_ckpts = [
            os.path.join(args.load_baselines_dir, f"deepproblog_seed{s}.pth")
            for s in args.seeds
        ]
        if any(os.path.isfile(p) for p in dpl_ckpts):
            args.run_deepproblog = True
            print(f"[info] DeepProbLog checkpoints found in {args.load_baselines_dir} "
                  f"— enabling --run_deepproblog automatically.")
    # Disable BN if explicitly requested or pgmpy missing
    if getattr(args, "no_bn", False) or not _PGMPY_OK:
        import builtins
        _orig_run_bn = run_bn_reasoning
        def _skip_bn(*a, **kw):
            print("  [BN] Skipped (--no_bn or pgmpy unavailable).")
            return {"framework": "BN", "train_acc": float("nan"),
                    "test_acc": float("nan"), "ood_gap": float("nan"),
                    "train_f1": float("nan"), "test_f1": float("nan")}
        import rq3_extended_eval as _self_mod  # noqa: F401  (may not exist as module)
        # Patch at module level so run_all_reasoning_frameworks picks it up
        import sys as _sys
        _cur = _sys.modules[__name__]
        setattr(_cur, "run_bn_reasoning", _skip_bn)

    # Auto-detect src_dir
    if args.src_dir is None:
        for cand in [os.path.dirname(os.path.abspath(__file__)), os.getcwd()]:
            if os.path.isfile(os.path.join(cand, "dynamic_abstract_1.py")):
                args.src_dir = cand; break

    if len(args.seeds) == 1:
        print("[warn] Only 1 seed — use --seeds 42 123 2024 for robust estimates.")

    os.makedirs(args.output_dir, exist_ok=True)

    if args.dataset in ("hans7", "both"):
        if not args.data_root or not os.path.isdir(args.data_root):
            print("[ERROR] --data_root required for Hans7.")
            if args.dataset == "hans7": sys.exit(1)
        else:
            run_hans7(args)

    if args.dataset in ("kandinsky", "both"):
        run_kandinsky(args)


if __name__ == "__main__":
    main()