#!/usr/bin/env python3
"""
==============================================================================
evaluate_ham_predicates.py  –  HAM10000 OCB Predicate Evaluation Pipeline
==============================================================================

Full pipeline: discover trained HAM10000 OCB checkpoints → extract predicates
→ compute concept accuracy vs GT → evaluate 3 synthetic clinical rules using
DILP, Decision Tree, Bayesian Network, and NS-CL → aggregate statistics with
std-dev (pooled across gamma & rung) → publication-quality plots.

HAM10000 Concept Layout  (15-dim, mirroring CLEVR schema)
----------------------------------------------------------
  size     cols 0-1   ← sex           [male, female]
  shape    cols 2-4   ← dx_type       [histo, consensus, confocal]
  color    cols 5-12  ← diagnosis     [akiec, bcc, bkl, df, mel, nv, vasc, pad]
  material cols 13-14 ← localization  [body, limb]

3 HAM Clinical Rules  (Simple / Disjunctive / Conjunctive)
-----------------------------------------------------------
  R1 – is_malignant   (Simple)      : dx ∈ {mel, bcc, akiec}
  R2 – is_mel_or_bcc  (Disjunctive) : dx ∈ {mel, bcc}
  R3 – mel_on_back    (Conjunctive) : dx == mel AND localization is back/trunk

Pooling & Std-Dev
-----------------
  Gamma and rung do not independently explain performance variation in the
  sweep (all runs with the same backbone+supervision have identical best_f1).
  Therefore we treat all (rung, gamma, seed) combinations sharing the same
  (backbone, label_ratio) as independent samples and compute mean ± std over
  that group. This gives error bars for every (backbone, supervision) cell.

Usage
-----
  python evaluate_ham_predicates.py \\
    --ham_runs     /home/Data/Unified_latent/MORE\\ BASELINES/scripts/ham_runs \\
    --metadata_csv /data/HAM10000_metadata.csv \\
    --image_dirs   /data/HAM10000_images_part_1 /data/HAM10000_images_part_2 \\
    --src_dir      /path/to/scripts    # directory with dynamic_abstract_1.py \\
    --output_dir   ./ham_eval_results  \\
    --device       cuda

Optional flags
    --supervisions 0.01 0.05 0.15   # filter (default: all found)
    --backbones    cnn dino          # filter (default: all found)
    --batch_size   32
    --n_eval_images 0               # 0 = use all val images
    --seed 42

==============================================================================
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import random
import sys
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# ── Optional imports ──────────────────────────────────────────────────────────
try:
    from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                                  classification_report)
    from sklearn.tree import DecisionTreeClassifier, export_text
    from sklearn.naive_bayes import GaussianNB
    from sklearn.model_selection import train_test_split
    _SKLEARN_OK = True
except ImportError:
    _SKLEARN_OK = False
    warnings.warn("scikit-learn not found; DT/BN/NS-CL will be skipped.")

try:
    from scipy.optimize import linear_sum_assignment
    _SCIPY_OK = True
except ImportError:
    _SCIPY_OK = False

# ── Project import guard ──────────────────────────────────────────────────────
_DA1_IMPORTED   = False
DynamicOCB_SlotVAE = None

# ==============================================================================
#  HAM10000 CLINICAL CONCEPT MAP
# ==============================================================================

HAM_DIAGNOSES    = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
HAM_DXTYPES      = ["histo", "consensus", "confocal"]
HAM_SEX          = ["male", "female"]
HAM_LOC_BINARY   = ["body", "limb"]   # binarised localisation

# 15-dim concept vector: 2+3+8+2 = 15
HAM_CONCEPT_NAMES: Dict[str, List[str]] = {
    "size":     ["male", "female"],                                           # 0-1
    "shape":    ["histo", "consensus", "confocal"],                           # 2-4
    "color":    ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc", "pad"],   # 5-12
    "material": ["body", "limb"],                                             # 13-14
}

HAM_FLAT_NAMES: List[str] = [
    f"{c}_{v}" for c, vs in HAM_CONCEPT_NAMES.items() for v in vs
]  # 15 elements

HAM_CONCEPT_SLICES: Dict[str, slice] = {}
_idx = 0
for _c, _vs in HAM_CONCEPT_NAMES.items():
    HAM_CONCEPT_SLICES[_c] = slice(_idx, _idx + len(_vs))
    _idx += len(_vs)

assert len(HAM_FLAT_NAMES) == 15, f"Expected 15 concept dims, got {len(HAM_FLAT_NAMES)}"


def _ham_col(name: str) -> int:
    """Return column index for a HAM flat concept name (e.g. 'color_mel')."""
    return HAM_FLAT_NAMES.index(name)


# ==============================================================================
#  3 HAM CLINICAL RULES  (Simple / Disjunctive / Conjunctive)
# ==============================================================================
#
#  R1 – is_malignant   (Simple)      : dx ∈ {mel, bcc, akiec}
#  R2 – is_mel_or_bcc  (Disjunctive) : dx ∈ {mel, bcc}
#  R3 – mel_on_back    (Conjunctive) : dx == mel  AND  localization is back/trunk
#
#  Notes
#  -----
#  * Malignant set follows standard dermatology convention: melanoma (mel),
#    basal cell carcinoma (bcc), and actinic keratosis / Bowen (akiec).
#  * R3 uses "back" → the predicate slot is `material_body`, because the
#    binarised localisation collapses back/trunk/chest into `body` (col 13).
#    Ground truth still uses the raw HAM10000 `localization` string and a
#    stricter check (back/trunk/chest only, excluding face/neck).
#
# ==============================================================================

# Diagnoses considered malignant/pre-malignant in dermatology
HAM_MALIGNANT = {"mel", "bcc", "akiec"}

# Localisation strings that count as "back" (trunk region) in HAM10000
HAM_BACK_TOKENS = ("back", "trunk", "chest", "abdomen")


def _is_limb(loc: str) -> bool:
    """Return True if localization string denotes a limb."""
    return any(k in str(loc).lower() for k in ["extremity", "foot", "hand"])


def _is_back(loc: str) -> bool:
    """Return True if localization string denotes the back / trunk region."""
    return any(k in str(loc).lower() for k in HAM_BACK_TOKENS)


HAM_RULES: List[Dict] = [
    # ── Rule R1 (Simple): is_malignant ───────────────────────────────────────
    {
        "id":   "R1",
        "name": "is_malignant",
        "kind": "simple",
        "description": (
            "Lesion is malignant or pre-malignant "
            "(diagnosis ∈ {melanoma, BCC, actinic keratosis})"
        ),
        "positive_condition": lambda row: (
            str(row.get("dx", "")) in HAM_MALIGNANT
        ),
        "prolog": (
            "malignant(I) :- color(I, mel_color). "
            "malignant(I) :- color(I, bcc_color). "
            "malignant(I) :- color(I, akiec_color)."
        ),
        # All three malignant atoms in OR; no other concept involved.
        "predicate_atoms":  ["color_mel", "color_bcc", "color_akiec"],
        "dilp_color_set":   ["color_mel", "color_bcc", "color_akiec"],
        "dilp_other_atoms": [],
    },

    # ── Rule R2 (Disjunctive): is_mel_or_bcc ─────────────────────────────────
    {
        "id":   "R2",
        "name": "is_mel_or_bcc",
        "kind": "disjunctive",
        "description": "Lesion is melanoma OR basal cell carcinoma",
        "positive_condition": lambda row: (
            str(row.get("dx", "")) in {"mel", "bcc"}
        ),
        "prolog": (
            "mel_or_bcc(I) :- color(I, mel_color). "
            "mel_or_bcc(I) :- color(I, bcc_color)."
        ),
        "predicate_atoms":  ["color_mel", "color_bcc"],
        "dilp_color_set":   ["color_mel", "color_bcc"],
        "dilp_other_atoms": [],
    },

    # ── Rule R3 (Conjunctive): mel_on_back ───────────────────────────────────
    {
        "id":   "R3",
        "name": "mel_on_back",
        "kind": "conjunctive",
        "description": (
            "Lesion is melanoma AND located on the back / trunk "
            "(diagnosis × localisation conjunction)"
        ),
        "positive_condition": lambda row: (
            str(row.get("dx", "")) == "mel"
            and _is_back(row.get("localization", ""))
        ),
        "prolog": (
            "mel_on_back(I) :- color(I, mel_color), material(I, body)."
        ),
        # `material_body` is the binarised slot that covers back/trunk/chest.
        "predicate_atoms":  ["color_mel", "material_body"],
        "dilp_color_set":   ["color_mel"],
        "dilp_other_atoms": ["material_body"],
    },
]


# ==============================================================================
#  CHECKPOINT DISCOVERY
# ==============================================================================

# Pattern: HAM_OCB_{backbone}_label{label_ratio}_{rung}_g{gamma}_s{seed}
_HAM_OCB_RE = re.compile(
    r"^HAM_OCB_(?P<bb>cnn|dino|resnet)"
    r"_label(?P<lr>\d+\.\d+)"
    r"_(?P<rung>R\d+)"
    r"_g(?P<gamma>\d+\.\d+)"
    r"_s(?P<seed>\d+)$"
)


def discover_ham_checkpoints(ham_runs_root: str) -> List[Dict]:
    """Walk ham_runs_root recursively and return all HAM OCB run metadata."""
    runs_root = str(ham_runs_root)
    if not os.path.isdir(runs_root):
        print(f"[WARN] ham_runs directory not found: {runs_root!r}")
        return []

    found = []
    seen  = set()

    for dirpath, dirnames, _files in os.walk(runs_root):
        for d in sorted(dirnames):
            m = _HAM_OCB_RE.match(d)
            if not m:
                continue
            full = os.path.join(dirpath, d)
            real = os.path.realpath(full)
            if real in seen:
                continue
            seen.add(real)

            ckpt = _latest_checkpoint(full)
            if ckpt is None:
                print(f"  [SKIP] No checkpoint in {d}")
                continue

            found.append({
                "run_dir":     full,
                "run_id":      d,
                "backbone":    m.group("bb"),
                "label_ratio": float(m.group("lr")),
                "rung":        m.group("rung"),
                "gamma":       float(m.group("gamma")),
                "seed":        int(m.group("seed")),
                "checkpoint":  ckpt,
                "dataset":     "HAM10000",
            })

    print(f"[discover] Found {len(found)} HAM OCB checkpoints under {runs_root}")
    by_bb = defaultdict(list)
    for r in found:
        by_bb[r["backbone"]].append(r["label_ratio"])
    for bb, lrs in sorted(by_bb.items()):
        lrs_u = sorted(set(lrs))
        print(f"   {bb:<10s}  {len(lrs)} runs  supervisions: {lrs_u}")
    return found


def _latest_checkpoint(run_dir: str) -> Optional[str]:
    """Return path to the highest-epoch checkpoint .pth in run_dir."""
    ckpts = []
    try:
        for fname in os.listdir(run_dir):
            m = re.match(r"checkpoint_epoch_(\d+)\.pth$", fname)
            if m:
                ckpts.append((int(m.group(1)), fname))
    except FileNotFoundError:
        return None
    if not ckpts:
        # Also look for a 'best_model.pth' or 'model_best.pth'
        for fname in os.listdir(run_dir):
            if fname.endswith(".pth"):
                return os.path.join(run_dir, fname)
        return None
    ckpts.sort()
    return os.path.join(run_dir, ckpts[-1][1])


# ==============================================================================
#  MODEL LOADING
# ==============================================================================

def _ensure_da1(src_dir: str):
    """Lazily import DynamicOCB_SlotVAE from dynamic_abstract_1.py."""
    global _DA1_IMPORTED, DynamicOCB_SlotVAE
    if _DA1_IMPORTED:
        return
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    try:
        from dynamic_abstract_1 import DynamicOCB_SlotVAE as _M, set_seed as _ss
        DynamicOCB_SlotVAE = _M
        _DA1_IMPORTED = True
    except ImportError as e:
        raise ImportError(
            f"Cannot import dynamic_abstract_1 from {src_dir!r}. "
            f"Pass --src_dir pointing to the directory with that file. "
            f"Original error: {e}"
        )


def load_ham_model(
    ckpt_info: Dict,
    device: torch.device,
    src_dir: str,
) -> torch.nn.Module:
    """Load a HAM10000 DynamicOCB_SlotVAE from a checkpoint dict.

    HAM always uses num_slots=1 (single lesion per image).
    """
    _ensure_da1(src_dir)
    ckpt_path = ckpt_info["checkpoint"]
    backbone  = ckpt_info["backbone"]

    ck = torch.load(ckpt_path, map_location=device, weights_only=False)

    state = ck.get("model_state_dict",
            ck.get("model_state",
            ck.get("state_dict", ck)))

    # ── Resolve decoder resolution ─────────────────────────────────────────
    dec_res = ck.get("decoder_resolution", None)
    if dec_res is None:
        pos_key = next((k for k in state if k.endswith("decoder.pos_grid")), None)
        if pos_key is not None:
            h, w = state[pos_key].shape[-2:]
            dec_res = (int(h), int(w))
    if dec_res is None:
        dec_res = (8, 8) if backbone == "cnn" else (28, 28)

    subspace_dims = ck.get("subspace_dims", None)

    model = DynamicOCB_SlotVAE(
        num_slots=1,           # HAM10000: single lesion per image
        backbone_type=backbone,
        initial_dims=subspace_dims,
        decoder_resolution=dec_res,
    )
    model.load_state_dict(state, strict=False)
    model.to(device)
    model.eval()
    return model


# ==============================================================================
#  HAM10000 VAL DATASET
# ==============================================================================

class HAM10000ValDataset(Dataset):
    """Minimal HAM10000 validation-set dataset for predicate extraction."""

    def __init__(
        self,
        metadata_csv: str,
        image_dirs: List[str],
        backbone: str,
        seed: int = 42,
        val_frac: float = 0.10,
        test_frac: float = 0.10,
        n_max: int = 0,
    ):
        import pandas as pd

        sz = (64, 64) if backbone == "cnn" else (224, 224)
        self.transform = transforms.Compose([
            transforms.Resize(sz),
            transforms.ToTensor(),
            transforms.Normalize([0.5] * 3, [0.5] * 3),
        ])

        meta = pd.read_csv(metadata_csv)
        meta["age"] = pd.to_numeric(meta["age"], errors="coerce").fillna(50.0)
        meta["sex"] = meta["sex"].fillna("unknown")
        meta["localization"] = meta["localization"].fillna("unknown")

        # Build image index
        path_idx: Dict[str, str] = {}
        for d in image_dirs:
            for fname in os.listdir(d):
                base = os.path.splitext(fname)[0]
                path_idx[base] = os.path.join(d, fname)

        meta["_path"] = meta["image_id"].map(path_idx)
        meta = meta.dropna(subset=["_path"]).reset_index(drop=True)

        # Reproducible split
        rng  = random.Random(seed)
        idx  = list(range(len(meta)))
        rng.shuffle(idx)
        n_test = max(1, int(test_frac * len(idx)))
        n_val  = max(1, int(val_frac  * len(idx)))
        val_idx = idx[n_test: n_test + n_val]
        if n_max > 0:
            val_idx = val_idx[:n_max]

        self.meta = meta.iloc[val_idx].reset_index(drop=True)

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, i):
        from PIL import Image as PIL_Image
        row   = self.meta.iloc[i]
        image = PIL_Image.open(str(row["_path"])).convert("RGB")
        return self.transform(image), dict(row)


def ham_val_collate(batch):
    imgs  = torch.stack([b[0] for b in batch])
    metas = [b[1] for b in batch]
    return imgs, metas


# ==============================================================================
#  PREDICATE EXTRACTION  (HAM-specific, K=1)
# ==============================================================================

@torch.no_grad()
def extract_ham_predicates(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[Dict[str, np.ndarray], List[Dict]]:
    """Run model over the val set and return predicate bundle + metadata rows.

    Returns
    -------
    predicates : dict with keys:
        'soft_probs'  (N, 1, 15)  per-concept softmax probabilities
        'hard_labels' (N, 1, 15)  argmax one-hot per concept
        'presence'    (N, 1)      slot presence probability
        'coords'      (N, 1, 2)   predicted coordinates
        'scene_vec'   (N, 15)     presence-weighted scene-level vector
    meta_rows : list of N metadata row dicts
    """
    model.eval()
    all_soft, all_hard, all_pres, all_coords = [], [], [], []
    all_meta: List[Dict] = []

    for imgs, metas in loader:
        imgs = imgs.to(device)
        B    = imgs.shape[0]
        out  = model(imgs)

        # ── Per-concept soft probabilities ───────────────────────────────────
        pred_logits = out.get("pred_logits")
        if isinstance(pred_logits, dict):
            soft_parts = []
            for concept, sl in HAM_CONCEPT_SLICES.items():
                n_cls   = sl.stop - sl.start
                logits_c = pred_logits[concept]          # (B, 1, n_cls)
                probs_c  = F.softmax(logits_c, dim=-1)   # (B, 1, n_cls)
                # Pad to match the expected width in HAM_FLAT_NAMES
                exp_width = len(HAM_CONCEPT_NAMES[concept])
                if probs_c.shape[-1] < exp_width:
                    pad = torch.zeros(B, 1, exp_width - probs_c.shape[-1],
                                      device=device)
                    probs_c = torch.cat([probs_c, pad], dim=-1)
                soft_parts.append(probs_c[:, :, :exp_width])
            soft_probs = torch.cat(soft_parts, dim=-1).cpu().numpy()  # (B, 1, 15)
        else:
            # Flat fallback (baseline models)
            ft = (pred_logits if isinstance(pred_logits, torch.Tensor)
                  else out.get("logits", torch.zeros(B, 1, 15)))
            if ft.dim() == 2:
                ft = ft.unsqueeze(1)
            soft_parts = []
            for concept, sl in HAM_CONCEPT_SLICES.items():
                exp_w = len(HAM_CONCEPT_NAMES[concept])
                lc = ft[:, :, sl.start:sl.stop]
                soft_parts.append(F.softmax(lc, dim=-1)[:, :, :exp_w])
            soft_probs = torch.cat(soft_parts, dim=-1).cpu().numpy()

        # ── Presence ─────────────────────────────────────────────────────────
        pres_t = None
        for pk in ("pred_presence_logits", "presence_logits", "presence"):
            _t = out.get(pk)
            if _t is not None:
                pres_t = _t; break
        if pres_t is None:
            pres_t = torch.ones(B, 1, device=device)
        if "logit" in (pk if pres_t is not None else ""):
            pres_np = torch.sigmoid(pres_t).cpu().numpy()
        else:
            pres_np = pres_t.float().cpu().numpy()
        if pres_np.ndim == 1:
            pres_np = pres_np[:, np.newaxis]
        pres_np = np.clip(pres_np, 0.0, 1.0)

        # ── Coordinates ──────────────────────────────────────────────────────
        coord_t = None
        for ck in ("pred_coords", "pred_xy", "coords", "slot_coords"):
            _t = out.get(ck)
            if _t is not None:
                coord_t = _t; break
        if coord_t is None:
            coord_t = torch.zeros(B, 1, 2, device=device)
        coords_np = coord_t.cpu().numpy()
        if coords_np.ndim == 2:
            coords_np = coords_np[:, np.newaxis, :]

        # ── Hard labels ───────────────────────────────────────────────────────
        hard_parts = []
        if isinstance(pred_logits, dict):
            for concept, sl in HAM_CONCEPT_SLICES.items():
                exp_w = len(HAM_CONCEPT_NAMES[concept])
                lc = pred_logits[concept][:, :, :exp_w]
                one_hot = F.one_hot(lc.argmax(-1), exp_w).float()
                hard_parts.append(one_hot)
        else:
            for i_p, (concept, sl) in enumerate(HAM_CONCEPT_SLICES.items()):
                exp_w = len(HAM_CONCEPT_NAMES[concept])
                hard_parts.append(F.one_hot(
                    torch.tensor(soft_probs[:, :, sl.start:sl.stop].argmax(-1)),
                    exp_w).float())
        hard_labels = torch.cat(hard_parts, dim=-1).cpu().numpy()

        all_soft.append(soft_probs)
        all_hard.append(hard_labels)
        all_pres.append(pres_np)
        all_coords.append(coords_np)
        all_meta.extend(metas)

    if not all_soft:
        return {}, []

    soft_probs  = np.concatenate(all_soft,   axis=0)
    hard_labels = np.concatenate(all_hard,   axis=0)
    presence    = np.concatenate(all_pres,   axis=0)
    coords      = np.concatenate(all_coords, axis=0)

    # Presence-weighted max-pool (trivial for K=1)
    scene_vec = (soft_probs * presence[:, :, None]).max(axis=1)

    predicates = {
        "soft_probs":  soft_probs,
        "hard_labels": hard_labels,
        "presence":    presence,
        "coords":      coords,
        "scene_vec":   scene_vec,
    }
    return predicates, all_meta


# ==============================================================================
#  GT PREDICATE BUILDER FROM METADATA
# ==============================================================================

def build_gt_predicates_ham(meta_rows: List[Dict]) -> Dict[str, np.ndarray]:
    """Build perfect 15-dim predicate bundle from metadata row dicts.

    Uses the same 15-dim layout as the model's output so concept accuracy
    can be computed by direct column comparison.
    """
    N   = len(meta_rows)
    K   = 1
    D   = 15
    soft = np.zeros((N, K, D), dtype=np.float32)
    pres = np.zeros((N, K),    dtype=np.float32)
    crd  = np.zeros((N, K, 2), dtype=np.float32)

    for i, row in enumerate(meta_rows):
        pres[i, 0] = 1.0

        # size ← sex
        sex = str(row.get("sex", ""))
        if sex in HAM_SEX:
            soft[i, 0, HAM_SEX.index(sex)] = 1.0

        # shape ← dx_type (first 3 only)
        dxt = str(row.get("dx_type", ""))
        if dxt in HAM_DXTYPES:
            soft[i, 0, 2 + HAM_DXTYPES.index(dxt)] = 1.0

        # color ← diagnosis (7 classes, col 12 = pad)
        dx = str(row.get("dx", ""))
        if dx in HAM_DIAGNOSES:
            soft[i, 0, 5 + HAM_DIAGNOSES.index(dx)] = 1.0

        # material ← localisation binarised
        limb = 1 if _is_limb(row.get("localization", "")) else 0
        soft[i, 0, 13 + limb] = 1.0

    scene_vec = (soft * pres[:, :, None]).max(axis=1)
    return {"soft_probs": soft, "hard_labels": soft.copy(),
            "presence": pres, "coords": crd, "scene_vec": scene_vec}


# ==============================================================================
#  GT RULE LABELS FROM METADATA
# ==============================================================================

def build_gt_labels_ham(
    meta_rows: List[Dict],
    rules: List[Dict],
) -> Dict[str, List[int]]:
    """Return binary rule labels for each image."""
    labels: Dict[str, List[int]] = {r["id"]: [] for r in rules}
    for row in meta_rows:
        for rule in rules:
            cond = rule.get("positive_condition")
            labels[rule["id"]].append(int(cond(row)) if cond else 0)
    return labels


# ==============================================================================
#  CONCEPT ACCURACY
# ==============================================================================

def compute_concept_accuracy(
    predicates:  Dict[str, np.ndarray],
    gt_predicates: Dict[str, np.ndarray],
) -> Dict[str, float]:
    """Per-concept accuracy via argmax comparison.

    For HAM (K=1) there is no ambiguity in slot assignment, so we skip
    Hungarian matching and directly compare the single slot per image.
    """
    soft  = predicates["soft_probs"]       # (N, 1, 15)
    gt_sp = gt_predicates["soft_probs"]    # (N, 1, 15)
    N = min(len(soft), len(gt_sp))
    soft  = soft[:N,  0, :]    # (N, 15)
    gt_sp = gt_sp[:N, 0, :]    # (N, 15)

    metrics: Dict[str, float] = {}
    for concept, sl in HAM_CONCEPT_SLICES.items():
        pred_cls = soft[:,  sl].argmax(-1)   # (N,)
        gt_cls   = gt_sp[:, sl].argmax(-1)   # (N,)
        # Only count rows where GT has a valid one-hot (sum > 0)
        valid = gt_sp[:, sl].sum(-1) > 0
        if valid.sum() == 0:
            metrics[f"{concept}_accuracy"] = float("nan")
            continue
        metrics[f"{concept}_accuracy"] = float((pred_cls[valid] == gt_cls[valid]).mean())

    metrics["overall_accuracy"] = float(np.nanmean(
        [v for k, v in metrics.items() if k.endswith("_accuracy")]
    ))
    return metrics


# ==============================================================================
#  REASONING FRAMEWORK UTILITIES
# ==============================================================================

def _atoms_to_cols(atom_names: List[str]) -> List[int]:
    """Convert HAM flat atom names to 15-dim column indices (silently skip unknowns)."""
    cols = []
    for a in atom_names:
        try:
            cols.append(HAM_FLAT_NAMES.index(a))
        except ValueError:
            pass
    return cols


def _stratified_split(X, y, test_frac=0.2, seed=42):
    """Class-stratified 80/20 split."""
    try:
        return train_test_split(
            X, y, test_size=test_frac, random_state=seed,
            stratify=y if len(np.unique(y)) > 1 else None, shuffle=True)
    except Exception:
        n = len(y)
        return X[:int(0.8*n)], X[int(0.8*n):], y[:int(0.8*n)], y[int(0.8*n):]


# ── Framework 1: DILP ─────────────────────────────────────────────────────────

def _dilp_score_ham(
    predicates: Dict[str, np.ndarray],
    rule: Dict,
) -> np.ndarray:
    """Compute per-image soft DILP score for a HAM clinical rule.

    Since HAM has K=1 (single lesion), the score is a simple product of
    concept probabilities with a disjunction over the diagnosis (color) slot.

    score_i = max_{dx ∈ color_set}( P(color=dx)_i )
              × prod_{a ∈ other_atoms}( P(a)_i )
    """
    soft = predicates["soft_probs"][:, 0, :]   # (N, 15)

    # Disjunction over diagnosis (color slot)
    color_set   = rule.get("dilp_color_set", [])
    other_atoms = rule.get("dilp_other_atoms", [])

    if color_set:
        color_cols = _atoms_to_cols(color_set)
        if color_cols:
            disjunction = soft[:, color_cols].max(axis=1)  # (N,)
        else:
            disjunction = np.ones(len(soft), dtype=np.float32)
    else:
        disjunction = np.ones(len(soft), dtype=np.float32)

    conjunction = np.ones(len(soft), dtype=np.float32)
    for atom in other_atoms:
        try:
            col = HAM_FLAT_NAMES.index(atom)
            conjunction *= soft[:, col]
        except ValueError:
            pass

    return (disjunction * conjunction).astype(np.float32)


def run_dilp(
    predicates: Dict[str, np.ndarray],
    gt_labels:  Dict[str, List[int]],
    rules: List[Dict],
    seed: int = 42,
) -> Dict[str, Dict]:
    """Train-free DILP evaluator using soft Horn-clause scores."""
    if not _SKLEARN_OK:
        return {r["id"]: {"method": "DILP", "error": "sklearn missing"}
                for r in rules}

    N = predicates["soft_probs"].shape[0]
    results = {}

    for rule in rules:
        ys = np.array(gt_labels.get(rule["id"], []))
        if len(ys) != N or ys.sum() < 3:
            results[rule["id"]] = {
                "method": "DILP", "accuracy": float("nan"),
                "f1": float("nan"), "auc": float("nan"),
                "note": f"insufficient positives (found {int(ys.sum())})",
                "n_pos_total": int(ys.sum()), "N": N,
            }
            continue

        scores = _dilp_score_ham(predicates, rule)          # (N,)
        idx    = np.arange(N)
        tr_idx, te_idx = _stratified_split(idx, ys, seed=seed)[:2], \
                          _stratified_split(idx, ys, seed=seed)[2:]
        # Use sklearn for stratified split
        idx_tr, idx_te, y_tr, y_te = _stratified_split(idx, ys, seed=seed)
        scores_tr = scores[idx_tr]
        scores_te = scores[idx_te]

        # Calibrate threshold on training split
        if len(np.unique(y_tr)) > 1:
            cands = np.linspace(0.05, 0.95, 19)
            best_thr, best_f1_tr = 0.5, -1.0
            for t in cands:
                p = (scores_tr > t).astype(int)
                ft = f1_score(y_tr, p, zero_division=0)
                if ft > best_f1_tr:
                    best_f1_tr, best_thr = ft, float(t)
        else:
            best_thr = 0.5

        preds = (scores_te > best_thr).astype(int)
        acc   = float(accuracy_score(y_te, preds))
        f1    = float(f1_score(y_te, preds, zero_division=0))
        try:
            auc = float(roc_auc_score(y_te, scores_te)) \
                if len(np.unique(y_te)) > 1 else float("nan")
        except Exception:
            auc = float("nan")

        results[rule["id"]] = {
            "method":     "DILP",
            "accuracy":   acc,
            "f1":         f1,
            "auc":        auc,
            "threshold":  float(best_thr),
            "n_train":    int(len(idx_tr)),
            "n_test":     int(len(idx_te)),
            "n_pos_test": int(y_te.sum()),
        }
    return results


# ── Framework 2: Decision Tree ────────────────────────────────────────────────

def run_decision_tree(
    predicates: Dict[str, np.ndarray],
    gt_labels:  Dict[str, List[int]],
    rules: List[Dict],
    max_depth: int = 5,
    seed: int = 42,
) -> Dict[str, Dict]:
    if not _SKLEARN_OK:
        return {r["id"]: {"method": "DT", "error": "sklearn missing"}
                for r in rules}

    scene_vecs = predicates["scene_vec"]  # (N, 15)
    results = {}

    for rule in rules:
        ys = np.array(gt_labels.get(rule["id"], []))
        if len(ys) != len(scene_vecs):
            results[rule["id"]] = {"method": "DT", "error": "length mismatch"}
            continue
        if ys.sum() < 3:
            results[rule["id"]] = {
                "method": "DT", "accuracy": float("nan"),
                "note": f"insufficient positives ({int(ys.sum())})"}
            continue

        X_tr, X_te, y_tr, y_te = _stratified_split(scene_vecs, ys, seed=seed)

        clf = DecisionTreeClassifier(
            max_depth=max_depth, min_samples_leaf=3,
            class_weight="balanced", random_state=seed)
        clf.fit(X_tr, y_tr)
        preds = clf.predict(X_te)
        acc   = float(accuracy_score(y_te, preds))
        f1    = float(f1_score(y_te, preds, zero_division=0))

        atom_cols = _atoms_to_cols(rule.get("predicate_atoms", []))
        rule_imp  = float(clf.feature_importances_[atom_cols].sum()) \
                    if atom_cols else float("nan")
        try:
            auc = float(roc_auc_score(y_te, clf.predict_proba(X_te)[:, 1]))
        except Exception:
            auc = float("nan")

        rule_text = export_text(clf, feature_names=HAM_FLAT_NAMES,
                                max_depth=max_depth)

        results[rule["id"]] = {
            "method":                 "DT",
            "accuracy":               acc,
            "f1":                     f1,
            "auc":                    auc,
            "rule_feature_importance": rule_imp,
            "rule_text_excerpt":      rule_text[:600],
            "n_train":                int(len(X_tr)),
            "n_test":                 int(len(X_te)),
            "n_pos_test":             int(y_te.sum()),
        }
    return results


# ── Framework 3: Bayesian Network (GaussianNB) ────────────────────────────────

def run_bayesian_network(
    predicates: Dict[str, np.ndarray],
    gt_labels:  Dict[str, List[int]],
    rules: List[Dict],
    seed: int = 42,
) -> Dict[str, Dict]:
    if not _SKLEARN_OK:
        return {r["id"]: {"method": "BN", "error": "sklearn missing"}
                for r in rules}

    scene_vecs = predicates["scene_vec"]  # (N, 15)
    results = {}

    for rule in rules:
        ys = np.array(gt_labels.get(rule["id"], []))
        if len(ys) != len(scene_vecs):
            results[rule["id"]] = {"method": "BN", "error": "length mismatch"}
            continue
        if ys.sum() < 5:
            results[rule["id"]] = {
                "method": "BN", "accuracy": float("nan"),
                "note": f"insufficient positives ({int(ys.sum())})"}
            continue

        atom_cols  = _atoms_to_cols(rule.get("predicate_atoms", []))
        feat_cols  = atom_cols if atom_cols else list(range(15))
        feat_names = [HAM_FLAT_NAMES[i] for i in feat_cols]
        X = scene_vecs[:, feat_cols].astype(np.float32)

        X_tr, X_te, y_tr, y_te = _stratified_split(X, ys, seed=seed)
        if len(np.unique(y_tr)) < 2:
            results[rule["id"]] = {
                "method": "BN", "accuracy": float("nan"),
                "note": "single class in train split"}
            continue

        clf = GaussianNB(var_smoothing=1e-6)
        clf.fit(X_tr, y_tr)
        preds = clf.predict(X_te)
        acc   = float(accuracy_score(y_te, preds))
        f1    = float(f1_score(y_te, preds, zero_division=0))
        try:
            auc = float(roc_auc_score(y_te, clf.predict_proba(X_te)[:, 1]))
        except Exception:
            auc = float("nan")

        results[rule["id"]] = {
            "method":     "BN",
            "accuracy":   acc,
            "f1":         f1,
            "auc":        auc,
            "n_train":    int(len(X_tr)),
            "n_test":     int(len(X_te)),
            "n_pos_test": int(y_te.sum()),
            "feature_atoms": feat_names,
        }
    return results


# ── Framework 4: NS-CL ────────────────────────────────────────────────────────

class _NSCLModule(torch.nn.Module):
    def __init__(self, n_concepts: int = 15, hidden: int = 32):
        super().__init__()
        self.proj = torch.nn.Linear(n_concepts, hidden)
        self.cls  = torch.nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cls(F.relu(self.proj(x))).squeeze(-1)


def run_nscl(
    predicates: Dict[str, np.ndarray],
    gt_labels:  Dict[str, List[int]],
    rules: List[Dict],
    device: torch.device,
    epochs: int = 150,
    lr: float = 3e-3,
    seed: int = 42,
) -> Dict[str, Dict]:
    if not _SKLEARN_OK:
        return {r["id"]: {"method": "NS-CL", "error": "sklearn missing"}
                for r in rules}

    torch.manual_seed(seed)
    scene_vecs = predicates["scene_vec"]
    results = {}

    for rule in rules:
        ys = np.array(gt_labels.get(rule["id"], []))
        if len(ys) != len(scene_vecs) or ys.sum() < 5:
            results[rule["id"]] = {
                "method": "NS-CL", "accuracy": float("nan"),
                "note": f"insufficient positives ({int(ys.sum())})"}
            continue

        X_tr_np, X_te_np, y_tr_np, y_te_np = _stratified_split(
            scene_vecs, ys, seed=seed)
        X_tr = torch.tensor(X_tr_np, dtype=torch.float32).to(device)
        X_te = torch.tensor(X_te_np, dtype=torch.float32).to(device)
        y_tr = torch.tensor(y_tr_np, dtype=torch.float32).to(device)

        model_ns = _NSCLModule(n_concepts=15, hidden=32).to(device)

        # Initialise towards rule-relevant atoms
        atom_cols = _atoms_to_cols(rule.get("predicate_atoms", []))
        if atom_cols:
            with torch.no_grad():
                init_w = torch.zeros(15)
                for c in atom_cols:
                    init_w[c] = 1.0
                model_ns.proj.weight.data[0].copy_(init_w)

        opt   = torch.optim.AdamW(model_ns.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        n_pos = (y_tr == 1).sum().float().clamp(min=1)
        n_neg = (y_tr == 0).sum().float()
        pw    = (n_neg / n_pos).clamp(max=10.0)

        for ep in range(epochs):
            model_ns.train()
            logits = model_ns(X_tr)
            loss   = F.binary_cross_entropy_with_logits(logits, y_tr, pos_weight=pw)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()

        model_ns.eval()
        with torch.no_grad():
            probs = torch.sigmoid(model_ns(X_te)).cpu().numpy()
        preds = (probs > 0.5).astype(int)
        acc   = float(accuracy_score(y_te_np, preds))
        f1    = float(f1_score(y_te_np, preds, zero_division=0))
        try:
            auc = float(roc_auc_score(y_te_np, probs))
        except Exception:
            auc = float("nan")

        results[rule["id"]] = {
            "method":     "NS-CL",
            "accuracy":   acc,
            "f1":         f1,
            "auc":        auc,
            "n_train":    int(len(X_tr_np)),
            "n_test":     int(len(X_te_np)),
            "n_pos_test": int(y_te_np.sum()),
        }
    return results


# ==============================================================================
#  PER-CHECKPOINT EVALUATION DRIVER
# ==============================================================================

def evaluate_checkpoint(
    ckpt_info: Dict,
    meta_rows: List[Dict],
    gt_preds:  Dict[str, np.ndarray],
    gt_labels: Dict[str, List[int]],
    device:    torch.device,
    src_dir:   str,
    args,
) -> Optional[Dict]:
    """Load one checkpoint, extract predicates, run all frameworks.

    Returns a result dict or None on failure.
    """
    run_id = ckpt_info["run_id"]
    bb     = ckpt_info["backbone"]
    sup    = ckpt_info["label_ratio"]
    print(f"  → {run_id}")

    try:
        model = load_ham_model(ckpt_info, device, src_dir)
    except Exception as e:
        print(f"    [ERROR loading model] {e}")
        return None

    # Build val loader with backbone-appropriate transforms
    try:
        loader = _build_val_loader(
            args.metadata_csv, args.image_dirs, bb,
            seed=42, n_max=args.n_eval_images, batch_size=args.batch_size)
    except Exception as e:
        print(f"    [ERROR building loader] {e}")
        return None

    try:
        predicates, eval_meta = extract_ham_predicates(model, loader, device)
    except Exception as e:
        print(f"    [ERROR extracting predicates] {e}")
        return None

    if not predicates or len(eval_meta) == 0:
        print(f"    [SKIP] Empty predicate extraction")
        return None

    # Rebuild GT for the specific rows returned by this loader
    gt_preds_run  = build_gt_predicates_ham(eval_meta)
    gt_labels_run = build_gt_labels_ham(eval_meta, HAM_RULES)

    # ── Concept accuracy ──────────────────────────────────────────────────────
    concept_acc = compute_concept_accuracy(predicates, gt_preds_run)
    print(f"    concept_acc: " +
          " | ".join(f"{k.split('_')[0]}={v:.3f}"
                     for k, v in concept_acc.items() if v == v))

    # ── Reasoning frameworks ──────────────────────────────────────────────────
    seed = ckpt_info.get("seed", 42)
    fw_results = {
        "DILP":  run_dilp(predicates, gt_labels_run, HAM_RULES, seed=seed),
        "DT":    run_decision_tree(predicates, gt_labels_run, HAM_RULES, seed=seed),
        "BN":    run_bayesian_network(predicates, gt_labels_run, HAM_RULES, seed=seed),
        "NS-CL": run_nscl(predicates, gt_labels_run, HAM_RULES,
                           device=device, seed=seed),
    }

    # Print quick summary
    for fw, fw_res in fw_results.items():
        f1s = [f"{r.get('f1', float('nan')):.3f}" for r in fw_res.values()]
        print(f"    {fw:6s}  F1: {f1s}")

    return {
        "run_id":      run_id,
        "backbone":    bb,
        "label_ratio": sup,
        "rung":        ckpt_info.get("rung", "?"),
        "gamma":       ckpt_info.get("gamma", 0.0),
        "seed":        seed,
        "concept_accuracy": concept_acc,
        "framework_results": fw_results,
        "n_eval_images": len(eval_meta),
    }


def _build_val_loader(
    metadata_csv: str,
    image_dirs:   List[str],
    backbone:     str,
    seed:         int = 42,
    n_max:        int = 0,
    batch_size:   int = 32,
) -> DataLoader:
    ds = HAM10000ValDataset(
        metadata_csv=metadata_csv,
        image_dirs=image_dirs,
        backbone=backbone,
        seed=seed,
        n_max=n_max,
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=False,
                      num_workers=16, collate_fn=ham_val_collate,
                      pin_memory=True)


# ==============================================================================
#  AGGREGATION: mean ± std across (rung, gamma) per (backbone, supervision)
# ==============================================================================

def aggregate_results(all_results: List[Dict]) -> Dict:
    """Group by (backbone, label_ratio) and compute mean ± std.

    All (rung, gamma, seed) runs sharing the same (backbone, label_ratio)
    are treated as independent samples (gamma-invariance pooling).
    """
    groups: Dict[Tuple, List[Dict]] = defaultdict(list)
    for r in all_results:
        key = (r["backbone"], r["label_ratio"])
        groups[key].append(r)

    aggregated = {}
    for (bb, sup), runs in sorted(groups.items()):
        # ── Concept accuracy ──────────────────────────────────────────────
        concept_keys = list(runs[0]["concept_accuracy"].keys())
        ca_stats = {}
        for ck in concept_keys:
            vals = [r["concept_accuracy"].get(ck, float("nan")) for r in runs]
            vals = [v for v in vals if v == v]   # drop NaN
            ca_stats[ck] = {
                "mean": float(np.mean(vals)) if vals else float("nan"),
                "std":  float(np.std(vals))  if len(vals) > 1 else 0.0,
                "n":    len(vals),
            }

        # ── Framework F1 ─────────────────────────────────────────────────
        fw_stats: Dict[str, Dict[str, Dict]] = {}
        for fw in ["DILP", "DT", "BN", "NS-CL"]:
            fw_stats[fw] = {}
            for rule in HAM_RULES:
                rid  = rule["id"]
                f1s  = []
                accs = []
                aucs = []
                for r in runs:
                    fw_res = r["framework_results"].get(fw, {})
                    rule_res = fw_res.get(rid, {})
                    f1  = rule_res.get("f1",  float("nan"))
                    acc = rule_res.get("accuracy", float("nan"))
                    auc = rule_res.get("auc", float("nan"))
                    if f1 == f1:  f1s.append(f1)
                    if acc == acc: accs.append(acc)
                    if auc == auc: aucs.append(auc)
                fw_stats[fw][rid] = {
                    "f1_mean":  float(np.mean(f1s))  if f1s  else float("nan"),
                    "f1_std":   float(np.std(f1s))   if len(f1s)  > 1 else 0.0,
                    "acc_mean": float(np.mean(accs)) if accs else float("nan"),
                    "acc_std":  float(np.std(accs))  if len(accs) > 1 else 0.0,
                    "auc_mean": float(np.mean(aucs)) if aucs else float("nan"),
                    "n":        len(f1s),
                }

        aggregated[(bb, sup)] = {
            "backbone":         bb,
            "label_ratio":      sup,
            "n_runs":           len(runs),
            "concept_accuracy": ca_stats,
            "framework_results": fw_stats,
        }

    return aggregated


# ==============================================================================
#  PLOTTING
# ==============================================================================

CONCEPT_DISPLAY = {
    "size":     "Sex\n(size slot)",
    "shape":    "Dx-Type\n(shape slot)",
    "color":    "Diagnosis\n(color slot)",
    "material": "Localization\n(material slot)",
    "overall":  "Overall",
}
CONCEPT_KEYS = ["size", "shape", "color", "material", "overall"]
BACKBONE_COLORS = {"cnn": "#4C72B0", "dino": "#DD8452", "resnet": "#55A868"}
FW_COLORS = {"DILP": "#4C72B0", "DT": "#DD8452", "BN": "#55A868", "NS-CL": "#C44E52"}
SUPERVISION_LABELS = {0.01: "1% sup", 0.05: "5% sup", 0.15: "15% sup"}


def _safe(v):
    return v if v == v else 0.0


# ── Plot 1: Concept accuracy vs supervision, per backbone ─────────────────────

def plot_concept_accuracy_vs_supervision(
    aggregated: Dict,
    output_path: str,
):
    """Line plot: concept accuracy × supervision, one line per backbone."""
    backbones = sorted({k[0] for k in aggregated})
    sups      = sorted({k[1] for k in aggregated})
    concepts  = ["size", "shape", "color", "material", "overall"]

    n_cols = len(concepts)
    fig, axes = plt.subplots(1, n_cols, figsize=(4 * n_cols, 4.5), sharey=False)
    fig.suptitle("HAM10000 OCB: Concept Accuracy vs Supervision Level",
                 fontsize=13, fontweight="bold", y=1.02)

    for ax, concept in zip(axes, concepts):
        key = f"{concept}_accuracy"
        for bb in backbones:
            means, stds, xs = [], [], []
            for sup in sups:
                agg = aggregated.get((bb, sup))
                if agg is None:
                    continue
                stat = agg["concept_accuracy"].get(key, {})
                means.append(_safe(stat.get("mean", float("nan"))))
                stds.append(_safe(stat.get("std", 0.0)))
                xs.append(sup * 100)  # percentage label

            if not xs:
                continue
            color = BACKBONE_COLORS.get(bb, "gray")
            ax.errorbar(xs, means, yerr=stds, marker="o", linewidth=2,
                        capsize=4, label=bb.upper(), color=color)

        ax.set_title(CONCEPT_DISPLAY.get(concept, concept), fontsize=10)
        ax.set_xlabel("Supervision (%)")
        ax.set_ylabel("Accuracy" if concept == concepts[0] else "")
        ax.set_xticks([s * 100 for s in sups])
        ax.set_xticklabels([f"{s:.0f}" for s in [s*100 for s in sups]])
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.3, linestyle="--")
        ax.legend(fontsize=8) if concept == concepts[0] else None

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[plot] concept_accuracy_vs_supervision → {output_path}")


# ── Plot 2: Concept accuracy heatmap (backbone × supervision) ─────────────────

def plot_concept_accuracy_heatmap(
    aggregated: Dict,
    output_path: str,
):
    """Heatmap grid: one subplot per concept, rows=supervision, cols=backbone."""
    backbones = sorted({k[0] for k in aggregated})
    sups      = sorted({k[1] for k in aggregated})
    concepts  = ["size", "shape", "color", "material", "overall"]

    n_c = len(concepts)
    fig, axes = plt.subplots(1, n_c, figsize=(3.5 * n_c, 3.5))
    fig.suptitle("HAM10000 OCB: Concept Accuracy Heatmap\n(rows=supervision, cols=backbone)",
                 fontsize=12, fontweight="bold")

    for ax, concept in zip(axes, concepts):
        key  = f"{concept}_accuracy"
        data = np.full((len(sups), len(backbones)), np.nan)
        for ri, sup in enumerate(sups):
            for ci, bb in enumerate(backbones):
                agg = aggregated.get((bb, sup))
                if agg is None:
                    continue
                stat = agg["concept_accuracy"].get(key, {})
                data[ri, ci] = _safe(stat.get("mean", float("nan")))

        sns.heatmap(data, annot=True, fmt=".2f", cmap="YlGnBu",
                    xticklabels=[b.upper() for b in backbones],
                    yticklabels=[f"{s:.0%}" for s in sups],
                    vmin=0, vmax=1, ax=ax,
                    annot_kws={"size": 9}, linewidths=0.5)
        ax.set_title(CONCEPT_DISPLAY.get(concept, concept), fontsize=10)
        ax.set_xlabel("Backbone")
        ax.set_ylabel("Supervision" if concept == concepts[0] else "")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[plot] concept_accuracy_heatmap → {output_path}")


# ── Plot 3: Rule F1 comparison across frameworks ──────────────────────────────

def plot_rule_framework_comparison(
    aggregated: Dict,
    output_path: str,
):
    """Grouped bar: for each (backbone, supervision), 4 bars (one per framework)
    grouped by rule, with error bars showing std across runs."""
    backbones = sorted({k[0] for k in aggregated})
    sups      = sorted({k[1] for k in aggregated})
    frameworks = ["DILP", "DT", "BN", "NS-CL"]
    rules      = HAM_RULES
    n_rules    = len(rules)

    # One figure per supervision level (3 total)
    for sup in sups:
        n_bb = len(backbones)
        fig, axes = plt.subplots(1, n_bb, figsize=(6 * n_bb, 5), sharey=True)
        if n_bb == 1:
            axes = [axes]
        fig.suptitle(f"Rule F1 by Reasoning Framework  —  supervision {sup:.0%}",
                     fontsize=12, fontweight="bold")

        for ax, bb in zip(axes, backbones):
            agg = aggregated.get((bb, sup))
            if agg is None:
                ax.set_visible(False)
                continue
            fw_res = agg["framework_results"]

            x          = np.arange(n_rules)
            bar_w      = 0.18
            fw_offsets = np.linspace(-(len(frameworks)-1)*bar_w/2,
                                      (len(frameworks)-1)*bar_w/2,
                                      len(frameworks))

            for fi, fw in enumerate(frameworks):
                means = [_safe(fw_res.get(fw, {}).get(r["id"], {}).get("f1_mean", 0))
                         for r in rules]
                stds  = [_safe(fw_res.get(fw, {}).get(r["id"], {}).get("f1_std", 0))
                         for r in rules]
                ax.bar(x + fw_offsets[fi], means, bar_w,
                       yerr=stds, capsize=3,
                       color=FW_COLORS[fw], label=fw, alpha=0.85,
                       error_kw={"elinewidth": 1.2})

            ax.set_title(f"{bb.upper()}", fontsize=11, fontweight="bold")
            ax.set_xticks(x)
            ax.set_xticklabels([r["id"] + "\n" + r["name"].replace("_", "\n")
                                 for r in rules], fontsize=8)
            ax.set_ylim(0, 1.05)
            ax.set_ylabel("F1 Score")
            ax.legend(fontsize=8)
            ax.grid(axis="y", alpha=0.3, linestyle="--")

        plt.tight_layout()
        path = output_path.replace(".png", f"_sup{sup:.3f}.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"[plot] rule_framework_comparison → {path}")


# ── Plot 4: F1 heatmap (backbone × supervision × framework) ──────────────────

def plot_f1_heatmap_per_rule(
    aggregated: Dict,
    output_path: str,
):
    """For each rule: heatmap of F1 scores with rows=(sup×fw) cols=backbone."""
    backbones  = sorted({k[0] for k in aggregated})
    sups       = sorted({k[1] for k in aggregated})
    frameworks = ["DILP", "DT", "BN", "NS-CL"]

    for rule in HAM_RULES:
        rid = rule["id"]

        # Build matrix: rows = (sup, fw) pairs, cols = backbones
        row_labels = [f"{fw}@{sup:.0%}" for sup in sups for fw in frameworks]
        data = np.full((len(row_labels), len(backbones)), np.nan)

        for ri, (sup, fw) in enumerate(
                [(s, f) for s in sups for f in frameworks]):
            for ci, bb in enumerate(backbones):
                agg = aggregated.get((bb, sup))
                if agg is None:
                    continue
                f1m = agg["framework_results"].get(fw, {}).get(rid, {}).get("f1_mean", float("nan"))
                data[ri, ci] = _safe(f1m)

        fig, ax = plt.subplots(figsize=(max(4, len(backbones)*2.5),
                                         max(5, len(row_labels)*0.5)))
        sns.heatmap(data, annot=True, fmt=".2f", cmap="RdYlGn",
                    xticklabels=[b.upper() for b in backbones],
                    yticklabels=row_labels,
                    vmin=0, vmax=1, ax=ax,
                    annot_kws={"size": 8}, linewidths=0.3)
        ax.set_title(f"Rule {rid}: {rule['name']}\nF1 Score (framework × supervision × backbone)",
                     fontsize=10, fontweight="bold")
        plt.tight_layout()
        path = output_path.replace(".png", f"_{rid}.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"[plot] f1_heatmap → {path}")


# ── Plot 5: Supervision scaling (F1 vs supervision per framework) ─────────────

def plot_f1_vs_supervision(
    aggregated: Dict,
    output_path: str,
):
    """Line plot: F1 vs supervision for each framework, per backbone × rule."""
    backbones  = sorted({k[0] for k in aggregated})
    sups       = sorted({k[1] for k in aggregated})
    frameworks = ["DILP", "DT", "BN", "NS-CL"]
    n_rules    = len(HAM_RULES)

    for bb in backbones:
        fig, axes = plt.subplots(1, n_rules, figsize=(5 * n_rules, 4.5),
                                  sharey=False)
        if n_rules == 1:
            axes = [axes]
        fig.suptitle(f"HAM OCB [{bb.upper()}]: Rule F1 vs Supervision",
                     fontsize=12, fontweight="bold")

        for ax, rule in zip(axes, HAM_RULES):
            rid = rule["id"]
            for fw in frameworks:
                means, errs, xs = [], [], []
                for sup in sups:
                    agg = aggregated.get((bb, sup))
                    if agg is None:
                        continue
                    stat = agg["framework_results"].get(fw, {}).get(rid, {})
                    means.append(_safe(stat.get("f1_mean", float("nan"))))
                    errs.append(_safe(stat.get("f1_std", 0.0)))
                    xs.append(sup * 100)
                if not xs:
                    continue
                ax.errorbar(xs, means, yerr=errs, marker="o", linewidth=2,
                            capsize=4, label=fw, color=FW_COLORS[fw])

            ax.set_title(f"{rid}: {rule['name'].replace('_', ' ')}", fontsize=9)
            ax.set_xlabel("Supervision (%)")
            ax.set_ylabel("F1 Score")
            ax.set_xticks([s * 100 for s in sups])
            ax.set_xticklabels([f"{s:.0f}" for s in [s*100 for s in sups]])
            ax.set_ylim(0, 1.05)
            ax.grid(alpha=0.3, linestyle="--")
            ax.legend(fontsize=8)

        plt.tight_layout()
        path = output_path.replace(".png", f"_{bb}.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"[plot] f1_vs_supervision → {path}")


# ── Plot 6: Combined backbone + framework comparison (paper table) ────────────

def plot_supervision_backbone_grid(
    aggregated: Dict,
    output_path: str,
):
    """3×3 grid: rows = backbone, cols = supervision, bars = frameworks per rule.
    This is the main 'paper figure' showing the full matrix."""
    backbones  = sorted({k[0] for k in aggregated})
    sups       = sorted({k[1] for k in aggregated})
    frameworks = ["DILP", "DT", "BN", "NS-CL"]
    n_rules    = len(HAM_RULES)
    rule_ids   = [r["id"] for r in HAM_RULES]

    n_rows = len(backbones)
    n_cols = len(sups)

    fig, axes = plt.subplots(n_rows, n_cols,
                              figsize=(5.5 * n_cols, 4.5 * n_rows),
                              sharey=True)
    if n_rows == 1:
        axes = axes[np.newaxis, :]
    if n_cols == 1:
        axes = axes[:, np.newaxis]

    fig.suptitle("HAM OCB Predicate → Rule F1  (backbone × supervision)",
                 fontsize=14, fontweight="bold", y=1.01)

    for ri, bb in enumerate(backbones):
        for ci, sup in enumerate(sups):
            ax  = axes[ri, ci]
            agg = aggregated.get((bb, sup))

            if agg is None:
                ax.text(0.5, 0.5, "No runs", ha="center", va="center",
                        transform=ax.transAxes, color="gray")
                ax.set_visible(True)
                continue

            fw_res = agg["framework_results"]
            x      = np.arange(n_rules)
            bar_w  = 0.18
            offsets = np.linspace(-(len(frameworks)-1)*bar_w/2,
                                    (len(frameworks)-1)*bar_w/2,
                                    len(frameworks))

            for fi, fw in enumerate(frameworks):
                means = [_safe(fw_res.get(fw, {}).get(rid, {}).get("f1_mean", 0))
                         for rid in rule_ids]
                stds  = [_safe(fw_res.get(fw, {}).get(rid, {}).get("f1_std", 0))
                         for rid in rule_ids]
                ax.bar(x + offsets[fi], means, bar_w,
                       yerr=stds, capsize=2.5,
                       color=FW_COLORS[fw], alpha=0.85, label=fw,
                       error_kw={"elinewidth": 1.0})

            ax.set_xlim(-0.5, n_rules - 0.5)
            ax.set_ylim(0, 1.05)
            ax.set_xticks(x)
            ax.set_xticklabels(rule_ids, fontsize=9)
            ax.grid(axis="y", alpha=0.3, linestyle="--")
            if ri == 0:
                ax.set_title(f"Supervision {sup:.0%}", fontsize=10, fontweight="bold")
            if ci == 0:
                ax.set_ylabel(f"{bb.upper()}\nF1 Score", fontsize=10)
            n_runs = agg["n_runs"]
            ax.text(0.98, 0.97, f"n={n_runs}", transform=ax.transAxes,
                    ha="right", va="top", fontsize=7, color="#555")

    # Legend
    handles = [plt.Rectangle((0,0), 1, 1, fc=FW_COLORS[fw]) for fw in frameworks]
    fig.legend(handles, frameworks, loc="lower center", ncol=len(frameworks),
               bbox_to_anchor=(0.5, -0.04), fontsize=10)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[plot] supervision_backbone_grid → {output_path}")


# ── Plot 7: Std-dev analysis ──────────────────────────────────────────────────

def plot_std_dev_analysis(
    aggregated: Dict,
    output_path: str,
):
    """Violin / box plots showing the spread (std) across gamma × rung runs."""
    backbones  = sorted({k[0] for k in aggregated})
    sups       = sorted({k[1] for k in aggregated})
    frameworks = ["DILP", "DT", "BN", "NS-CL"]

    # Collect per-rule F1 std dev per (bb, sup) cell
    sup_labels  = [f"{s:.0%}" for s in sups]
    data_matrix = {fw: {bb: [] for bb in backbones} for fw in frameworks}

    for (bb, sup), agg in aggregated.items():
        for fw in frameworks:
            for rule in HAM_RULES:
                std = _safe(
                    agg["framework_results"].get(fw, {})
                       .get(rule["id"], {}).get("f1_std", 0.0))
                data_matrix[fw][bb].append(std)

    fig, axes = plt.subplots(1, len(frameworks),
                              figsize=(4 * len(frameworks), 4.5), sharey=True)
    fig.suptitle("HAM OCB: F1 Std-Dev Across γ × Rung Runs",
                 fontsize=12, fontweight="bold")

    for ax, fw in zip(axes, frameworks):
        data = [data_matrix[fw][bb] for bb in backbones]
        bp = ax.boxplot(data, patch_artist=True,
                        boxprops=dict(linewidth=1.5),
                        medianprops=dict(color="black", linewidth=2))
        for patch, bb in zip(bp["boxes"], backbones):
            patch.set_facecolor(BACKBONE_COLORS.get(bb, "gray"))
            patch.set_alpha(0.7)

        ax.set_title(fw, fontsize=11, fontweight="bold")
        ax.set_xticks(range(1, len(backbones) + 1))
        ax.set_xticklabels([b.upper() for b in backbones])
        ax.set_ylabel("F1 Std Dev" if fw == frameworks[0] else "")
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[plot] std_dev_analysis → {output_path}")


# ==============================================================================
#  PER-CHECKPOINT PLOTS  (every model as a point — no aggregation)
# ==============================================================================
#
#  These plots use `all_results` directly so each trained checkpoint is one
#  point. Useful for inspecting variance across γ × rung × seed without the
#  averaging step.
#
# ==============================================================================

def plot_per_checkpoint_concept_accuracy(
    all_results: List[Dict],
    output_dir:  str,
):
    """One figure per concept showing every checkpoint as a scatter point.

    X-axis: supervision (%).  Y-axis: concept accuracy.
    Different markers/colours for backbone, mean line per backbone.
    """
    concepts = ["size", "shape", "color", "material", "overall"]
    backbones = sorted({r["backbone"] for r in all_results})

    for concept in concepts:
        fig, ax = plt.subplots(figsize=(8, 5.5))
        key = f"{concept}_accuracy"

        # Per-backbone scatter + mean line
        for bb in backbones:
            xs_pts, ys_pts = [], []
            sup_mean: Dict[float, List[float]] = defaultdict(list)
            for r in all_results:
                if r["backbone"] != bb:
                    continue
                acc = r["concept_accuracy"].get(key, float("nan"))
                if acc != acc:
                    continue
                sup = r["label_ratio"]
                xs_pts.append(sup * 100)
                ys_pts.append(acc)
                sup_mean[sup].append(acc)

            color = BACKBONE_COLORS.get(bb, "gray")
            if xs_pts:
                ax.scatter(xs_pts, ys_pts, s=42, alpha=0.55,
                           color=color, edgecolors="white", linewidths=0.6,
                           label=f"{bb.upper()} (n={len(xs_pts)})", zorder=3)
            # Mean line through per-supervision means
            if sup_mean:
                xs_line = sorted(sup_mean.keys())
                ys_line = [float(np.mean(sup_mean[s])) for s in xs_line]
                ax.plot([s*100 for s in xs_line], ys_line,
                        color=color, linewidth=2.2, linestyle="--", alpha=0.85,
                        marker="o", markersize=8, markerfacecolor="white",
                        markeredgewidth=2, zorder=4)

        ax.set_title(f"HAM10000 OCB — {CONCEPT_DISPLAY.get(concept, concept).replace(chr(10), ' ')}\n"
                     f"Concept accuracy per checkpoint",
                     fontsize=11, fontweight="bold")
        ax.set_xlabel("Supervision (%)", fontsize=10)
        ax.set_ylabel("Concept Accuracy", fontsize=10)
        ax.set_ylim(-0.02, 1.05)
        ax.grid(alpha=0.3, linestyle="--")
        ax.legend(fontsize=9, loc="best")
        plt.tight_layout()

        path = os.path.join(output_dir, f"per_ckpt_concept_acc_{concept}.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"[plot] per_ckpt_concept_acc_{concept} → {path}")


def plot_per_checkpoint_reasoning_accuracy(
    all_results: List[Dict],
    output_dir:  str,
    metric:      str = "f1",   # "f1" | "accuracy" | "auc"
):
    """One figure per (framework × rule) showing every checkpoint as a point.

    X-axis: supervision (%).  Y-axis: rule metric (F1 by default).
    Different colours for backbones.
    """
    frameworks = ["DILP", "DT", "BN", "NS-CL"]
    backbones  = sorted({r["backbone"] for r in all_results})

    metric_label = {"f1": "F1 Score", "accuracy": "Accuracy", "auc": "ROC-AUC"}.get(
        metric, metric.upper())

    for fw in frameworks:
        for rule in HAM_RULES:
            rid  = rule["id"]
            name = rule["name"]
            fig, ax = plt.subplots(figsize=(8, 5.5))

            for bb in backbones:
                xs_pts, ys_pts = [], []
                sup_mean: Dict[float, List[float]] = defaultdict(list)
                for r in all_results:
                    if r["backbone"] != bb:
                        continue
                    rr = r["framework_results"].get(fw, {}).get(rid, {})
                    v  = rr.get(metric, float("nan"))
                    if v != v:
                        continue
                    sup = r["label_ratio"]
                    xs_pts.append(sup * 100)
                    ys_pts.append(v)
                    sup_mean[sup].append(v)

                color = BACKBONE_COLORS.get(bb, "gray")
                if xs_pts:
                    ax.scatter(xs_pts, ys_pts, s=42, alpha=0.55,
                               color=color, edgecolors="white", linewidths=0.6,
                               label=f"{bb.upper()} (n={len(xs_pts)})", zorder=3)
                if sup_mean:
                    xs_line = sorted(sup_mean.keys())
                    ys_line = [float(np.mean(sup_mean[s])) for s in xs_line]
                    ax.plot([s*100 for s in xs_line], ys_line,
                            color=color, linewidth=2.2, linestyle="--", alpha=0.85,
                            marker="o", markersize=8, markerfacecolor="white",
                            markeredgewidth=2, zorder=4)

            kind = rule.get("kind", "").capitalize()
            ax.set_title(f"HAM10000 — {fw}  |  {rid}: {name.replace('_', ' ')}  "
                         f"({kind})\nReasoning {metric_label} per checkpoint",
                         fontsize=10.5, fontweight="bold")
            ax.set_xlabel("Supervision (%)", fontsize=10)
            ax.set_ylabel(metric_label, fontsize=10)
            ax.set_ylim(-0.02, 1.05)
            ax.grid(alpha=0.3, linestyle="--")
            ax.legend(fontsize=9, loc="best")
            plt.tight_layout()

            path = os.path.join(
                output_dir,
                f"per_ckpt_{metric}_{fw.replace('-', '')}_{rid}_{name}.png"
            )
            plt.savefig(path, dpi=150, bbox_inches="tight")
            plt.close()
            print(f"[plot] per_ckpt_{metric}_{fw}_{rid} → {path}")


def plot_per_checkpoint_framework_summary(
    all_results: List[Dict],
    output_dir:  str,
):
    """One combined figure per framework: 1 row × N_rules columns.
    Each subplot has every checkpoint as a scatter point coloured by backbone."""
    frameworks = ["DILP", "DT", "BN", "NS-CL"]
    backbones  = sorted({r["backbone"] for r in all_results})
    n_rules    = len(HAM_RULES)

    for fw in frameworks:
        fig, axes = plt.subplots(1, n_rules, figsize=(5.2 * n_rules, 4.8),
                                  sharey=True)
        if n_rules == 1:
            axes = [axes]
        fig.suptitle(f"Per-checkpoint F1 — {fw}",
                     fontsize=12, fontweight="bold")

        for ax, rule in zip(axes, HAM_RULES):
            rid = rule["id"]
            for bb in backbones:
                xs_pts, ys_pts = [], []
                sup_mean: Dict[float, List[float]] = defaultdict(list)
                for r in all_results:
                    if r["backbone"] != bb:
                        continue
                    rr = r["framework_results"].get(fw, {}).get(rid, {})
                    v  = rr.get("f1", float("nan"))
                    if v != v:
                        continue
                    xs_pts.append(r["label_ratio"] * 100)
                    ys_pts.append(v)
                    sup_mean[r["label_ratio"]].append(v)

                color = BACKBONE_COLORS.get(bb, "gray")
                if xs_pts:
                    ax.scatter(xs_pts, ys_pts, s=36, alpha=0.55, color=color,
                               edgecolors="white", linewidths=0.5,
                               label=bb.upper(), zorder=3)
                if sup_mean:
                    xs_line = sorted(sup_mean.keys())
                    ys_line = [float(np.mean(sup_mean[s])) for s in xs_line]
                    ax.plot([s*100 for s in xs_line], ys_line,
                            color=color, linewidth=2, linestyle="--",
                            alpha=0.85, marker="o", markersize=7,
                            markerfacecolor="white", markeredgewidth=1.8,
                            zorder=4)

            kind = rule.get("kind", "").capitalize()
            ax.set_title(f"{rid}: {rule['name'].replace('_', ' ')}\n({kind})",
                         fontsize=9.5)
            ax.set_xlabel("Supervision (%)")
            ax.set_ylim(-0.02, 1.05)
            ax.grid(alpha=0.3, linestyle="--")
            ax.legend(fontsize=8)

        axes[0].set_ylabel("F1 Score")
        plt.tight_layout()
        path = os.path.join(output_dir, f"per_ckpt_summary_{fw.replace('-', '')}.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"[plot] per_ckpt_summary_{fw} → {path}")


def plot_per_checkpoint_concept_summary(
    all_results: List[Dict],
    output_dir:  str,
):
    """Combined figure: 1 row × 5 concept columns; per-checkpoint scatter."""
    concepts  = ["size", "shape", "color", "material", "overall"]
    backbones = sorted({r["backbone"] for r in all_results})

    fig, axes = plt.subplots(1, len(concepts), figsize=(4.5 * len(concepts), 4.8),
                              sharey=True)
    fig.suptitle("Per-checkpoint concept accuracy (HAM10000 OCB)",
                 fontsize=12, fontweight="bold")

    for ax, concept in zip(axes, concepts):
        key = f"{concept}_accuracy"
        for bb in backbones:
            xs_pts, ys_pts = [], []
            sup_mean: Dict[float, List[float]] = defaultdict(list)
            for r in all_results:
                if r["backbone"] != bb:
                    continue
                acc = r["concept_accuracy"].get(key, float("nan"))
                if acc != acc:
                    continue
                xs_pts.append(r["label_ratio"] * 100)
                ys_pts.append(acc)
                sup_mean[r["label_ratio"]].append(acc)

            color = BACKBONE_COLORS.get(bb, "gray")
            if xs_pts:
                ax.scatter(xs_pts, ys_pts, s=36, alpha=0.55, color=color,
                           edgecolors="white", linewidths=0.5,
                           label=bb.upper(), zorder=3)
            if sup_mean:
                xs_line = sorted(sup_mean.keys())
                ys_line = [float(np.mean(sup_mean[s])) for s in xs_line]
                ax.plot([s*100 for s in xs_line], ys_line,
                        color=color, linewidth=2, linestyle="--", alpha=0.85,
                        marker="o", markersize=7, markerfacecolor="white",
                        markeredgewidth=1.8, zorder=4)

        ax.set_title(CONCEPT_DISPLAY.get(concept, concept).replace("\n", " "),
                     fontsize=10)
        ax.set_xlabel("Supervision (%)")
        ax.set_ylim(-0.02, 1.05)
        ax.grid(alpha=0.3, linestyle="--")
        ax.legend(fontsize=8)

    axes[0].set_ylabel("Concept Accuracy")
    plt.tight_layout()
    path = os.path.join(output_dir, "per_ckpt_summary_concepts.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[plot] per_ckpt_summary_concepts → {path}")


# ==============================================================================
#  CSV / JSON SUMMARY WRITERS
# ==============================================================================

def write_csv_summary(aggregated: Dict, path: str):
    rows = []
    for (bb, sup), agg in sorted(aggregated.items()):
        base = {"backbone": bb, "label_ratio": sup, "n_runs": agg["n_runs"]}
        # Concept accuracy
        for ck, stat in agg["concept_accuracy"].items():
            base[f"ca_{ck}_mean"] = f"{stat['mean']:.4f}" if stat["mean"] == stat["mean"] else "nan"
            base[f"ca_{ck}_std"]  = f"{stat['std']:.4f}"
        # Framework F1
        for fw, fw_dict in agg["framework_results"].items():
            for rid, stats in fw_dict.items():
                base[f"{fw}_{rid}_f1_mean"] = f"{stats['f1_mean']:.4f}" if stats["f1_mean"] == stats["f1_mean"] else "nan"
                base[f"{fw}_{rid}_f1_std"]  = f"{stats['f1_std']:.4f}"
        rows.append(base)

    if not rows:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[csv] Summary written to {path}")


def write_json_summary(all_results: List[Dict], aggregated: Dict, path: str):
    def _safe_j(v):
        if isinstance(v, float):
            return v if v == v else None
        if isinstance(v, np.floating):
            return float(v) if not np.isnan(v) else None
        if isinstance(v, np.integer):
            return int(v)
        return v

    def _clean(obj):
        if isinstance(obj, dict):
            return {k: _clean(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_clean(v) for v in obj]
        return _safe_j(obj)

    out = {
        "rules": [{"id": r["id"], "name": r["name"],
                   "description": r["description"]} for r in HAM_RULES],
        "aggregated": {f"{bb}_{sup:.3f}": _clean(v)
                       for (bb, sup), v in aggregated.items()},
        "per_run": _clean(all_results),
    }
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[json] Full results written to {path}")


# ==============================================================================
#  MAIN PIPELINE
# ==============================================================================

def main():
    args  = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    print("\n" + "="*70)
    print("  HAM10000 OCB Predicate Evaluation Pipeline")
    print("="*70)
    print(f"  ham_runs    : {args.ham_runs}")
    print(f"  metadata    : {args.metadata_csv}")
    print(f"  src_dir     : {args.src_dir}")
    print(f"  output_dir  : {args.output_dir}")
    print(f"  device      : {args.device}")
    print(f"  supervisions: {args.supervisions or 'all'}")
    print(f"  backbones   : {args.backbones or 'all'}")
    print("="*70 + "\n")

    # ── 1. Discover checkpoints ────────────────────────────────────────────
    all_ckpts = discover_ham_checkpoints(args.ham_runs)

    # Filter
    if args.supervisions:
        all_ckpts = [c for c in all_ckpts
                     if any(abs(c["label_ratio"] - s) < 1e-6 for s in args.supervisions)]
    if args.backbones:
        all_ckpts = [c for c in all_ckpts if c["backbone"] in args.backbones]

    if not all_ckpts:
        print("[ERROR] No matching checkpoints found. Check --ham_runs and filters.")
        return

    print(f"\n[info] {len(all_ckpts)} checkpoints after filtering.\n")

    # ── 2. Import model class ──────────────────────────────────────────────
    try:
        _ensure_da1(args.src_dir)
    except ImportError as e:
        print(f"[ERROR] {e}")
        print("  Hint: pass --src_dir pointing to the folder with dynamic_abstract_1.py")
        return

    # ── 3. Evaluate each checkpoint ────────────────────────────────────────
    all_results: List[Dict] = []
    total = len(all_ckpts)

    for i, ckpt_info in enumerate(all_ckpts, 1):
        print(f"\n[{i}/{total}] {ckpt_info['run_id']}")
        result = evaluate_checkpoint(
            ckpt_info=ckpt_info,
            meta_rows=[], gt_preds={}, gt_labels={},   # rebuilt inside
            device=device, src_dir=args.src_dir, args=args,
        )
        if result is not None:
            all_results.append(result)

        # Save incremental JSON after each checkpoint
        _incremental_path = os.path.join(args.output_dir, "_per_run_results.json")
        with open(_incremental_path, "w") as f:
            json.dump(all_results, f, indent=2, default=lambda x: None)

    if not all_results:
        print("[ERROR] No successful evaluations. Check paths and model compatibility.")
        return

    print(f"\n[info] {len(all_results)} / {total} checkpoints evaluated successfully.")

    # ── 4. Aggregate ────────────────────────────────────────────────────────
    print("\n[aggregate] Pooling results across γ × rung per (backbone, supervision) ...")
    aggregated = aggregate_results(all_results)

    print("\n[summary]")
    print(f"  {'backbone':<10} {'sup':>7}  {'n_runs':>6}  "
          f"{'color_acc':>9}  {'DILP-R1':>9}  {'DT-R1':>9}")
    print("  " + "-"*65)
    for (bb, sup), agg in sorted(aggregated.items()):
        ca  = _safe(agg["concept_accuracy"].get("color_accuracy", {}).get("mean", float("nan")))
        d1  = _safe(agg["framework_results"].get("DILP", {}).get("R1", {}).get("f1_mean", float("nan")))
        dt1 = _safe(agg["framework_results"].get("DT", {}).get("R1", {}).get("f1_mean", float("nan")))
        print(f"  {bb:<10} {sup:>7.1%}  {agg['n_runs']:>6}  "
              f"{ca:>9.3f}  {d1:>9.3f}  {dt1:>9.3f}")

    # ── 5. Write summaries ──────────────────────────────────────────────────
    write_csv_summary(aggregated, os.path.join(args.output_dir, "results_summary.csv"))
    write_json_summary(all_results, aggregated,
                       os.path.join(args.output_dir, "results_summary.json"))

    # ── 6. Plots ────────────────────────────────────────────────────────────
    print("\n[plots] Generating figures ...")
    plot_dir = os.path.join(args.output_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)

    plot_concept_accuracy_vs_supervision(
        aggregated, os.path.join(plot_dir, "concept_acc_vs_supervision.png"))

    plot_concept_accuracy_heatmap(
        aggregated, os.path.join(plot_dir, "concept_acc_heatmap.png"))

    plot_rule_framework_comparison(
        aggregated, os.path.join(plot_dir, "rule_fw_comparison.png"))

    plot_f1_heatmap_per_rule(
        aggregated, os.path.join(plot_dir, "f1_heatmap.png"))

    plot_f1_vs_supervision(
        aggregated, os.path.join(plot_dir, "f1_vs_supervision.png"))

    plot_supervision_backbone_grid(
        aggregated, os.path.join(plot_dir, "supervision_backbone_grid.png"))

    plot_std_dev_analysis(
        aggregated, os.path.join(plot_dir, "std_dev_analysis.png"))

    # ── Per-checkpoint plots (every model as a point, no averaging) ──────────
    per_ckpt_dir = os.path.join(plot_dir, "per_checkpoint")
    os.makedirs(per_ckpt_dir, exist_ok=True)
    print("\n[plots] Per-checkpoint scatter plots ...")

    # Concept accuracy: one figure per concept + one combined summary
    plot_per_checkpoint_concept_accuracy(all_results, per_ckpt_dir)
    plot_per_checkpoint_concept_summary(all_results, per_ckpt_dir)

    # Reasoning accuracy: one figure per (framework × rule) + one combined per framework
    plot_per_checkpoint_reasoning_accuracy(all_results, per_ckpt_dir, metric="f1")
    plot_per_checkpoint_reasoning_accuracy(all_results, per_ckpt_dir, metric="accuracy")
    plot_per_checkpoint_framework_summary(all_results, per_ckpt_dir)

    print(f"\n[Done] All outputs saved to {args.output_dir}/")
    print("  results_summary.csv         — per (backbone, supervision) mean±std table")
    print("  results_summary.json        — full nested results")
    print("  plots/concept_acc_vs_supervision.png    — concept acc line plots")
    print("  plots/concept_acc_heatmap.png           — concept acc heatmap grid")
    print("  plots/rule_fw_comparison_sup*.png       — rule F1 per framework (per sup)")
    print("  plots/f1_heatmap_R*.png                 — full F1 heatmap per rule")
    print("  plots/f1_vs_supervision_*.png           — F1 scaling curves")
    print("  plots/supervision_backbone_grid.png     — main paper figure")
    print("  plots/std_dev_analysis.png              — γ × rung variance analysis")
    print("  plots/per_checkpoint/                   — every model as a point")
    print("     per_ckpt_concept_acc_<concept>.png      — concept acc, one per concept")
    print("     per_ckpt_summary_concepts.png           — concept acc (all concepts)")
    print("     per_ckpt_<f1|accuracy>_<FW>_R<n>_*.png  — rule perf, one per (fw, rule)")
    print("     per_ckpt_summary_<FW>.png               — rule F1 (all rules) per framework")


# ==============================================================================
#  ARGUMENT PARSER
# ==============================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description="Evaluate HAM10000 OCB checkpoints: concept accuracy + reasoning",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ── Required paths ───────────────────────────────────────────────────────
    p.add_argument("--ham_runs",
                   default="/home/Data/Unified_latent/MORE BASELINES/scripts/ham_runs",
                   help="Root directory containing HAM_OCB_* run folders")
    p.add_argument("--metadata_csv", required=True,
                   help="Path to HAM10000_metadata.csv")
    p.add_argument("--image_dirs", nargs="+", required=True,
                   help="Directories containing HAM10000 images")
    p.add_argument("--src_dir", default=None,
                   help="Directory containing dynamic_abstract_1.py. "
                        "Defaults to the same directory as this script.")
    p.add_argument("--output_dir", default="./ham_predicate_eval",
                   help="Output directory for results and plots")

    # ── Filtering ────────────────────────────────────────────────────────────
    p.add_argument("--supervisions", nargs="*", type=float, default=None,
                   help="Label ratios to evaluate (default: all found)")
    p.add_argument("--backbones", nargs="*", default=None,
                   help="Backbones to evaluate (default: all found)")

    # ── Eval settings ─────────────────────────────────────────────────────────
    p.add_argument("--n_eval_images", type=int, default=0,
                   help="Max val images per run (0 = all val images)")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    args = p.parse_args()

    # Auto-detect src_dir
    if args.src_dir is None:
        _here = os.path.dirname(os.path.abspath(__file__))
        for cand in [_here, os.path.join(_here, "scripts"),
                     os.path.dirname(_here)]:
            if os.path.isfile(os.path.join(cand, "dynamic_abstract_1.py")):
                args.src_dir = cand
                break
        if args.src_dir is None:
            args.src_dir = _here

    print(f"[info] src_dir resolved to: {args.src_dir}")
    return args


if __name__ == "__main__":
    main()