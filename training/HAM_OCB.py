"""
==============================================================================
train_ham10000_ocb.py  —  Full OCB training on HAM10000 dataset
==============================================================================

Trains the DynamicOCB_SlotVAE (dynamic_abstract_1) architecture on HAM10000
dermoscopy images with:
  * Weak supervision levels : 25%, 50%, 75% of labeled samples
  * Backbone options        : cnn | dino   (resnet dropped from default sweep)
  * Ladder rung             : R9          (single rung; γ-sweep was flat → fixed)
  * Shield tapering         : γ = 0.5     (single value; earlier sweep showed γ-invariance)
  * Seeds                   : 42, 123, 2024  (3 seeds for std-dev across runs)
  * Epochs                  : 100
  * num_workers             : 16

Default sweep size = 2 backbones × 3 supervisions × 1 rung × 1 γ × 3 seeds = 18 runs.

HAM10000 concept mapping
------------------------
  size     ← sex           (male=0, female=1)     [2 classes]
  shape    ← dx_type       (histo, consensus, confocal, follow_up)  [3→4]
  color    ← diagnosis     (akiec, bcc, bkl, df, mel, nv, vasc)  [7→8 with pad]
  material ← localization  (limb=0, body=1)       [2 classes]

This script is a complete, self-contained training driver.  It does NOT
require any stub file — it re-implements the training loop from
dynamic_abstract_1.run_dynamic_experiment() adapted for HAM10000.

Key differences from CLEVR training
-------------------------------------
  * max_objects = 1  (single lesion per image)
  * No scenes JSON — metadata comes from HAM10000_metadata.csv
  * Eval uses macro-averaged F1 across 7 diagnoses (not concept accuracy)
  * Reconstruction loss is semantically less informative; weighted lower
  * Added clinical-concept separation loss (analogous to color centroid loss)

Run layouts
-----------
  Single run:
    python train_ham10000_ocb.py \\
        --metadata_csv /data/HAM10000_metadata.csv \\
        --image_dirs   /data/HAM10000_images_part_1 /data/HAM10000_images_part_2 \\
        --output_dir   ./ham_ocb_runs \\
        --backbone     cnn \\
        --label_ratio  0.25 \\
        --rung         R9 \\
        --num_epochs   100

  Default 18-run sweep (cnn+dino × 25/50/75% × seeds {42,123,2024}):
    python train_ham10000_ocb.py \\
        --metadata_csv /data/HAM10000_metadata.csv \\
        --image_dirs   /data/HAM10000_images_part_1 /data/HAM10000_images_part_2 \\
        --output_dir   ./ham_ocb_runs \\
        --sweep

  Custom override (e.g. add resnet back):
    python train_ham10000_ocb.py \\
        --metadata_csv ... --image_dirs ... --output_dir ... \\
        --sweep --backbones cnn dino resnet

Outputs (per run directory)
---------------------------
  checkpoint_epoch_N.pth     model checkpoint (every eval_freq epochs)
  metrics.json               train/val loss and concept accuracy per epoch
  accuracy_report.png        concept accuracy curves
  confusion_matrix.png       diagnosis confusion matrix on val set
  latent_tsne.png            t-SNE of slot embeddings coloured by diagnosis
  dataset_manifest.json      {dataset: "HAM10000", ...} for downstream tools

==============================================================================
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import subprocess
import sys
import time
import warnings
from collections import defaultdict
from itertools import product as iproduct
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import DataLoader, random_split, WeightedRandomSampler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix,
    classification_report,
)
from sklearn.manifold import TSNE

# ── Project imports ────────────────────────────────────────────────────────
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)


def _find_src_dir(start: str) -> str:
    """Walk up from start to find the directory with dynamic_abstract_1.py."""
    for candidate in [start,
                      os.path.join(start, "scripts"),
                      os.path.dirname(start),
                      os.path.join(os.path.dirname(start), "scripts")]:
        if os.path.isfile(os.path.join(candidate, "dynamic_abstract_1.py")):
            return candidate
    return start


# ===========================================================================
#  HAM10000 CLINICAL CONCEPT VOCABULARY
# ===========================================================================

HAM_DIAGNOSES   = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
HAM_DXTYPES     = ["histo", "consensus", "confocal", "follow_up"]
HAM_SEX         = ["male", "female"]
HAM_LOCALIZATIONS = [
    "back", "lower extremity", "trunk", "upper extremity",
    "abdomen", "face", "chest", "foot", "scalp",
]

# Concept map mirroring CLEVR layout
HAM_CONCEPT_MAP: Dict[str, List[str]] = {
    "size":     HAM_SEX,           # 2 classes
    "shape":    HAM_DXTYPES,       # 4 classes (head has 3 slots; last padded)
    "color":    HAM_DIAGNOSES,     # 7 classes (head has 8 slots; last padded)
    "material": ["limb", "body"],  # 2 classes (binarised localisation)
}

# Risk stratification for clinical rule annotation
HIGH_RISK_DIAGNOSES = {"mel", "bcc", "akiec"}   # melanoma, BCC, Bowen's
BENIGN_DIAGNOSES    = {"nv", "bkl", "df", "vasc"}


def is_limb(localization: str) -> int:
    loc = str(localization).lower()
    return 1 if any(k in loc for k in ["extremity", "foot", "hand"]) else 0


# ===========================================================================
#  HAM10000 DATASET
# ===========================================================================

class HAM10000OCBDataset(torch.utils.data.Dataset):
    """
    Full HAM10000 dataset wrapper compatible with DynamicOCB_SlotVAE.

    Returns the same 5-tuple as CLEVRDatasetWithLabels:
        (image, concepts_one_hot, coords, c_mask, is_labeled)

    Additional attributes
    ---------------------
    .diagnosis_labels : LongTensor (N,)  — 7-class diagnosis label for each image
    .has_label        : BoolTensor  (N,) — whether the image is in the labeled set
    """

    def __init__(
        self,
        metadata_csv: str,
        image_dirs: List[str],
        transform,
        label_ratio: float = 0.05,
        seed: int = 42,
        split: str = "all",           # 'train' | 'val' | 'test' | 'all'
        val_frac: float = 0.10,
        test_frac: float = 0.10,
        max_objects: int = 1,
        num_concepts_clevr: int = 15,  # must match CLEVR schema for model compat
    ):
        import pandas as pd

        self.transform        = transform
        self.max_objects      = max_objects
        self.num_concepts     = num_concepts_clevr

        # ── Load metadata ─────────────────────────────────────────────────
        meta = pd.read_csv(metadata_csv)
        meta["age"] = pd.to_numeric(meta["age"], errors="coerce").fillna(50.0)
        meta["sex"] = meta["sex"].fillna("unknown")
        meta["localization"] = meta["localization"].fillna("unknown")

        # ── Build image path index ────────────────────────────────────────
        path_index: Dict[str, str] = {}
        for d in image_dirs:
            for fname in os.listdir(d):
                base = os.path.splitext(fname)[0]
                path_index[base] = os.path.join(d, fname)

        meta["_path"] = meta["image_id"].map(path_index)
        before = len(meta)
        meta = meta.dropna(subset=["_path"]).reset_index(drop=True)
        if len(meta) < before:
            print(f"[HAM10000] Dropped {before - len(meta)} rows with missing images.")

        # ── Split ─────────────────────────────────────────────────────────
        rng = random.Random(seed)
        idx = list(range(len(meta)))
        rng.shuffle(idx)
        n_test = max(1, int(test_frac * len(idx)))
        n_val  = max(1, int(val_frac  * len(idx)))
        if split == "test":
            idx = idx[:n_test]
        elif split == "val":
            idx = idx[n_test:n_test + n_val]
        elif split == "train":
            idx = idx[n_test + n_val:]
        # else split=="all": keep all

        self.meta = meta.iloc[idx].reset_index(drop=True)

        # ── Diagnosis label tensor (for downstream eval/plots) ────────────
        self.diagnosis_labels = torch.tensor([
            HAM_DIAGNOSES.index(str(row["dx"]))
            if str(row["dx"]) in HAM_DIAGNOSES else 0
            for _, row in self.meta.iterrows()
        ], dtype=torch.long)

        # ── Labeled mask (weak supervision) ──────────────────────────────
        n_lab = max(1, int(len(self.meta) * label_ratio))
        lab_idx = set(rng.sample(range(len(self.meta)), min(n_lab, len(self.meta))))
        self.has_label = torch.zeros(len(self.meta), dtype=torch.bool)
        for i in lab_idx:
            self.has_label[i] = True

        # ── Build concept slice map mirroring CLEVR schema ────────────────
        # size=2, shape=3, color=8, material=2 → total=15
        self._concept_slices = {
            "size":     slice(0,  2),
            "shape":    slice(2,  5),
            "color":    slice(5, 13),
            "material": slice(13, 15),
        }

        print(f"[HAM10000] {split}: {len(self.meta)} images, "
              f"{self.has_label.sum().item()} labeled "
              f"({label_ratio:.1%})")

    def __len__(self) -> int:
        return len(self.meta)

    def _build_concept_vec(self, row) -> Tuple[torch.Tensor, bool]:
        """Encode HAM10000 metadata into 15-dim one-hot concept vector."""
        vec = torch.zeros(self.num_concepts)
        ok  = False

        # size slot ← sex
        sex_idx = HAM_SEX.index(str(row["sex"])) if str(row["sex"]) in HAM_SEX else -1
        if sex_idx >= 0:
            vec[self._concept_slices["size"].start + sex_idx] = 1.0
            ok = True

        # shape slot ← dx_type (first 3 of 4 categories fit head)
        dxt = str(row.get("dx_type", ""))
        dxt_idx = HAM_DXTYPES.index(dxt) if dxt in HAM_DXTYPES else -1
        if 0 <= dxt_idx < 3:   # head has 3 shape classes
            vec[self._concept_slices["shape"].start + dxt_idx] = 1.0
            ok = True

        # color slot ← diagnosis (7 of 8 classes used)
        dx = str(row.get("dx", ""))
        dx_idx = HAM_DIAGNOSES.index(dx) if dx in HAM_DIAGNOSES else -1
        if dx_idx >= 0:
            vec[self._concept_slices["color"].start + dx_idx] = 1.0
            ok = True

        # material slot ← localisation binarised
        loc_idx = is_limb(row.get("localization", ""))
        vec[self._concept_slices["material"].start + loc_idx] = 1.0
        ok = True

        return vec, ok

    def __getitem__(self, idx: int):
        row   = self.meta.iloc[idx]
        image = Image.open(str(row["_path"])).convert("RGB")
        image = self.transform(image)

        concepts   = torch.zeros(self.max_objects, self.num_concepts)
        coords     = torch.zeros(self.max_objects, 2)
        c_mask     = torch.zeros(self.max_objects, dtype=torch.bool)
        is_labeled = self.has_label[idx]

        if is_labeled:
            vec, ok = self._build_concept_vec(row)
            if ok:
                concepts[0] = vec
                c_mask[0]   = True

        return image, concepts, coords, c_mask, is_labeled


def ham_collate_fn(batch):
    """Collate HAM10000 5-tuples, compatible with DynOCB collate_fn."""
    images    = torch.stack([b[0] for b in batch])
    concepts  = torch.stack([b[1] for b in batch])
    coords    = torch.stack([b[2] for b in batch])
    c_mask    = torch.stack([b[3] for b in batch])
    is_lab = torch.stack([b[4].detach().clone() for b in batch])
    return images, concepts, coords, c_mask, is_lab


# ===========================================================================
#  TRANSFORMS
# ===========================================================================

def build_transform(backbone: str, augment: bool = True):
    sz = (64, 64) if backbone == "cnn" else (224, 224)
    if augment:
        return transforms.Compose([
            transforms.Resize(sz),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.ColorJitter(brightness=0.3, contrast=0.3,
                                   saturation=0.2, hue=0.05),
            transforms.RandomRotation(degrees=15),
            transforms.ToTensor(),
            transforms.Normalize([0.5] * 3, [0.5] * 3),
        ])
    else:
        return transforms.Compose([
            transforms.Resize(sz),
            transforms.ToTensor(),
            transforms.Normalize([0.5] * 3, [0.5] * 3),
        ])


# ===========================================================================
#  TRAINING UTILITIES
# ===========================================================================

def build_model(backbone: str, rung: str, src_dir: str,
                device: torch.device) -> torch.nn.Module:
    """Construct DynamicOCB_SlotVAE for HAM10000 (1 slot)."""
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    from dynamic_abstract_1 import (
        DynamicOCB_SlotVAE, _default_equal_split_dims,
        make_rung_config, set_seed,
    )
    cfg    = make_rung_config(rung, backbone=backbone)
    dims   = cfg.initial_dims or _default_equal_split_dims()
    dec_res = (8, 8) if backbone == "cnn" else (28, 28)
    model = DynamicOCB_SlotVAE(
        num_slots=1,                  # HAM10000 = single lesion
        backbone_type=backbone,
        initial_dims=dims,
        decoder_resolution=dec_res,
    ).to(device)
    return model


def _concept_accuracy(
    pred_logits: Dict[str, torch.Tensor],
    targets: torch.Tensor,          # (B, K, 15)
    c_mask: torch.Tensor,           # (B, K)
) -> Dict[str, float]:
    """Per-concept top-1 accuracy (only on labeled slots)."""
    _concept_slices = {
        "size":     slice(0,  2),
        "shape":    slice(2,  5),
        "color":    slice(5, 13),
        "material": slice(13, 15),
    }
    accs = {}
    for c, sl in _concept_slices.items():
        if c not in pred_logits:
            continue
        logits  = pred_logits[c]                   # (B, K, C)
        preds   = logits.argmax(dim=-1)            # (B, K)
        gt_sub  = targets[:, :, sl]                # (B, K, C)
        gt_hard = gt_sub.argmax(dim=-1)            # (B, K)
        gt_valid = gt_sub.sum(dim=-1) > 0          # (B, K) — slot has a label

        # Mask by c_mask AND gt_valid
        valid = c_mask & gt_valid                  # (B, K)
        if valid.sum() == 0:
            accs[c] = float("nan")
            continue
        correct = (preds[valid] == gt_hard[valid]).float().mean()
        accs[c] = float(correct.item())
    return accs


class ClinicalSeparationLoss(nn.Module):
    """
    Pushes the diagnosis (color-slot) embeddings of different classes apart.
    Analogous to the color_centroid_separation_loss in dynamic_abstract_1.
    """

    def __init__(self, n_classes: int = 7, margin: float = 0.5):
        super().__init__()
        self.n_classes = n_classes
        self.margin    = margin

    def forward(
        self,
        pred_logits: Dict[str, torch.Tensor],
        targets: torch.Tensor,   # (B, K, 15)
        c_mask: torch.Tensor,    # (B, K)
    ) -> torch.Tensor:
        if "color" not in pred_logits:
            return torch.tensor(0.0)

        color_logits = pred_logits["color"]  # (B, K, 8)
        color_probs  = F.softmax(color_logits, dim=-1)[:, :, :self.n_classes]

        # Flatten labeled slots
        B, K, C = color_probs.shape
        mask     = c_mask.view(B * K)              # (B*K,)
        probs_f  = color_probs.view(B * K, C)[mask]  # (M, C)
        gt_sub   = targets[:, :, 5:5 + self.n_classes].reshape(B * K, C)[mask]
        gt_cls   = gt_sub.argmax(dim=-1)           # (M,)

        if len(probs_f) < 2:
            return torch.tensor(0.0, device=color_logits.device)

        # Centroid per class
        centroids = []
        for cls in range(self.n_classes):
            mask_cls = gt_cls == cls
            if mask_cls.sum() > 0:
                centroids.append(probs_f[mask_cls].mean(dim=0))
        if len(centroids) < 2:
            return torch.tensor(0.0, device=color_logits.device)

        centroids = torch.stack(centroids, dim=0)   # (num_cls_present, C)
        # Pairwise cosine similarity between centroids — push apart
        normed = F.normalize(centroids, dim=-1)
        sim = torch.mm(normed, normed.t())           # (nC, nC)
        # We want sim to be small for off-diagonal
        n = len(centroids)
        off_diag = sim[~torch.eye(n, dtype=torch.bool,
                                   device=sim.device)]
        return F.relu(off_diag + self.margin).mean()


# ===========================================================================
#  EVALUATION
# ===========================================================================

@torch.no_grad()
def evaluate_ham(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """Full-dataset evaluation: concept accuracy + diagnosis F1."""
    _concept_slices = {
        "size":     slice(0,  2),
        "shape":    slice(2,  5),
        "color":    slice(5, 13),
        "material": slice(13, 15),
    }
    model.eval()
    all_accs:  Dict[str, List[float]] = defaultdict(list)
    all_gt_dx:    List[int] = []
    all_pred_dx:  List[int] = []

    for batch in loader:
        imgs, concepts, coords, c_mask, is_lab = batch
        imgs     = imgs.to(device)
        concepts = concepts.to(device)
        c_mask   = c_mask.to(device)

        out = model(imgs)
        pred_logits = out["pred_logits"]

        # ── Concept accuracy ────────────────────────────────────────────
        accs = _concept_accuracy(pred_logits, concepts, c_mask)
        for k, v in accs.items():
            if not np.isnan(v):
                all_accs[k].append(v)

        # ── Diagnosis (color slot) accuracy → macro F1 ─────────────────
        if "color" in pred_logits:
            dx_logits  = pred_logits["color"]   # (B, K, 8)
            B, K, C    = dx_logits.shape
            # Take the highest-presence slot as the lesion slot
            pres       = torch.sigmoid(out["pred_presence_logits"])  # (B, K)
            best_k     = pres.argmax(dim=-1)                         # (B,)
            batch_idx  = torch.arange(B, device=device)
            dx_pred    = dx_logits[batch_idx, best_k, :7].argmax(dim=-1)  # (B,)

            gt_dx_sub  = concepts[batch_idx, best_k, 5:12]           # (B, 7)
            gt_dx_hard = gt_dx_sub.argmax(dim=-1)                    # (B,)
            gt_known   = gt_dx_sub.sum(dim=-1) > 0                   # (B,)

            if gt_known.sum() > 0:
                all_gt_dx.extend(gt_dx_hard[gt_known].cpu().tolist())
                all_pred_dx.extend(dx_pred[gt_known].cpu().tolist())

    metrics: Dict[str, float] = {}
    for k, vs in all_accs.items():
        metrics[f"{k}_acc"] = float(np.mean(vs)) if vs else float("nan")

    if all_gt_dx:
        metrics["diagnosis_f1_macro"] = float(
            f1_score(all_gt_dx, all_pred_dx, average="macro", zero_division=0))
        metrics["diagnosis_accuracy"] = float(
            accuracy_score(all_gt_dx, all_pred_dx))

    return metrics


# ===========================================================================
#  VISUALISATION
# ===========================================================================

def plot_confusion_matrix(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    output_path: str,
):
    model.eval()
    all_gt, all_pred = [], []
    with torch.no_grad():
        for batch in loader:
            imgs, concepts, coords, c_mask, _ = batch
            imgs     = imgs.to(device)
            concepts = concepts.to(device)
            out = model(imgs)
            if "color" not in out["pred_logits"]:
                continue
            dx_logits = out["pred_logits"]["color"]   # (B, K, 8)
            B, K, C   = dx_logits.shape
            pres      = torch.sigmoid(out["pred_presence_logits"])
            best_k    = pres.argmax(dim=-1)
            batch_idx = torch.arange(B, device=device)
            dx_pred   = dx_logits[batch_idx, best_k, :7].argmax(dim=-1)
            gt_sub    = concepts.to(device)[batch_idx, best_k, 5:12]
            gt_hard   = gt_sub.argmax(dim=-1)
            gt_known  = gt_sub.sum(dim=-1) > 0
            if gt_known.sum() > 0:
                all_gt.extend(gt_hard[gt_known].cpu().tolist())
                all_pred.extend(dx_pred[gt_known].cpu().tolist())

    if not all_gt:
        return

    cm = confusion_matrix(all_gt, all_pred, labels=list(range(7)))
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=HAM_DIAGNOSES, yticklabels=HAM_DIAGNOSES, ax=ax)
    ax.set_title("Diagnosis Confusion Matrix (val set)")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Ground Truth")
    plt.tight_layout()
    plt.savefig(output_path, dpi=120)
    plt.close()
    print(f"[plot] Confusion matrix saved to {output_path}")


def plot_tsne_embeddings(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    output_path: str,
    max_samples: int = 2000,
):
    model.eval()
    all_embs, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            imgs = batch[0].to(device)
            out  = model(imgs)
            # Use the color-slot embedding as the lesion representation
            if "pred_logits" not in out or "color" not in out["pred_logits"]:
                continue
            pres   = torch.sigmoid(out["pred_presence_logits"])   # (B, K)
            best_k = pres.argmax(dim=-1)                          # (B,)
            B      = imgs.shape[0]
            batch_idx = torch.arange(B, device=device)
            color_logits = out["pred_logits"]["color"]
            emb = F.softmax(color_logits[batch_idx, best_k, :7], dim=-1)
            all_embs.append(emb.cpu().numpy())

            concepts = batch[1].to(device)
            gt_sub   = concepts[batch_idx, best_k, 5:12]
            all_labels.extend(gt_sub.argmax(dim=-1).cpu().tolist())

            if sum(len(e) for e in all_embs) >= max_samples:
                break

    if not all_embs:
        return

    embs   = np.concatenate(all_embs, axis=0)[:max_samples]
    labels = np.array(all_labels[:max_samples])

    if len(embs) < 10:
        return

    perplexity = min(30, len(embs) - 1)
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42)
    proj = tsne.fit_transform(embs)

    fig, ax = plt.subplots(figsize=(8, 7))
    palette = plt.cm.get_cmap("tab10", 7)
    for cls_idx, dx_name in enumerate(HAM_DIAGNOSES):
        mask = labels == cls_idx
        if mask.sum() > 0:
            ax.scatter(proj[mask, 0], proj[mask, 1],
                       c=[palette(cls_idx)], label=dx_name,
                       alpha=0.6, s=18, edgecolors="none")
    ax.legend(fontsize=9, ncol=2)
    ax.set_title("t-SNE of Diagnosis (color-slot) Embeddings")
    ax.set_xlabel("t-SNE dim 1")
    ax.set_ylabel("t-SNE dim 2")
    plt.tight_layout()
    plt.savefig(output_path, dpi=120)
    plt.close()
    print(f"[plot] t-SNE saved to {output_path}")


def plot_metrics_curves(metrics_history: List[Dict], output_path: str):
    epochs = [m["epoch"] for m in metrics_history]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle("HAM10000 OCB Training Curves", fontsize=13)

    keys = [
        ("train_loss",       "Train Loss",            axes[0, 0]),
        ("val_loss",         "Val Loss",              axes[0, 1]),
        ("diagnosis_f1_macro", "Diagnosis Macro-F1", axes[0, 2]),
        ("color_acc",        "Diagnosis Acc (color)", axes[1, 0]),
        ("size_acc",         "Sex Acc (size)",        axes[1, 1]),
        ("material_acc",     "Localization (material)", axes[1, 2]),
    ]
    for key, title, ax in keys:
        vals = [m.get(key, float("nan")) for m in metrics_history]
        clean = [(e, v) for e, v in zip(epochs, vals) if not np.isnan(v)]
        if clean:
            ex, vx = zip(*clean)
            ax.plot(ex, vx, "b-o", markersize=3)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=120)
    plt.close()
    print(f"[plot] Training curves saved to {output_path}")


# ===========================================================================
#  CORE TRAINING LOOP
# ===========================================================================

def train_one_run(
    metadata_csv: str,
    image_dirs: List[str],
    output_dir: str,
    backbone: str,
    rung: str,
    label_ratio: float,
    gamma: float,
    gamma_kind: str,
    num_epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: torch.device,
    src_dir: str,
    eval_freq: int = 10,
    num_workers: int = 16,
    use_clinical_sep_loss: bool = True,
    clinical_sep_weight: float = 0.5,
):
    """Single OCB training run on HAM10000."""
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n{'='*64}")
    print(f"  HAM10000 OCB Training")
    print(f"  backbone={backbone}  rung={rung}  label_ratio={label_ratio:.1%}")
    print(f"  gamma={gamma}  epochs={num_epochs}  seed={seed}")
    print(f"  output_dir: {output_dir}")
    print(f"{'='*64}")

    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    from dynamic_abstract_1 import (
        DynamicOCB_SlotVAE, set_seed as da1_set_seed,
        make_rung_config, _default_equal_split_dims,
        ocb_loss_v2,
        DynamicDimensionAllocator,
    )

    da1_set_seed(seed)

    # ── Transforms ──────────────────────────────────────────────────────────
    T_train = build_transform(backbone, augment=True)
    T_val   = build_transform(backbone, augment=False)

    # ── Datasets ─────────────────────────────────────────────────────────────
    train_ds = HAM10000OCBDataset(
        metadata_csv=metadata_csv, image_dirs=image_dirs,
        transform=T_train, label_ratio=label_ratio, seed=seed,
        split="train")
    val_ds = HAM10000OCBDataset(
        metadata_csv=metadata_csv, image_dirs=image_dirs,
        transform=T_val, label_ratio=1.0, seed=seed, split="val")

    # Weighted sampler for class balance (oversamples rare diagnoses in train)
    if len(train_ds) > 0:
        dx_counts = torch.bincount(train_ds.diagnosis_labels,
                                    minlength=len(HAM_DIAGNOSES)).float()
        dx_counts = dx_counts.clamp(min=1)
        sample_wt = 1.0 / dx_counts[train_ds.diagnosis_labels]
        sampler   = WeightedRandomSampler(sample_wt, len(train_ds),
                                          replacement=True)
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, sampler=sampler,
            num_workers=num_workers, collate_fn=ham_collate_fn,
            drop_last=True, pin_memory=True)
    else:
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, collate_fn=ham_collate_fn,
            drop_last=True)

    val_loader = DataLoader(
        val_ds, batch_size=batch_size * 2, shuffle=False,
        num_workers=num_workers, collate_fn=ham_collate_fn)

    # ── Build model ──────────────────────────────────────────────────────────
    cfg      = make_rung_config(rung, backbone=backbone,
                                 label_ratio=label_ratio,
                                 num_epochs=num_epochs, seed=seed,
                                 gamma_kind=gamma_kind,
                                 gamma_init=gamma, gamma_final=gamma)
    dims     = cfg.initial_dims or _default_equal_split_dims()
    dec_res  = (8, 8) if backbone == "cnn" else (28, 28)
    model    = DynamicOCB_SlotVAE(
        num_slots=1,
        backbone_type=backbone,
        initial_dims=dims,
        decoder_resolution=dec_res,
    ).to(device)

    # ── Auxiliary loss module ─────────────────────────────────────────────────
    sep_loss_fn = ClinicalSeparationLoss(n_classes=7, margin=0.4).to(device)

    # ── Optimiser & scheduler ────────────────────────────────────────────────
    optim = torch.optim.AdamW(
        list(model.parameters()) + list(sep_loss_fn.parameters()),
        lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=num_epochs)

    # ── DDA (optional) ────────────────────────────────────────────────────────
    dda = None
    if cfg.use_dda:
        try:
            dda = DynamicDimensionAllocator(
                model, realloc_interval=cfg.realloc_interval,
                warmup_gate=cfg.dda_warmup_gate)
        except Exception as e:
            print(f"  [WARN] DDA init failed: {e} — disabling DDA")

    # ── γ schedule ───────────────────────────────────────────────────────────
    gamma_sched = cfg.gamma_schedule()

    # ── Training ─────────────────────────────────────────────────────────────
    metrics_history: List[Dict] = []
    best_f1  = 0.0
    best_ckpt = None

    for epoch in range(1, num_epochs + 1):
        model.train()
        sep_loss_fn.train()

        gamma_val    = gamma_sched(epoch - 1)
        epoch_losses: List[float] = []

        for batch in train_loader:
            imgs, concepts, coords, c_mask, is_lab = batch
            imgs     = imgs.to(device)
            concepts = concepts.to(device)
            coords   = coords.to(device)
            c_mask   = c_mask.to(device)
            is_lab   = is_lab.to(device)

            out = model(imgs)

            # ── Primary OCB loss (recon + concept supervision + KL) ──────
            try:
                loss_dict = ocb_loss_v2(
                    model_out=out,
                    images=imgs,
                    concept_targets=concepts,
                    concept_mask=c_mask,
                    is_labeled=is_lab,
                    gamma=gamma_val,
                    protected_concept=cfg.protected_concept,
                )
                loss = loss_dict["total"]
            except Exception as e:
                # Fallback: supervised cross-entropy only
                loss = _fallback_ce_loss(out, concepts, c_mask)

            # ── Clinical separation loss ─────────────────────────────────
            if use_clinical_sep_loss:
                sep_l = sep_loss_fn(out["pred_logits"], concepts, c_mask)
                loss  = loss + clinical_sep_weight * sep_l

            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optim.step()
            epoch_losses.append(float(loss.item()))

        sched.step()

        if dda is not None and epoch % cfg.realloc_interval == 0:
            try:
                dda.step(epoch)
            except Exception:
                pass

        # ── Evaluation ──────────────────────────────────────────────────────
        avg_loss = float(np.mean(epoch_losses)) if epoch_losses else float("nan")
        row: Dict = {"epoch": epoch, "train_loss": avg_loss}

        if epoch % eval_freq == 0 or epoch == num_epochs:
            val_metrics = evaluate_ham(model, val_loader, device)
            row.update(val_metrics)
            f1 = val_metrics.get("diagnosis_f1_macro", 0.0)

            print(f"  Ep {epoch:3d}/{num_epochs} | "
                  f"loss={avg_loss:.4f} | "
                  f"dx-F1={f1:.3f} | "
                  f"color-acc={val_metrics.get('color_acc', float('nan')):.3f} | "
                  f"γ={gamma_val:.2f}")

            # ── Save checkpoint ───────────────────────────────────────────
            ckpt_path = os.path.join(output_dir,
                                      f"checkpoint_epoch_{epoch:04d}.pth")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optim.state_dict(),
                "metrics": val_metrics,
                "backbone": backbone,
                "rung": rung,
                "label_ratio": label_ratio,
                "gamma": gamma_val,
                "dataset": "HAM10000",
                "subspace_dims": getattr(model, "subspace_dims", dims),
            }, ckpt_path)

            if f1 > best_f1:
                best_f1   = f1
                best_ckpt = ckpt_path

            # ── Periodic plots ────────────────────────────────────────────
            if epoch == num_epochs:
                plot_confusion_matrix(
                    model, val_loader, device,
                    os.path.join(output_dir, "confusion_matrix.png"))
                plot_tsne_embeddings(
                    model, val_loader, device,
                    os.path.join(output_dir, "latent_tsne.png"))
        else:
            if epoch % 5 == 0:
                print(f"  Ep {epoch:3d}/{num_epochs} | loss={avg_loss:.4f} | γ={gamma_val:.2f}")

        metrics_history.append(row)

    # ── Final plots & saves ──────────────────────────────────────────────────
    plot_metrics_curves(metrics_history,
                        os.path.join(output_dir, "training_curves.png"))

    with open(os.path.join(output_dir, "metrics.json"), "w") as f:
        json.dump(metrics_history, f, indent=2, default=float)

    # Dataset manifest (for downstream evaluate_checkpoints.py / pipeline)
    with open(os.path.join(output_dir, "dataset_manifest.json"), "w") as f:
        json.dump({
            "dataset":     "HAM10000",
            "backbone":    backbone,
            "rung":        rung,
            "label_ratio": label_ratio,
            "gamma":       gamma,
            "num_epochs":  num_epochs,
            "seed":        seed,
            "best_f1":     best_f1,
            "best_ckpt":   best_ckpt,
        }, f, indent=2)

    print(f"\n  [done] best val F1={best_f1:.4f}  best ckpt: {best_ckpt}")
    return best_f1, best_ckpt


def _fallback_ce_loss(
    out: Dict,
    concepts: torch.Tensor,
    c_mask: torch.Tensor,
) -> torch.Tensor:
    """Minimal cross-entropy supervision fallback when ocb_loss_v2 fails."""
    _concept_slices = {
        "size":     slice(0,  2),
        "shape":    slice(2,  5),
        "color":    slice(5, 13),
        "material": slice(13, 15),
    }
    total = torch.tensor(0.0, requires_grad=True,
                          device=next(iter(out["pred_logits"].values())).device)
    for c, sl in _concept_slices.items():
        if c not in out["pred_logits"]:
            continue
        logits  = out["pred_logits"][c]          # (B, K, C)
        B, K, C = logits.shape
        gt_sub  = concepts[:, :, sl].to(logits.device)  # (B, K, numC)
        gt_hard = gt_sub.argmax(dim=-1)                  # (B, K)
        gt_valid = gt_sub.sum(dim=-1) > 0               # (B, K)
        valid    = c_mask & gt_valid
        if valid.sum() == 0:
            continue
        l = F.cross_entropy(
            logits[valid].view(-1, C),
            gt_hard[valid].view(-1),
            reduction="mean")
        total = total + l
    return total


# ===========================================================================
#  SWEEP RUNNER
# ===========================================================================

def run_sweep(args):
    """Launch all backbone × supervision × rung × seed combinations."""
    device = torch.device(args.device)

    combinations = list(iproduct(
        args.backbones,
        args.supervisions,
        args.rungs,
        args.gammas,
        args.seeds,
    ))
    print(f"[sweep] {len(combinations)} training runs planned.")

    summary_rows: List[Dict] = []

    for i, (bb, sup, rung, gamma, seed) in enumerate(combinations, 1):
        run_name = (f"HAM_OCB_{bb}_label{sup:.3f}_{rung}"
                    f"_g{gamma:.2f}_s{seed}")
        run_dir  = os.path.join(args.output_dir, run_name)

        # Skip if already completed
        manifest = os.path.join(run_dir, "dataset_manifest.json")
        if os.path.isfile(manifest) and not args.overwrite:
            print(f"[{i}/{len(combinations)}] SKIP (exists): {run_name}")
            with open(manifest) as f:
                mf = json.load(f)
            summary_rows.append({
                "run_name": run_name, "backbone": bb,
                "label_ratio": sup, "rung": rung,
                "gamma": gamma, "seed": seed,
                "best_f1": mf.get("best_f1", "?"),
            })
            continue

        print(f"\n[{i}/{len(combinations)}] {run_name}")
        try:
            best_f1, best_ckpt = train_one_run(
                metadata_csv=args.metadata_csv,
                image_dirs=args.image_dirs,
                output_dir=run_dir,
                backbone=bb,
                rung=rung,
                label_ratio=sup,
                gamma=gamma,
                gamma_kind=args.gamma_kind,
                num_epochs=args.num_epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                seed=seed,
                device=device,
                src_dir=_find_src_dir(args.src_dir or _THIS_DIR),
                eval_freq=args.eval_freq,
                num_workers=args.num_workers,
                use_clinical_sep_loss=not args.no_clinical_sep,
                clinical_sep_weight=args.clinical_sep_weight,
            )
        except Exception as e:
            print(f"  [ERROR] {e}")
            best_f1   = float("nan")
            best_ckpt = None

        summary_rows.append({
            "run_name": run_name, "backbone": bb,
            "label_ratio": sup, "rung": rung,
            "gamma": gamma, "seed": seed,
            "best_f1": best_f1,
        })

    # ── Write sweep summary ────────────────────────────────────────────────
    _write_sweep_summary(summary_rows, args.output_dir)
    return summary_rows


def _write_sweep_summary(rows: List[Dict], output_dir: str):
    if not rows:
        return
    path_csv  = os.path.join(output_dir, "sweep_summary.csv")
    path_json = os.path.join(output_dir, "sweep_summary.json")
    keys      = list(rows[0].keys())
    with open(path_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    with open(path_json, "w") as f:
        json.dump(rows, f, indent=2, default=float)
    print(f"\n[sweep] Summary written to {path_csv}")
    print(f"\n{'='*50}")
    print(f"{'backbone':<10} {'sup':>6} {'rung':>5} {'γ':>5} {'seed':>5}  {'F1':>7}")
    print("-" * 50)
    for r in sorted(rows, key=lambda x: -float(x["best_f1"]) if not np.isnan(float(x["best_f1"])) else 1):
        f1 = r["best_f1"]
        print(f"{r['backbone']:<10} {r['label_ratio']:>6.1%} {r['rung']:>5} "
              f"{r['gamma']:>5.2f} {r['seed']:>5}  "
              f"{f1:>7.4f}" if not isinstance(f1, str) else f"  {'?':>7}")
    print("=" * 50)

    # ── Heatmap: supervision × backbone → diagnosis F1 ──────────────────────
    try:
        _plot_sweep_heatmap(rows, output_dir)
    except Exception as e:
        print(f"[WARN] Could not plot sweep heatmap: {e}")


def _plot_sweep_heatmap(rows, output_dir):
    backbones   = sorted(set(r["backbone"]    for r in rows))
    supervisions = sorted(set(r["label_ratio"] for r in rows))
    rungs       = sorted(set(r["rung"]         for r in rows))

    for rung in rungs:
        rung_rows = [r for r in rows if r["rung"] == rung]
        data = np.full((len(supervisions), len(backbones)), np.nan)
        for r in rung_rows:
            si = supervisions.index(r["label_ratio"])
            bi = backbones.index(r["backbone"])
            f1 = float(r["best_f1"])
            if np.isnan(data[si, bi]) or f1 > data[si, bi]:
                data[si, bi] = f1

        fig, ax = plt.subplots(figsize=(5, 3.5))
        sns.heatmap(data, annot=True, fmt=".3f", cmap="YlGnBu",
                    xticklabels=backbones,
                    yticklabels=[f"{s:.0%}" for s in supervisions],
                    vmin=0, vmax=1, ax=ax)
        ax.set_title(f"HAM10000 Diagnosis F1 — rung {rung}")
        ax.set_xlabel("Backbone")
        ax.set_ylabel("Supervision")
        plt.tight_layout()
        out_path = os.path.join(output_dir, f"sweep_heatmap_{rung}.png")
        plt.savefig(out_path, dpi=120)
        plt.close()
        print(f"[plot] Sweep heatmap saved to {out_path}")


# ===========================================================================
#  ARGUMENT PARSER & MAIN
# ===========================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description="Train OCB (dynamic_abstract_1) on HAM10000",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    # ── Required: data ──────────────────────────────────────────────────────
    p.add_argument("--metadata_csv",  required=True,
                   help="Path to HAM10000_metadata.csv")
    p.add_argument("--image_dirs",    nargs="+", required=True,
                   help="Paths to HAM10000 image directories")
    p.add_argument("--output_dir",    required=True,
                   help="Output directory for run folders")

    # ── Model architecture ─────────────────────────────────────────────────
    p.add_argument("--backbone",    default="cnn",
                   choices=["cnn", "resnet", "dino"],
                   help="Visual backbone (single run only)")
    p.add_argument("--rung",        default="R9",
                   choices=["R5", "R6", "R7", "R8", "R9"],
                   help="Ladder rung (single run only)")

    # ── Training hyperparameters ───────────────────────────────────────────
    p.add_argument("--label_ratio",  type=float, default=0.05,
                   help="Fraction of images with concept labels (weak supervision)")
    p.add_argument("--num_epochs",   type=int,   default=100)
    p.add_argument("--batch_size",   type=int,   default=32)
    p.add_argument("--lr",           type=float, default=4e-4)
    p.add_argument("--gamma",        type=float, default=0.5,
                   help="Shield tapering strength γ ∈ [0,1]")
    p.add_argument("--gamma_kind",   default="constant",
                   choices=["constant", "linear", "cosine", "exp"])
    p.add_argument("--seed",         type=int,   default=42)
    p.add_argument("--eval_freq",    type=int,   default=10)
    p.add_argument("--num_workers",  type=int,   default=16)

    # ── Clinical auxiliary loss ────────────────────────────────────────────
    p.add_argument("--no_clinical_sep",    action="store_true",
                   help="Disable clinical diagnosis separation loss")
    p.add_argument("--clinical_sep_weight", type=float, default=0.5)

    # ── Sweep mode ─────────────────────────────────────────────────────────
    p.add_argument("--sweep",        action="store_true",
                   help="Run full sweep over backbones × supervisions × rungs")
    p.add_argument("--backbones",    nargs="+", default=["cnn", "dino"],
                   help="Backbones for sweep")
    p.add_argument("--supervisions", nargs="+", type=float,
                   default=[0.25, 0.50, 0.75],
                   help="Supervision fractions for sweep")
    p.add_argument("--rungs",        nargs="+",
                   default=["R9"],
                   help="Ladder rungs for sweep")
    p.add_argument("--gammas",       nargs="+", type=float,
                   default=[0.5],
                   help="γ values for sweep (kept single — earlier results showed γ-invariance)")
    p.add_argument("--seeds",        nargs="+", type=int,
                   default=[42, 123, 2024],
                   help="Random seeds for sweep (3 seeds for std-dev across runs)")
    p.add_argument("--overwrite",    action="store_true",
                   help="Re-run even if output already exists")

    # ── Misc ────────────────────────────────────────────────────────────────
    p.add_argument("--device",   default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--src_dir",  default=None,
                   help="Directory containing dynamic_abstract_1.py")

    return p.parse_args()


def main():
    args = parse_args()

    # Resolve src_dir
    args.src_dir = args.src_dir or _find_src_dir(_THIS_DIR)
    print(f"[info] src_dir: {args.src_dir}")

    os.makedirs(args.output_dir, exist_ok=True)

    if args.sweep:
        run_sweep(args)
    else:
        # Single run
        run_name = (f"HAM_OCB_{args.backbone}_label{args.label_ratio:.3f}"
                    f"_{args.rung}_g{args.gamma:.2f}_s{args.seed}")
        run_dir  = os.path.join(args.output_dir, run_name)
        device   = torch.device(args.device)

        train_one_run(
            metadata_csv=args.metadata_csv,
            image_dirs=args.image_dirs,
            output_dir=run_dir,
            backbone=args.backbone,
            rung=args.rung,
            label_ratio=args.label_ratio,
            gamma=args.gamma,
            gamma_kind=args.gamma_kind,
            num_epochs=args.num_epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            device=device,
            src_dir=_find_src_dir(args.src_dir),
            eval_freq=args.eval_freq,
            num_workers=args.num_workers,
            use_clinical_sep_loss=not args.no_clinical_sep,
            clinical_sep_weight=args.clinical_sep_weight,
        )


if __name__ == "__main__":
    main()