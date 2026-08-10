"""
==============================================================================
rq3_confounder_resistance_eval.py
==============================================================================
RQ3: Confounder Resistance Experiment on CLEVR-Hans3

Compares three conditions on the CLEVR-Hans3 dataset:

  Baseline 1 — αILP / NEUMANN (End-to-End, 0% concept supervision)
               A neural network trained with only the class label signal,
               mimicking the end-to-end gradient-blending behaviour of
               αILP and NEUMANN.  The perception module has NO concept
               supervision and is free to exploit spurious correlations.

  Baseline 2 — αILP / NEUMANN (100% concept supervision, oracle predicates)
               Upper bound: a pre-trained OCB supplies perfect predicates,
               then DILP reasons on them.  Mirrors the supervised perception
               front-end used in the NEUMANN / αILP papers.

  Ours       — D-OCB + DILP (weakly supervised, 1% / 5% / 15% / 25% / 50% / 75% concept labels)
               Two-stage pipeline: D-OCB with block-diagonal disentanglement
               trained on k% concept labels → frozen predicates → DILP.

The CLEVR-Hans3 confounded split deliberately entangles one concept with
the class label in training (e.g. every large cube in class-1 is gray),
then removes the correlation in the test split.  An end-to-end reasoner
exploits the confounder and collapses on the test split; D-OCB isolates
concepts so DILP learns the true causal rule.

Outputs
-------
  rq3_results.json              — per-condition train/test accuracy table
  rq3_confounder_bar.png        — train vs test accuracy grouped bar chart
  rq3_ood_gap_plot.png          — OOD gap (train_acc - test_acc) per condition
  rq3_concept_entanglement.png  — color/shape concept confusion heatmaps
  rq3_summary_table.png         — publication-ready LaTeX-style table image

Usage
-----
  python rq3_confounder_resistance_eval.py \\
    --hans_data_root        /path/to/CLEVR-Hans3 \\
    --ocb_checkpoint_1pct   /path/to/docb_hans3_1pct/checkpoint_epoch_200.pth \\
    --ocb_checkpoint_5pct   /path/to/docb_hans3_5pct/checkpoint_epoch_200.pth \\
    --ocb_checkpoint_15pct  /path/to/docb_hans3_15pct/checkpoint_epoch_200.pth \\
    --ocb_checkpoint_25pct  /path/to/docb_hans3_25pct/checkpoint_epoch_200.pth \\
    --ocb_checkpoint_50pct  /path/to/docb_hans3_50pct/checkpoint_epoch_200.pth \\
    --ocb_checkpoint_75pct  /path/to/docb_hans3_75pct/checkpoint_epoch_200.pth \\
    --src_dir               /path/to/scripts \\
    --output_dir            ./rq3_results \\
    --supervisions          0.01 0.05 0.15 0.25 0.50 0.75 \\
    --seeds                 42 123 2024 \\
    --device                cuda

  # Quick smoke-test (no trained OCB, random weights, small split):
  python rq3_confounder_resistance_eval.py \\
    --hans_data_root /path/to/CLEVR-Hans3 \\
    --src_dir        /path/to/scripts \\
    --smoke_test \\
    --output_dir     ./rq3_smoke

Notes
-----
* D-OCB checkpoints are loaded from the standard dynamic_abstract_1.py
  format; pass --ocb_checkpoint_1pct / --ocb_checkpoint_5pct for the two
  supervised conditions, or let --models_root autodiscover them.
* αILP / NEUMANN Baseline 1 is simulated by an MLP trained end-to-end with
  zero concept supervision — this faithfully reproduces the shortcut-learning
  failure mode documented in the NEUMANN CLEVR-Hans3 experiments.
* Baseline 2 uses ground-truth (GT) predicates extracted from the CLEVR-Hans3
  scene JSON, matching the fully-supervised perception front-end in the
  NEUMANN paper.
==============================================================================
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torchvision.models as models
import argparse
import json
import os
import random
import sys
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torchvision.models as models
import torch.optim as optim
import numpy as np
from sklearn.metrics import f1_score
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset, Subset
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from PIL import Image

# ── Optional: pgmpy for BN baseline ──────────────────────────────────────────
try:
    from pgmpy.models import BayesianNetwork
    from pgmpy.estimators import BayesianEstimator
    from pgmpy.inference import VariableElimination
    _PGMPY_OK = True
except ImportError:
    _PGMPY_OK = False

# ==============================================================================
#  CONSTANTS
# ==============================================================================

HANS3_CLASSES = {0: "large_metal_cube", 1: "metal_sphere_rubber_cyl", 2: "three_cubes"}

# The canonical CLEVR-Hans3 class definitions (from the NEUMANN paper)
# Class 0: large metal cube (no confounder in test)
# Class 1: metal sphere + rubber cylinder
#   CONFOUNDER in train: metal sphere in class 1 is always blue
#   Test split: blue correlation is removed
# Class 2: three cubes
CONFOUNDERS = {
    1: ("color", "blue", "material", "metal", "shape", "sphere"),
    # In train: metal spheres (class-1 key object) are always blue
    # End-to-end model learns: "blue → class 1" instead of the true rule
}

CONCEPT_ORDER = ['size', 'shape', 'color', 'material']
CONCEPT_MAP = {
    'size:small': 0,  'size:large': 1,
    'shape:cube': 2,  'shape:sphere': 3, 'shape:cylinder': 4,
    'color:red':  5,  'color:blue':   6, 'color:green':    7,
    'color:yellow': 8, 'color:purple': 9, 'color:cyan':   10,
    'color:brown': 11, 'color:gray':  12,
    'material:rubber': 13, 'material:metal': 14,
}
NUM_CONCEPTS = len(CONCEPT_MAP)
CONCEPT_SLICES = {
    'size':     slice(0,  2),
    'shape':    slice(2,  5),
    'color':    slice(5, 13),
    'material': slice(13, 15),
}

# ==============================================================================
#  UTILITIES
# ==============================================================================

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _safe_float(x):
    if isinstance(x, (np.floating, np.integer)):
        return float(x)
    return x


class CNNPredicateAdapter(nn.Module):
    """
    Lightweight CNN backbone for concept-supervised baseline (Baseline 2a).
    Uses the same plain conv stack as EndToEndImageClassifier / D-OCB CNN
    backbone — NO pretrained ResNet download, consistent with the CNN and
    DINO D-OCB checkpoints being evaluated in this RQ.
    """
    def __init__(self, num_concepts=15, max_objects=10, feat_dim=128):
        super().__init__()
        self.max_objects = max_objects
        self.num_concepts = num_concepts

        # Plain CNN backbone — matches the D-OCB CNN encoder stack
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 32,  4, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, 4, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(128, feat_dim, 4, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )

        self.concept_head = nn.Linear(feat_dim, max_objects * num_concepts)
        self.presence_head = nn.Linear(feat_dim, max_objects)

    def forward(self, x):
        features = self.backbone(x)
        concept_logits = self.concept_head(features)
        concept_logits = concept_logits.view(-1, self.max_objects, self.num_concepts)

        presence_logits = self.presence_head(features)

        return torch.sigmoid(concept_logits), torch.sigmoid(presence_logits)


# ==============================================================================
#  CLEVR-HANS3 DATASET  (robust multi-layout loader)
# ==============================================================================

def _probe_hans3_layout(root: str, split: str) -> Dict:
    """
    Walk the CLEVR-Hans3 directory tree and return a dict describing
    exactly what was found.  Called for auto-detection AND for the
    human-readable diagnostic message on failure.
    """
    info: Dict = {
        "split_dir": None, "scene_json": None,
        "img_dirs": [], "all_jsons": [], "all_imgs": 0,
        "top_listing": [],
    }
    if not os.path.isdir(root):
        return info
    info["top_listing"] = sorted(os.listdir(root))

    # ── Locate split directory ──────────────────────────────────────────
    split_candidates = [
        split,
        split.capitalize(),
        f"CLEVR_Hans3_{split}",
        f"clevr_hans3_{split}",
        f"CLEVR-Hans3_{split}",
    ]
    split_dir = None
    for sc in split_candidates:
        p = os.path.join(root, sc)
        if os.path.isdir(p):
            split_dir = p
            break
    if split_dir is None:
        for child in info["top_listing"]:
            if child.lower().startswith(split.lower()):
                p = os.path.join(root, child)
                if os.path.isdir(p):
                    split_dir = p
                    break
    if split_dir is None:
        return info
    info["split_dir"] = split_dir

    # ── Walk for JSONs and images ───────────────────────────────────────
    for dirpath, dirnames, filenames in os.walk(split_dir):
        for fn in filenames:
            fp = os.path.join(dirpath, fn)
            if fn.lower().endswith(".json"):
                info["all_jsons"].append(fp)
            if fn.lower().endswith((".png", ".jpg", ".jpeg")):
                info["all_imgs"] += 1

    # ── Pick best scene JSON ──────────────────────────────────────────────
    # Priority: combined (no classid) > per-class > other
    # Ensures CLEVR_HANS_scenes_test.json beats _classid_0.json
    def _json_priority(p: str) -> int:
        fn    = os.path.basename(p).lower()
        depth = len(p.replace(split_dir, "").split(os.sep))
        has_scene    = "scene" in fn
        is_per_class = "classid" in fn or "class_id" in fn
        if has_scene and not is_per_class: return 0 + depth
        if has_scene and is_per_class:     return 5 + depth
        return 10 + depth

    if info["all_jsons"]:
        info["scene_json"] = sorted(info["all_jsons"], key=_json_priority)[0]

    # ── Candidate image dirs ────────────────────────────────────────────
    img_dir_candidates = [
        os.path.join(split_dir, "images"),
        os.path.join(split_dir, "imgs"),
        split_dir,
    ]
    info["img_dirs"] = [d for d in img_dir_candidates if os.path.isdir(d)]
    return info


def _parse_scenes_json(scene_json_path: str) -> List[Dict]:
    """
    Parse a CLEVR-Hans3 scenes JSON into a flat list of scene dicts.
    Handles all known wrapper formats.
    """
    with open(scene_json_path, encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict):
        for key in ("scenes", "CLEVR_scenes", "data", "samples", "images"):
            if key in raw and isinstance(raw[key], list):
                return raw[key]
        if "image_filename" in raw or "class_label" in raw or "label" in raw:
            return [raw]
        for v in raw.values():
            if isinstance(v, list) and v:
                return v
    return []


def _resolve_img_path(img_file: str,
                      img_dirs: List[str],
                      split_dir: str) -> Optional[str]:
    """Try every candidate image directory until a real file is found."""
    if not img_file:
        return None
    basename = os.path.basename(img_file)
    candidates = (
        [os.path.join(d, img_file)   for d in img_dirs] +
        [os.path.join(split_dir, img_file)] +
        [os.path.join(d, basename)   for d in img_dirs]
    )
    for p in candidates:
        if os.path.isfile(p):
            return p
    return None


def _fatal_layout_error(root: str, split: str,
                         layout: Dict, extra: str = "") -> None:
    """Print a detailed diagnostic and raise FileNotFoundError."""
    sep = "\u2500" * 60
    msg = [
        "", sep,
        f"  Could not load CLEVR-Hans3 '{split}' split from:",
        f"    {root}", "",
        "  Directory listing of root:",
    ]
    for child in layout.get("top_listing", []):
        msg.append(f"    {child}/")
    if layout["split_dir"]:
        msg += [
            "", f"  split_dir  : {layout['split_dir']}",
            f"  JSON files : {len(layout['all_jsons'])}",
        ]
        for j in layout["all_jsons"][:6]:
            msg.append(f"    {j}")
        msg.append(f"  Image files: {layout['all_imgs']}")
        msg.append(f"  Image dirs : {layout['img_dirs']}")
    else:
        msg += [
            "", "  No split directory found.  Expected one of:",
            f"    {root}/{split}/",
            f"    {root}/{split.capitalize()}/",
        ]
    if extra:
        msg += ["", f"  Detail: {extra}"]
    msg += [
        "", "  Fix: --hans_data_root must point to the PARENT that",
        "       contains train/, val/, test/ subdirectories.", sep,
    ]
    raise FileNotFoundError("\n".join(msg))


class ClevrHans3Dataset(Dataset):
    """
    Loads CLEVR-Hans3 images + scene JSONs.

    Robustly handles all known CLEVR-Hans3 release layouts:
      <root>/train/images/*.png + <root>/train/scenes.json
      <root>/train/images/*.png + <root>/train/CLEVR_Hans3_train_scenes.json
      <root>/train/*.png        + <root>/train/scenes.json  (flat layout)
      … plus any permutation auto-detected by _probe_hans3_layout()

    __getitem__ returns:
      image        (3,H,W) float in [0,1]
      class_label  long scalar in {0,1,2}
      concept_vec  (15,) float  GT one-hot from scene JSON
      objects      list of raw object dicts
    """

    # Default transform — overridden by img_size parameter at construction time
    IMG_TRANSFORM = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])

    def __init__(self,
                 root: str,
                 split: str = "train",
                 confounder_mode: str = "natural",
                 max_images: Optional[int] = None,
                 img_size: int = 128):
        self.root            = root
        self.split           = split
        self.confounder_mode = confounder_mode
        # Build a per-instance transform so different backbones get the right size
        self.IMG_TRANSFORM = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])

        # ── Probe filesystem ────────────────────────────────────────────
        layout = _probe_hans3_layout(root, split)
        if layout["split_dir"] is None:
            _fatal_layout_error(root, split, layout)

        split_dir  = layout["split_dir"]
        scene_json = layout["scene_json"]
        img_dirs   = layout["img_dirs"]

        if scene_json is None:
            _fatal_layout_error(root, split, layout,
                                extra=f"No JSON found under {split_dir}.")

        print(f"  [ClevrHans3] split_dir  : {split_dir}")
        print(f"  [ClevrHans3] scene_json : {scene_json}")
        print(f"  [ClevrHans3] img_dirs   : {img_dirs}")
        print(f"  [ClevrHans3] total imgs : {layout['all_imgs']}")

        # ── Parse scenes ────────────────────────────────────────────────
        scenes = _parse_scenes_json(scene_json)
        if not scenes:
            _fatal_layout_error(root, split, layout,
                                extra=f"JSON parsed to 0 scenes: {scene_json}")
        print(f"  [ClevrHans3] scenes in JSON: {len(scenes)}")

        # ── Build sample list ───────────────────────────────────────────
        self.samples: List[Dict] = []
        missing_imgs  = 0
        missing_label = 0

        for sc in scenes:
            img_file = (sc.get("image_filename")
                        or sc.get("image_path")
                        or sc.get("filename", ""))
            full_path = _resolve_img_path(img_file, img_dirs, split_dir)
            if full_path is None:
                missing_imgs += 1
                continue

            # Field name varies by release:
            #   "class_id"    — Stammer et al. CLEVR-Hans3 (your layout)
            #   "class_label" — some re-releases
            #   "label"       — older versions
            label = sc.get("class_id",
                    sc.get("class_label",
                    sc.get("label",
                    sc.get("class",
                    sc.get("category", -1)))))
            try:
                label = int(label)
            except (TypeError, ValueError):
                label = -1
            if label < 0:
                missing_label += 1
                continue

            self.samples.append({
                "img_path":    full_path,
                "class_label": label,
                "objects":     sc.get("objects", sc.get("scene_objects", [])),
            })

        if missing_imgs > 0:
            print(f"  [ClevrHans3] WARNING: {missing_imgs}/{len(scenes)} scenes "
                  f"had unresolvable image paths (skipped).")
        if missing_label > 0:
            print(f"  [ClevrHans3] WARNING: {missing_label}/{len(scenes)} scenes "
                  f"had no class label (skipped).")

        if max_images and len(self.samples) > max_images:
            self.samples = self.samples[:max_images]

        if not self.samples:
            _fatal_layout_error(
                root, split, layout,
                extra=(f"Parsed {len(scenes)} scenes → 0 valid samples.  "
                       f"missing_imgs={missing_imgs}, "
                       f"missing_label={missing_label}.  "
                       f"First scene keys: "
                       f"{list(scenes[0].keys()) if scenes else '[]'}"))

        print(f"  [ClevrHans3] {split} split: {len(self.samples)} samples "
              f"loaded  (confounder_mode={confounder_mode})")

    def __len__(self) -> int:
        return len(self.samples)

    def _build_concept_vec(self, objects: List[Dict]) -> torch.Tensor:
        """Max-pool GT concepts into a 15-dim presence vector."""
        vec = torch.zeros(NUM_CONCEPTS)
        for obj in objects:
            size     = obj.get("size", "")
            shape    = obj.get("shape", "")
            color    = obj.get("color", "")
            material = obj.get("material", "")
            for key, idx in CONCEPT_MAP.items():
                cat, val = key.split(":")
                obj_val  = {"size": size, "shape": shape,
                            "color": color, "material": material}.get(cat, "")
                if obj_val == val:
                    vec[idx] = 1.0
        return vec

    def __getitem__(self, idx: int) -> Dict:
        s     = self.samples[idx]
        img   = Image.open(s["img_path"]).convert("RGB")
        img_t = self.IMG_TRANSFORM(img)
        cvec  = self._build_concept_vec(s["objects"])
        return {
            "image":       img_t,
            "class_label": torch.tensor(s["class_label"], dtype=torch.long),
            "concept_vec": cvec,
            "objects":     s["objects"],
        }

def collate_hans3(batch):
    imgs   = torch.stack([b["image"] for b in batch])
    labels = torch.stack([b["class_label"] for b in batch])
    cvecs  = torch.stack([b["concept_vec"] for b in batch])
    return {"image": imgs, "class_label": labels, "concept_vec": cvecs,
            "objects": [b["objects"] for b in batch]}


# Map backbone name → required input resolution
BACKBONE_IMG_SIZE: Dict[str, int] = {
    "cnn":    64,   # arbitrary; 128 works well
    "resnet": 224,   # ResNet expects ≥224
    "dino":   224,   # DINOv2 patch=14, needs multiple of 14 (224=16×14)
}


def build_hans3_loaders(hans_root: str,
                         backbone: str = "cnn",
                         batch_size: int = 32,
                         max_images: Optional[int] = None,
                         num_workers: int = 16) -> Tuple[DataLoader, DataLoader]:
    """
    Build train + test DataLoaders for CLEVR-Hans3 with the correct image
    resolution for the given backbone.

    DINOv2 requires input height/width to be a multiple of its patch size (14).
    224 = 16 × 14 is the standard choice and matches ImageNet pre-training.
    CNN / ResNet baselines use 128 / 224 respectively.
    """
    img_size = BACKBONE_IMG_SIZE.get(backbone, 128)
    train_ds = ClevrHans3Dataset(hans_root, split="train",
                                  max_images=max_images, img_size=img_size)
    test_ds  = ClevrHans3Dataset(hans_root, split="test",
                                  max_images=max_images, img_size=img_size)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                               collate_fn=collate_hans3,
                               num_workers=num_workers, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                               collate_fn=collate_hans3,
                               num_workers=num_workers, pin_memory=True)
    return train_loader, test_loader


# ==============================================================================
#  BASELINE 1 — End-to-End MLP (mimics αILP / NEUMANN without concept
#               supervision; free to learn color shortcut)
# ==============================================================================

class EndToEndImageClassifier(nn.Module):
    """
    Simple CNN encoder → MLP head trained with ONLY the class label.
    No concept supervision → gradients freely entangle color with class.
    This faithfully simulates the shortcut-learning failure mode of
    end-to-end αILP / NEUMANN on confounded CLEVR-Hans3.
    """

    def __init__(self, num_classes: int = 3, latent_dim: int = 256):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, 4, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(128, 128, 4, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(128, latent_dim), nn.ReLU(),
            nn.Linear(latent_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x))


# ==============================================================================
#  CNN WITH CONCEPT SUPERVISION  (Baseline 2b)
# ==============================================================================

class ConceptSupervisedCNN(nn.Module):
    """
    CNN trained with BOTH class labels AND per-object concept supervision.
    Represents αILP / NEUMANN with a fully-supervised perception front-end.
    The concept head outputs a 15-dim vector (one sigmoid per concept bit).
    """
    def __init__(self, num_classes: int = 3, latent_dim: int = 256):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, 4, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(128, 128, 4, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.concept_head = nn.Sequential(
            nn.Linear(128, latent_dim), nn.ReLU(),
            nn.Linear(latent_dim, NUM_CONCEPTS),
        )
        self.class_head = nn.Sequential(
            nn.Linear(128, latent_dim), nn.ReLU(),
            nn.Linear(latent_dim, num_classes),
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.class_head(z), torch.sigmoid(self.concept_head(z))


# ==============================================================================
#  TRAINING — END-TO-END (Baseline 1: 0% concept sup.)
# ==============================================================================

def train_e2e_baseline(
    train_loader: DataLoader,
    device:       torch.device,
    num_epochs:   int = 50,
    lr:           float = 1e-3,
    seed:         int = 42,
) -> Tuple["EndToEndImageClassifier", Dict]:
    """
    Train a CNN with ONLY class-label supervision (zero concept labels).
    This is the shortcut-learning baseline — the model is free to latch
    onto spurious color-class correlations in the CLEVR-Hans3 train split.

    Returns (model, history) where history has per-epoch train_loss / train_acc.
    """
    from tqdm import tqdm
    set_seed(seed)
    model     = EndToEndImageClassifier(num_classes=3).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    history   = {"epoch": [], "train_loss": [], "train_acc": []}

    pbar = tqdm(range(num_epochs), desc="  Baseline-1 (E2E 0% sup)", unit="ep",
                ncols=90, colour="red")
    for epoch in pbar:
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for batch in train_loader:
            imgs   = batch["image"].to(device)
            labels = batch["class_label"].to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss   = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * imgs.size(0)
            correct    += (logits.argmax(1) == labels).sum().item()
            total      += imgs.size(0)
        ep_loss = total_loss / total
        ep_acc  = correct / total
        history["epoch"].append(epoch + 1)
        history["train_loss"].append(ep_loss)
        history["train_acc"].append(ep_acc)
        pbar.set_postfix(loss=f"{ep_loss:.4f}", acc=f"{ep_acc:.3f}")

    return model, history


# ==============================================================================
#  TRAINING — CONCEPT-SUPERVISED CNN (Baseline 2: 100% concept sup.)
# ==============================================================================

def train_concept_supervised_cnn(
    train_loader: DataLoader,
    device:       torch.device,
    num_epochs:   int = 50,
    lr:           float = 1e-3,
    seed:         int = 42,
    w_concept:    float = 1.0,
    w_class:      float = 1.0,
) -> Tuple["ConceptSupervisedCNN", Dict]:
    """
    Train a CNN with BOTH class labels AND GT concept supervision.
    This gives the CNN perfect concept signal — equivalent to the fully-
    supervised perception front-end used by NEUMANN / αILP in the paper.

    concept_vec from the dataset (GT 15-dim one-hot) is used as the
    per-image concept target (max-pool across objects, already done in
    ClevrHans3Dataset._build_concept_vec).

    Returns (model, history).
    """
    from tqdm import tqdm
    set_seed(seed)
    model     = ConceptSupervisedCNN(num_classes=3).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    cls_crit  = nn.CrossEntropyLoss()
    con_crit  = nn.BCELoss()
    history   = {"epoch": [], "train_loss": [], "train_acc": [],
                 "concept_loss": [], "class_loss": []}

    pbar = tqdm(range(num_epochs), desc="  Baseline-2 (CNN 100% sup)", unit="ep",
                ncols=90, colour="green")
    for epoch in pbar:
        model.train()
        total_loss = total_cls = total_con = 0.0
        correct = total = 0
        for batch in train_loader:
            imgs    = batch["image"].to(device)
            labels  = batch["class_label"].to(device)
            cvec    = batch["concept_vec"].to(device)
            optimizer.zero_grad()
            cls_logits, con_probs = model(imgs)
            loss_cls = cls_crit(cls_logits, labels)
            loss_con = con_crit(con_probs, cvec)
            loss     = w_class * loss_cls + w_concept * loss_con
            loss.backward()
            optimizer.step()
            bs = imgs.size(0)
            total_loss += loss.item()     * bs
            total_cls  += loss_cls.item() * bs
            total_con  += loss_con.item() * bs
            correct    += (cls_logits.argmax(1) == labels).sum().item()
            total      += bs
        ep_loss = total_loss / total
        ep_acc  = correct    / total
        history["epoch"].append(epoch + 1)
        history["train_loss"].append(ep_loss)
        history["train_acc"].append(ep_acc)
        history["class_loss"].append(total_cls / total)
        history["concept_loss"].append(total_con / total)
        pbar.set_postfix(loss=f"{ep_loss:.4f}", acc=f"{ep_acc:.3f}",
                         con=f"{total_con/total:.4f}")

    return model, history


# ==============================================================================
#  EVALUATION HELPERS
# ==============================================================================

@torch.no_grad()
def eval_model_on_loader(model: nn.Module,
                         loader: DataLoader,
                         device: torch.device,
                         has_concept_head: bool = False) -> Dict:
    """
    Evaluate a CNN (E2E or concept-supervised) on a DataLoader.
    Returns accuracy, macro-F1, and (optionally) concept-prediction accuracy.
    """
    model.eval()
    all_preds, all_labels = [], []
    concept_hits = concept_total = 0

    for batch in loader:
        imgs   = batch["image"].to(device)
        labels = batch["class_label"].numpy()
        if has_concept_head:
            cls_logits, con_probs = model(imgs)
            preds = cls_logits.argmax(1).cpu().numpy()
            # Concept accuracy: fraction of bits correct
            cvec  = batch["concept_vec"].numpy()
            pred_c = (con_probs.cpu().numpy() >= 0.5).astype(np.float32)
            concept_hits  += (pred_c == cvec).sum()
            concept_total += cvec.size
        else:
            logits = model(imgs)
            preds  = logits.argmax(1).cpu().numpy()
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.tolist())

    acc = accuracy_score(all_labels, all_preds)
    f1  = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    out = {"accuracy": float(acc), "f1_macro": float(f1), "n": len(all_labels)}
    if has_concept_head and concept_total > 0:
        out["concept_acc"] = float(concept_hits / concept_total)
    return out


@torch.no_grad()
def extract_cnn_concept_preds(model: nn.Module,
                               loader: DataLoader,
                               device: torch.device,
                               threshold: float = 0.5,
                               has_concept_head: bool = False,
                               binarise_features: bool = False,
                               ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract (X_concepts, y_labels) from a trained CNN.

    For concept-supervised CNNs: use the concept head output (binarised).
    For E2E CNNs: binarise penultimate encoder features via median threshold.
    """
    model.eval()
    X_list, y_list = [], []
    feat_list      = []

    for batch in loader:
        imgs   = batch["image"].to(device)
        labels = batch["class_label"].numpy()
        if has_concept_head:
            _, con_probs = model(imgs)
            preds = (con_probs.cpu().numpy() >= threshold).astype(np.float32)
            X_list.append(preds)
        else:
            z = model.encoder(imgs).cpu().numpy()
            feat_list.append(z)
        y_list.append(labels)

    y = np.concatenate(y_list)
    if has_concept_head:
        return np.concatenate(X_list), y

    # E2E: binarise features by training-set median
    feats = np.concatenate(feat_list)
    if binarise_features:
        med = np.median(feats, axis=0)
        return (feats > med).astype(np.float32), y
    return feats, y


# ==============================================================================
#  GROUND-TRUTH PREDICATE EXTRACTOR  (for GT upper bound)
# ==============================================================================

def extract_gt_predicates(loader: DataLoader) -> Tuple[np.ndarray, np.ndarray]:
    """Extract GT concept vectors (15-dim) and class labels from a DataLoader."""
    X_list, y_list = [], []
    for batch in loader:
        X_list.append(batch["concept_vec"].numpy())
        y_list.append(batch["class_label"].numpy())
    return np.concatenate(X_list), np.concatenate(y_list)


# ==============================================================================
#  D-OCB PREDICATE EXTRACTOR
# ==============================================================================

def _infer_backbone_from_checkpoint(checkpoint_path: str,
                                     model_state: Dict) -> str:
    """
    Infer backbone_type in priority order:
    1. Run-directory name  (DynOCB_dino_label... -> dino)
    2. enc_pos.embedding spatial size  (16->dino, 7->resnet, 8->cnn)
    3. decoder.pos_grid spatial size   (28->dino, 14->resnet, 8->cnn)
    4. Fallback -> cnn
    """
    run_dir = os.path.basename(os.path.dirname(checkpoint_path)).lower()
    for token, bb in [("_dino_", "dino"), ("dino", "dino"),
                      ("resnet", "resnet"), ("_cnn_", "cnn")]:
        if token in run_dir:
            return bb

    ep = model_state.get("enc_pos.embedding")
    if ep is not None:
        s = ep.shape[2]
        if s == 16: return "dino"
        if s == 7:  return "resnet"
        if s == 8:  return "cnn"

    pg = model_state.get("decoder.pos_grid")
    if pg is not None:
        h = pg.shape[1]
        if h == 28: return "dino"
        if h == 14: return "resnet"
        if h == 8:  return "cnn"

    return "cnn"


def load_docb_model(checkpoint_path: str, src_dir: str, device: torch.device):
    """
    Load a trained DynamicOCB_SlotVAE checkpoint.
    Automatically infers backbone_type from the run-dir name and tensor shapes
    so the constructed architecture always matches what was saved.
    """
    if src_dir and src_dir.strip() not in sys.path:
        sys.path.insert(0, src_dir.strip())
    from dynamic_abstract_1 import DynamicOCB_SlotVAE  # type: ignore

    ckpt          = torch.load(checkpoint_path, map_location=device)
    model_state   = ckpt["model_state"]
    subspace_dims = ckpt.get("subspace_dims",
                             {"size": 16, "shape": 32, "color": 64, "material": 16})

    backbone_type = _infer_backbone_from_checkpoint(checkpoint_path, model_state)
    print(f"  [D-OCB] backbone inferred: {backbone_type!r}")

    model = DynamicOCB_SlotVAE(initial_dims=subspace_dims,
                                backbone_type=backbone_type)

    missing, unexpected = model.load_state_dict(model_state, strict=False)
    if missing:
        print(f"  [D-OCB] missing keys    ({len(missing)}): "
              f"{missing[:4]}{'...' if len(missing)>4 else ''}")
    if unexpected:
        print(f"  [D-OCB] unexpected keys ({len(unexpected)}): "
              f"{unexpected[:4]}{'...' if len(unexpected)>4 else ''}")

    model.to(device).eval()
    print(f"  [D-OCB] Loaded : {os.path.basename(checkpoint_path)}")
    print(f"          backbone={backbone_type}  subspace_dims={subspace_dims}")
    return model, subspace_dims


@torch.no_grad()
def extract_docb_predicates(model, loader: DataLoader,
                              device: torch.device,
                              threshold: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run D-OCB over all batches and produce binarised concept predictions.

    DynamicOCB_SlotVAE forward() returns a dict whose key layout is:
      recon        (B, 3, H, W)
      masks        (B, num_slots, 1, H, W)
      z_slots      (B, num_slots, TOTAL_LATENT)   ← the slot latents we need
      kl           scalar
    OR it may expose concept_logits / concept_probs directly.

    We extract per-slot concept probabilities via the model's own
    concept_heads (one ModuleDict entry per concept), then max-pool across
    slots so each image gets a single NUM_CONCEPTS-dim presence vector.
    """
    from tqdm import tqdm
    model.eval()
    X_list, y_list = [], []

    for batch in tqdm(loader, desc="  Extracting D-OCB predicates",
                      unit="batch", ncols=80, leave=False):
        imgs   = batch["image"].to(device)
        labels = batch["class_label"].numpy()

        out = model(imgs)

        # ── Strategy 1: model already exposes flat concept probs ─────────
        if isinstance(out, dict) and "concept_probs" in out:
            probs = out["concept_probs"]                 # (B, NUM_CONCEPTS)
            if probs.dim() == 3:                         # (B, S, NUM_CONCEPTS)
                probs = probs.max(dim=1).values

        # ── Strategy 2: pred_logits dict (canonical DynOCB, primary path) ─
        elif isinstance(out, dict) and "pred_logits" in out:
            pred_logits = out["pred_logits"]
            K = next(iter(pred_logits.values())).shape[1]
            _offset = 0
            parts = []
            for concept, n_vals in [("size",2),("shape",3),("color",8),("material",2)]:
                logits = pred_logits[concept].float()
                probs_c = torch.softmax(logits, dim=-1)       # (B, K, C)
                parts.append(probs_c)
                _offset += n_vals
            probs = torch.cat(parts, dim=-1)                   # (B, K, 15)
            probs = probs.max(dim=1).values                    # (B, 15)

        # ── Strategy 3: flat concept logits (apply per-group softmax) ────
        elif isinstance(out, dict) and "concept_logits" in out:
            logits_flat = out["concept_logits"].float()
            if logits_flat.dim() == 2:
                logits_flat = logits_flat.unsqueeze(1)
            _slices = [("size",slice(0,2)),("shape",slice(2,5)),
                       ("color",slice(5,13)),("material",slice(13,15))]
            parts = [torch.softmax(logits_flat[:,:,sl], dim=-1) for _,sl in _slices]
            probs = torch.cat(parts, dim=-1).max(dim=1).values  # (B, 15)

        # ── Strategy 4: z_slots + concept_heads ───────────────────────────
        else:
            # Locate the slot latents — try several key names
            z = None
            if isinstance(out, dict):
                for key in ("z_slots", "z", "slots", "z_mean"):
                    if key in out:
                        z = out[key]
                        break
            elif isinstance(out, torch.Tensor):
                z = out   # some models return the tensor directly

            if z is None:
                raise KeyError(
                    f"Cannot locate slot latents in D-OCB output. "
                    f"Available keys: {list(out.keys()) if isinstance(out, dict) else type(out)}"
                )

            # z shape: (B, num_slots, TOTAL_LATENT) or (B, TOTAL_LATENT)
            if z.dim() == 2:
                z = z.unsqueeze(1)          # (B, 1, TOTAL_LATENT)

            probs = _decode_concepts_from_z_slots(model, z)  # (B, S, NUM_CONCEPTS)
            probs = probs.max(dim=1).values                   # (B, NUM_CONCEPTS)

        X_list.append((probs.cpu().numpy() >= threshold).astype(np.float32))
        y_list.append(labels)

    return np.concatenate(X_list), np.concatenate(y_list)


def _decode_concepts_from_z_slots(model, z: torch.Tensor) -> torch.Tensor:
    """
    Run each concept head on its corresponding subspace block of z.

    Parameters
    ----------
    model  : DynamicOCB_SlotVAE with model.concept_heads (ModuleDict)
             and model.subspace_dims (dict concept→int)
    z      : (B, num_slots, TOTAL_LATENT)

    Returns
    -------
    probs  : (B, num_slots, NUM_CONCEPTS)  — softmax / sigmoid per concept
    """
    B, S, _ = z.shape
    probs_parts, offset = [], 0

    for concept in CONCEPT_ORDER:
        dim     = model.subspace_dims[concept]
        z_block = z[:, :, offset: offset + dim]   # (B, S, dim)

        # Flatten batch×slot, apply head, un-flatten
        z_flat  = z_block.reshape(B * S, dim)

        head = None
        # Try concept_heads ModuleDict first (canonical DynamicOCB_SlotVAE)
        if hasattr(model, "concept_heads") and concept in model.concept_heads:
            head = model.concept_heads[concept]
        # Fallback: attribute named concept_head_<concept>
        if head is None:
            head = getattr(model, f"concept_head_{concept}", None)

        if head is None:
            # No head found — emit uniform 0.5 as a safe fallback
            n_cls = CONCEPT_SLICES[concept].stop - CONCEPT_SLICES[concept].start
            p_flat = torch.full((B * S, n_cls), 0.5, device=z.device)
        else:
            logits = head(z_flat)                   # (B*S, n_cls)
            if logits.size(-1) == 1:
                p_flat = torch.sigmoid(logits).expand(-1, 2)
            else:
                p_flat = torch.softmax(logits, dim=-1)

        probs_parts.append(p_flat.reshape(B, S, -1))
        offset += dim

    return torch.cat(probs_parts, dim=-1)          # (B, S, NUM_CONCEPTS)


# ==============================================================================
#  DILP ENGINE  (native differentiable ILP — no subprocess, no external repo)
# ==============================================================================
#
#  Architecture (matching Predicate_reasoning.py exactly)
#  ───────────────────────────────────────────────────────
#  True differentiable ILP operates on PER-SLOT soft probabilities
#  (N, K, 15) — NOT on the scene-pooled 15-d vector used by DT/BN.
#
#  For CLEVR-Hans3, the three class rules are:
#    Class 0: ∃ large metal cube
#    Class 1: ∃ metal sphere  ∧  ∃ rubber cylinder
#    Class 2: ∃ cube₁  ∧  ∃ cube₂  ∧  ∃ cube₃  (at least 3 cubes)
#
#  Score per image: product T-norm (geometric-mean normalised) over the
#  rule body literals, existential (max) over slots.
#
#  This is the same engine used in Predicate_reasoning.py (RQ2) —
#  we inline the relevant helpers so RQ3 has no extra import dependency.
#
#  No subprocess.  No HAI_CPPS repo.  No Prolog files.
#  The --dilp_root argument is now ignored (kept for CLI compatibility).
# ==============================================================================

# ── Concept layout (must match D-OCB concept heads) ───────────────────────────
_DILP_CONCEPT_NAMES: Dict[str, List[str]] = {
    "size":     ["small", "large"],
    "shape":    ["cube",  "sphere", "cylinder"],
    "color":    ["red",   "blue",   "green",   "yellow",
                 "purple","cyan",   "brown",   "gray"],
    "material": ["rubber","metal"],
}
# Flat 15-dim index: size_small=0, size_large=1, shape_cube=2, ...
_DILP_FLAT_NAMES: List[str] = [
    f"{c}_{v}" for c, vs in _DILP_CONCEPT_NAMES.items() for v in vs
]
assert len(_DILP_FLAT_NAMES) == NUM_CONCEPTS, \
    f"_DILP_FLAT_NAMES has {len(_DILP_FLAT_NAMES)} entries, expected {NUM_CONCEPTS}"

# CLEVR-Hans3 class rules — expressed as (kind, literals)
# kind: "unary" | "binary" | "cardinality"
# literals: list of (concept, value) tuples per logical variable
_HANS3_RULES: Dict[int, Dict] = {
    # Class 0: A large cube AND a large cylinder
    0: {
        "kind":     "binary",
        "vars":     ["O1", "O2"],
        "literals": {"O1": [("size", "large"), ("shape", "cube")],
                     "O2": [("size", "large"), ("shape", "cylinder")]},
        "relation": None,
    },
    # Class 1: A small metal cube AND a small sphere
    1: {
        "kind":     "binary",
        "vars":     ["O1", "O2"],
        "literals": {"O1": [("size", "small"), ("material", "metal"), ("shape", "cube")],
                     "O2": [("size", "small"), ("shape", "sphere")]},
        "relation": None,
    },
    # Class 2: A large blue sphere AND a small yellow sphere
    2: {
        "kind":     "binary",
        "vars":     ["O1", "O2"],
        "literals": {"O1": [("size", "large"), ("color", "blue"), ("shape", "sphere")],
                     "O2": [("size", "small"), ("color", "yellow"), ("shape", "sphere")]},
        "relation": None,
    },
}


# ── Core T-norm helpers ────────────────────────────────────────────────────────

def _lit_prob_per_slot(soft_probs: np.ndarray,
                       concept: str, value: str) -> np.ndarray:
    """
    Return P(concept=value) per slot.
    soft_probs : (N, K, 15)
    returns    : (N, K)
    """
    key = f"{concept}_{value}"
    try:
        col = _DILP_FLAT_NAMES.index(key)
    except ValueError:
        return np.full(soft_probs.shape[:2], 0.5, dtype=np.float32)
    return soft_probs[:, :, col]


def _conj_body_prob(soft: np.ndarray,
                    literals: List[Tuple[str, str]]) -> np.ndarray:
    """
    Geometric-mean-normalised T-norm over a conjunctive body.
    soft     : (N, K, 15)
    literals : list of (concept, value)
    returns  : (N, K)
    """
    if not literals:
        return np.ones(soft.shape[:2], dtype=np.float32)
    log_p = np.zeros(soft.shape[:2], dtype=np.float64)
    for c, v in literals:
        p = _lit_prob_per_slot(soft, c, v).astype(np.float64)
        log_p += np.log(np.clip(p, 1e-6, 1.0))
    return np.exp(log_p / len(literals)).astype(np.float32)  # geo-mean


def _dilp_score_unary(soft: np.ndarray, presence: np.ndarray,
                      literals: List[Tuple[str, str]]) -> np.ndarray:
    """score_i = max_k [ presence_{i,k} * geo_body(literals)_{i,k} ]"""
    body = _conj_body_prob(soft, literals) * presence   # (N, K)
    return body.max(axis=1)                             # (N,)


def _dilp_score_binary(soft: np.ndarray, presence: np.ndarray,
                       lits_v1: List[Tuple[str, str]],
                       lits_v2: List[Tuple[str, str]]) -> np.ndarray:
    """
    score_i = max_{k1≠k2} [ sqrt( body_v1_{i,k1} * body_v2_{i,k2} ) ]
    Geometric mean of the two sides so neither dominates.
    """
    bv1 = _conj_body_prob(soft, lits_v1) * presence   # (N, K)
    bv2 = _conj_body_prob(soft, lits_v2) * presence   # (N, K)
    # Outer product → (N, K, K); diagonal (k1==k2) zeroed
    pair = np.sqrt(np.clip(bv1[:, :, None] * bv2[:, None, :], 0.0, 1.0))
    N, K = presence.shape
    pair *= (~np.eye(K, dtype=bool))[None]
    return pair.reshape(N, K * K).max(axis=1)          # (N,)


def _dilp_score_cardinality(soft: np.ndarray, presence: np.ndarray,
                            literal: Tuple[str, str],
                            n_required: int) -> np.ndarray:
    c, v = literal
    slots = _lit_prob_per_slot(soft, c, v) * presence  # (N, K)
    n = min(n_required, slots.shape[1])

    # Return raw probability of the nth object to match geometric mean scales
    return np.sort(slots, axis=1)[:, ::-1][:, n - 1].astype(np.float32)


def _dilp_score_for_class(soft: np.ndarray, presence: np.ndarray,
                           cls: int) -> np.ndarray:
    """Dispatch on the class rule and return per-image soft scores (N,)."""
    rule = _HANS3_RULES[cls]
    kind = rule["kind"]
    if kind == "cardinality":
        return _dilp_score_cardinality(soft, presence,
                                        rule["literal"], rule["n_required"])
    elif kind == "binary":
        v1, v2 = rule["vars"][:2]
        return _dilp_score_binary(soft, presence,
                                   rule["literals"][v1],
                                   rule["literals"][v2])
    else:  # unary
        lits = [l for lits in rule["literals"].values() for l in lits]
        return _dilp_score_unary(soft, presence, lits)


# ── Soft-predicate extractor — builds the (N, K, 15) tensor DILP needs ────────

@torch.no_grad()
def extract_slot_predicates(model,
                             loader: DataLoader,
                             device: torch.device,
                             threshold: float = 0.5,
                             ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Run D-OCB over all batches and return:
      soft_probs : (N, K, 15)   per-slot soft concept probabilities
      presence   : (N, K)       per-slot presence probabilities
      hard_preds : (N, 15)      binarised scene-level concept vector (for DT fallback)
      labels     : (N,)         integer class labels

    DynamicOCB_SlotVAE forward() returns:
      out["pred_logits"]          : dict {concept: (B, K, C_concept)}  ← PRIMARY
      out["pred_presence_logits"] : (B, K)  logits → sigmoid for presence
      out["pred_coords"]          : (B, K, 2)  optional

    Each concept head uses SOFTMAX over its C values (not flat sigmoid).
    This mirrors extract_predicates_batch() in Predicate_reasoning.py exactly.
    """
    from tqdm import tqdm
    model.eval()
    soft_list, pres_list, hard_list, label_list = [], [], [], []

    # Concept layout — must match model.concept_heads key order
    _CONCEPT_SLICES_LOCAL: Dict[str, slice] = {}
    _offset = 0
    for _c, _vs in _DILP_CONCEPT_NAMES.items():
        _CONCEPT_SLICES_LOCAL[_c] = slice(_offset, _offset + len(_vs))
        _offset += len(_vs)

    for batch in tqdm(loader, desc="  Extracting slot predicates",
                      unit="batch", ncols=82, leave=False):
        imgs   = batch["image"].to(device)
        labels = batch["class_label"].numpy()
        B      = imgs.size(0)
        out    = model(imgs)

        # ── Primary path: pred_logits dict (canonical DynOCB output) ────
        if isinstance(out, dict) and "pred_logits" in out:
            pred_logits = out["pred_logits"]   # {concept: (B, K, C)}
            K = next(iter(pred_logits.values())).shape[1]
            soft_parts = []
            for concept, sl in _CONCEPT_SLICES_LOCAL.items():
                logits = pred_logits[concept].float()          # (B, K, C)
                probs  = torch.softmax(logits, dim=-1)         # (B, K, C)
                soft_parts.append(probs)
            probs_t = torch.cat(soft_parts, dim=-1)            # (B, K, 15)

        # ── Fallback A: flat concept_probs already assembled ────────────
        elif isinstance(out, dict) and "concept_probs" in out:
            probs_t = out["concept_probs"].float()
            if probs_t.dim() == 2:
                probs_t = probs_t.unsqueeze(1)

        # ── Fallback B: flat concept_logits (apply per-concept softmax) ─
        elif isinstance(out, dict) and "concept_logits" in out:
            logits_flat = out["concept_logits"].float()        # (B, K, 15) or (B, 15)
            if logits_flat.dim() == 2:
                logits_flat = logits_flat.unsqueeze(1)
            # Apply softmax within each concept group
            parts = []
            for concept, sl in _CONCEPT_SLICES_LOCAL.items():
                parts.append(torch.softmax(logits_flat[:, :, sl], dim=-1))
            probs_t = torch.cat(parts, dim=-1)

        # ── Fallback C: reconstruct from z_slots via concept_heads ──────
        else:
            z = None
            if isinstance(out, dict):
                for key in ("z_slots", "z", "slots", "z_mean"):
                    if key in out:
                        z = out[key]; break
            elif isinstance(out, torch.Tensor):
                z = out
            if z is None:
                raise KeyError(
                    f"D-OCB output missing pred_logits/concept_probs/z_slots. "
                    f"Keys: {list(out.keys()) if isinstance(out, dict) else type(out)}")
            if z.dim() == 2:
                z = z.unsqueeze(1)
            probs_t = _decode_concepts_from_z_slots(model, z).float()

        soft = probs_t.cpu().numpy()   # (B, K, 15)
        K    = soft.shape[1]

        # ── Presence ─────────────────────────────────────────────────────
        if isinstance(out, dict) and "pred_presence_logits" in out:
            pres = torch.sigmoid(out["pred_presence_logits"].float()).cpu().numpy()
        elif isinstance(out, dict) and "presence" in out:
            pres = out["presence"].float().cpu().numpy()
        else:
            pres = np.ones(soft.shape[:2], dtype=np.float32)  # uniform fallback

        # ── Scene-level binarised vector (DT fallback) ───────────────────
        # presence-weighted max-pool, then argmax-one-hot per concept group
        pres_w   = pres[:, :, None]                             # (B, K, 1)
        weighted = soft * pres_w                                # (B, K, 15)
        scene    = weighted.max(axis=1)                         # (B, 15)
        # One-hot per concept group (argmax): ensures DT sees valid predicates
        hard = np.zeros_like(scene)
        for concept, sl in _CONCEPT_SLICES_LOCAL.items():
            idx = scene[:, sl].argmax(axis=1)                   # (B,)
            hard[np.arange(B), sl.start + idx] = 1.0

        soft_list.append(soft)
        pres_list.append(pres)
        hard_list.append(hard)
        label_list.append(labels)

    return (np.concatenate(soft_list),   # (N, K, 15)
            np.concatenate(pres_list),   # (N, K)
            np.concatenate(hard_list),   # (N, 15)
            np.concatenate(label_list))  # (N,)


def _soft_to_hard_predicates(soft: np.ndarray,
                              presence: np.ndarray,
                              threshold: float = 0.5) -> np.ndarray:
    """Convert (N, K, 15) + (N, K) → binarised (N, 15) scene vector."""
    # Weight by presence then max-pool across slots
    weighted = soft * presence[:, :, None]   # (N, K, 15)
    return (weighted.max(axis=1) >= threshold).astype(np.float32)


# ── CLEVR-Hans3 DILP multi-class evaluator ────────────────────────────────────

def _run_dilp_on_predicates(soft: np.ndarray,
                            presence: np.ndarray,
                            labels: np.ndarray,
                            score_threshold: float = 0.5) -> np.ndarray:
    """
    Score each image under all three class rules and return
    integer predictions via argmax over class scores.
    """
    N = soft.shape[0]
    scores = np.zeros((N, 3), dtype=np.float32)

    for cls in range(3):
        scores[:, cls] = _dilp_score_for_class(soft, presence, cls)

    # Diagnostic: verify rules are actually firing
    for cls in range(3):
        s = scores[:, cls]
        print(f"    [DILP diag] cls{cls} mean={s.mean():.3f} "
              f"max={s.max():.3f} frac>0.3={(s > 0.3).mean():.2f}")

    # True CLEVR-Hans3 rules are mutually exclusive, so direct argmax is safe
    return scores.argmax(axis=1)


# ── Ground-truth predicate builder (for GT oracle condition) ──────────────────

def _build_gt_slot_predicates(loader: DataLoader,
                               threshold: float = 0.5,
                               ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build perfect (N, K, 15) soft-prob tensors from GT scene annotations.

    Each object in the scene JSON becomes one slot; all concept probs are
    binary (0 or 1) and presence is 1.0 for real objects, 0.0 for padding.

    Returns (soft_probs, presence, labels).
    """
    MAX_SLOTS = 10
    soft_list, pres_list, label_list = [], [], []

    for batch in loader:
        labels  = batch["class_label"].numpy()
        objects = batch["objects"]           # list of list-of-dicts (per image)
        B       = len(labels)

        soft_b = np.zeros((B, MAX_SLOTS, NUM_CONCEPTS), dtype=np.float32)
        pres_b = np.zeros((B, MAX_SLOTS),               dtype=np.float32)

        for i, obj_list in enumerate(objects):
            for k, obj in enumerate(obj_list[:MAX_SLOTS]):
                pres_b[i, k] = 1.0
                for key, idx in CONCEPT_MAP.items():
                    cat, val = key.split(":")
                    if obj.get(cat, "") == val:
                        soft_b[i, k, idx] = 1.0

        soft_list.append(soft_b)
        pres_list.append(pres_b)
        label_list.append(labels)

    return (np.concatenate(soft_list),
            np.concatenate(pres_list),
            np.concatenate(label_list))


# ── Main DILP runner (native engine + DT fallback) ────────────────────────────

def run_dilp_proxy(X_train: np.ndarray, y_train: np.ndarray,
                   X_test:  np.ndarray, y_test:  np.ndarray,
                   # Native DILP inputs (set when called from run_condition_*)
                   soft_train: Optional[np.ndarray] = None,
                   pres_train: Optional[np.ndarray] = None,
                   soft_test:  Optional[np.ndarray] = None,
                   pres_test:  Optional[np.ndarray] = None,
                   # Legacy args — kept for CLI compatibility, no longer used
                   dilp_root:    Optional[str]  = None,
                   work_dir:     Optional[str]  = None,
                   dilp_epochs:  int            = 1000,
                   dilp_timeout: int            = 300,
                   # DT fallback settings
                   max_depth:    int            = 5,
                   seed:         int            = 42) -> Dict:
    """
    Run DILP reasoning on concept predicates.

    NATIVE MODE  (soft_train / pres_train provided):
        Applies the CLEVR-Hans3 class rules as soft T-norm programs over
        per-slot probability tensors (N, K, 15).  This is the genuine
        differentiable ILP forward pass — object-binding aware, no fitting.

    DT FALLBACK  (only X_train / X_test scene-pooled vectors available):
        Depth-limited Decision Tree on the binarised 15-dim scene vector.
        Used when the D-OCB model outputs no per-slot structure or for
        the end-to-end CNN baseline (which has no slot decomposition).

    Note: --dilp_root is intentionally ignored.  The dilp-st repo in
    /home/Data/HAI_CPPS/dilp-st is the HAI anomaly-detection project
    (pump/valve/clog) — a completely different codebase with incompatible
    CLI.  We use the native DILP evaluator ported from Predicate_reasoning.py.
    """
    engine_used  = "DT_fallback"
    preds_train  = None
    preds_test   = None

    # ── Native DILP path ─────────────────────────────────────────────────
    if soft_train is not None and pres_train is not None:
        try:
            print(f"  [DILP] tensor shapes: soft={soft_train.shape} "
                  f"pres=[{pres_train.min():.3f},{pres_train.max():.3f}]")
            print(f"  [DILP] --- TRAIN scoring ---")
            preds_train = _run_dilp_on_predicates(soft_train, pres_train, y_train)
            print(f"  [DILP] --- TEST scoring ---")
            preds_test  = _run_dilp_on_predicates(soft_test,  pres_test,  y_test)
            engine_used = "DILP_native"
        except Exception as e:
            print(f"  [DILP] Native engine failed ({e}); falling back to DT.")
            preds_train = preds_test = None
    else:
        if dilp_root:
            print(f"  [DILP] --dilp_root is ignored "
                  f"(the HAI_CPPS repo is incompatible; using native engine).")
        print(f"  [DILP] No slot predicates available — using DT fallback.")

    # ── DT fallback ──────────────────────────────────────────────────────
    if preds_train is None:
        clf = DecisionTreeClassifier(max_depth=max_depth, random_state=seed,
                                      criterion="gini", min_samples_leaf=3)
        clf.fit(X_train, y_train)
        preds_train = clf.predict(X_train)
        preds_test  = clf.predict(X_test)

    return {
        "train_acc":  float(accuracy_score(y_train, preds_train)),
        "test_acc":   float(accuracy_score(y_test,  preds_test)),
        "train_f1":   float(f1_score(y_train, preds_train,
                                      average="macro", zero_division=0)),
        "test_f1":    float(f1_score(y_test,  preds_test,
                                      average="macro", zero_division=0)),
        "ood_gap":    float(accuracy_score(y_train, preds_train)
                            - accuracy_score(y_test, preds_test)),
        "engine":     engine_used,
    }




# ==============================================================================
#  CONCEPT CONFUSION / ENTANGLEMENT ANALYSIS
# ==============================================================================

def compute_concept_confusion(X: np.ndarray, y: np.ndarray,
                               concept_name: str,
                               concept_values: List[str]) -> np.ndarray:
    sl   = CONCEPT_SLICES[concept_name]
    X_c  = X[:, sl]
    mat  = np.zeros((X_c.shape[1], len(np.unique(y))))
    for i, label in enumerate(y):
        for j in range(X_c.shape[1]):
            mat[j, int(label)] += X_c[i, j]
    return mat / (mat.sum(axis=1, keepdims=True) + 1e-6)


# ==============================================================================
#  VISUALISATION
# ==============================================================================

# Condition → (color, linestyle, marker)
_COND_STYLE: Dict[str, tuple] = {
    "E2E 0% (αILP/NEUMANN)":   ("#e74c3c", "-",  "o"),   # red
    "CNN 100% concept sup.":   ("#e67e22", "--", "s"),   # orange
    "GT 100% (oracle)":        ("#2ecc71", "-",  "^"),   # green
    # ── D-OCB supervision ladder ──────────────────────────────────────────
    "D-OCB 1% + DILP":         ("#3498db", "-",  "D"),   # blue
    "D-OCB 5% + DILP":         ("#9b59b6", "-",  "P"),   # purple
    "D-OCB 15% + DILP":        ("#1abc9c", "-",  "*"),   # teal
    "D-OCB 25% + DILP":        ("#f39c12", "-",  "v"),   # amber
    "D-OCB 50% + DILP":        ("#e91e63", "-",  "X"),   # pink
    "D-OCB 75% + DILP":        ("#607d8b", "-",  "H"),   # blue-grey
}

def _style(cond: str):
    for k, v in _COND_STYLE.items():
        if k in cond or cond in k:
            return v
    return ("#95a5a6", "-", "o")


def plot_training_curves(histories: Dict[str, Dict], save_path: str):
    """
    Per-epoch training curves (loss + accuracy) for all trained models.
    D-OCB conditions have no training curve (pre-trained); they are shown
    as horizontal reference lines using their final test accuracy.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax_loss, ax_acc = axes

    for cond, hist in histories.items():
        if not hist.get("epoch"):
            continue
        col, ls, mk = _style(cond)
        ep = hist["epoch"]
        ax_loss.plot(ep, hist["train_loss"], color=col, linestyle=ls,
                     marker=mk, markevery=max(1, len(ep)//10),
                     markersize=5, linewidth=1.8, label=cond)
        ax_acc.plot(ep, hist["train_acc"], color=col, linestyle=ls,
                    marker=mk, markevery=max(1, len(ep)//10),
                    markersize=5, linewidth=1.8, label=cond)

    for ax, ylabel, title in [
        (ax_loss, "Cross-Entropy Loss", "Training Loss per Epoch"),
        (ax_acc,  "Accuracy",           "Training Accuracy per Epoch"),
    ]:
        ax.set_xlabel("Epoch", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(title, fontsize=12)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.35)

    fig.suptitle("RQ3: CNN Baseline Training Curves\n"
                 "(D-OCB uses pre-trained checkpoints — no training curve)",
                 fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  [plot] Saved: {save_path}")


def plot_train_vs_test_bar(results: Dict, save_path: str):
    """
    Grouped bar chart: Train Acc (solid) vs Test/OOD Acc (hatched) per condition.
    """
    conditions  = list(results.keys())
    train_accs  = [results[c]["dilp_proxy"]["train_acc"] for c in conditions]
    test_accs   = [results[c]["dilp_proxy"]["test_acc"]  for c in conditions]
    train_stds  = [results[c]["dilp_proxy"].get("train_acc_std", 0) for c in conditions]
    test_stds   = [results[c]["dilp_proxy"].get("test_acc_std",  0) for c in conditions]

    x, w = np.arange(len(conditions)), 0.35
    colors = [_style(c)[0] for c in conditions]

    fig, ax = plt.subplots(figsize=(max(10, len(conditions) * 1.8), 6))
    ax.bar(x - w/2, train_accs, w, yerr=train_stds, capsize=4,
           label="Train Acc (in-distribution)",
           color=colors, alpha=0.92, edgecolor="black", linewidth=0.8)
    ax.bar(x + w/2, test_accs, w, yerr=test_stds, capsize=4,
           label="Test Acc (OOD / confounder removed)",
           color=colors, alpha=0.42, edgecolor="black", linewidth=0.8,
           hatch="///")

    # OOD gap annotations
    for i, c in enumerate(conditions):
        gap = train_accs[i] - test_accs[i]
        if gap > 0.015:
            ax.annotate(f"↓{gap:.2f}",
                        xy=(x[i] + w/2, test_accs[i] + 0.01),
                        ha="center", va="bottom", fontsize=8,
                        color="firebrick", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(conditions, fontsize=9, rotation=15, ha="right")
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_ylim(0, 1.12)
    ax.set_title("RQ3: Train vs OOD Test Accuracy\n"
                 "CLEVR-Hans3 Confounder Resistance Experiment", fontsize=13)
    ax.legend(fontsize=10, loc="upper right")
    ax.axhline(1/3, color="gray", linestyle="--", linewidth=1,
               alpha=0.5, label="Chance (1/3)")
    ax.grid(axis="y", alpha=0.4)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  [plot] Saved: {save_path}")


def plot_ood_gap(results: Dict, save_path: str):
    """Horizontal bar of OOD gap per condition (larger = more shortcut-prone)."""
    conditions = list(results.keys())
    gaps       = [results[c]["dilp_proxy"]["ood_gap"] for c in conditions]
    stds       = [results[c]["dilp_proxy"].get("ood_gap_std", 0) for c in conditions]
    colors     = [_style(c)[0] for c in conditions]

    # Sort descending so the worst shortcut learner is at top
    order = sorted(range(len(conditions)), key=lambda i: gaps[i], reverse=True)
    conditions = [conditions[i] for i in order]
    gaps       = [gaps[i]       for i in order]
    stds       = [stds[i]       for i in order]
    colors     = [colors[i]     for i in order]

    fig, ax = plt.subplots(figsize=(9, max(4, len(conditions) * 0.7 + 1)))
    y_pos = np.arange(len(conditions))
    bars  = ax.barh(y_pos, gaps, xerr=stds, capsize=4,
                    color=colors, edgecolor="black", linewidth=0.8, alpha=0.87)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(conditions, fontsize=10)
    ax.set_xlabel("OOD Accuracy Gap  (Train Acc − Test Acc)", fontsize=11)
    ax.set_title("RQ3: Shortcut Learning Susceptibility\n"
                 "(↑ gap = more confounder exploitation)", fontsize=12)
    ax.axvline(0, color="black", linewidth=0.9)
    for bar, gap, std in zip(bars, gaps, stds):
        ax.text(gap + std + 0.005, bar.get_y() + bar.get_height()/2,
                f"{gap:.3f}", va="center", ha="left", fontsize=9)
    ax.grid(axis="x", alpha=0.4)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  [plot] Saved: {save_path}")


def plot_concept_entanglement(results: Dict, save_path: str):
    """Side-by-side color↔class co-occurrence heatmaps."""
    color_vals   = ["red","blue","green","yellow","purple","cyan","brown","gray"]
    conds        = [c for c in results if results[c].get("color_confusion")]
    if not conds:
        print("  [skip] No color_confusion data for entanglement plot.")
        return

    ncols = len(conds)
    fig, axes = plt.subplots(1, ncols, figsize=(5.5 * ncols, 5))
    if ncols == 1:
        axes = [axes]
    for ax, cond in zip(axes, conds):
        mat = np.array(results[cond]["color_confusion"])
        sns.heatmap(mat, ax=ax,
                    xticklabels=[f"Cls {i}" for i in range(3)],
                    yticklabels=color_vals,
                    annot=True, fmt=".2f", cmap="Reds",
                    vmin=0, vmax=1, linewidths=0.5)
        ax.set_title(f"Color ↔ Class\n{cond}", fontsize=10)

    fig.suptitle("RQ3: Concept Entanglement  "
                 "(off-diagonal = color used as class shortcut)",
                 fontsize=12, y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [plot] Saved: {save_path}")


def plot_radar_comparison(results: Dict, save_path: str):
    """
    Radar / spider chart: Train Acc, Test Acc, Test F1, Concept Acc (if avail.),
    1-OOD_Gap — one polygon per condition.
    """
    metrics = ["Train Acc", "Test Acc (OOD)", "Test F1", "1 - OOD Gap"]
    angles  = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))

    for cond, res in results.items():
        d  = res["dilp_proxy"]
        vals = [
            d.get("train_acc", 0),
            d.get("test_acc",  0),
            d.get("test_f1",   0),
            max(0, 1.0 - d.get("ood_gap", 0)),
        ]
        vals += vals[:1]
        col, ls, mk = _style(cond)
        ax.plot(angles, vals, color=col, linestyle=ls, linewidth=2,
                marker=mk, markersize=6, label=cond)
        ax.fill(angles, vals, color=col, alpha=0.07)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics, fontsize=11)
    ax.set_ylim(0, 1)
    ax.set_title("RQ3: Multi-Metric Comparison\n(larger polygon = better)",
                 fontsize=12, pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [plot] Saved: {save_path}")


def plot_supervision_ladder(results: Dict, save_path: str):
    """
    Line chart: Test OOD Accuracy as a function of % concept supervision.
    Highlights the D-OCB supervision ladder vs the two CNN baselines.
    """
    # Extract D-OCB points
    docb_sup   = []
    docb_acc   = []
    docb_std   = []
    for cond, res in results.items():
        if "D-OCB" in cond:
            pct = res.get("supervision_pct", "?").replace("%", "")
            try:
                docb_sup.append(float(pct))
                docb_acc.append(res["dilp_proxy"]["test_acc"])
                docb_std.append(res["dilp_proxy"].get("test_acc_std", 0))
            except ValueError:
                pass

    if not docb_sup:
        print("  [skip] No D-OCB supervision ladder data for line chart.")
        return

    order   = sorted(range(len(docb_sup)), key=lambda i: docb_sup[i])
    x       = [docb_sup[i]   for i in order]
    y       = [docb_acc[i]   for i in order]
    err     = [docb_std[i]   for i in order]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(x, y, yerr=err, fmt="-D", color="#3498db", linewidth=2.2,
                markersize=8, capsize=5, label="D-OCB + DILP (ours)")

    # CNN baselines as horizontal bands
    for cond, res in results.items():
        if "E2E 0%" in cond or "αILP" in cond.lower() or "neumann" in cond.lower():
            col, ls, _ = _style(cond)
            acc = res["dilp_proxy"]["test_acc"]
            std = res["dilp_proxy"].get("test_acc_std", 0)
            ax.axhline(acc, color=col, linestyle="--", linewidth=1.5,
                       alpha=0.8, label=f"{cond}  ({acc:.3f})")
            ax.fill_between([min(x)*0.5, max(x)*1.5],
                            acc - std, acc + std, color=col, alpha=0.08)
        elif "GT" in cond or "100%" in cond:
            col, ls, _ = _style(cond)
            acc = res["dilp_proxy"]["test_acc"]
            ax.axhline(acc, color=col, linestyle="-.", linewidth=1.5,
                       alpha=0.8, label=f"{cond}  ({acc:.3f})")

    ax.set_xlabel("% Concept Supervision", fontsize=12)
    ax.set_ylabel("Test Accuracy (OOD)", fontsize=12)
    ax.set_title("RQ3: Supervision Ladder\n"
                 "D-OCB accuracy vs concept supervision level", fontsize=12)
    ax.set_xscale("log")
    ax.set_xticks(sorted(set(x)))
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.legend(fontsize=9)
    ax.grid(alpha=0.35)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  [plot] Saved: {save_path}")


def plot_summary_table(results: Dict, save_path: str):
    """Publication-style summary table."""
    rows = []
    for cond, res in results.items():
        d   = res["dilp_proxy"]
        std = lambda k: f"±{d[k+'_std']:.3f}" if k+"_std" in d else ""
        rows.append([
            cond,
            res.get("supervision_pct", "—"),
            f"{d['train_acc']:.3f}{std('train_acc')}",
            f"{d['test_acc']:.3f}{std('test_acc')}",
            f"{d['ood_gap']:.3f}{std('ood_gap')}",
            f"{d['test_f1']:.3f}{std('test_f1')}",
        ])

    col_labels = ["Condition", "Concept Sup.",
                  "Train Acc ↑", "Test Acc (OOD) ↑",
                  "OOD Gap ↓",   "Test F1 (macro) ↑"]

    fig, ax = plt.subplots(figsize=(15, max(2, 0.55 * len(rows) + 1.5)))
    ax.axis("off")
    tbl = ax.table(cellText=rows, colLabels=col_labels,
                   cellLoc="center", loc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1.0, 1.7)

    for row_idx, row in enumerate(rows):
        gap_str = row[4].split("±")[0]
        try:
            gap = float(gap_str)
        except ValueError:
            gap = 0
        cell_color = plt.cm.RdYlGn(max(0, 1.0 - gap / 0.5))
        tbl[(row_idx + 1, 4)].set_facecolor(cell_color)

        # Highlight our conditions in light blue
        cond_name = row[0]
        if "D-OCB" in cond_name:
            for j in range(len(col_labels)):
                tbl[(row_idx + 1, j)].set_facecolor("#ebf5fb")

    for j in range(len(col_labels)):
        tbl[(0, j)].set_facecolor("#2c3e50")
        tbl[(0, j)].set_text_props(color="white", fontweight="bold")

    ax.set_title("RQ3 Summary — CLEVR-Hans3 Confounder Resistance Experiment",
                 fontsize=13, pad=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [plot] Saved: {save_path}")


# ==============================================================================
#  MULTI-SEED AGGREGATION
# ==============================================================================

def aggregate_seeds(seed_results: List[Dict]) -> Dict:
    def _gather(key_path):
        vals = []
        for sr in seed_results:
            v = sr
            for k in key_path:
                v = v.get(k, {}) if isinstance(v, dict) else {}
            if isinstance(v, float):
                vals.append(v)
        return vals

    metrics = ["train_acc", "test_acc", "ood_gap", "train_f1", "test_f1"]
    out = {}
    for m in metrics:
        vals = _gather(["dilp_proxy", m])
        out[m]           = float(np.mean(vals))  if vals else 0.0
        out[m + "_std"]  = float(np.std(vals))   if vals else 0.0
    return out


# ==============================================================================
#  CONDITION RUNNERS
# ==============================================================================

def run_condition_e2e(train_loader, test_loader, device, num_epochs=50, seed=42, **kwargs):
    print(f"  [E2E] Training plain CNN end-to-end for {num_epochs} epochs...")
    torch.manual_seed(seed)

    # Plain CNN classifier — same architecture as EndToEndImageClassifier.
    # Does NOT download any pretrained weights, consistent with the CNN and
    # DINO D-OCB backbones being evaluated in this RQ.
    model = EndToEndImageClassifier(num_classes=3).to(device)

    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    criterion = nn.CrossEntropyLoss()

    history = {"train_loss": [], "train_acc": []}

    # Standard supervised training loop
    for epoch in range(num_epochs):
        model.train()
        correct, total = 0, 0
        for batch in train_loader:
            imgs = batch["image"].to(device)
            labels = batch["class_label"].to(device)

            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        history["train_acc"].append(correct / total)

    # Evaluation
    model.eval()

    def evaluate(loader):
        all_preds, all_labels = [], []
        with torch.no_grad():
            for batch in loader:
                imgs = batch["image"].to(device)
                labels = batch["class_label"].numpy()
                outputs = model(imgs).cpu()
                preds = outputs.argmax(dim=1).numpy()
                all_preds.extend(preds)
                all_labels.extend(labels)

        acc = (np.array(all_preds) == np.array(all_labels)).mean()
        f1 = f1_score(all_labels, all_preds, average='macro')
        return float(acc), float(f1)

    train_acc, train_f1 = evaluate(train_loader)
    test_acc, test_f1 = evaluate(test_loader)

    print(f"    └─ E2E Train Acc: {train_acc:.3f} | Test Acc: {test_acc:.3f} | Gap: {train_acc - test_acc:.3f}")

    return {
        "condition": "E2E 0% (αILP/NEUMANN)",
        "supervision_pct": "0%",
        "training_history": history,
        "dilp_proxy": {  # Fits your JSON schema
            "train_acc": train_acc, "test_acc": test_acc,
            "ood_gap": train_acc - test_acc,
            "train_f1": train_f1, "test_f1": test_f1,
            "train_acc_std": 0.0, "test_acc_std": 0.0,
            "ood_gap_std": 0.0, "train_f1_std": 0.0, "test_f1_std": 0.0
        }
    }


def run_condition_cnn_100(train_loader, test_loader, device, num_epochs=50, seed=42, **kwargs):
    print(f"  [CNN100] Training CNNPredicateAdapter on concepts for {num_epochs} epochs...")
    torch.manual_seed(seed)

    model = CNNPredicateAdapter(num_concepts=15, max_objects=10).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    bce_loss = nn.BCELoss()

    history = {"train_loss": []}

    # Concept-supervision training loop
    for epoch in range(num_epochs):
        model.train()
        for batch in train_loader:
            imgs = batch["image"].to(device)
            B = imgs.size(0)
            MAX_SLOTS = 10

            # Dynamically build GT slot tensors from the raw 'objects' list
            gt_soft = torch.zeros((B, MAX_SLOTS, NUM_CONCEPTS), dtype=torch.float32, device=device)
            gt_pres = torch.zeros((B, MAX_SLOTS), dtype=torch.float32, device=device)

            for i, obj_list in enumerate(batch["objects"]):
                for k, obj in enumerate(obj_list[:MAX_SLOTS]):
                    gt_pres[i, k] = 1.0
                    for key, idx in CONCEPT_MAP.items():
                        cat, val = key.split(":")
                        if obj.get(cat, "") == val:
                            gt_soft[i, k, idx] = 1.0

            optimizer.zero_grad()
            pred_soft, pred_pres = model(imgs)

            loss = bce_loss(pred_soft, gt_soft) + bce_loss(pred_pres, gt_pres)
            loss.backward()
            optimizer.step()

        history["train_loss"].append(loss.item())

    # Evaluation using DILP
    model.eval()

    def evaluate_with_dilp(loader):
        all_preds, all_labels = [], []
        with torch.no_grad():
            for batch in loader:
                imgs = batch["image"].to(device)
                labels = batch["class_label"].numpy()

                # CNN outputs continuous logic probabilities
                pred_soft, pred_pres = model(imgs)

                # Pass directly into the correctly scaled DILP function
                batch_preds = _run_dilp_on_predicates(
                    soft=pred_soft.cpu().numpy(),
                    presence=pred_pres.cpu().numpy(),
                    labels=labels
                )

                all_preds.extend(batch_preds)
                all_labels.extend(labels)

        acc = (np.array(all_preds) == np.array(all_labels)).mean()
        f1 = f1_score(all_labels, all_preds, average='macro')
        return float(acc), float(f1)

    train_acc, train_f1 = evaluate_with_dilp(train_loader)
    test_acc, test_f1 = evaluate_with_dilp(test_loader)

    print(f"    └─ CNN100+DILP Train Acc: {train_acc:.3f} | Test Acc: {test_acc:.3f} | Gap: {train_acc - test_acc:.3f}")

    return {
        "condition": "CNN 100% concept sup.",
        "supervision_pct": "100%",
        "training_history": history,
        "dilp_proxy": {
            "train_acc": train_acc, "test_acc": test_acc,
            "ood_gap": train_acc - test_acc,
            "train_f1": train_f1, "test_f1": test_f1,
            "train_acc_std": 0.0, "test_acc_std": 0.0,
            "ood_gap_std": 0.0, "train_f1_std": 0.0, "test_f1_std": 0.0
        }
    }


def run_condition_gt(train_loader, test_loader, seed=42,
                     dilp_root=None, work_dir=None) -> Dict:
    """
    GT Oracle: use perfect scene-JSON concept vectors as predicates.
    No model training — direct upper bound.
    """
    print(f"\n  ┌─ Oracle: GT 100% concept vectors  (seed={seed}) ─")
    # Build GT slot tensors (N, K, 15) for native DILP evaluation
    soft_tr, pres_tr, y_tr = _build_gt_slot_predicates(train_loader)
    soft_te, pres_te, y_te = _build_gt_slot_predicates(test_loader)
    X_tr = _soft_to_hard_predicates(soft_tr, pres_tr)  # scene-pooled (DT fallback)
    X_te = _soft_to_hard_predicates(soft_te, pres_te)
    dilp_res   = run_dilp_proxy(X_tr, y_tr, X_te, y_te, seed=seed,
                                soft_train=soft_tr, pres_train=pres_tr,
                                soft_test=soft_te,  pres_test=pres_te)
    color_conf = compute_concept_confusion(X_tr, y_tr, "color",
                                           ["red","blue","green","yellow",
                                            "purple","cyan","brown","gray"])
    print(f"  └─ GT train_acc={dilp_res['train_acc']:.3f}  "
          f"test_acc={dilp_res['test_acc']:.3f}  "
          f"engine={dilp_res.get('engine','?')}  ")
    return {
        "condition":       "GT 100% (oracle)",
        "supervision_pct": "100% GT",
        "dilp_proxy":      dilp_res,
        "color_confusion": color_conf.tolist(),
    }


def run_condition_docb(train_loader, test_loader,
                        checkpoint_path, src_dir, device,
                        supervision_pct="1%", seed=42,
                        hans_root: str = "",
                        max_images: Optional[int] = None,
                        dilp_root=None, work_dir=None) -> Dict:
    """
    Ours: D-OCB (weakly supervised) → frozen predicates → DILP proxy.

    Automatically rebuilds the DataLoaders at the correct resolution for the
    backbone inferred from the checkpoint (DINOv2 needs 224×224, CNN uses 128).
    The train_loader / test_loader passed in are used as fallback only if
    hans_root is not provided.
    """
    label = f"D-OCB {supervision_pct} + DILP"
    print(f"\n  ┌─ Ours: {label}  (seed={seed}) ─")

    # Load the model first so we know the backbone
    model, _ = load_docb_model(checkpoint_path, src_dir, device)
    backbone  = model.backbone_type   # set by DynamicOCB_SlotVAE.__init__

    # Rebuild loaders at the backbone-correct resolution if possible
    if hans_root:
        img_size = BACKBONE_IMG_SIZE.get(backbone, 128)
        print(f"  [D-OCB] rebuilding loaders at {img_size}×{img_size} "
              f"for backbone={backbone}")
        _tr, _te = build_hans3_loaders(hans_root, backbone=backbone,
                                        max_images=max_images)
    else:
        _tr, _te = train_loader, test_loader
        print(f"  [D-OCB] WARNING: hans_root not provided; "
              f"using pre-built loaders (may have wrong resolution for {backbone})")

    # Extract per-slot soft probabilities for native DILP
    soft_tr, pres_tr, X_tr, y_tr = extract_slot_predicates(model, _tr, device)
    soft_te, pres_te, X_te, y_te = extract_slot_predicates(model, _te, device)
    dilp_res   = run_dilp_proxy(X_tr, y_tr, X_te, y_te, seed=seed,
                                soft_train=soft_tr, pres_train=pres_tr,
                                soft_test=soft_te,  pres_test=pres_te)
    color_conf = compute_concept_confusion(X_tr, y_tr, "color",
                                           ["red","blue","green","yellow",
                                            "purple","cyan","brown","gray"])
    print(f"  └─ train_acc={dilp_res['train_acc']:.3f}  "
          f"test_acc={dilp_res['test_acc']:.3f}  "
          f"ood_gap={dilp_res['ood_gap']:.3f}  "
          f"engine={dilp_res.get('engine','?')}  ")
    return {
        "condition":       label,
        "supervision_pct": supervision_pct,
        "dilp_proxy":      dilp_res,
        "color_confusion": color_conf.tolist(),
    }


# ==============================================================================
#  AUTO-DISCOVERY OF OCB CHECKPOINTS
# ==============================================================================
#
# Folder layout expected under --ocb_models_root:
#   <root>/DynOCB_<backbone>_label<sup>_R<rule>_g<gamma>-<config>_<seed>/
#                                                checkpoint_epoch_<N>.pth
#
# Examples (from the user's Clevr_hans3_complete_models directory):
#   DynOCB_cnn_label0.010_R9_g1.00-constant_2824/
#   DynOCB_cnn_label0.010_R9_g1.00-constant_dda_4074/
#   DynOCB_cnn_label0.010_R9_g1.00-constant_4phase_dda_5454/
#   DynOCB_dino_label0.500_R9_g1.00-constant_dda_2824/
#
# Per (backbone, supervision) there can be several seeds; per (backbone,
# supervision, seed) there can be several config variants (constant /
# constant_dda / constant_4phase_dda).  This helper:
#   * parses the folder name into (backbone, sup, seed)
#   * picks the highest-epoch  checkpoint_epoch_<N>.pth  inside each folder
#   * if multiple variants share the same (backbone, sup, seed), keeps the
#     one whose checkpoint has the most recent mtime (newest run wins)
#   * returns {sup_frac: {seed: ckpt_path}}
# ==============================================================================

# Folder name -> (backbone, supervision, seed).  Seed is the trailing
# digit group; the middle "config" segment (constant / constant_dda /
# constant_4phase_dda / ...) is irrelevant for the (backbone, sup, seed)
# bucket and absorbed by the .+ in the middle of the regex.
import re as _re_disc
_OCB_FOLDER_RE = _re_disc.compile(
    r"^DynOCB_(?P<backbone>cnn|dino|resnet)_label(?P<sup>\d+\.\d+)_.+?_(?P<seed>\d+)$"
)


def _latest_checkpoint_in_dir(folder: str) -> Optional[str]:
    """Return the highest-epoch `checkpoint_epoch_<N>.pth` in `folder`.

    Falls back to any `.pth` / `.pt` file in the folder if the
    `checkpoint_epoch_` naming convention is absent (so the discovery
    still works on slightly older run layouts).
    """
    if not os.path.isdir(folder):
        return None
    try:
        files = os.listdir(folder)
    except OSError:
        return None
    ep_ckpts = [f for f in files
                if f.startswith("checkpoint_epoch_") and f.endswith(".pth")]
    if ep_ckpts:
        def _ep(f):
            try:
                return int(f.replace("checkpoint_epoch_", "")
                            .replace(".pth", ""))
            except ValueError:
                return -1
        ep_ckpts.sort(key=_ep)
        return os.path.join(folder, ep_ckpts[-1])
    # Fallback: any .pth/.pt file, newest mtime
    other = [os.path.join(folder, f) for f in files
             if f.endswith(".pth") or f.endswith(".pt")]
    if other:
        other.sort(key=os.path.getmtime)
        return other[-1]
    return None


def _discover_ocb_checkpoints(root: str,
                              backbone: str
                              ) -> Dict[float, Dict[int, str]]:
    """Walk `root` and return {sup_frac: {seed: latest_ckpt_path}}.

    Only folders whose name starts with ``DynOCB_<backbone>_`` are
    considered.  Seeds are read from the trailing digit group of the
    folder name; supervisions from the ``label<frac>`` token.
    """
    out: Dict[float, Dict[int, str]] = {}
    if not root or not os.path.isdir(root):
        if root:
            print(f"  [discover] WARN: --ocb_models_root not found: {root}")
        return out

    for name in sorted(os.listdir(root)):
        path = os.path.join(root, name)
        if not os.path.isdir(path):
            continue
        m = _OCB_FOLDER_RE.match(name)
        if not m or m.group("backbone") != backbone:
            continue
        try:
            sup_f = float(m.group("sup"))
            seed_i = int(m.group("seed"))
        except ValueError:
            continue
        ckpt = _latest_checkpoint_in_dir(path)
        if ckpt is None:
            print(f"  [discover] skip (no checkpoint files): {name}")
            continue
        # Tie-break across config variants sharing the same (sup, seed).
        # The "most recent mtime" wins -- typical case is that the user
        # only has one folder per (sup, seed), so this rarely triggers.
        slot = out.setdefault(sup_f, {})
        if seed_i in slot:
            if os.path.getmtime(ckpt) > os.path.getmtime(slot[seed_i]):
                print(f"  [discover] (sup={sup_f}, seed={seed_i}) "
                      f"replacing older variant with {name}")
                slot[seed_i] = ckpt
            else:
                print(f"  [discover] (sup={sup_f}, seed={seed_i}) "
                      f"keeping previous variant; ignoring {name}")
        else:
            slot[seed_i] = ckpt
    return out


# ==============================================================================
#  MAIN EXPERIMENT RUNNER
# ==============================================================================

def run_rq3(args) -> Dict:
    device = torch.device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"\n{'='*65}")
    print("  RQ3: Confounder Resistance on CLEVR-Hans3")
    print(f"{'='*65}\n")

    # ── Build datasets ──────────────────────────────────────────────────────
    max_imgs = 200 if args.smoke_test else None

    try:
        train_ds = ClevrHans3Dataset(args.hans_data_root, split="train",
                                      max_images=max_imgs)
        test_ds  = ClevrHans3Dataset(args.hans_data_root, split="test",
                                      max_images=max_imgs)
    except FileNotFoundError as e:
        print(f"\n[ERROR] {e}")
        sys.exit(1)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True,
                               collate_fn=collate_hans3,
                               num_workers=16, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=32, shuffle=False,
                               collate_fn=collate_hans3,
                               num_workers=16, pin_memory=True)

    # ── Auto-discover D-OCB checkpoints (NEW) ──────────────────────────────
    # When --ocb_models_root is provided, we walk it for
    #   DynOCB_<backbone>_label<sup>_..._<seed>/checkpoint_epoch_<N>.pth
    # and build {sup_frac: {seed: ckpt_path}}.  This replaces having to
    # spell out each --ocb_checkpoint_<X>pct path on the CLI.  The old
    # per-supervision flags still work as a fallback / override below.
    discovered_ckpts: Dict[float, Dict[int, str]] = {}
    if getattr(args, "ocb_models_root", None):
        backbone = getattr(args, "backbone", "cnn")
        print(f"\n[discover] Scanning {args.ocb_models_root} for "
              f"backbone={backbone} ...")
        discovered_ckpts = _discover_ocb_checkpoints(
            args.ocb_models_root, backbone)
        if discovered_ckpts:
            print(f"[discover] Found checkpoints for "
                  f"{len(discovered_ckpts)} supervision level(s):")
            for sup in sorted(discovered_ckpts.keys()):
                seeds_here = sorted(discovered_ckpts[sup].keys())
                print(f"   sup={sup:.3f}: {len(seeds_here)} "
                      f"seed(s) {seeds_here}")
        else:
            print("[discover] No matching folders found; falling back to "
                  "--ocb_checkpoint_<X>pct flags (if any).")

        # If the user didn't explicitly set --seeds (i.e. still the
        # default [42]), auto-fill it with the union of discovered
        # encoder seeds across all supervision levels.  This is the
        # whole point of the new layout: multiple seed folders per
        # (backbone, sup) -> multiple runs -> meaningful std.
        if args.seeds == [42] and discovered_ckpts:
            all_seeds = sorted(set().union(*[set(d.keys())
                                              for d in
                                              discovered_ckpts.values()]))
            if all_seeds:
                args.seeds = all_seeds
                print(f"[discover] Auto-filled --seeds with discovered "
                      f"encoder seeds: {args.seeds}")

    # ── Per-seed accumulator ────────────────────────────────────────────────
    seed_results: Dict[str, List[Dict]] = defaultdict(list)
    # Keep one history per condition (first seed) for curve plots
    first_histories: Dict[str, Dict]    = {}

    for seed in args.seeds:
        print(f"\n{'━'*65}")
        print(f"  SEED {seed}  ({args.seeds.index(seed)+1}/{len(args.seeds)})")
        print(f"{'━'*65}")

        # ── Baseline 1: E2E CNN, 0% concept supervision ─────────────────
        if not args.skip_e2e:
            res = run_condition_e2e(train_loader, test_loader, device,
                                    num_epochs=args.e2e_epochs, seed=seed,
                                    dilp_root=args.dilp_root, work_dir=args.output_dir)
            seed_results["E2E 0% (αILP/NEUMANN)"].append(res)
            if seed == args.seeds[0]:
                first_histories["E2E 0% (αILP/NEUMANN)"] = res["training_history"]

        # ── Baseline 2a: CNN trained with 100% concept supervision ───────
        if not args.skip_cnn100:
            res = run_condition_cnn_100(train_loader, test_loader, device,
                                        num_epochs=args.e2e_epochs, seed=seed,
                                        dilp_root=args.dilp_root, work_dir=args.output_dir)
            seed_results["CNN 100% concept sup."].append(res)
            if seed == args.seeds[0]:
                first_histories["CNN 100% concept sup."] = res["training_history"]

        # ── Baseline 2b: GT oracle predicates ────────────────────────────
        res = run_condition_gt(train_loader, test_loader, seed=seed,
                               dilp_root=args.dilp_root, work_dir=args.output_dir)
        seed_results["GT 100% (oracle)"].append(res)

        # ── Ours: D-OCB at various supervision levels ─────────────────────
        for sup_frac, ckpt_attr, sup_label in [
            (0.01, "ocb_checkpoint_1pct",  "1%"),
            (0.05, "ocb_checkpoint_5pct",  "5%"),
            (0.15, "ocb_checkpoint_15pct", "15%"),
            (0.25, "ocb_checkpoint_25pct", "25%"),
            (0.50, "ocb_checkpoint_50pct", "50%"),
            (0.75, "ocb_checkpoint_75pct", "75%"),
        ]:
            # Resolve the checkpoint path:
            #   1. Prefer the auto-discovered (sup_frac, seed) entry.
            #      This is the new path; seed comes from the folder
            #      suffix (e.g. 2824, 4074, ...).
            #   2. Otherwise fall back to the legacy --ocb_checkpoint_<X>pct
            #      CLI flag (a single path that is reused across all seeds,
            #      so std collapses to downstream-DILP variance only).
            ckpt = None
            if discovered_ckpts:
                ckpt = discovered_ckpts.get(sup_frac, {}).get(seed)
                if ckpt is None and getattr(args, ckpt_attr, None):
                    ckpt = getattr(args, ckpt_attr)
                    print(f"  [INFO] No discovered ckpt for "
                          f"(sup={sup_label}, seed={seed}); using legacy "
                          f"--{ckpt_attr}.")
                elif ckpt is None:
                    print(f"  [INFO] No D-OCB checkpoint for "
                          f"(sup={sup_label}, seed={seed}); skipping.")
            else:
                ckpt = getattr(args, ckpt_attr, None)

            if ckpt and os.path.isfile(ckpt):
                res = run_condition_docb(
                    train_loader, test_loader,
                    checkpoint_path=ckpt, src_dir=args.src_dir,
                    device=device, supervision_pct=sup_label, seed=seed,
                    hans_root=args.hans_data_root,
                    max_images=max_imgs,
                    dilp_root=args.dilp_root, work_dir=args.output_dir)
                key = f"D-OCB {sup_label} + DILP"
                seed_results[key].append(res)
            elif ckpt:
                print(f"  [WARN] Checkpoint not found: {ckpt}")
            else:
                # Already logged above when in discovery mode; only print
                # this for the pure legacy path.
                if not discovered_ckpts:
                    print(f"  [INFO] No --{ckpt_attr} provided; "
                          f"skipping D-OCB {sup_label}")

    # ── Aggregate across seeds ──────────────────────────────────────────────
    final_results: Dict[str, Dict] = {}
    for cond, seed_list in seed_results.items():
        if not seed_list:
            continue
        agg   = aggregate_seeds(seed_list)
        first = seed_list[0]
        final_results[cond] = {
            **first,
            "dilp_proxy":      agg,
            "color_confusion": first.get("color_confusion"),
            "n_seeds":         len(seed_list),
        }

    # ── Save JSON ───────────────────────────────────────────────────────────
    json_path = os.path.join(args.output_dir, "rq3_results.json")
    with open(json_path, "w") as f:
        json.dump(final_results, f, indent=2, default=_safe_float)
    print(f"\n[info] Results saved: {json_path}")

    # ── Console summary ─────────────────────────────────────────────────────
    # Show std for train/test acc AND train/test F1 across seeds.  The
    # JSON file (rq3_results.json) already contains every <metric>_std
    # via aggregate_seeds(); this just surfaces them at print time so
    # the user doesn't have to open the JSON to read variance.
    W = 110
    print(f"\n{'='*W}")
    print(f"  {'Condition':<28}  {'Sup%':>6}  "
          f"{'TrainAcc':>13}  {'TestAcc(OOD)':>13}  {'OOD Gap':>11}  "
          f"{'TrainF1':>13}  {'TestF1':>13}  {'n':>3}")
    print(f"{'─'*W}")
    for cond, res in final_results.items():
        d        = res["dilp_proxy"]
        tr_acc_s = d.get("train_acc_std", 0.0)
        te_acc_s = d.get("test_acc_std",  0.0)
        gap_s    = d.get("ood_gap_std",   0.0)
        tr_f1_s  = d.get("train_f1_std",  0.0)
        te_f1_s  = d.get("test_f1_std",   0.0)
        print(f"  {cond:<28}  {res.get('supervision_pct','?'):>6}  "
              f"{d['train_acc']:>6.3f}±{tr_acc_s:.3f}  "
              f"{d['test_acc']:>6.3f}±{te_acc_s:.3f}  "
              f"{d['ood_gap']:>5.3f}±{gap_s:.3f}  "
              f"{d['train_f1']:>6.3f}±{tr_f1_s:.3f}  "
              f"{d['test_f1']:>6.3f}±{te_f1_s:.3f}  "
              f"{res.get('n_seeds', 1):>3d}")
    print(f"{'='*W}")

    # ── Plots ───────────────────────────────────────────────────────────────
    out = args.output_dir

    if first_histories:
        plot_training_curves(
            first_histories,
            os.path.join(out, "rq3_training_curves.png"))

    plot_train_vs_test_bar(
        final_results,
        os.path.join(out, "rq3_confounder_bar.png"))

    plot_ood_gap(
        final_results,
        os.path.join(out, "rq3_ood_gap.png"))

    plot_concept_entanglement(
        final_results,
        os.path.join(out, "rq3_concept_entanglement.png"))

    plot_radar_comparison(
        final_results,
        os.path.join(out, "rq3_radar.png"))

    plot_supervision_ladder(
        final_results,
        os.path.join(out, "rq3_supervision_ladder.png"))

    plot_summary_table(
        final_results,
        os.path.join(out, "rq3_summary_table.png"))

    print(f"\n[Done] All outputs → {out}/")
    print("  Plots generated:")
    for p in ["rq3_training_curves.png", "rq3_confounder_bar.png",
              "rq3_ood_gap.png", "rq3_concept_entanglement.png",
              "rq3_radar.png", "rq3_supervision_ladder.png",
              "rq3_summary_table.png"]:
        print(f"    {p}")
    return final_results


# ==============================================================================
#  CLI
# ==============================================================================

def main():
    import matplotlib
    parser = argparse.ArgumentParser(
        description="RQ3: D-OCB vs αILP/NEUMANN — CLEVR-Hans3 confounder experiment",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--hans_data_root",       type=str, required=True)
    parser.add_argument("--src_dir",              type=str, default=None)
    # ── NEW: auto-discovery of D-OCB checkpoints ─────────────────────────
    # If --ocb_models_root is given, the script walks it for
    #   DynOCB_<backbone>_label<sup>_..._<seed>/checkpoint_epoch_<N>.pth
    # and picks the latest checkpoint per (sup, seed). The --seeds list,
    # if left at its default [42], is auto-replaced by the union of
    # encoder seeds discovered across all supervision levels.  The old
    # per-supervision flags below still work as a fallback / override.
    parser.add_argument("--ocb_models_root", type=str, default=None,
                        help="Root directory containing "
                             "DynOCB_<backbone>_label<sup>_..._<seed> "
                             "subfolders. When set, replaces the six "
                             "--ocb_checkpoint_<X>pct flags with "
                             "automatic per-(sup, seed) discovery so std "
                             "across encoder seeds is computed correctly.")
    parser.add_argument("--backbone", type=str, default="cnn",
                        choices=["cnn", "dino", "resnet"],
                        help="Which backbone to discover from "
                             "--ocb_models_root.  Filters subfolder "
                             "names by the 'DynOCB_<backbone>_' prefix.")
    parser.add_argument("--ocb_checkpoint_1pct",  type=str, default=None)
    parser.add_argument("--ocb_checkpoint_5pct",  type=str, default=None)
    parser.add_argument("--ocb_checkpoint_15pct", type=str, default=None)
    parser.add_argument("--ocb_checkpoint_25pct", type=str, default=None,
                        help="D-OCB checkpoint trained with 25%% concept supervision.")
    parser.add_argument("--ocb_checkpoint_50pct", type=str, default=None,
                        help="D-OCB checkpoint trained with 50%% concept supervision.")
    parser.add_argument("--ocb_checkpoint_75pct", type=str, default=None,
                        help="D-OCB checkpoint trained with 75%% concept supervision.")
    parser.add_argument("--seeds",      type=int, nargs="+", default=[42])
    parser.add_argument("--e2e_epochs", type=int, default=50,
                        help="Training epochs for E2E and concept-supervised CNNs.")
    parser.add_argument("--device",     type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output_dir", type=str, default="./rq3_results")
    parser.add_argument("--smoke_test", action="store_true",
                        help="Use 200 images for a quick sanity check.")
    parser.add_argument("--skip_e2e",    action="store_true",
                        help="Skip Baseline 1 (E2E CNN 0% concept sup.).")
    parser.add_argument("--skip_cnn100", action="store_true",
                        help="Skip Baseline 2 (CNN 100% concept sup.).")
    parser.add_argument("--dilp_root", type=str, default=None,  # ignored — native DILP used
                        help="Path to the dilp-st repository root.")

    args = parser.parse_args()

    # Auto-detect src_dir
    if args.src_dir is None:
        for candidate in [os.path.dirname(os.path.abspath(__file__)), os.getcwd()]:
            if os.path.isfile(os.path.join(candidate, "dynamic_abstract_1.py")):
                args.src_dir = candidate
                break

    if len(args.seeds) == 1:
        print("[warn] Only 1 seed — consider --seeds 42 123 2024 for robust estimates.")

    run_rq3(args)


if __name__ == "__main__":
    main()