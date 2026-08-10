"""
==============================================================================
 rq1_clevr_evaluation.py — Unified RQ1 comparison: OCB vs 6 baselines on CLEVR
==============================================================================

WHAT THIS SCRIPT DOES
─────────────────────
Aggregates per-concept accuracy across seven methods, two backbones
(CNN, DINO) and six supervision levels (1, 5, 15, 25, 50, 75%), then
produces three publication-ready figures and two tables (CSV + LaTeX).

The seven methods split into two evaluation modes:

  ─── Mode A · Re-evaluate from checkpoint (train + val per-concept) ───
   1. OCB              (DynamicOCB-SlotVAE)
   2. SlotVAE-KL       (ConceptualMixtureVAE, β = 0.1)
   3. SlotVAE-NoVAE    (SlotAttnNoVAE)
   4. Vanilla + SA     (VanillaCNN_SA / VanillaDINO_SA)

  ─── Mode B · Read existing val-only JSONs (val per-concept only) ─────
   5. CEM              (cem_epoch_metrics_{bb}_{sup}pct_fold{N}.json)
   6. ProbCBM          (probcbm_epoch_metrics_{bb}_{sup}pct_fold{N}.json)
   7. SlotFormer       (slotformer_epoch_metrics_{bb}_{sup}pct_fold{N}.json)

The 5% column is missing for the three Mode-B baselines (they were
trained at 1/15/25/50/75 only).  We REPORT 5% as N/A for those
methods rather than fabricating it.

OUTPUT
──────
  output_dir/
    rq1_summary.csv             flat (method, backbone, sup, split, ...)
    rq1_summary_long.csv        long format for plotting tools
    rq1_table.tex               booktabs LaTeX table for the paper
    rq1_table.md                same content as markdown
    fig_lines_all_methods.png   Figure 1 — 7-method line overlay
    fig_bargrid_2x4.png         Figure 2 — 2x4 grid (backbone × concept)
    fig_train_vs_val_gap.png    Figure 3 — overfitting story (Mode A only)
    fig_lines_per_concept.png   bonus per-concept line plots

USAGE — new unified baseline root (recommended)
────────────────────────────────────────────────
  The three Mode-B baselines (CEM, ProbCBM, SlotFormer) all write their
  *_epoch_metrics_*.json files into per-method sub-folders under a single
  results root:

      results/
        cem/           ← cem_epoch_metrics_{bb}_{sup}pct_fold{N}.json
        probcbm/       ← probcbm_epoch_metrics_*.json
        slotformer/    ← slotformer_epoch_metrics_*.json

  Pass --baselines_dir pointing at that root and the script auto-discovers
  every method / backbone / supervision / fold combination:

  CUDA_VISIBLE_DEVICES=1 python rq1_clevr_evaluation.py \\
      --clevr_data_dir       /home/Data/Dataset/CLEVR_v1.0/images/train \\
      --clevr_scenes_train   /home/Data/Dataset/CLEVR_v1.0/scenes/CLEVR_train_scenes.json \\
      --clevr_val_dir        /home/Data/Dataset/CLEVR_v1.0/images/val \\
      --clevr_scenes_val     /home/Data/Dataset/CLEVR_v1.0/scenes/CLEVR_val_scenes.json \\
      --ocb_dir              "/home/Data/Unified_latent/MORE BASELINES/scripts/runs/rq4" \\
      --slotvae_kl_dir       "/home/Data/Unified_latent/MORE BASELINES/scripts/runs/R4_CNN_Custom_Sweep" \\
      --novae_dir            /home/Data/Reasoning_concepts/slotvae_NoVAE_results \\
      --vansa_dir            /home/Data/Reasoning_concepts/vanilla_plus_SA_results \\
      --baselines_dir        "/home/Data/Unified_latent/MORE BASELINES/results" \\
      --output_dir           ./rq1_paper_figs \\
      --num_workers          16 \\
      --batch_size           64 \\
      --train_eval_samples   3000

  Discovery order under --baselines_dir:
    1. results/cem/           → all cem_epoch_metrics_*.json
    2. results/probcbm/       → all probcbm_epoch_metrics_*.json
    3. results/slotformer/    → all slotformer_epoch_metrics_*.json
    4. results/ (root flat)   → any *.json not already found above (fallback)

  Sub-folder names are matched case-insensitively so "CEM", "cem", "Cem"
  all work.  Files are matched by the standard JSON_RE pattern so backbone
  and supervision are parsed from the filename — no extra flags needed.

USAGE — legacy per-backbone dirs (still supported)
────────────────────────────────────────────────────
  The old six-arg form still works; --baselines_dir takes precedence when
  both are supplied.

  python rq1_clevr_evaluation.py \\
      ...                                                                \\
      --cem_cnn_dir          /path/to/cem_results_cnn \\
      --cem_dino_dir         /path/to/cem_results_dino \\
      --probcbm_cnn_dir      /path/to/probcbm_results_cnn \\
      --probcbm_dino_dir     /path/to/probcbm_results_dino \\
      --slotformer_cnn_dir   /path/to/slotformer_results_CNN \\
      --slotformer_dino_dir  /path/to/slotformer_results_DINO

HONEST NOTES
────────────
  • Folds are counted per (method, backbone, supervision) cell; std is
    0.0 for single-fold cells.  The LaTeX table marks single-fold cells
    with a † dagger so reviewers see this clearly.
  • train_eval_samples caps how many train-set images we run through each
    Mode-A model to estimate train-set per-concept accuracy.  3000 is a
    reasonable trade-off (a few minutes per checkpoint at bs=64); set
    higher for a tighter estimate or 0 to disable train-side eval entirely.
  • Mode-B methods have NO train-side per-concept accuracy in this script;
    they have only what's already in their *_epoch_metrics_*.json files
    (val_per_concept and train_loss only).  This is a real limitation of
    the upstream training scripts, NOT a hack on our side.
==============================================================================
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import time
import warnings
from collections import defaultdict
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

warnings.filterwarnings('ignore', category=UserWarning)

# Heavy deps imported lazily inside Mode-A code paths so Mode-B-only
# users can run this without torch installed.
torch = None
DataLoader = None
transforms = None
linear_sum_assignment = None


# ============================================================================
#  CONSTANTS
# ============================================================================

METHODS_MODE_A   = ['OCB', 'SlotVAE-KL', 'SlotVAE-NoVAE', 'Vanilla+SA']
METHODS_MODE_B   = ['CEM', 'ProbCBM', 'SlotFormer']
METHODS_ALL      = METHODS_MODE_A + METHODS_MODE_B
BACKBONES        = ['cnn', 'dino']
SUP_LEVELS       = [1, 5, 15, 25, 50, 75]
CONCEPTS         = ['size', 'shape', 'color', 'material']
CONCEPT_DIMS     = {'size': 2, 'shape': 3, 'color': 8, 'material': 2}
# Slice into the 15-D concept one-hot vector
CONCEPT_SLICES   = {'size':     slice(0, 2),
                    'shape':    slice(2, 5),
                    'color':    slice(5, 13),
                    'material': slice(13, 15)}

# Method styling for figures — chosen to be print-friendly and colourblind-safe
METHOD_STYLE = {
    'OCB':            {'color': '#e31a1c', 'marker': '*', 'ls': '-',  'lw': 3.0, 'ms': 13, 'zorder': 9},
    'SlotVAE-KL':     {'color': '#2ca02c', 'marker': 'D', 'ls': '-',  'lw': 2.2, 'ms': 8,  'zorder': 7},
    'SlotVAE-NoVAE':  {'color': '#17becf', 'marker': 'v', 'ls': '-',  'lw': 2.0, 'ms': 8,  'zorder': 6},
    'Vanilla+SA':     {'color': '#9467bd', 'marker': 'P', 'ls': '-.', 'lw': 2.0, 'ms': 8,  'zorder': 5},
    'CEM':            {'color': '#1f77b4', 'marker': 'o', 'ls': ':',  'lw': 1.8, 'ms': 6,  'zorder': 4},
    'ProbCBM':        {'color': '#d62728', 'marker': 's', 'ls': ':',  'lw': 1.8, 'ms': 6,  'zorder': 4},
    'SlotFormer':     {'color': '#ff7f0e', 'marker': '^', 'ls': ':',  'lw': 1.8, 'ms': 6,  'zorder': 4},
}


# ============================================================================
#  DISCOVERY  —  walk the directories the user specified, find runs
# ============================================================================
#
# Run-dir naming patterns (one per method).  These were verified against
# the user's actual on-disk layout in screenshots:
#
#   OCB:           DynOCB_<bb>_label<lr>_RQ4_diagnostic_*           (bb lowercase, lr decimal)
#   SlotVAE-KL:    SlotVAE_KL_<BB>_label_<pct>pct_b<beta>_<rand>    (BB uppercase, pct int)
#   SlotVAE-NoVAE: SlotNoVAE_<BB>_label_<pct>pct_<rand>             (BB uppercase, pct int)
#   Vanilla+SA:    VanillaSA<BB>_label_<pct>pct_<rand>              (BB uppercase, pct int)
#
# JSON-only baselines, in flat folders:
#   <method>_epoch_metrics_<bb>_<sup>pct_fold<N>.json
#       method ∈ {cem, probcbm, slotformer}, bb lowercase, sup int, N int

OCB_RE         = re.compile(r'^DynOCB_(?P<bb>cnn|dino|resnet)_label(?P<lr>\d+\.\d+)_.*$')
SLOTVAE_KL_RE  = re.compile(r'^SlotVAE_KL_(?P<bb>CNN|DINO|RESNET)_label_(?P<pct>\d+)pct_.*$', re.I)
NOVAE_RE       = re.compile(r'^SlotNoVAE_(?P<bb>CNN|DINO|RESNET)_label_(?P<pct>\d+)pct_.*$', re.I)
VANSA_RE       = re.compile(r'^VanillaSA(?P<bb>CNN|DINO|RESNET)_label_(?P<pct>\d+)pct_.*$', re.I)
JSON_RE        = re.compile(r'^(?P<model>cem|probcbm|slotformer)_epoch_metrics_'
                            r'(?P<bb>cnn|dino|resnet)_'
                            r'(?P<sup>\d+)pct_fold(?P<fold>\d+)\.json$', re.I)


def _find_latest_checkpoint(run_dir: str) -> Optional[str]:
    """
    Pick the highest-numbered checkpoint_epoch_*.pth in run_dir.
    Returns None if no checkpoints found.
    """
    if not os.path.isdir(run_dir):
        return None
    cands = []
    for fn in os.listdir(run_dir):
        m = re.match(r'checkpoint_epoch_(\d+)\.pth$', fn)
        if m:
            cands.append((int(m.group(1)), os.path.join(run_dir, fn)))
    if not cands:
        return None
    cands.sort()
    return cands[-1][1]


def discover_mode_a(dir_path: Optional[str], method: str) -> List[Dict]:
    """
    Scan dir_path for one of the four Mode-A methods.
    Returns a list of {method, backbone, supervision, fold, run_dir, ckpt}.
    """
    if not dir_path or not os.path.isdir(dir_path):
        return []

    pat = {'OCB': OCB_RE, 'SlotVAE-KL': SLOTVAE_KL_RE,
           'SlotVAE-NoVAE': NOVAE_RE, 'Vanilla+SA': VANSA_RE}[method]

    found = []
    for name in sorted(os.listdir(dir_path)):
        m = pat.match(name)
        if not m:
            continue
        run_dir = os.path.join(dir_path, name)
        if not os.path.isdir(run_dir):
            continue

        bb  = m.group('bb').lower()
        if bb == 'resnet':
            continue  # caller asked to ignore ResNet
        if 'lr' in m.groupdict():
            sup = int(round(float(m.group('lr')) * 100))
        else:
            sup = int(m.group('pct'))

        ckpt = _find_latest_checkpoint(run_dir)
        if ckpt is None:
            print(f"  [warn] no checkpoint in {name}; skipping")
            continue

        found.append({
            'method':      method,
            'backbone':    bb,
            'supervision': sup,
            'fold':        1,                       # Mode-A is single-seed
            'run_dir':     run_dir,
            'ckpt':        ckpt,
        })
    return found


def discover_mode_b(dir_path: Optional[str], method: str) -> List[Dict]:
    """
    Scan dir_path for one of the three Mode-B (JSON-only) baselines.
    Returns a list of {method, backbone, supervision, fold, json_path}.
    """
    if not dir_path or not os.path.isdir(dir_path):
        return []

    method_key = method.lower()
    found = []
    for name in sorted(os.listdir(dir_path)):
        m = JSON_RE.match(name)
        if not m or m.group('model').lower() != method_key:
            continue
        bb  = m.group('bb').lower()
        if bb == 'resnet':
            continue
        sup  = int(m.group('sup'))
        fold = int(m.group('fold'))
        json_path = os.path.join(dir_path, name)
        found.append({
            'method':      method,
            'backbone':    bb,
            'supervision': sup,
            'fold':        fold,
            'json_path':   json_path,
        })
    return found


def discover_mode_b_root(root_dir: Optional[str]) -> List[Dict]:
    """
    Auto-discover ALL three Mode-B baselines (CEM, ProbCBM, SlotFormer)
    from a single unified results root that has the layout:

        root_dir/
          cem/           ← cem_epoch_metrics_{bb}_{sup}pct_fold{N}.json
          probcbm/       ← probcbm_epoch_metrics_*.json
          slotformer/    ← slotformer_epoch_metrics_*.json
          <flat *.json>  ← fallback: any JSON in the root itself

    Discovery order for each method:
      1. root_dir/<method>/     (exact lowercase sub-folder)
      2. root_dir/<METHOD>/     (exact uppercase sub-folder)
      3. Any sub-folder whose name matches the method name (case-insensitive)
      4. root_dir/ itself       (flat layout, for backward compatibility)

    All folds, all backbones, and all supervision levels are picked up
    automatically — no extra flags required.

    Returns the combined list of run dicts (same schema as discover_mode_b).
    """
    if not root_dir or not os.path.isdir(root_dir):
        return []

    found: List[Dict] = []
    seen_paths: set = set()  # avoid double-counting if the same file is found twice

    for method in METHODS_MODE_B:
        method_key = method.lower()  # 'cem' | 'probcbm' | 'slotformer'

        # ── Build the list of directories to scan for this method ────────────
        candidate_dirs: List[str] = []

        # 1+2: exact sub-folder names (lowercase, then uppercase)
        for variant in (method_key, method.upper()):
            d = os.path.join(root_dir, variant)
            if os.path.isdir(d):
                candidate_dirs.append(d)

        # 3: any sub-folder whose name contains the method key (case-insensitive)
        try:
            for entry in sorted(os.scandir(root_dir), key=lambda e: e.name):
                if entry.is_dir() and method_key in entry.name.lower():
                    if entry.path not in candidate_dirs:
                        candidate_dirs.append(entry.path)
        except PermissionError:
            pass

        # 4: root itself as a flat fallback (catches old-style layouts)
        if root_dir not in candidate_dirs:
            candidate_dirs.append(root_dir)

        # ── Scan each candidate directory ────────────────────────────────────
        for scan_dir in candidate_dirs:
            if not os.path.isdir(scan_dir):
                continue
            try:
                names = sorted(os.listdir(scan_dir))
            except PermissionError:
                continue
            for name in names:
                m = JSON_RE.match(name)
                if not m or m.group('model').lower() != method_key:
                    continue
                bb = m.group('bb').lower()
                if bb == 'resnet':
                    continue
                json_path = os.path.join(scan_dir, name)
                if json_path in seen_paths:
                    continue
                seen_paths.add(json_path)
                found.append({
                    'method':      method,
                    'backbone':    bb,
                    'supervision': int(m.group('sup')),
                    'fold':        int(m.group('fold')),
                    'json_path':   json_path,
                })

    # Sort for deterministic ordering in logs
    found.sort(key=lambda r: (r['method'], r['backbone'], r['supervision'], r['fold']))

    # Print a discovery summary so the user can verify everything was found
    if found:
        from collections import Counter
        counts = Counter((r['method'], r['backbone']) for r in found)
        print(f"  [baselines_dir] discovered {len(found)} JSON run files "
              f"under '{root_dir}':")
        for (method, bb), n in sorted(counts.items()):
            sups = sorted({r['supervision'] for r in found
                           if r['method'] == method and r['backbone'] == bb})
            folds_per_sup = {s: sorted({r['fold'] for r in found
                             if r['method'] == method and r['backbone'] == bb
                             and r['supervision'] == s}) for s in sups}
            fold_str = '  '.join(
                f"sup{s}%→fold{folds_per_sup[s]}" for s in sups)
            print(f"    {method:12s}/{bb:4s}  ({n} files)  {fold_str}")
    else:
        print(f"  [baselines_dir] WARNING: no JSON run files found under '{root_dir}'. "
              f"Check that sub-folders are named 'cem', 'probcbm', 'slotformer' "
              f"and contain *_epoch_metrics_*.json files.")

    return found


# ============================================================================
#  MODE-B PARSE  —  read existing *_epoch_metrics_*.json
# ============================================================================

def load_mode_b_run(json_path: str) -> Optional[Dict[str, float]]:
    """
    Read a Mode-B JSON file and return the FINAL-epoch per-concept val accuracy:
       {size, shape, color, material, mean}
    Returns None if the file is malformed or empty.

    The JSON file has the shape (from probcbm_baseline._dump_epoch_json):
        {'epochs': [
            {'epoch': N, 'train_loss': ..., 'val_acc': ..., 'val_per_concept': {...}},
            ...
        ]}
    Some baselines store the per-concept dict at a different key (e.g.
    val_size / val_color etc); we accept both.
    """
    try:
        with open(json_path, 'r') as f:
            data = json.load(f)
    except (json.JSONDecodeError, IOError) as e:
        print(f"  [warn] could not parse {json_path}: {e}")
        return None

    epochs = data.get('epochs', []) or data.get('history', [])
    if not epochs:
        return None
    last = epochs[-1]

    accs = {}
    # Format A — nested:   {'val_per_concept': {'size': 0.91, ...}}
    if 'val_per_concept' in last and isinstance(last['val_per_concept'], dict):
        for c in CONCEPTS:
            accs[c] = float(last['val_per_concept'].get(c, np.nan))
    # Format B — flat:     {'val_size': 0.91, 'val_color': 0.74, ...}
    else:
        for c in CONCEPTS:
            v = last.get(f'val_{c}', last.get(c, np.nan))
            accs[c] = float(v)

    valid = [v for v in accs.values() if not np.isnan(v)]
    accs['mean'] = float(np.mean(valid)) if valid else np.nan
    return accs


# ============================================================================
#  MODE-A SUPPORT  — lazy imports, dataset, model builders
# ============================================================================

def _import_torch():
    """Lazy-load torch + companions so Mode-B-only users don't need it."""
    global torch, DataLoader, transforms, linear_sum_assignment
    if torch is not None:
        return
    import torch as _torch
    from torch.utils.data import DataLoader as _DL
    import torchvision.transforms as _tf
    from scipy.optimize import linear_sum_assignment as _lsa
    torch = _torch
    DataLoader = _DL
    transforms = _tf
    linear_sum_assignment = _lsa


def _build_clevr_loader(image_dir: str, scenes_file: str, image_size: int,
                        max_objects: int, batch_size: int, num_workers: int,
                        max_samples: Optional[int] = None):
    """
    Build a DataLoader over CLEVR images.  Yields 5-tuples
       (image, concepts_one_hot, coords, mask, is_labeled)
    matching the contract every baseline uses.
    """
    _import_torch()
    from PIL import Image
    from torch.utils.data import Dataset

    # Tracks whether to use ImageNet-style normalization for DINO inputs.
    # DINO checkpoints expect ImageNet stats; the other backbones use [-1,1].
    if image_size >= 224:
        normalize = transforms.Normalize([0.485, 0.456, 0.406],
                                         [0.229, 0.224, 0.225])
    else:
        normalize = transforms.Normalize([0.5]*3, [0.5]*3)

    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        normalize,
    ])

    with open(scenes_file, 'r') as f:
        scenes = json.load(f)['scenes']
    if max_samples is not None and len(scenes) > max_samples:
        # Deterministic subset (first N) so train-side eval is consistent
        # across methods/runs.
        scenes = scenes[:max_samples]

    # Build the concept-encoding map matching what every baseline trains on:
    #   index 0-1   size       (small, large)
    #   index 2-4   shape      (cube, sphere, cylinder)
    #   index 5-12  color      (red, blue, green, yellow, purple, cyan, brown, gray)
    #   index 13-14 material   (rubber, metal)
    CONCEPT_MAP = {
        'size:small':0, 'size:large':1,
        'shape:cube':2, 'shape:sphere':3, 'shape:cylinder':4,
        'color:red':5, 'color:blue':6, 'color:green':7, 'color:yellow':8,
        'color:purple':9, 'color:cyan':10, 'color:brown':11, 'color:gray':12,
        'material:rubber':13, 'material:metal':14,
    }

    class _DS(Dataset):
        def __init__(self):
            self.scenes = scenes
            self.image_paths = [os.path.join(image_dir, s['image_filename'])
                                for s in scenes]
        def __len__(self):
            return len(self.scenes)
        def __getitem__(self, idx):
            scene = self.scenes[idx]
            img = Image.open(self.image_paths[idx]).convert('RGB')
            w, h = img.size
            concepts = _torch_zeros((max_objects, 15))
            coords = _torch_zeros((max_objects, 2))
            mask = _torch_zeros((max_objects,), bool=True)
            n = min(len(scene['objects']), max_objects)
            for i in range(n):
                o = scene['objects'][i]
                concepts[i, CONCEPT_MAP[f"size:{o['size']}"]]      = 1
                concepts[i, CONCEPT_MAP[f"shape:{o['shape']}"]]    = 1
                concepts[i, CONCEPT_MAP[f"color:{o['color']}"]]    = 1
                concepts[i, CONCEPT_MAP[f"material:{o['material']}"]] = 1
                px = o['pixel_coords']
                coords[i, 0] = (px[0] / w) * 2 - 1
                coords[i, 1] = (px[1] / h) * 2 - 1
                mask[i] = True
            return (transform(img), concepts, coords, mask,
                    torch.tensor(True))

    def _collate(batch):
        imgs, concepts, coords, masks, flags = zip(*batch)
        return (torch.stack(imgs), torch.stack(concepts), torch.stack(coords),
                torch.stack(masks), torch.tensor(flags, dtype=torch.bool))

    return DataLoader(_DS(), batch_size=batch_size, shuffle=False,
                      num_workers=num_workers, pin_memory=True,
                      collate_fn=_collate)


def _torch_zeros(shape, bool=False):
    """Tiny shim to make the dataset code work before torch is imported."""
    _import_torch()
    if bool:
        return torch.zeros(shape, dtype=torch.bool)
    return torch.zeros(shape)


# ─── Model builders for each Mode-A method ──────────────────────────────────

def _build_ocb_model(ckpt: Dict, backbone: str, device):
    """
    Build a DynamicOCB_SlotVAE matching the architecture saved in ckpt.
    Imports the class lazily so users without the OCB source don't crash.
    """
    _import_torch()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    try:
        from dynamic_abstract_1 import DynamicOCB_SlotVAE
    except Exception as e:
        raise RuntimeError(f"Cannot import DynamicOCB_SlotVAE: {e}")

    subspace_dims = ckpt.get('subspace_dims', None)
    if subspace_dims is None:
        raise RuntimeError("OCB checkpoint missing 'subspace_dims'")
    decoder_res = (8, 8) if backbone == 'cnn' else (28, 28)
    model = DynamicOCB_SlotVAE(
        num_slots=10, backbone_type=backbone,
        initial_dims=subspace_dims, decoder_resolution=decoder_res,
    ).to(device)
    return model


def _build_slotvae_kl_model(backbone: str, device):
    """ConceptualMixtureVAE from Train_slotvae_with_kl.py."""
    _import_torch()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    try:
        from slot_vae_Kl_loss import ConceptualMixtureVAE
    except Exception as e:
        raise RuntimeError(f"Cannot import ConceptualMixtureVAE: {e}")
    return ConceptualMixtureVAE(num_slots=10, backbone_type=backbone,
                                hidden_dim=128).to(device)


def _build_novae_model(backbone: str, device):
    """SlotAttnNoVAE from Train_slotvae_no_vae_loss.py."""
    _import_torch()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    try:
        from Train_slotvae_no_vae_loss import build_no_vae_model
    except Exception as e:
        raise RuntimeError(f"Cannot import build_no_vae_model: {e}")
    return build_no_vae_model(backbone, num_slots=10, hidden_dim=64).to(device)


def _build_vansa_model(backbone: str, device):
    """VanillaCNN_SA / VanillaDINO_SA from Train_Vanilla_with_SA.py."""
    _import_torch()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    try:
        from Train_Vanilla_with_SA import build_vanilla_sa_model
    except Exception as e:
        raise RuntimeError(f"Cannot import build_vanilla_sa_model: {e}")
    return build_vanilla_sa_model(backbone, num_slots=10).to(device)


MODEL_BUILDERS = {
    'OCB':           _build_ocb_model,
    'SlotVAE-KL':    lambda ckpt, bb, dev: _build_slotvae_kl_model(bb, dev),
    'SlotVAE-NoVAE': lambda ckpt, bb, dev: _build_novae_model(bb, dev),
    'Vanilla+SA':    lambda ckpt, bb, dev: _build_vansa_model(bb, dev),
}


# ============================================================================
#  MODE-A EVALUATION  —  Hungarian-matched per-concept accuracy
# ============================================================================
#
# All four Mode-A models expose the same forward output:
#    {'pred_logits': {size, shape, color, material}, 'pred_coords', ...}
# So a single evaluator works for all of them.

def _evaluate_loader(model, loader, device) -> Dict[str, float]:
    """
    Hungarian-match slots to ground-truth objects, then accumulate per-
    concept top-1 accuracy.  Returns {'size', 'shape', 'color', 'material',
    'mean'} averaged over all matched (slot, object) pairs.
    """
    _import_torch()
    import torch.nn.functional as F

    model.eval()
    correct = {c: 0 for c in CONCEPTS}
    total   = {c: 0 for c in CONCEPTS}

    with torch.no_grad():
        for batch in loader:
            imgs, concepts, coords, mask, _flag = batch
            imgs     = imgs.to(device, non_blocking=True)
            concepts = concepts.to(device, non_blocking=True)
            mask     = mask.to(device, non_blocking=True)

            out = model(imgs)
            pred = out['pred_logits']    # dict {concept: [B, K, n_classes]}
            B, K, _ = pred['size'].shape

            for i in range(B):
                n_real = int(mask[i].sum().item())
                if n_real == 0:
                    continue

                # Build cost matrix [K x n_real]: total CE across concepts
                cost = np.zeros((K, n_real), dtype=np.float64)
                for c in CONCEPTS:
                    logits = pred[c][i]                                # [K, n_classes]
                    probs  = F.softmax(logits, dim=-1).cpu().numpy()
                    gt     = concepts[i, :n_real, CONCEPT_SLICES[c]] \
                                .argmax(-1).cpu().numpy()
                    for oi in range(n_real):
                        cost[:, oi] -= np.log(np.clip(probs[:, gt[oi]], 1e-9, 1.0))

                row, col = linear_sum_assignment(cost)
                row = row[:n_real]; col = col[:n_real]

                # Tally per-concept correctness on the matched pairs
                for c in CONCEPTS:
                    p = pred[c][i, row].argmax(-1).cpu().numpy()
                    g = concepts[i, col, CONCEPT_SLICES[c]] \
                            .argmax(-1).cpu().numpy()
                    correct[c] += int((p == g).sum())
                    total[c]   += int(len(p))

    out = {c: (correct[c] / total[c] if total[c] else float('nan'))
           for c in CONCEPTS}
    vals = [v for v in out.values() if not math.isnan(v)]
    out['mean'] = float(np.mean(vals)) if vals else float('nan')
    return out


def evaluate_mode_a_run(run: Dict, args, device, loaders) -> Dict[str, Any]:
    """
    Load checkpoint for one Mode-A run and evaluate on BOTH train and val
    loaders.  Returns {'val': {size, shape, color, material, mean},
    'train': {...}}.
    """
    _import_torch()
    method = run['method']
    bb     = run['backbone']
    print(f"  [{method}/{bb}/sup={run['supervision']}%] "
          f"loading {os.path.basename(run['ckpt'])}")

    ckpt = torch.load(run['ckpt'], map_location='cpu', weights_only=False)
    state = ckpt.get('model_state', ckpt.get('state_dict', ckpt))

    model = MODEL_BUILDERS[method](ckpt, bb, device)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:    print(f"     [warn] {len(missing)} missing keys")
    if unexpected: print(f"     [warn] {len(unexpected)} unexpected keys")
    model.eval()

    results: Dict[str, Any] = {}
    for split, loader in loaders.items():
        if loader is None:
            continue
        if split == 'train' and args.train_eval_samples == 0:
            continue
        t0 = time.time()
        results[split] = _evaluate_loader(model, loader, device)
        dt = time.time() - t0
        print(f"     {split:5s}  → "
              + "  ".join(f"{c}={results[split][c]:.3f}" for c in CONCEPTS)
              + f"  mean={results[split]['mean']:.3f}   ({dt:.0f}s)")

    # Free GPU memory between runs
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results


# ============================================================================
#  AGGREGATION  —  fold-level rows → (method, backbone, sup) cells
# ============================================================================

def aggregate(rows: List[Dict]) -> List[Dict]:
    """
    Aggregate per-fold rows into per-cell summary rows.
    Each input row has fields:
        method, backbone, supervision, fold, split, size, shape, color, material, mean
    Output one row per (method, backbone, sup, split) with mean/std and n_folds.
    """
    by_cell = defaultdict(list)
    for r in rows:
        key = (r['method'], r['backbone'], r['supervision'], r['split'])
        by_cell[key].append(r)

    out = []
    for (method, bb, sup, split), runs in sorted(by_cell.items()):
        agg = {'method': method, 'backbone': bb, 'supervision': sup,
               'split': split, 'n_folds': len(runs)}
        for c in CONCEPTS + ['mean']:
            vals = [r[c] for r in runs if not math.isnan(r.get(c, float('nan')))]
            if vals:
                agg[c]            = float(np.mean(vals))
                agg[f'{c}_std']   = float(np.std(vals)) if len(vals) > 1 else 0.0
            else:
                agg[c]          = float('nan')
                agg[f'{c}_std'] = float('nan')
        out.append(agg)
    return out


# ============================================================================
#  TABLES
# ============================================================================

def write_csv(rows: List[Dict], path: str):
    """Wide CSV: one row per (method, backbone, supervision, split)."""
    cols = ['method', 'backbone', 'supervision', 'split', 'n_folds']
    for c in CONCEPTS + ['mean']:
        cols += [c, f'{c}_std']
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            row = {k: r.get(k, '') for k in cols}
            for k in cols:
                if isinstance(row[k], float) and not math.isnan(row[k]):
                    row[k] = round(row[k], 4)
            w.writerow(row)
    print(f"  [csv] wrote {path}")


def write_csv_long(rows: List[Dict], path: str):
    """
    Long-format CSV: one row per (method, backbone, supervision, split,
    concept).  Easier to consume in pandas/seaborn for ad-hoc plotting.
    """
    cols = ['method', 'backbone', 'supervision', 'split',
            'concept', 'value', 'std', 'n_folds']
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            for c in CONCEPTS + ['mean']:
                v = r.get(c, float('nan'))
                s = r.get(f'{c}_std', float('nan'))
                w.writerow({
                    'method':      r['method'],
                    'backbone':    r['backbone'],
                    'supervision': r['supervision'],
                    'split':       r['split'],
                    'concept':     c,
                    'value':       '' if (isinstance(v, float) and math.isnan(v))
                                   else round(v, 4),
                    'std':         '' if (isinstance(s, float) and math.isnan(s))
                                   else round(s, 4),
                    'n_folds':     r.get('n_folds', 0),
                })
    print(f"  [csv] wrote {path}")


def write_latex(rows: List[Dict], path: str, split: str = 'val'):
    """
    Publication-ready LaTeX table (booktabs + multirow):
       rows = backbones × methods, columns = supervision levels,
       values = mean accuracy (with std subscript), N/A for missing cells.
    Bolds the per-column winner.
    """
    by_cell = {(r['method'], r['backbone'], r['supervision']): r
               for r in rows if r['split'] == split}

    def fmt(method, bb, sup, key='mean', bold=False, mark_single=False):
        r = by_cell.get((method, bb, sup))
        if r is None or math.isnan(r.get(key, float('nan'))):
            return r'\textit{n/a}'
        m = r[key] * 100
        s = r.get(f'{key}_std', 0.0) * 100
        marker = '' if (r.get('n_folds', 1) > 1 or not mark_single) else r'^{\dagger}'
        # Wrap in $...$ so the underscore and superscript render as math
        if s > 0:
            inner = rf'{m:.1f}_{{\pm {s:.1f}}}{marker}'
        else:
            inner = rf'{m:.1f}{marker}'
        cell = f'${inner}$'
        return r'\textbf{' + cell + '}' if bold else cell

    lines = []
    lines.append(r'\begin{table*}[t]')
    lines.append(r'\centering')
    lines.append(rf'\caption{{RQ1 — CLEVR per-concept {split} accuracy (\%) across '
                 r'methods, backbones, and supervision levels.  '
                 r'Cell entries are mean$_{\pm\text{std}}$; '
                 r'$^{\dagger}$ marks cells with a single fold (std=0). '
                 r'Bold = best in column.}}')
    lines.append(r'\label{tab:rq1_clevr_' + split + '}')
    lines.append(r'\begin{tabular}{ll' + 'c' * len(SUP_LEVELS) + '}')
    lines.append(r'\toprule')
    header = (r'\textbf{Backbone} & \textbf{Method} & ' +
              ' & '.join(rf'\textbf{{{s}\%}}' for s in SUP_LEVELS) + r' \\')
    lines.append(header)
    lines.append(r'\midrule')

    for bi, bb in enumerate(BACKBONES):
        # Compute per-column winners across methods for this backbone
        winners = {}
        for sup in SUP_LEVELS:
            best, best_method = -1.0, None
            for method in METHODS_ALL:
                r = by_cell.get((method, bb, sup))
                if r is None or math.isnan(r.get('mean', float('nan'))):
                    continue
                if r['mean'] > best:
                    best = r['mean']; best_method = method
            winners[sup] = best_method

        # First row in this multirow gets the backbone label
        n_methods = len(METHODS_ALL)
        for mi, method in enumerate(METHODS_ALL):
            cells = []
            for sup in SUP_LEVELS:
                cells.append(fmt(method, bb, sup, 'mean',
                                 bold=(winners.get(sup) == method),
                                 mark_single=True))
            if mi == 0:
                bb_cell = rf'\multirow{{{n_methods}}}{{*}}{{\textbf{{{bb.upper()}}}}}'
            else:
                bb_cell = ''
            method_disp = method.replace('+SA', r'+SA')   # keep \PLus literal
            lines.append(f'{bb_cell} & {method_disp} & ' + ' & '.join(cells) + r' \\')
        if bi < len(BACKBONES) - 1:
            lines.append(r'\midrule')

    lines.append(r'\bottomrule')
    lines.append(r'\end{tabular}')
    lines.append(r'\end{table*}')

    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f"  [tex] wrote {path}")


def write_markdown(rows: List[Dict], path: str, split: str = 'val'):
    """Same data as LaTeX but rendered as a markdown table for easy reading."""
    by_cell = {(r['method'], r['backbone'], r['supervision']): r
               for r in rows if r['split'] == split}
    with open(path, 'w') as f:
        f.write(f'# RQ1 CLEVR comparison — split: {split}\n\n')
        for bb in BACKBONES:
            f.write(f'### Backbone: {bb.upper()}\n\n')
            f.write('| Method | ' + ' | '.join(f'{s}%' for s in SUP_LEVELS) + ' |\n')
            f.write('|---|' + '---|' * len(SUP_LEVELS) + '\n')
            for method in METHODS_ALL:
                cells = []
                for sup in SUP_LEVELS:
                    r = by_cell.get((method, bb, sup))
                    if r is None or math.isnan(r.get('mean', float('nan'))):
                        cells.append('—')
                    else:
                        m = r['mean'] * 100; s = r.get('mean_std', 0.0) * 100
                        n = r.get('n_folds', 1)
                        marker = '†' if n <= 1 else ''
                        cells.append(f'{m:.1f}±{s:.1f}{marker}')
                f.write(f'| {method} | ' + ' | '.join(cells) + ' |\n')
            f.write('\n')
        f.write('\n† = single-fold cell (std = 0).\n')
    print(f"  [md ] wrote {path}")


# ============================================================================
#  FIGURES
# ============================================================================

def _bycell(rows, split):
    return {(r['method'], r['backbone'], r['supervision']): r
            for r in rows if r['split'] == split}


def plot_lines_all_methods(rows, output_path: str, split: str = 'val'):
    """
    Figure 1 — Line overlay.  Two subplots (CNN, DINO).  X = supervision,
    Y = mean per-concept accuracy.  One line per method.
    """
    by_cell = _bycell(rows, split)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)

    for ax, bb in zip(axes, BACKBONES):
        for method in METHODS_ALL:
            style = METHOD_STYLE[method]
            xs, ys, es = [], [], []
            for sup in SUP_LEVELS:
                r = by_cell.get((method, bb, sup))
                if r is None or math.isnan(r.get('mean', float('nan'))):
                    continue
                xs.append(sup); ys.append(r['mean'] * 100)
                es.append(r.get('mean_std', 0.0) * 100)
            if not xs:
                continue
            ax.errorbar(xs, ys, yerr=es,
                        color=style['color'], marker=style['marker'],
                        linestyle=style['ls'], linewidth=style['lw'],
                        markersize=style['ms'], zorder=style['zorder'],
                        capsize=3, label=method)
        ax.set_xscale('log')
        ax.set_xticks(SUP_LEVELS); ax.set_xticklabels([f'{s}%' for s in SUP_LEVELS])
        ax.set_xlabel('Concept supervision', fontsize=12)
        if bb == 'cnn':
            ax.set_ylabel(f'Mean per-concept {split} accuracy (%)', fontsize=12)
        ax.set_title(f'{bb.upper()}', fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 102)

    axes[-1].legend(loc='lower right', fontsize=10, framealpha=0.95)
    fig.suptitle(f'RQ1 — Mean concept accuracy ({split}) vs supervision',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  [fig] wrote {output_path}")


def plot_bargrid_2x4(rows, output_path: str, split: str = 'val'):
    """
    Figure 2 — 2 (backbone) × 4 (concept) grid.  Each subplot has 7 method
    bars at the 6 supervision levels (35 bars per subplot total).
    """
    by_cell = _bycell(rows, split)
    fig, axes = plt.subplots(2, 4, figsize=(20, 9), sharey=True)
    bar_width = 0.11
    x_base = np.arange(len(SUP_LEVELS))

    for bi, bb in enumerate(BACKBONES):
        for ci, concept in enumerate(CONCEPTS):
            ax = axes[bi, ci]
            for mi, method in enumerate(METHODS_ALL):
                ys, es, valid_x = [], [], []
                for si, sup in enumerate(SUP_LEVELS):
                    r = by_cell.get((method, bb, sup))
                    if r is None or math.isnan(r.get(concept, float('nan'))):
                        ys.append(0); es.append(0); continue
                    ys.append(r[concept] * 100)
                    es.append(r.get(f'{concept}_std', 0.0) * 100)
                    valid_x.append(si)
                x = x_base + (mi - len(METHODS_ALL)/2 + 0.5) * bar_width
                style = METHOD_STYLE[method]
                bars = ax.bar(x, ys, bar_width, yerr=es,
                              color=style['color'], edgecolor='black',
                              linewidth=0.4, capsize=2, label=method,
                              error_kw={'elinewidth': 0.6})
                # Hatch the bars where the value is 0 (missing data)
                for si, b in enumerate(bars):
                    if ys[si] == 0:
                        b.set_hatch('////')
                        b.set_alpha(0.3)

            ax.set_xticks(x_base)
            ax.set_xticklabels([f'{s}%' for s in SUP_LEVELS], fontsize=9)
            ax.set_ylim(0, 102)
            ax.grid(axis='y', alpha=0.3)
            ax.set_title(f'{bb.upper()} | {concept}', fontsize=11, fontweight='bold')
            if ci == 0:
                ax.set_ylabel(f'{split} accuracy (%)', fontsize=11)

    # Single legend for the figure
    handles, labels = axes[0, 0].get_legend_handles_labels()
    hatched = mpatches.Patch(facecolor='lightgray', edgecolor='black',
                             hatch='////', alpha=0.3,
                             label='missing (no data)')
    handles.append(hatched); labels.append('missing (no data)')
    fig.legend(handles, labels, loc='lower center', ncol=4, fontsize=11,
               bbox_to_anchor=(0.5, -0.04), frameon=True)
    fig.suptitle(f'RQ1 — Per-concept {split} accuracy '
                 f'(2 backbones × 4 concepts × 6 supervision levels)',
                 fontsize=14, fontweight='bold', y=1.00)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  [fig] wrote {output_path}")


def plot_train_vs_val_gap(rows, output_path: str):
    """
    Figure 3 — Overfitting story.  For each Mode-A method (the 4 with
    train-side data), plot train_mean - val_mean per supervision.
    Mode-B methods are shown with hatched zero-bars and a 'val-only'
    legend entry.

    A negative gap = val > train (rare, weird).
    A positive gap = train > val (the typical overfitting story).
    A larger gap at low supervision = generalisation suffers under weak supervision.
    """
    train_by = _bycell(rows, 'train')
    val_by   = _bycell(rows, 'val')

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    bar_width = 0.13
    x_base = np.arange(len(SUP_LEVELS))

    for ax, bb in zip(axes, BACKBONES):
        for mi, method in enumerate(METHODS_ALL):
            style = METHOD_STYLE[method]
            gaps = []
            for sup in SUP_LEVELS:
                tr = train_by.get((method, bb, sup))
                vl = val_by.get((method, bb, sup))
                if tr is None or vl is None:
                    gaps.append(0)
                    continue
                if math.isnan(tr.get('mean', float('nan'))) or \
                   math.isnan(vl.get('mean', float('nan'))):
                    gaps.append(0)
                    continue
                gaps.append((tr['mean'] - vl['mean']) * 100)
            x = x_base + (mi - len(METHODS_ALL)/2 + 0.5) * bar_width
            bars = ax.bar(x, gaps, bar_width, color=style['color'],
                          edgecolor='black', linewidth=0.4, label=method)
            for si, b in enumerate(bars):
                if gaps[si] == 0:    # missing
                    b.set_hatch('////')
                    b.set_alpha(0.4)

        ax.axhline(0, color='black', lw=0.6)
        ax.set_xticks(x_base)
        ax.set_xticklabels([f'{s}%' for s in SUP_LEVELS])
        ax.set_xlabel('Supervision', fontsize=12)
        if bb == 'cnn':
            ax.set_ylabel('Train mean − Val mean accuracy (%)\n'
                          '(higher = more overfitting)', fontsize=11)
        ax.set_title(f'{bb.upper()}', fontsize=13, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)

    axes[-1].legend(loc='upper right', fontsize=9, framealpha=0.95, ncol=2)
    fig.suptitle('RQ1 — Train–Val generalisation gap\n'
                 '(CEM/ProbCBM/SlotFormer have no train-side data on disk; '
                 'shown as hatched zero bars)',
                 fontsize=12, y=1.04)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  [fig] wrote {output_path}")


def plot_lines_per_concept(rows, output_path: str, split: str = 'val'):
    """
    Bonus — per-concept line plots (one row per backbone × 4 concept cols).
    Useful if reviewers ask 'how does color accuracy scale with supervision?'.
    """
    by_cell = _bycell(rows, split)
    fig, axes = plt.subplots(2, 4, figsize=(20, 9), sharey=True)

    for bi, bb in enumerate(BACKBONES):
        for ci, concept in enumerate(CONCEPTS):
            ax = axes[bi, ci]
            for method in METHODS_ALL:
                style = METHOD_STYLE[method]
                xs, ys, es = [], [], []
                for sup in SUP_LEVELS:
                    r = by_cell.get((method, bb, sup))
                    if r is None or math.isnan(r.get(concept, float('nan'))):
                        continue
                    xs.append(sup); ys.append(r[concept] * 100)
                    es.append(r.get(f'{concept}_std', 0.0) * 100)
                if xs:
                    ax.errorbar(xs, ys, yerr=es,
                                color=style['color'], marker=style['marker'],
                                linestyle=style['ls'], linewidth=style['lw'] * 0.7,
                                markersize=style['ms'] * 0.7, capsize=2, label=method)
            # Chance line for this concept (1/n_classes)
            chance = 100.0 / CONCEPT_DIMS[concept]
            ax.axhline(chance, color='gray', linestyle=':', alpha=0.6, lw=0.8)
            ax.text(SUP_LEVELS[0], chance + 1, f'chance ({chance:.0f}%)',
                    fontsize=7, color='gray')
            ax.set_xscale('log')
            ax.set_xticks(SUP_LEVELS); ax.set_xticklabels([f'{s}%' for s in SUP_LEVELS])
            ax.set_ylim(0, 102)
            ax.grid(True, alpha=0.3)
            ax.set_title(f'{bb.upper()} | {concept}', fontsize=11, fontweight='bold')
            if ci == 0:
                ax.set_ylabel(f'{split} accuracy (%)', fontsize=11)

    axes[0, -1].legend(loc='lower right', fontsize=8, framealpha=0.95)
    fig.suptitle(f'RQ1 — Per-concept {split} accuracy vs supervision',
                 fontsize=14, fontweight='bold', y=1.00)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  [fig] wrote {output_path}")


# ============================================================================
#  MAIN
# ============================================================================

def main():
    p = argparse.ArgumentParser(
        description='RQ1 unified evaluation across 7 methods on CLEVR.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    # Data
    p.add_argument('--clevr_data_dir',      type=str, required=True,
                   help='CLEVR train images dir (for re-evaluating Mode-A checkpoints)')
    p.add_argument('--clevr_scenes_train',  type=str, required=True)
    p.add_argument('--clevr_val_dir',       type=str, required=True,
                   help='CLEVR val images dir')
    p.add_argument('--clevr_scenes_val',    type=str, required=True)

    # Mode-A method dirs
    p.add_argument('--ocb_dir',            type=str, default=None,
                   help='Folder containing DynOCB_* run subdirs')
    p.add_argument('--slotvae_kl_dir',     type=str, default=None,
                   help='Folder containing SlotVAE_KL_* run subdirs')
    p.add_argument('--novae_dir',          type=str, default=None,
                   help='Folder containing SlotNoVAE_* run subdirs')
    p.add_argument('--vansa_dir',          type=str, default=None,
                   help='Folder containing VanillaSA* run subdirs')

    # Mode-B method dirs — NEW: single unified root (recommended)
    p.add_argument('--baselines_dir',       type=str, default=None,
                   help='Root folder produced by run_baselines.sh, containing '
                        'sub-folders cem/, probcbm/, slotformer/ each holding '
                        '*_epoch_metrics_*.json files.  When supplied, ALL three '
                        'Mode-B baselines are discovered automatically across all '
                        'backbones, supervision levels, and folds — no other '
                        '--cem_*/--probcbm_*/--slotformer_* flags needed. '
                        'Takes precedence over the legacy per-backbone dirs below.')

    # Mode-B method dirs — LEGACY: one per backbone (still supported)
    p.add_argument('--cem_cnn_dir',          type=str, default=None,
                   help='[legacy] Flat folder of cem_epoch_metrics_cnn_*.json')
    p.add_argument('--cem_dino_dir',         type=str, default=None,
                   help='[legacy] Flat folder of cem_epoch_metrics_dino_*.json')
    p.add_argument('--probcbm_cnn_dir',      type=str, default=None,
                   help='[legacy] Flat folder of probcbm_epoch_metrics_cnn_*.json')
    p.add_argument('--probcbm_dino_dir',     type=str, default=None,
                   help='[legacy] Flat folder of probcbm_epoch_metrics_dino_*.json')
    p.add_argument('--slotformer_cnn_dir',   type=str, default=None,
                   help='[legacy] Flat folder of slotformer_epoch_metrics_cnn_*.json')
    p.add_argument('--slotformer_dino_dir',  type=str, default=None,
                   help='[legacy] Flat folder of slotformer_epoch_metrics_dino_*.json')

    # Output + loader settings
    p.add_argument('--output_dir',          type=str, required=True)
    p.add_argument('--num_workers',         type=int, default=16)
    p.add_argument('--batch_size',          type=int, default=64)
    p.add_argument('--train_eval_samples',  type=int, default=3000,
                   help='Cap on train-set samples for Mode-A train-side eval. '
                        '0 disables train-side eval entirely.')
    p.add_argument('--val_eval_samples',    type=int, default=0,
                   help='0 = full val set; >0 caps for faster iteration')
    p.add_argument('--cnn_image_size',      type=int, default=64)
    p.add_argument('--dino_image_size',     type=int, default=224)
    p.add_argument('--skip_mode_a',         action='store_true',
                   help='Skip Mode-A re-evaluation entirely; only aggregate '
                        'Mode-B JSONs (useful for quick figure-only iteration)')

    args = p.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # ─── Step 1 · Discover all runs ─────────────────────────────────────────
    print('\n══════ STEP 1 · DISCOVERY ══════')
    mode_a_runs: List[Dict] = []
    mode_a_runs += discover_mode_a(args.ocb_dir,        'OCB')
    mode_a_runs += discover_mode_a(args.slotvae_kl_dir, 'SlotVAE-KL')
    mode_a_runs += discover_mode_a(args.novae_dir,      'SlotVAE-NoVAE')
    mode_a_runs += discover_mode_a(args.vansa_dir,      'Vanilla+SA')

    mode_b_runs: List[Dict] = []
    if args.baselines_dir:
        # ── New unified root: auto-discover all three methods ────────────────
        print(f"  [Mode-B] using --baselines_dir: {args.baselines_dir}")
        mode_b_runs += discover_mode_b_root(args.baselines_dir)
    else:
        # ── Legacy: six separate backbone-split dirs ─────────────────────────
        print("  [Mode-B] using legacy per-backbone dir flags")
        mode_b_runs += discover_mode_b(args.cem_cnn_dir,         'CEM')
        mode_b_runs += discover_mode_b(args.cem_dino_dir,        'CEM')
        mode_b_runs += discover_mode_b(args.probcbm_cnn_dir,     'ProbCBM')
        mode_b_runs += discover_mode_b(args.probcbm_dino_dir,    'ProbCBM')
        mode_b_runs += discover_mode_b(args.slotformer_cnn_dir,  'SlotFormer')
        mode_b_runs += discover_mode_b(args.slotformer_dino_dir, 'SlotFormer')

    print(f"  Mode-A runs (checkpoint-based, train+val): {len(mode_a_runs)}")
    for method in METHODS_MODE_A:
        n = sum(1 for r in mode_a_runs if r['method'] == method)
        print(f"     {method:18s}  {n} runs")
    print(f"  Mode-B runs (JSON-only, val-only):         {len(mode_b_runs)}")
    for method in METHODS_MODE_B:
        n = sum(1 for r in mode_b_runs if r['method'] == method)
        print(f"     {method:18s}  {n} runs")

    if not mode_a_runs and not mode_b_runs:
        print('\n[ERROR] no runs found from any method; check your --*_dir args.')
        return

    # ─── Step 2 · Mode-B: read existing JSONs (cheap, do it first) ──────────
    print('\n══════ STEP 2 · MODE-B (val-only JSON parse) ══════')
    rows: List[Dict] = []
    for run in mode_b_runs:
        accs = load_mode_b_run(run['json_path'])
        if accs is None:
            print(f"  [skip] {os.path.basename(run['json_path'])}")
            continue
        rows.append({
            **{k: run[k] for k in ('method', 'backbone', 'supervision', 'fold')},
            'split': 'val',
            **accs,
        })
    print(f"  parsed {sum(1 for r in rows if r['method'] in METHODS_MODE_B)} val records")

    # ─── Step 3 · Mode-A: re-evaluate checkpoints on train + val ─────────────
    if not args.skip_mode_a and mode_a_runs:
        print('\n══════ STEP 3 · MODE-A (checkpoint re-evaluation) ══════')
        _import_torch()
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"  device: {device}")

        # Build loaders once per backbone, reuse across methods
        loaders_cache: Dict[Tuple[str, str], Any] = {}
        def _get_loader(split: str, bb: str):
            key = (split, bb)
            if key in loaders_cache:
                return loaders_cache[key]
            if split == 'train':
                if args.train_eval_samples == 0:
                    loaders_cache[key] = None
                    return None
                img_dir = args.clevr_data_dir
                scenes  = args.clevr_scenes_train
                cap     = args.train_eval_samples
            else:
                img_dir = args.clevr_val_dir
                scenes  = args.clevr_scenes_val
                cap     = args.val_eval_samples or None
            size = args.cnn_image_size if bb == 'cnn' else args.dino_image_size
            print(f"     building {split} loader for {bb} (size={size}, cap={cap})")
            loaders_cache[key] = _build_clevr_loader(
                img_dir, scenes, size, max_objects=10,
                batch_size=args.batch_size, num_workers=args.num_workers,
                max_samples=cap,
            )
            return loaders_cache[key]

        for run in mode_a_runs:
            try:
                loaders = {'train': _get_loader('train', run['backbone']),
                           'val':   _get_loader('val',   run['backbone'])}
                res = evaluate_mode_a_run(run, args, device, loaders)
            except Exception as e:
                print(f"  [fail] {run['method']}/{run['backbone']}/sup={run['supervision']}%: {e}")
                continue
            for split, accs in res.items():
                rows.append({
                    **{k: run[k] for k in ('method', 'backbone', 'supervision', 'fold')},
                    'split': split,
                    **accs,
                })

    elif args.skip_mode_a:
        print('\n[skip] Mode-A re-evaluation disabled by --skip_mode_a')

    # ─── Step 4 · Aggregate ──────────────────────────────────────────────────
    print('\n══════ STEP 4 · AGGREGATE ══════')
    agg_rows = aggregate(rows)
    print(f"  aggregated {len(rows)} raw rows → {len(agg_rows)} cells")

    # Print a quick summary table to stdout
    print('\n  Quick val summary (mean over folds, per method × backbone × sup):')
    for bb in BACKBONES:
        print(f'    Backbone: {bb.upper()}')
        for method in METHODS_ALL:
            cells = []
            for sup in SUP_LEVELS:
                r = next((r for r in agg_rows
                          if r['method'] == method and r['backbone'] == bb
                          and r['supervision'] == sup and r['split'] == 'val'),
                         None)
                if r is None or math.isnan(r['mean']):
                    cells.append('  —  ')
                else:
                    cells.append(f'{r["mean"]*100:5.1f}')
            print(f'      {method:18s}  '
                  + '  '.join(f'{s}%={c}' for s, c in zip(SUP_LEVELS, cells)))

    # ─── Step 5 · Write tables ───────────────────────────────────────────────
    print('\n══════ STEP 5 · TABLES ══════')
    write_csv     (agg_rows, os.path.join(args.output_dir, 'rq1_summary.csv'))
    write_csv_long(agg_rows, os.path.join(args.output_dir, 'rq1_summary_long.csv'))
    write_latex   (agg_rows, os.path.join(args.output_dir, 'rq1_table_val.tex'),   'val')
    write_markdown(agg_rows, os.path.join(args.output_dir, 'rq1_table_val.md'),    'val')
    # Train-side table only if Mode-A ran
    if any(r['split'] == 'train' for r in agg_rows):
        write_latex   (agg_rows, os.path.join(args.output_dir, 'rq1_table_train.tex'), 'train')
        write_markdown(agg_rows, os.path.join(args.output_dir, 'rq1_table_train.md'),  'train')

    # ─── Step 6 · Figures ────────────────────────────────────────────────────
    print('\n══════ STEP 6 · FIGURES ══════')
    plot_lines_all_methods(agg_rows,
        os.path.join(args.output_dir, 'fig_lines_all_methods.png'), 'val')
    plot_bargrid_2x4(agg_rows,
        os.path.join(args.output_dir, 'fig_bargrid_2x4.png'),       'val')
    plot_lines_per_concept(agg_rows,
        os.path.join(args.output_dir, 'fig_lines_per_concept.png'), 'val')
    if any(r['split'] == 'train' for r in agg_rows):
        plot_train_vs_val_gap(agg_rows,
            os.path.join(args.output_dir, 'fig_train_vs_val_gap.png'))
    else:
        print('  [skip] fig_train_vs_val_gap (no train-side data)')

    print(f"\n✓ all outputs in {args.output_dir}\n")


if __name__ == '__main__':
    main()