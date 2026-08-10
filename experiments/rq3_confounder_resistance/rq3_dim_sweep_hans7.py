"""
==============================================================================
rq3_dim_sweep_hans7.py
==============================================================================
Sub-experiment for the D-OCB paper: latent-dimension sweep on CLEVR-Hans7
(CNN backbone only) with corrected concept-block correlation visualisation.

What this script does
---------------------
EXPERIMENT A — Main 30-run DDA vs no-DDA sweep  (NEW)
  Trains DynamicOCB_SlotVAE under a full grid:
      d0 ∈ {16, 32, 56, 76, 150, 250, 500}   (equal per-concept initial dim)
      ρ  ∈ {1%, 5%, 15%}                       (concept supervision ratio)
      DDA: on  (15 runs)  |  DDA: off  (15 runs)   → 30 total
  For each run the model checkpoint is saved at the final epoch so that
  train/test accuracy can be evaluated independently later.
  Key question: does DDA close the accuracy gap between small and large d0,
  and at what parameter cost?

EXPERIMENT B — Color-overgrowth control  (existing)
  Fixed total budget (B = 304), color dim ∈ {76, 96, 108}, DDA off.
  Tests the hypothesis that over-allocating one concept degrades mean accuracy.

Visualisation outputs (all saved to --output_dir)
--------------------------------------------------
  comparison_mean_acc.png        — mean accuracy vs d0, DDA on vs off,
                                   one panel per supervision ratio
  per_concept_accuracy_grid.png  — 2×2 concept grid, accuracy vs d0,
                                   DDA (solid) vs no-DDA (dashed), per ρ
  per_concept_heatmaps.png       — annotated heatmap (d0 × ρ), DDA / no-DDA
  param_efficiency.png           — accuracy vs total parameter count scatter
  dda_gain_by_concept.png        — per-concept accuracy GAIN from DDA
  dda_final_dim_allocation.png   — stacked bar: how DDA redistributes dims
  equal_sweep_summary.png        — legacy mean-acc summary
  color_overgrowth_summary.png   — legacy overgrowth summary
  snapshots/<tag>/corr_*.png     — corrected z_clean correlation plots

CSV outputs
-----------
  dim_sweep_dda.csv              — 15-run DDA grid
  dim_sweep_nodda.csv            — 15-run no-DDA grid
  dim_sweep_results.csv          — legacy combined (also written)
  color_overgrowth.csv           — overgrowth control

Usage — smoke test (1 config, fast):
    python rq3_dim_sweep_hans7.py \
        --data_root /path/to/CLEVR-Hans7 \
        --output_dir ./results \
        --d0_list 16 \
        --label_ratios 0.05 \
        --epochs 5 \
        --skip_overgrowth

Usage — full 30-run paper grid:
    python rq3_dim_sweep_hans7.py \
        --data_root /path/to/CLEVR-Hans7 \
        --output_dir ./results \
        --d0_list 16 32 56 76 150 250 500 \
        --label_ratios 0.01 0.05 0.15 \
        --color_overgrowth 76 96 108 \
        --save_epochs 50 100 \
        --epochs 100

Requires: PyTorch, torchvision, sklearn, matplotlib, seaborn, tqdm.
==============================================================================
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import os
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import numpy as np
import seaborn as sns
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

# ──────────────────────────────────────────────────────────────────────────────
#  Architecture import (resolved at runtime so we can pass --arch_module)
# ──────────────────────────────────────────────────────────────────────────────
ARCH = None  # set in main()


def _import_arch(module_path: str):
    """Import the D-OCB architecture module. Supports either a Python module
    name on PYTHONPATH or a direct .py path."""
    global ARCH
    if module_path.endswith(".py") and os.path.isfile(module_path):
        spec = importlib.util.spec_from_file_location("dynamic_abstract", module_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)  # type: ignore[arg-type]
    else:
        mod = importlib.import_module(module_path)
    ARCH = mod
    return mod


# ──────────────────────────────────────────────────────────────────────────────
#  CLEVR-HANS7 LAYOUT RESOLVER
# ──────────────────────────────────────────────────────────────────────────────
#
#  CLEVR-Hans7 distributions vary.  The two layouts in the wild are:
#
#    Layout A — combined scenes JSON (Rq3_Ext.py canonical):
#        <root>/train/images/*.png
#        <root>/train/CLEVR_HANS_scenes_train.json     <-- single combined file
#
#    Layout B — per-scene JSONs split by class (this is what the user has):
#        <root>/train/images/*.png
#        <root>/train/scenes/CLEVR_Hans_classid_<C>_<NNNNNN>.json   one file
#                                                                   per scene
#
#  The architecture's CLEVRDatasetWithLabels expects a single combined JSON
#  file with a 'scenes' top-level key.  This resolver:
#
#    1. Accepts EITHER --data_root pointing at the dataset root
#       (containing train/val/test) OR at a specific split directory.
#    2. Resolves the actual images directory.
#    3. If a combined scenes JSON is already present in the split dir, uses
#       it directly.
#    4. Otherwise looks for a 'scenes/' subdirectory of per-scene JSONs and
#       merges them into a single combined JSON, written ONCE to
#       <split>/CLEVR_HANS_scenes_<split>.merged.json, then re-used on
#       subsequent runs.
#    5. Echoes the resolved paths so the user can sanity-check.
#
#  Class-id from filename is captured as scene['class_id'] when merging, so
#  the resulting combined file is also usable by Rq3_Ext.py's loader.
# ──────────────────────────────────────────────────────────────────────────────

import glob
import re

_CLASSID_RE = re.compile(r"classid[_-]?(\d+)", re.IGNORECASE)


def resolve_hans7_paths(data_root: str, scenes_arg: Optional[str],
                        split: str = "train",
                        force_rebuild: bool = False
                        ) -> Tuple[str, str]:
    """
    Resolve (img_dir, scenes_json_path) for a CLEVR-Hans7-style layout.

    Args
    ----
    data_root    : either the dataset root (containing train/val/test) or a
                   specific split directory (containing images/ and scenes
                   either as a single JSON file or as a 'scenes/' subdir of
                   per-scene JSONs).
    scenes_arg   : the user-supplied --scenes value.  May be:
                     * a path to a single combined JSON file (used as-is),
                     * a path to a directory of per-scene JSONs (merged),
                     * None / empty   (auto-discover under data_root).
    split        : 'train' | 'val' | 'test'.  Used when data_root points at
                   the dataset root.
    force_rebuild: rebuild the merged JSON even if a cached copy exists.

    Returns
    -------
    (img_dir, combined_scenes_json) — both absolute paths, ready for
    CLEVRDatasetWithLabels.
    """
    data_root = os.path.abspath(data_root)
    # Decide whether data_root is the dataset root or already a split dir.
    candidate_splits = [os.path.join(data_root, split),
                         os.path.join(data_root, split.capitalize())]
    split_dir = next((p for p in candidate_splits if os.path.isdir(p)),
                     data_root)

    # ── 1. Images directory ──────────────────────────────────────────────
    img_dir_candidates = [os.path.join(split_dir, "images"),
                           os.path.join(split_dir, "image"),
                           split_dir]
    img_dir = next((d for d in img_dir_candidates
                     if os.path.isdir(d) and any(
                         f.lower().endswith((".png", ".jpg", ".jpeg"))
                         for f in os.listdir(d))),
                    None)
    if img_dir is None:
        raise FileNotFoundError(
            f"Could not find an images directory under {split_dir}. "
            f"Looked in: {img_dir_candidates}")

    # ── 2. Scenes JSON ───────────────────────────────────────────────────
    # Priority order:
    #   (a) explicit scenes_arg pointing at a file → use directly
    #   (b) explicit scenes_arg pointing at a directory of per-scene JSONs
    #       → merge
    #   (c) combined JSON discovered under split_dir
    #   (d) per-scene JSONs discovered under split_dir/scenes/ → merge
    cached_merged = os.path.join(
        split_dir, f"CLEVR_HANS_scenes_{split}.merged.json")

    def _is_combined(path: str) -> bool:
        """A 'combined' JSON has either a list at top level or a dict with
        a 'scenes' / 'CLEVR_scenes' / 'data' key."""
        try:
            with open(path) as f:
                head = f.read(2048)
        except Exception:
            return False
        return ('"scenes"' in head or '"CLEVR_scenes"' in head
                or '"data"' in head or head.lstrip().startswith("["))

    chosen_json: Optional[str] = None
    per_scene_dir: Optional[str] = None

    if scenes_arg:
        scenes_arg = os.path.abspath(scenes_arg)
        if os.path.isfile(scenes_arg):
            if _is_combined(scenes_arg):
                chosen_json = scenes_arg
            else:
                # A single per-scene file was passed; treat its parent as the
                # per-scene directory.
                per_scene_dir = os.path.dirname(scenes_arg)
        elif os.path.isdir(scenes_arg):
            per_scene_dir = scenes_arg
        else:
            raise FileNotFoundError(f"--scenes not found: {scenes_arg}")

    if chosen_json is None and per_scene_dir is None:
        # Auto-discover under split_dir.
        # (c) combined JSON at split_dir/CLEVR_HANS_scenes_<split>.json or
        #     any *.json that looks combined (no 'classid' in name).
        for candidate in sorted(glob.glob(os.path.join(split_dir, "*.json"))):
            name = os.path.basename(candidate).lower()
            if "classid" in name:
                continue
            if _is_combined(candidate):
                chosen_json = candidate
                break
        # (d) per-scene dir at split_dir/scenes/
        if chosen_json is None:
            cand = os.path.join(split_dir, "scenes")
            if os.path.isdir(cand):
                per_scene_dir = cand

    # ── 3. Merge per-scene JSONs if needed ───────────────────────────────
    if chosen_json is None:
        if per_scene_dir is None:
            raise FileNotFoundError(
                f"Could not locate scenes for split '{split}' under "
                f"{split_dir}. Tried combined *.json and per-scene "
                f"directory 'scenes/'.")
        # Use cached merged file if available and not forced to rebuild.
        if (not force_rebuild) and os.path.isfile(cached_merged) \
                and os.path.getsize(cached_merged) > 1024:
            chosen_json = cached_merged
            print(f"[resolver] using cached merged scenes → {cached_merged}")
        else:
            print(f"[resolver] merging per-scene JSONs from {per_scene_dir} "
                  f"→ {cached_merged}")
            chosen_json = _merge_per_scene_jsons(
                per_scene_dir, cached_merged)

    print(f"[resolver] split='{split}'  img_dir={img_dir}")
    print(f"[resolver] split='{split}'  scenes ={chosen_json}")
    return img_dir, chosen_json


def _merge_per_scene_jsons(per_scene_dir: str, out_path: str) -> str:
    """Merge a directory of per-scene JSON files into one combined JSON
    compatible with CLEVRDatasetWithLabels (top-level 'scenes' list).

    Captures the class id from filenames matching '*classid_<C>_*' and
    stores it as scene['class_id'] so Hans7 class labels are preserved.
    """
    files = sorted(glob.glob(os.path.join(per_scene_dir, "*.json")))
    if not files:
        raise FileNotFoundError(
            f"No *.json files found in {per_scene_dir}")
    print(f"[resolver] merging {len(files)} per-scene JSONs ...")
    scenes_out: List[Dict] = []
    skipped = 0
    for fp in files:
        try:
            with open(fp) as f:
                data = json.load(f)
        except Exception as e:
            skipped += 1
            if skipped <= 5:
                print(f"  [resolver] WARN: cannot read {fp}: {e}")
            continue
        # A per-scene file is usually a single scene dict, but some
        # distributions wrap it in {'scenes': [scene]}.
        if isinstance(data, dict) and "scenes" in data \
                and isinstance(data["scenes"], list):
            scene_list = data["scenes"]
        elif isinstance(data, list):
            scene_list = data
        else:
            scene_list = [data]
        # Capture class id from filename if not already present in the JSON.
        m = _CLASSID_RE.search(os.path.basename(fp))
        cid = int(m.group(1)) if m else None
        for sc in scene_list:
            if not isinstance(sc, dict):
                continue
            if cid is not None and "class_id" not in sc:
                sc["class_id"] = cid
            # Make sure image_filename is set (some Hans7 dumps store it
            # under 'filename' or omit the .png extension).
            if "image_filename" not in sc:
                sc["image_filename"] = (sc.get("filename")
                                        or sc.get("image", ""))
            scenes_out.append(sc)
    if not scenes_out:
        raise ValueError(
            f"No scenes parsed from {per_scene_dir} "
            f"(scanned {len(files)} files, {skipped} unreadable).")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"scenes": scenes_out}, f)
    print(f"[resolver] wrote merged scenes: {out_path}  "
          f"({len(scenes_out)} scenes, {skipped} skipped)")
    return out_path


# ──────────────────────────────────────────────────────────────────────────────
#  SAFE DATASET WRAPPER  (mirrors PATCH 11 from Rq3_Ext.py)
# ──────────────────────────────────────────────────────────────────────────────
#
#  The CLEVR-Hans7 train split contains a handful of truncated / corrupt PNGs
#  that crash PIL with "unrecognized data stream contents".  Rq3_Ext.py
#  handles this inside ClevrHans7Dataset.__getitem__ by catching OSError and
#  cycling to the next index.  The architecture's CLEVRDatasetWithLabels does
#  not have this guard, so we wrap it here.
#
#  SafeDatasetWrapper:
#    • catches (OSError, IOError, SyntaxError, ValueError) from any
#      dataset's __getitem__
#    • logs the bad index ONCE (per instance) and steps to idx+1
#    • raises RuntimeError only if the ENTIRE dataset is unreadable
# ──────────────────────────────────────────────────────────────────────────────

class SafeDatasetWrapper(torch.utils.data.Dataset):
    """Wraps any map-style dataset so that corrupt samples (PIL OSError, etc.)
    are silently skipped by cycling to the next valid index.  Drop-in
    replacement for the underlying dataset in DataLoader."""

    def __init__(self, dataset: torch.utils.data.Dataset):
        self._ds = dataset
        self._bad_indices: set = set()

    def __len__(self) -> int:
        return len(self._ds)  # type: ignore[arg-type]

    def __getitem__(self, idx: int):
        n = len(self._ds)  # type: ignore[arg-type]
        cur = int(idx)
        for _attempt in range(n):
            if cur in self._bad_indices:
                cur = (cur + 1) % n
                continue
            try:
                return self._ds[cur]
            except (OSError, IOError, SyntaxError, ValueError) as exc:
                if cur not in self._bad_indices:
                    self._bad_indices.add(cur)
                    print(f"  [SafeDataset] skipping corrupt sample at "
                          f"index {cur}: "
                          f"{type(exc).__name__}: {str(exc)[:80]}")
                cur = (cur + 1) % n
        raise RuntimeError(
            f"SafeDatasetWrapper: all {n} samples appear to be unreadable. "
            f"Check the dataset path and file integrity.")

    # Proxy attribute access so the wrapper is transparent.
    def __getattr__(self, name: str):
        return getattr(self._ds, name)


# ──────────────────────────────────────────────────────────────────────────────
#  CORRECTED CORRELATION VISUALISATION
# ──────────────────────────────────────────────────────────────────────────────
#
#  The buggy plots (corr_epoch_5/100) showed two failures:
#    (a) "color" and "material" labels overlapped because the script placed
#        TWO labels at almost-identical pixel positions when the trailing
#        concept blocks were narrow.
#    (b) When dim allocation changed across epochs the label order drifted
#        away from the block order on the diagonal — i.e., the y-axis showed
#        "color / material" while the actual diagonal blocks were in
#        CONCEPT_ORDER = [size, shape, color, material].
#
#  The corrected function below
#    * computes each block's [start, end) along the axis,
#    * places ONE tick at each block centre,
#    * draws the red separators at block boundaries (not at midpoints),
#    * renders the label as two lines: "<concept>\n[<d>d]" with multiline ha
#      alignment (no collision with the next label),
#    * draws ALL ticks in CONCEPT_ORDER, so the order matches the diagonal.
# ──────────────────────────────────────────────────────────────────────────────

def _block_starts_and_centres(dims_ordered: "OrderedDict[str, int]"
                              ) -> Tuple[List[int], List[float], List[int]]:
    """Return (block_start_indices, block_centre_indices, block_widths) for
    a strictly-ordered dict of concept dims."""
    starts: List[int] = []
    centres: List[float] = []
    widths: List[int] = []
    cursor = 0
    for _, w in dims_ordered.items():
        starts.append(cursor)
        centres.append(cursor + w / 2.0)
        widths.append(w)
        cursor += w
    starts.append(cursor)  # final boundary (= total dim)
    return starts, centres, widths


def plot_zclean_correlation(z_clean: np.ndarray,
                            subspace_dims: Dict[str, int],
                            concept_order: List[str],
                            save_path: str,
                            title_suffix: str = "",
                            min_label_separation_px: int = 32) -> None:
    """
    Robust correlation-matrix plot for the clean concept latent z_clean.

    Args
    ----
    z_clean         : np.ndarray  [N_objects, D_total]  -- z_clean reshaped
                       across batch and slot dimensions.
    subspace_dims   : Dict[str, int]  -- current per-concept allocation.
    concept_order   : List[str]       -- canonical order (matches diagonal).
    save_path       : str             -- output PNG path.
    title_suffix    : str             -- e.g. "  (epoch 100, d0=36, ρ=5%)".
    min_label_separation_px : int     -- if two adjacent block CENTRES sit
                       within this many pixels in figure space, the smaller
                       label is offset vertically so they no longer overlap.
                       This is the fix for the buggy plots where two labels
                       were rendered on top of each other.
    """
    # Order dict by CONCEPT_ORDER so diagonal ↔ ticks always agree.
    dims_ordered: "OrderedDict[str, int]" = OrderedDict()
    for c in concept_order:
        if c not in subspace_dims:
            raise KeyError(f"subspace_dims missing concept '{c}'")
        dims_ordered[c] = int(subspace_dims[c])
    total = sum(dims_ordered.values())
    if z_clean.shape[1] != total:
        raise ValueError(f"z_clean has {z_clean.shape[1]} dims, "
                         f"but subspace_dims sum to {total}.")

    # 1. Correlation matrix.  We compute |Pearson| because sign is irrelevant
    #    for "is this dim correlated with that one?".  Diagonal = 1 by def.
    z = z_clean - z_clean.mean(axis=0, keepdims=True)
    std = z.std(axis=0, keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)        # guard against dead dims
    zn = z / std
    n = zn.shape[0]
    corr = np.abs((zn.T @ zn) / max(n - 1, 1))
    corr = np.clip(corr, 0.0, 1.0)

    # 2. Block geometry along both axes.
    starts, centres, widths = _block_starts_and_centres(dims_ordered)

    # 3. Figure.
    fig_size = max(10.0, min(16.0, total / 18.0))
    fig, ax = plt.subplots(figsize=(fig_size + 1.5, fig_size))
    im = ax.imshow(corr, cmap="viridis", vmin=0.0, vmax=1.0,
                   aspect="equal", interpolation="nearest")

    # 4. Red separators between blocks (NOT at midpoints — that was the
    #    original bug).  Skip the outer edges of the matrix.
    for s in starts[1:-1]:
        ax.axhline(s - 0.5, color="red", linewidth=1.4)
        ax.axvline(s - 0.5, color="red", linewidth=1.4)

    # 5. Ticks: one per block, placed at block centres.
    tick_locs = centres
    tick_labels = [f"{c}\n[{dims_ordered[c]}d]" for c in concept_order]

    # 5a. Collision avoidance.  When two adjacent blocks have small widths
    #     (e.g. material=16, color=16 in the d0=16 sweep) their tick CENTRES
    #     can sit within a few pixels of each other; matplotlib then renders
    #     the two labels stacked on top of each other (the bug visible in the
    #     uploaded epoch-5/epoch-100 plots).  We detect that and offset the
    #     smaller block's label outward.
    def _x_to_px(xs: List[float]) -> List[float]:
        # Map data coords -> display pixels for the current axes.
        return [ax.transData.transform((x, 0))[0] for x in xs]

    px_centres = _x_to_px(tick_locs)
    x_pads = [0.0] * len(tick_locs)   # extra vertical pad below the axis (data units)
    for i in range(1, len(px_centres)):
        if px_centres[i] - px_centres[i - 1] < min_label_separation_px:
            # adjacent labels collide — stagger them vertically in axis units
            x_pads[i] = -1.0 * (i % 2)  # alternate; "-1" means push down one line

    ax.set_xticks(tick_locs)
    ax.set_yticks(tick_locs)
    ax.set_xticklabels(tick_labels, fontsize=11, ha="center")
    ax.set_yticklabels(tick_labels, fontsize=11, va="center")

    # Apply per-label y-pad (xlabels) and x-pad (ylabels) for collision avoid.
    for i, t in enumerate(ax.get_xticklabels()):
        if x_pads[i] < 0:
            t.set_y(t.get_position()[1] - 0.025 * abs(x_pads[i]))
    for i, t in enumerate(ax.get_yticklabels()):
        if x_pads[i] < 0:
            t.set_x(t.get_position()[0] - 0.025 * abs(x_pads[i]))

    # 6. Title and colour-bar.
    ax.set_title(f"|Correlation| of z_clean{title_suffix}",
                 fontsize=13, pad=14)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("|corr|", fontsize=11)

    # 7. Optional rectangular highlight around the diagonal blocks — makes
    #    the "intended" block-diagonal structure unambiguous to a reviewer.
    for s, w, c in zip(starts[:-1], widths, concept_order):
        rect = mpatches.Rectangle((s - 0.5, s - 0.5), w, w,
                                   fill=False, edgecolor="white",
                                   linewidth=0.8, linestyle="--")
        ax.add_patch(rect)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ──────────────────────────────────────────────────────────────────────────────
#  COLLECT z_clean OVER A LOADER  (for the correlation visualisation)
# ──────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def collect_zclean(model, loader, device, max_objects: int = 4096
                   ) -> np.ndarray:
    """Run the model in eval mode and stack z_clean across batch & slot dims
    until we have at least `max_objects` rows."""
    model.eval()
    collected: List[np.ndarray] = []
    n = 0
    for batch in loader:
        imgs = batch[0].to(device)
        out = model(imgs)
        z = out["z_clean"]                            # [B, K, D]
        b, k, d = z.shape
        collected.append(z.reshape(b * k, d).detach().cpu().numpy())
        n += b * k
        if n >= max_objects:
            break
    if not collected:
        return np.zeros((0, 0), dtype=np.float32)
    return np.concatenate(collected, axis=0)


# ──────────────────────────────────────────────────────────────────────────────
#  PER-CONCEPT VALIDATION ACCURACY
# ──────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def evaluate_concept_accuracy(model, loader, device,
                              concept_slices: Dict[str, slice]
                              ) -> Dict[str, float]:
    """Hungarian-matched per-concept top-1 accuracy on the labelled subset of
    each batch.  Returns dict {concept_name: accuracy_in_[0,1]}.

    Uses the trained model's own _build_cost_matrix + linear_sum_assignment
    via dynamic_abstract.hungarian_matching_loss path is NOT needed here —
    we directly compute argmax accuracy after Hungarian alignment to GT slots.
    """
    from scipy.optimize import linear_sum_assignment
    model.eval()

    n_classes = {c: (concept_slices[c].stop - concept_slices[c].start)
                 for c in concept_slices}
    correct = {c: 0 for c in concept_slices}
    total   = {c: 0 for c in concept_slices}

    for batch in loader:
        imgs, concepts, coords, c_mask, is_labeled = batch
        labelled = is_labeled.bool()
        if labelled.sum() == 0:
            continue
        imgs     = imgs[labelled].to(device)
        concepts = concepts[labelled].to(device)
        c_mask   = c_mask[labelled].to(device)
        out      = model(imgs)
        pred_logits = out["pred_logits"]  # dict {c: [B,K,n_c]}

        b = imgs.shape[0]
        k = next(iter(pred_logits.values())).shape[1]

        # Build a simple BCE cost over concepts for matching.
        cost = torch.zeros(b, k, concepts.shape[1], device=device)
        for c, sl in concept_slices.items():
            gt = concepts[..., sl].float()                       # [B, M, n_c]
            lg = pred_logits[c]                                  # [B, K, n_c]
            m = gt.shape[1]
            cost += F.binary_cross_entropy_with_logits(
                lg.unsqueeze(2).expand(-1, -1, m, -1),
                gt.unsqueeze(1).expand(-1, k, -1, -1),
                reduction="none",
            ).sum(-1)

        for i in range(b):
            n_real = int(c_mask[i].sum().item())
            if n_real == 0:
                continue
            ci = cost[i, :, :n_real].detach().cpu().numpy()
            row, col = linear_sum_assignment(ci)
            for c, sl in concept_slices.items():
                pl = pred_logits[c][i, row]                       # [n_real, n_c]
                gt_oh = concepts[i, col, sl]                      # [n_real, n_c]
                pl_arg = pl.argmax(-1)
                gt_arg = gt_oh.argmax(-1)
                correct[c] += int((pl_arg == gt_arg).sum().item())
                total[c]   += n_real

    return {c: (correct[c] / total[c] if total[c] > 0 else 0.0)
            for c in concept_slices}


# ──────────────────────────────────────────────────────────────────────────────
#  ONE TRAINING RUN  (single (d0 or {dims}, ρ) configuration)
# ──────────────────────────────────────────────────────────────────────────────
def run_one_config(
    *,
    initial_dims: Dict[str, int],
    label_ratio: float,
    epochs: int,
    data_root: str,
    scenes_json: str,
    output_dir: str,
    tag: str,
    use_dda: bool,
    realloc_interval: int,
    snapshot_every: int,
    save_epochs: List[int],
    batch_size: int,
    num_slots: int,
    lr: float,
    seed: int,
    device: torch.device,
) -> Dict:
    """Train one D-OCB instance, snapshot corrected correlation plots every
    `snapshot_every` epochs, save model checkpoints at `save_epochs`, and
    return a result dict with final metrics."""
    assert ARCH is not None, "_import_arch() must be called first"

    # IMPORTANT: dynamic_abstract enforces sum(initial_dims) == TOTAL_LATENT
    # via assert in DynamicOCB_SlotVAE.__init__.  We therefore override
    # TOTAL_LATENT at runtime to match our requested budget.
    new_total = sum(initial_dims.values())
    ARCH.TOTAL_LATENT = new_total
    # Sanity print for the user.
    print(f"\n[run] tag={tag}  initial_dims={initial_dims}  "
          f"total={new_total}  ρ={label_ratio:.3f}  epochs={epochs}  "
          f"DDA={'on' if use_dda else 'off'}")

    # Reproducibility.
    ARCH.set_seed(seed)

    # ── Data ──────────────────────────────────────────────────────────────
    # Paths are pre-resolved by main() via resolve_hans7_paths(), which
    # handles both the combined-JSON layout and the per-scene-JSON layout
    # (merging once and caching).
    img_dir_resolved      = data_root      # already resolved in main()
    scenes_json_resolved  = scenes_json    # already resolved in main()

    import torchvision.transforms as T
    img_size = 64  # CNN backbone default in dynamic_abstract
    tfm = T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
    ])
    full_ds = ARCH.CLEVRDatasetWithLabels(
        img_dir=img_dir_resolved, scenes_json=scenes_json_resolved,
        transform=tfm, max_objects=num_slots, label_ratio=label_ratio)
    # Wrap with SafeDatasetWrapper so corrupt PNGs (PIL OSError:
    # "unrecognized data stream contents") are silently skipped by cycling
    # to the next valid index — same as PATCH 11 in Rq3_Ext.py.
    full_ds = SafeDatasetWrapper(full_ds)
    n_total = len(full_ds)
    n_val   = max(256, int(0.1 * n_total))
    n_train = n_total - n_val
    train_ds, val_ds = torch.utils.data.random_split(
        full_ds, [n_train, n_val],
        generator=torch.Generator().manual_seed(seed))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=32, collate_fn=ARCH.collate_fn,
                              drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=32, collate_fn=ARCH.collate_fn)

    # ── Model ─────────────────────────────────────────────────────────────
    model = ARCH.DynamicOCB_SlotVAE(num_slots=num_slots, backbone_type="cnn",
                                     initial_dims=initial_dims).to(device)

    # Calibrate σ on labelled subset.
    model.calibrate_sigmas(train_loader, device, n_steps=200)

    # Optimiser.
    opt = torch.optim.Adam(filter(lambda p: p.requires_grad,
                                  model.parameters()), lr=lr)

    # DDA.
    dda = None
    if use_dda:
        dda = ARCH.DynamicDimensionAllocator(
            realloc_interval=realloc_interval,
            warmup_gate=min(15, epochs // 4),
        )

    # ── Snapshot folder ──────────────────────────────────────────────────
    snap_dir = os.path.join(output_dir, "snapshots", tag)
    os.makedirs(snap_dir, exist_ok=True)

    # ── Training loop ────────────────────────────────────────────────────
    concept_slices = ARCH.CONCEPT_SLICES
    history: List[Dict] = []
    realloc_log: List[Dict] = []

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_total = 0.0
        n_batches = 0
        pbar = tqdm(train_loader, desc=f"[{tag}] ep{epoch:03d}", leave=False)
        for batch in pbar:
            imgs, concepts, coords, c_mask, is_labeled = batch
            imgs     = imgs.to(device)
            concepts = concepts.to(device)
            coords   = coords.to(device)
            c_mask   = c_mask.to(device)
            is_labeled = is_labeled.to(device)

            out = model(imgs)
            loss, comps = ARCH.ocb_loss_v2(
                out, imgs, concepts, coords, c_mask, is_labeled,
                model.log_sigmas, dict(model.subspace_dims),
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            model.apply_warmup_mask() if hasattr(model, "apply_warmup_mask") else None
            epoch_total += float(loss.item())
            n_batches += 1
            pbar.set_postfix(loss=f"{loss.item():.3f}")

        # ── Validation: per-concept accuracy ─────────────────────────────
        accs = evaluate_concept_accuracy(model, val_loader, device,
                                         concept_slices)
        mean_acc = float(np.mean(list(accs.values())))
        print(f"  [{tag}] ep{epoch:03d}  loss={epoch_total / max(1, n_batches):.3f}  "
              f"accs={ {c: round(a, 3) for c, a in accs.items()} }  "
              f"mean={mean_acc:.3f}  dims={dict(model.subspace_dims)}")
        history.append({
            "epoch": epoch,
            "loss":  epoch_total / max(1, n_batches),
            **{f"acc_{c}": a for c, a in accs.items()},
            "mean_acc": mean_acc,
            **{f"dim_{c}": int(model.subspace_dims[c])
               for c in ARCH.CONCEPT_ORDER},
        })

        # ── DDA decision ─────────────────────────────────────────────────
        if dda is not None:
            dda.record_accuracy(accs)
            new_dims = dda.decide(model, epoch, val_loader, device)
            if new_dims is not None and new_dims != dict(model.subspace_dims):
                changed = model.reallocate(new_dims)
                if changed:
                    realloc_log.append({"epoch": epoch, "new_dims": dict(new_dims)})
                    # Re-build the optimiser to pick up the new parameters.
                    opt = torch.optim.Adam(
                        filter(lambda p: p.requires_grad, model.parameters()),
                        lr=lr)

        # ── Correlation snapshot ─────────────────────────────────────────
        if epoch % snapshot_every == 0 or epoch == epochs:
            try:
                z_all = collect_zclean(model, val_loader, device,
                                       max_objects=4096)
                fig_path = os.path.join(
                    snap_dir, f"corr_epoch_{epoch:03d}.png")
                plot_zclean_correlation(
                    z_all, dict(model.subspace_dims),
                    list(ARCH.CONCEPT_ORDER),
                    fig_path,
                    title_suffix=f"  ({tag}, epoch {epoch})",
                )
                print(f"  [{tag}] saved correlation plot → {fig_path}")
            except Exception as e:
                print(f"  [{tag}] WARN: correlation plot failed: {e}")

        # ── Model checkpoint ─────────────────────────────────────────────
        if epoch in save_epochs:
            ckpt_path = os.path.join(snap_dir, f"checkpoint_ep{epoch:03d}.pt")
            torch.save({
                "epoch":             epoch,
                "model_state_dict":  model.state_dict(),
                "optimizer_state_dict": opt.state_dict(),
                "subspace_dims":     dict(model.subspace_dims),
                "initial_dims":      initial_dims,
                "tag":               tag,
                "label_ratio":       label_ratio,
                "use_dda":           use_dda,
                "concept_accs":      accs,
                "mean_acc":          mean_acc,
            }, ckpt_path)
            print(f"  [{tag}] saved checkpoint → {ckpt_path}")

    # ── Final result row ─────────────────────────────────────────────────
    final_accs = evaluate_concept_accuracy(model, val_loader, device,
                                           concept_slices)
    final_dims = dict(model.subspace_dims)
    n_params   = sum(p.numel() for p in model.parameters())

    # Always save checkpoint at the very last epoch (in case it wasn't in
    # save_epochs already — guarantees every run has a retrievable model).
    if epochs not in save_epochs:
        ckpt_path = os.path.join(snap_dir, f"checkpoint_ep{epochs:03d}.pt")
        torch.save({
            "epoch":             epochs,
            "model_state_dict":  model.state_dict(),
            "optimizer_state_dict": opt.state_dict(),
            "subspace_dims":     final_dims,
            "initial_dims":      initial_dims,
            "tag":               tag,
            "label_ratio":       label_ratio,
            "use_dda":           use_dda,
            "concept_accs":      final_accs,
            "mean_acc":          float(np.mean(list(final_accs.values()))),
        }, ckpt_path)
        print(f"  [{tag}] saved final checkpoint → {ckpt_path}")

    # Persist history & realloc log.
    with open(os.path.join(snap_dir, "history.json"), "w") as f:
        json.dump({"tag": tag, "history": history,
                    "realloc_log": realloc_log,
                    "initial_dims": initial_dims,
                    "final_dims":   final_dims,
                    "label_ratio":  label_ratio,
                    "use_dda":      use_dda,
                    "n_params":     n_params},
                  f, indent=2)

    return {
        "tag":            tag,
        "label_ratio":    label_ratio,
        "use_dda":        use_dda,
        "initial_dims":   initial_dims,
        "final_dims":     final_dims,
        "n_params":       n_params,
        **{f"final_acc_{c}": final_accs[c] for c in concept_slices},
        "final_mean_acc": float(np.mean(list(final_accs.values()))),
        "n_reallocs":     len(realloc_log),
    }


# ──────────────────────────────────────────────────────────────────────────────
#  EXPERIMENT GRIDS
# ──────────────────────────────────────────────────────────────────────────────
def build_equal_dims(d0: int) -> Dict[str, int]:
    """Equal d0-per-concept allocation (total = 4 * d0)."""
    return {c: d0 for c in ["size", "shape", "color", "material"]}


def build_color_overgrowth_dims(color_dim: int,
                                fixed_total: int = 304
                                ) -> Dict[str, int]:
    """Allocation where 'color' gets `color_dim` dims and the other three
    concepts split the remainder equally.  Used for the over-allocation
    hypothesis test."""
    remainder = fixed_total - color_dim
    if remainder < 3 * 16:
        raise ValueError(f"color_dim={color_dim} leaves only {remainder} "
                         f"for 3 concepts (min 16 each → 48 required).")
    per_other = remainder // 3
    # Snap to multiple of 4 for block-diagonal alignment.
    per_other = (per_other // 4) * 4
    drift = remainder - 3 * per_other
    dims = {"size":   per_other,
            "shape":  per_other,
            "material": per_other + drift,
            "color":  color_dim}
    assert sum(dims.values()) == fixed_total
    return dims


# ──────────────────────────────────────────────────────────────────────────────
#  CSV writer
# ──────────────────────────────────────────────────────────────────────────────
def write_csv(rows: List[Dict], path: str) -> None:
    if not rows:
        return
    # Collect all keys across rows; flatten dict-valued cells to JSON.
    keys = []
    for r in rows:
        for k in r.keys():
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            flat = {k: (json.dumps(v) if isinstance(v, dict) else v)
                    for k, v in r.items()}
            w.writerow(flat)


# ──────────────────────────────────────────────────────────────────────────────
#  MAIN
# ──────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(
        description="Latent-dimension sweep on CLEVR-Hans7 (CNN backbone).")
    ap.add_argument("--data_root",  required=True,
                    help="CLEVR-Hans7 root (containing train/val/test) OR "
                         "the specific train split directory.")
    ap.add_argument("--scenes",     default=None,
                    help="Optional. Either a combined scenes JSON file OR "
                         "a directory of per-scene JSONs (will be merged "
                         "once and cached). If omitted, auto-discovers a "
                         "'scenes/' subdir under <data_root>/train/.")
    ap.add_argument("--force_rebuild_scenes", action="store_true",
                    help="Rebuild the cached merged scenes JSON even if it "
                         "already exists. Use after re-downloading the "
                         "dataset.")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--arch_module", default="dynamic_abstract_1_patched.py",
                    help="Either an importable module name or a .py path.")

    # ── Main 30-run grid ──────────────────────────────────────────────────
    ap.add_argument("--d0_list", type=int, nargs="+",
                    default=[16, 32, 56, 76, 150, 250, 500],
                    help="Per-concept initial dims (equal across all concepts)."
                         " total latent = 4 × d0. Default: 16 32 56 76 150 "
                         "250 500 (7 points, 30 runs with DDA+no-DDA each).")
    ap.add_argument("--label_ratios", type=float, nargs="+",
                    default=[0.01, 0.05, 0.15],
                    help="Concept supervision ratios. Default: 0.01 0.05 0.15")
    ap.add_argument("--skip_dda_sweep",   action="store_true",
                    help="Skip the DDA-on runs.")
    ap.add_argument("--skip_nodda_sweep", action="store_true",
                    help="Skip the DDA-off (fixed-dim) runs.")

    # ── Color-overgrowth control ──────────────────────────────────────────
    ap.add_argument("--color_overgrowth", type=int, nargs="*",
                    default=[76, 96, 108])
    ap.add_argument("--overgrowth_total", type=int, default=304)
    ap.add_argument("--overgrowth_label_ratio", type=float, default=0.05)
    ap.add_argument("--skip_overgrowth", action="store_true")

    # ── Training schedule ─────────────────────────────────────────────────
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--save_epochs", type=int, nargs="+", default=[100],
                    help="Epochs at which to save a model checkpoint. "
                         "The final epoch is always saved. Default: [100].")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--num_slots",  type=int, default=10)
    ap.add_argument("--lr",         type=float, default=4e-4)
    ap.add_argument("--seed",       type=int, default=42)

    # ── DDA ───────────────────────────────────────────────────────────────
    ap.add_argument("--realloc_interval", type=int, default=10)

    # ── Snapshots ─────────────────────────────────────────────────────────
    ap.add_argument("--snapshot_every", type=int, default=5,
                    help="Save a correlation plot every N epochs.")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[main] device={device}")
    print(f"[main] importing architecture from {args.arch_module}")
    _import_arch(args.arch_module)

    # Resolve dataset paths once for all 30 runs.
    img_dir_resolved, scenes_json_resolved = resolve_hans7_paths(
        data_root=args.data_root, scenes_arg=args.scenes, split="train",
        force_rebuild=args.force_rebuild_scenes)

    save_epochs = sorted(set(args.save_epochs + [args.epochs]))

    # ── Shared kwargs passed to every run_one_config call ────────────────
    common = dict(
        epochs=args.epochs,
        data_root=img_dir_resolved,
        scenes_json=scenes_json_resolved,
        output_dir=args.output_dir,
        realloc_interval=args.realloc_interval,
        snapshot_every=args.snapshot_every,
        save_epochs=save_epochs,
        batch_size=args.batch_size,
        num_slots=args.num_slots,
        lr=args.lr,
        seed=args.seed,
        device=device,
    )

    dda_rows:    List[Dict] = []
    nodda_rows:  List[Dict] = []
    overgrow_rows: List[Dict] = []

    # ── 1. DDA-ON sweep ──────────────────────────────────────────────────
    if not args.skip_dda_sweep:
        print(f"\n{'='*70}")
        print(f"  EXPERIMENT A-1: DDA ON  "
              f"({len(args.d0_list)} dims × {len(args.label_ratios)} ρ = "
              f"{len(args.d0_list)*len(args.label_ratios)} runs)")
        print(f"{'='*70}")
        for d0 in args.d0_list:
            for rho in args.label_ratios:
                tag = f"DDA_d0={d0}_rho={int(round(rho*100))}"
                row = run_one_config(
                    initial_dims=build_equal_dims(d0),
                    label_ratio=rho,
                    tag=tag,
                    use_dda=True,
                    **common,
                )
                row["d0_initial"] = d0
                dda_rows.append(row)
                write_csv(dda_rows,
                          os.path.join(args.output_dir, "dim_sweep_dda.csv"))

    # ── 2. DDA-OFF sweep ─────────────────────────────────────────────────
    if not args.skip_nodda_sweep:
        print(f"\n{'='*70}")
        print(f"  EXPERIMENT A-2: DDA OFF  "
              f"({len(args.d0_list)} dims × {len(args.label_ratios)} ρ = "
              f"{len(args.d0_list)*len(args.label_ratios)} runs)")
        print(f"{'='*70}")
        for d0 in args.d0_list:
            for rho in args.label_ratios:
                tag = f"noDDA_d0={d0}_rho={int(round(rho*100))}"
                row = run_one_config(
                    initial_dims=build_equal_dims(d0),
                    label_ratio=rho,
                    tag=tag,
                    use_dda=False,
                    **common,
                )
                row["d0_initial"] = d0
                nodda_rows.append(row)
                write_csv(nodda_rows,
                          os.path.join(args.output_dir, "dim_sweep_nodda.csv"))

    # ── 3. Color-overgrowth control ──────────────────────────────────────
    if not args.skip_overgrowth and args.color_overgrowth:
        print(f"\n{'='*70}")
        print("  EXPERIMENT B: COLOR-OVERGROWTH CONTROL")
        print(f"{'='*70}")
        for cdim in args.color_overgrowth:
            try:
                dims = build_color_overgrowth_dims(
                    cdim, fixed_total=args.overgrowth_total)
            except ValueError as e:
                print(f"[overgrowth] skipping color_dim={cdim}: {e}")
                continue
            tag = (f"overgrow_color={cdim}_"
                   f"total={args.overgrowth_total}_"
                   f"rho={int(round(args.overgrowth_label_ratio*100))}")
            row = run_one_config(
                initial_dims=dims,
                label_ratio=args.overgrowth_label_ratio,
                tag=tag,
                use_dda=False,
                **common,
            )
            row["color_dim_initial"] = cdim
            row["overgrowth_total"]  = args.overgrowth_total
            overgrow_rows.append(row)
            write_csv(overgrow_rows,
                      os.path.join(args.output_dir, "color_overgrowth.csv"))

    # ── 4. Legacy combined CSV (for backward compat) ─────────────────────
    all_equal_rows = dda_rows + nodda_rows
    for r in all_equal_rows:
        if "d0_initial" not in r:
            r["d0_initial"] = list(r["initial_dims"].values())[0]
    write_csv(all_equal_rows,
              os.path.join(args.output_dir, "dim_sweep_results.csv"))

    # ── 5. Comprehensive visualisation ───────────────────────────────────
    if dda_rows or nodda_rows:
        print("\n[main] generating comparison plots ...")
        _plot_comparison_mean_acc(dda_rows, nodda_rows, args.output_dir)
        _plot_per_concept_accuracy_grid(dda_rows, nodda_rows, args.output_dir)
        _plot_per_concept_heatmaps(dda_rows, nodda_rows, args.output_dir)
        _plot_param_efficiency(dda_rows, nodda_rows, args.output_dir)
        _plot_dda_gain_by_concept(dda_rows, nodda_rows, args.output_dir)
        _plot_dda_final_dim_allocation(dda_rows, args.output_dir)
        # Legacy summary
        _plot_equal_sweep_summary(dda_rows, args.output_dir)
    if overgrow_rows:
        _plot_overgrowth_summary(overgrow_rows, args.output_dir)

    print(f"\n[main] done.  Outputs at: {args.output_dir}")


# ──────────────────────────────────────────────────────────────────────────────
#  COMPREHENSIVE VISUALISATION SUITE
# ──────────────────────────────────────────────────────────────────────────────

_CONCEPTS    = ["size", "shape", "color", "material"]
_CON_COLORS  = {"size": "#4C72B0", "shape": "#DD8452",
                "color": "#55A868", "material": "#C44E52"}
_DDA_COLOR   = "#2563EB"   # blue  — DDA on
_NODDA_COLOR = "#DC2626"   # red   — DDA off
_RHO_MARKERS = {1: "o", 5: "s", 15: "^"}
_RHO_LABELS  = {0.01: "1%", 0.05: "5%", 0.15: "15%"}


def _rho_pct(r: float) -> int:
    return int(round(r * 100))


def _sorted_d0(rows: List[Dict]) -> List[int]:
    return sorted({r["d0_initial"] for r in rows})


# ── Plot 1: Mean accuracy vs d0, DDA on vs off, one panel per ρ ──────────────
def _plot_comparison_mean_acc(dda_rows: List[Dict], nodda_rows: List[Dict],
                               output_dir: str) -> None:
    """3-panel figure: one per supervision ratio, each panel shows mean concept
    accuracy vs latent dim d0 for DDA on (solid blue) and DDA off (dashed red).
    X-axis is log-scaled so the large spread (16–500) is readable."""
    rhos = sorted({r["label_ratio"] for r in dda_rows + nodda_rows})
    d0s  = sorted({r["d0_initial"]  for r in dda_rows + nodda_rows})

    fig, axes = plt.subplots(1, len(rhos), figsize=(5 * len(rhos), 5),
                             sharey=True)
    if len(rhos) == 1:
        axes = [axes]

    for ax, rho in zip(axes, rhos):
        for rows, color, ls, lbl in [
                (dda_rows,   _DDA_COLOR,   "-",  "DDA on"),
                (nodda_rows, _NODDA_COLOR, "--", "DDA off"),
        ]:
            pts = {r["d0_initial"]: r["final_mean_acc"] * 100
                   for r in rows if abs(r["label_ratio"] - rho) < 1e-6}
            xs = sorted(pts)
            ys = [pts[x] for x in xs]
            ax.plot(xs, ys, color=color, linestyle=ls, linewidth=2.2,
                    marker="o", markersize=7, label=lbl)

        ax.set_xscale("log")
        ax.set_xticks(d0s)
        ax.set_xticklabels([str(d) for d in d0s], fontsize=9)
        ax.set_xlabel("Initial dim per concept (d0)", fontsize=11)
        ax.set_title(f"Supervision ρ = {_RHO_LABELS[rho]}", fontsize=12,
                     fontweight="bold")
        ax.grid(True, alpha=0.3, which="both")
        ax.legend(fontsize=9)
        ax.set_ylim(0, 105)

    axes[0].set_ylabel("Mean concept accuracy (%)", fontsize=11)
    fig.suptitle(
        "CLEVR-Hans7: Mean Concept Accuracy vs Latent Dimension\n"
        "(CNN backbone, equal allocation across concepts)",
        fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "comparison_mean_acc.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [plot] comparison_mean_acc.png")


# ── Plot 2: 2×2 per-concept grid, DDA solid vs no-DDA dashed, per ρ ─────────
def _plot_per_concept_accuracy_grid(dda_rows: List[Dict],
                                    nodda_rows: List[Dict],
                                    output_dir: str) -> None:
    """2×2 subplot grid (one per concept). Each subplot shows concept accuracy
    vs d0 with one line per supervision ratio; DDA=solid, no-DDA=dashed."""
    rhos   = sorted({r["label_ratio"] for r in dda_rows + nodda_rows})
    d0s    = sorted({r["d0_initial"]  for r in dda_rows + nodda_rows})
    cmap   = plt.cm.get_cmap("cool", len(rhos))
    rho_c  = {rho: cmap(i) for i, rho in enumerate(rhos)}

    fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharey=False)
    axes_flat = axes.flatten()

    for idx, concept in enumerate(_CONCEPTS):
        ax = axes_flat[idx]
        key = f"final_acc_{concept}"

        for rho in rhos:
            col   = rho_c[rho]
            label = _RHO_LABELS[rho]
            for rows, ls, lw, src in [
                    (dda_rows,   "-",  2.2, "DDA"),
                    (nodda_rows, "--", 1.6, "no-DDA"),
            ]:
                pts = {r["d0_initial"]: r[key] * 100
                       for r in rows
                       if abs(r["label_ratio"] - rho) < 1e-6 and key in r}
                if not pts:
                    continue
                xs = sorted(pts)
                ys = [pts[x] for x in xs]
                ax.plot(xs, ys, color=col, linestyle=ls, linewidth=lw,
                        marker="o", markersize=6,
                        label=f"{label} {src}" if idx == 0 else "_")

        ax.set_xscale("log")
        ax.set_xticks(d0s)
        ax.set_xticklabels([str(d) for d in d0s], fontsize=8)
        ax.set_title(f"Concept: {concept.upper()}", fontsize=12,
                     fontweight="bold",
                     color=_CON_COLORS[concept])
        ax.set_xlabel("d0 (dim per concept)", fontsize=10)
        ax.set_ylabel("Accuracy (%)", fontsize=10)
        ax.grid(True, alpha=0.3, which="both")
        ax.set_ylim(0, 105)

    # Shared legend on top-left panel.
    axes_flat[0].legend(fontsize=8, ncol=2, loc="lower right")
    fig.suptitle(
        "Per-Concept Accuracy vs Latent Dimension\n"
        "(solid = DDA on, dashed = DDA off; colour = supervision %)",
        fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "per_concept_accuracy_grid.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [plot] per_concept_accuracy_grid.png")


# ── Plot 3: Annotated heatmap (d0 × ρ) — DDA and no-DDA side by side ────────
def _plot_per_concept_heatmaps(dda_rows: List[Dict], nodda_rows: List[Dict],
                                output_dir: str) -> None:
    """Two heatmaps side by side (DDA on | DDA off).
    Rows = d0 values (ascending), Cols = supervision ratios.
    Cell = mean concept accuracy, annotated with the actual value."""
    d0s  = sorted({r["d0_initial"]  for r in dda_rows + nodda_rows})
    rhos = sorted({r["label_ratio"] for r in dda_rows + nodda_rows})

    def _build_matrix(rows):
        M = np.full((len(d0s), len(rhos)), np.nan)
        for r in rows:
            ri = d0s.index(r["d0_initial"])
            ci = rhos.index(r["label_ratio"])
            M[ri, ci] = r["final_mean_acc"] * 100
        return M

    fig, axes = plt.subplots(1, 2, figsize=(5 * len(rhos) + 2, 0.8 * len(d0s) + 2))
    rho_labels = [_RHO_LABELS[r] for r in rhos]
    d0_labels  = [str(d) for d in d0s]

    for ax, rows, title in [
            (axes[0], dda_rows,   "DDA ON"),
            (axes[1], nodda_rows, "DDA OFF"),
    ]:
        M = _build_matrix(rows)
        mask = np.isnan(M)
        sns.heatmap(M, ax=ax, annot=True, fmt=".1f",
                    xticklabels=rho_labels, yticklabels=d0_labels,
                    cmap="YlOrRd", vmin=0, vmax=100,
                    linewidths=0.5, linecolor="gray",
                    mask=mask, cbar_kws={"label": "Mean acc (%)"})
        ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
        ax.set_xlabel("Supervision ratio ρ", fontsize=11)
        ax.set_ylabel("Initial dim per concept d0", fontsize=11)

    fig.suptitle("Mean Concept Accuracy (%) — CLEVR-Hans7 CNN Backbone",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "per_concept_heatmaps.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [plot] per_concept_heatmaps.png")


# ── Plot 4: Parameter efficiency scatter ──────────────────────────────────────
def _plot_param_efficiency(dda_rows: List[Dict], nodda_rows: List[Dict],
                            output_dir: str) -> None:
    """Scatter plot: total model parameters (M) vs mean concept accuracy.
    Each point is one run; DDA=circles, no-DDA=squares; colour=ρ.
    Annotated with d0 value. Shows the accuracy-cost trade-off curve."""
    rhos  = sorted({r["label_ratio"] for r in dda_rows + nodda_rows})
    cmap  = plt.cm.get_cmap("plasma", len(rhos))
    rho_c = {rho: cmap(i) for i, rho in enumerate(rhos)}

    fig, ax = plt.subplots(figsize=(9, 6))

    for rows, marker, msize, src_label in [
            (dda_rows,   "o", 100, "DDA on"),
            (nodda_rows, "s", 80,  "DDA off"),
    ]:
        for r in rows:
            rho = r["label_ratio"]
            n_m = r.get("n_params", 0) / 1e6
            acc = r["final_mean_acc"] * 100
            d0  = r["d0_initial"]
            sc  = ax.scatter(n_m, acc, c=[rho_c[rho]], marker=marker,
                             s=msize, edgecolors="k", linewidths=0.5,
                             zorder=3, alpha=0.85)
            ax.annotate(f"d{d0}", (n_m, acc),
                        textcoords="offset points", xytext=(4, 3),
                        fontsize=7, color="dimgray")

    # Legend: supervision ratios (colour) + DDA markers (shape)
    for rho in rhos:
        ax.scatter([], [], c=[rho_c[rho]], marker="o", s=70,
                   label=f"ρ={_RHO_LABELS[rho]}", edgecolors="k",
                   linewidths=0.5)
    ax.scatter([], [], c="gray", marker="o", s=70, label="DDA on",
               edgecolors="k", linewidths=0.5)
    ax.scatter([], [], c="gray", marker="s", s=60, label="DDA off",
               edgecolors="k", linewidths=0.5)

    ax.set_xlabel("Total model parameters (M)", fontsize=12)
    ax.set_ylabel("Final mean concept accuracy (%)", fontsize=12)
    ax.set_title("Parameter Efficiency: Accuracy vs Model Size\n"
                 "(CLEVR-Hans7, CNN backbone — annotated with d0)",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 105)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "param_efficiency.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [plot] param_efficiency.png")


# ── Plot 5: DDA accuracy gain by concept ──────────────────────────────────────
def _plot_dda_gain_by_concept(dda_rows: List[Dict], nodda_rows: List[Dict],
                               output_dir: str) -> None:
    """For each supervision ratio (one subplot), show the per-concept and mean
    accuracy GAIN from DDA = acc_DDA − acc_noDDA, vs d0 (log scale).
    A positive bar/line = DDA helped; negative = DDA hurt (rare)."""
    rhos = sorted({r["label_ratio"] for r in dda_rows + nodda_rows})
    d0s  = sorted({r["d0_initial"]  for r in dda_rows + nodda_rows})

    # Index DDA and no-DDA rows by (d0, rho).
    def _idx(rows):
        return {(r["d0_initial"], r["label_ratio"]): r for r in rows}
    dda_idx   = _idx(dda_rows)
    nodda_idx = _idx(nodda_rows)

    all_concepts_plus_mean = _CONCEPTS + ["mean"]
    concept_colors = {**_CON_COLORS, "mean": "black"}
    concept_lw     = {c: 1.8 for c in _CONCEPTS}
    concept_lw["mean"] = 2.6

    fig, axes = plt.subplots(1, len(rhos), figsize=(5 * len(rhos), 5),
                             sharey=True)
    if len(rhos) == 1:
        axes = [axes]

    for ax, rho in zip(axes, rhos):
        for concept in all_concepts_plus_mean:
            gains = []
            valid_d0s = []
            for d0 in d0s:
                key = (d0, rho)
                if key not in dda_idx or key not in nodda_idx:
                    continue
                dr = dda_idx[key]
                nr = nodda_idx[key]
                if concept == "mean":
                    gain = (dr["final_mean_acc"] - nr["final_mean_acc"]) * 100
                else:
                    k = f"final_acc_{concept}"
                    if k not in dr or k not in nr:
                        continue
                    gain = (dr[k] - nr[k]) * 100
                gains.append(gain)
                valid_d0s.append(d0)

            if not gains:
                continue
            ax.plot(valid_d0s, gains,
                    color=concept_colors[concept],
                    linewidth=concept_lw[concept],
                    marker="o", markersize=6,
                    label=concept,
                    linestyle="-" if concept == "mean" else "--")

        ax.axhline(0, color="gray", linewidth=0.8, linestyle=":")
        ax.set_xscale("log")
        ax.set_xticks(d0s)
        ax.set_xticklabels([str(d) for d in d0s], fontsize=9)
        ax.set_xlabel("d0", fontsize=11)
        ax.set_title(f"ρ = {_RHO_LABELS[rho]}", fontsize=12,
                     fontweight="bold")
        ax.grid(True, alpha=0.3, which="both")

    axes[0].set_ylabel("Accuracy gain from DDA  (pp)", fontsize=11)
    axes[0].legend(fontsize=9)
    fig.suptitle(
        "Per-Concept Accuracy Gain: DDA on − DDA off  (CLEVR-Hans7)\n"
        "Positive = DDA helps; concept mean shown in black",
        fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "dda_gain_by_concept.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [plot] dda_gain_by_concept.png")


# ── Plot 6: DDA final dim allocation (stacked bar) ────────────────────────────
def _plot_dda_final_dim_allocation(dda_rows: List[Dict],
                                    output_dir: str) -> None:
    """Stacked bar chart showing how DDA redistributes the latent budget.
    One panel per supervision ratio; X = d0 initial; bars = final per-concept
    dims (stacked). A dashed horizontal line marks the initial equal budget
    per concept, showing clearly how DDA grows or shrinks each subspace."""
    if not dda_rows:
        return
    rhos = sorted({r["label_ratio"] for r in dda_rows})
    d0s  = sorted({r["d0_initial"]  for r in dda_rows})

    fig, axes = plt.subplots(1, len(rhos), figsize=(5 * len(rhos), 5),
                             sharey=False)
    if len(rhos) == 1:
        axes = [axes]

    bar_width = 0.6
    concept_colors_list = [_CON_COLORS[c] for c in _CONCEPTS]

    for ax, rho in zip(axes, rhos):
        subset = [r for r in dda_rows if abs(r["label_ratio"] - rho) < 1e-6]
        subset = sorted(subset, key=lambda r: r["d0_initial"])
        x_pos  = np.arange(len(subset))

        bottoms = np.zeros(len(subset))
        for cidx, concept in enumerate(_CONCEPTS):
            final_dim_key = f"final_acc_{concept}"   # fallback
            # Prefer reading from final_dims dict stored in the row.
            heights = []
            for r in subset:
                fd = r.get("final_dims")
                if isinstance(fd, dict) and concept in fd:
                    heights.append(int(fd[concept]))
                else:
                    # fall back: if final_dims not present use initial
                    heights.append(r["d0_initial"])
            heights = np.array(heights, dtype=float)
            ax.bar(x_pos, heights, bar_width, bottom=bottoms,
                   color=concept_colors_list[cidx], label=concept,
                   edgecolor="white", linewidth=0.5)
            bottoms += heights

        # Initial equal-split reference lines.
        for i, r in enumerate(subset):
            d0 = r["d0_initial"]
            for c_i in range(1, len(_CONCEPTS)):
                ax.plot([i - bar_width / 2, i + bar_width / 2],
                        [d0 * c_i, d0 * c_i],
                        color="black", linewidth=0.7, linestyle=":")

        ax.set_xticks(x_pos)
        ax.set_xticklabels([str(r["d0_initial"]) for r in subset], fontsize=9)
        ax.set_xlabel("Initial d0 per concept", fontsize=10)
        ax.set_ylabel("Final dim count", fontsize=10)
        ax.set_title(f"ρ = {_RHO_LABELS[rho]}", fontsize=12,
                     fontweight="bold")
        ax.grid(True, alpha=0.25, axis="y")

    axes[0].legend(title="Concept", fontsize=9, loc="upper left")
    fig.suptitle(
        "DDA Final Dimension Allocation per Concept (CLEVR-Hans7)\n"
        "Dotted lines = initial equal split; bars = DDA-adjusted final dims",
        fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "dda_final_dim_allocation.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [plot] dda_final_dim_allocation.png")


# ── Legacy plots (kept for backward compat) ───────────────────────────────────
def _plot_equal_sweep_summary(rows: List[Dict], output_dir: str) -> None:
    """Final mean concept accuracy vs label ratio, one line per d0."""
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(7, 5))
    by_d0: Dict[int, List[Tuple[float, float]]] = {}
    for r in rows:
        d0 = r.get("d0_initial", list(r["initial_dims"].values())[0])
        by_d0.setdefault(d0, []).append((r["label_ratio"], r["final_mean_acc"]))
    for d0, pts in sorted(by_d0.items()):
        pts.sort()
        xs = [p[0] * 100 for p in pts]
        ys = [p[1] * 100 for p in pts]
        ax.plot(xs, ys, marker="o", linewidth=2, label=f"d0={d0} (total {4*d0})")
    ax.set_xlabel("Concept supervision (%)")
    ax.set_ylabel("Final mean concept accuracy (%)")
    ax.set_title("Equal-allocation sweep on CLEVR-Hans7 (CNN)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "equal_sweep_summary.png"), dpi=150)
    plt.close(fig)


def _plot_overgrowth_summary(rows: List[Dict], output_dir: str) -> None:
    """Per-concept and mean final accuracy vs initial color-subspace size."""
    if not rows:
        return
    rows = sorted(rows, key=lambda r: r["color_dim_initial"])
    xs = [r["color_dim_initial"] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 5))
    for c in _CONCEPTS:
        ys = [r[f"final_acc_{c}"] * 100 for r in rows]
        ax.plot(xs, ys, marker="o", label=c, color=_CON_COLORS[c])
    ys_mean = [r["final_mean_acc"] * 100 for r in rows]
    ax.plot(xs, ys_mean, marker="s", linewidth=2.4, color="black", label="mean")
    ax.set_xlabel(f"Initial 'color' dim (total fixed = "
                  f"{rows[0]['overgrowth_total']})")
    ax.set_ylabel("Final concept accuracy (%)")
    ax.set_title("Color-overgrowth control on CLEVR-Hans7 (DDA off)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "color_overgrowth_summary.png"), dpi=150)
    plt.close(fig)


# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import importlib.util  # noqa: F401
    main()