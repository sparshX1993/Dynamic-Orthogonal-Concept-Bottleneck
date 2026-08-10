"""
eval_checkpoints.py
====================
Standalone evaluation script for D-OCB latent-dimension sweep checkpoints.

Scans a snapshot directory tree for every  checkpoint_ep100.pt,
loads each model (correctly restoring DDA-adjusted dims), and evaluates
Hungarian-matched per-concept accuracy on the OFFICIAL CLEVR-Hans7
  • train split  (label_ratio = 1.0 → all samples labelled)
  • test  split  (label_ratio = 1.0 → all samples labelled)

Outputs
-------
  eval_results.csv           — full per-checkpoint results table
  fig_test_accuracy.png      — test-split accuracy vs d0, DDA vs no-DDA
                               (3 panels, one per supervision ratio)
  fig_ood_gap.png            — OOD gap heatmap (train − test accuracy)
                               (DDA ON | DDA OFF side by side)

Usage
-----
python eval_checkpoints.py \\
    --snapshots_root  "/path/to/rq3_dim_sweep_results_NEW/snapshots" \\
    --data_root       "/path/to/CLEVR-Hans7" \\
    --arch_module     "/path/to/dynamic_abstract_1_patched.py" \\
    --output_dir      ./eval_output \\
    --batch_size 64 \\
    --num_workers 4

The script is FULLY SELF-CONTAINED — no imports from rq3_dim_sweep_hans7.py.
All helper functions (resolver, SafeDatasetWrapper, evaluate_concept_accuracy)
are included inline so this file can be dropped anywhere.
"""

from __future__ import annotations

import argparse
import csv
import glob
import importlib
import importlib.util
import json
import os
import re
import sys
import traceback
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import seaborn as sns
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

# ─────────────────────────────────────────────────────────────────────────────
#  CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
CONCEPTS      = ["size", "shape", "color", "material"]
CON_COLORS    = {"size": "#4C72B0", "shape": "#DD8452",
                 "color": "#55A868", "material": "#C44E52"}
DDA_COLOR     = "#2563EB"    # solid blue
NODDA_COLOR   = "#DC2626"    # dashed red
_CLASSID_RE   = re.compile(r"classid[_-]?(\d+)", re.IGNORECASE)

ARCH = None   # set by _import_arch()


# ─────────────────────────────────────────────────────────────────────────────
#  ARCHITECTURE IMPORT
# ─────────────────────────────────────────────────────────────────────────────
def _import_arch(module_path: str):
    global ARCH
    if module_path.endswith(".py") and os.path.isfile(module_path):
        spec = importlib.util.spec_from_file_location("dynamic_abstract",
                                                       module_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)          # type: ignore[arg-type]
    else:
        mod = importlib.import_module(module_path)
    ARCH = mod
    return mod


# ─────────────────────────────────────────────────────────────────────────────
#  CLEVR-HANS7 LAYOUT RESOLVER  (identical to rq3_dim_sweep_hans7.py)
# ─────────────────────────────────────────────────────────────────────────────
def resolve_hans7_paths(data_root: str,
                        scenes_arg: Optional[str],
                        split: str = "train",
                        force_rebuild: bool = False
                        ) -> Tuple[str, str]:
    data_root = os.path.abspath(data_root)
    candidate_splits = [os.path.join(data_root, split),
                        os.path.join(data_root, split.capitalize())]
    split_dir = next((p for p in candidate_splits if os.path.isdir(p)),
                     data_root)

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
            f"No images directory under {split_dir}.")

    cached_merged = os.path.join(
        split_dir, f"CLEVR_HANS_scenes_{split}.merged.json")

    def _is_combined(path):
        try:
            head = open(path).read(2048)
        except Exception:
            return False
        return ('"scenes"' in head or '"CLEVR_scenes"' in head
                or '"data"' in head or head.lstrip().startswith("["))

    chosen_json: Optional[str] = None
    per_scene_dir: Optional[str] = None

    if scenes_arg:
        scenes_arg = os.path.abspath(scenes_arg)
        if os.path.isfile(scenes_arg):
            chosen_json = scenes_arg if _is_combined(scenes_arg) else None
            if chosen_json is None:
                per_scene_dir = os.path.dirname(scenes_arg)
        elif os.path.isdir(scenes_arg):
            per_scene_dir = scenes_arg

    if chosen_json is None and per_scene_dir is None:
        for candidate in sorted(glob.glob(os.path.join(split_dir, "*.json"))):
            if "classid" in os.path.basename(candidate).lower():
                continue
            if _is_combined(candidate):
                chosen_json = candidate
                break
        if chosen_json is None:
            cand = os.path.join(split_dir, "scenes")
            if os.path.isdir(cand):
                per_scene_dir = cand

    if chosen_json is None:
        if per_scene_dir is None:
            raise FileNotFoundError(
                f"Cannot locate scenes for split '{split}' under {split_dir}")
        if (not force_rebuild) and os.path.isfile(cached_merged) \
                and os.path.getsize(cached_merged) > 1024:
            chosen_json = cached_merged
            print(f"[resolver] using cached → {cached_merged}")
        else:
            chosen_json = _merge_per_scene_jsons(per_scene_dir, cached_merged)

    print(f"[resolver] {split}  img_dir = {img_dir}")
    print(f"[resolver] {split}  scenes  = {chosen_json}")
    return img_dir, chosen_json


def _merge_per_scene_jsons(per_scene_dir: str, out_path: str) -> str:
    files = sorted(glob.glob(os.path.join(per_scene_dir, "*.json")))
    if not files:
        raise FileNotFoundError(f"No *.json in {per_scene_dir}")
    print(f"[resolver] merging {len(files)} per-scene JSONs ...")
    scenes_out: List[Dict] = []
    skipped = 0
    for fp in files:
        try:
            data = json.load(open(fp))
        except Exception as e:
            skipped += 1
            continue
        if isinstance(data, dict) and "scenes" in data \
                and isinstance(data["scenes"], list):
            scene_list = data["scenes"]
        elif isinstance(data, list):
            scene_list = data
        else:
            scene_list = [data]
        m = _CLASSID_RE.search(os.path.basename(fp))
        cid = int(m.group(1)) if m else None
        for sc in scene_list:
            if not isinstance(sc, dict):
                continue
            if cid is not None and "class_id" not in sc:
                sc["class_id"] = cid
            if "image_filename" not in sc:
                sc["image_filename"] = sc.get("filename", sc.get("image", ""))
            scenes_out.append(sc)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    json.dump({"scenes": scenes_out}, open(out_path, "w"))
    print(f"[resolver] wrote {out_path}  ({len(scenes_out)} scenes, "
          f"{skipped} skipped)")
    return out_path


# ─────────────────────────────────────────────────────────────────────────────
#  SAFE DATASET WRAPPER  (PATCH 11 from Rq3_Ext.py)
# ─────────────────────────────────────────────────────────────────────────────
class SafeDatasetWrapper(torch.utils.data.Dataset):
    def __init__(self, dataset):
        self._ds = dataset
        self._bad: set = set()

    def __len__(self):
        return len(self._ds)

    def __getitem__(self, idx):
        n, cur = len(self._ds), int(idx)
        for _ in range(n):
            if cur in self._bad:
                cur = (cur + 1) % n
                continue
            try:
                return self._ds[cur]
            except (OSError, IOError, SyntaxError, ValueError) as exc:
                if cur not in self._bad:
                    self._bad.add(cur)
                    print(f"  [SafeDs] skip corrupt idx {cur}: "
                          f"{type(exc).__name__}: {str(exc)[:60]}")
                cur = (cur + 1) % n
        raise RuntimeError("SafeDatasetWrapper: no readable samples found.")

    def __getattr__(self, name):
        return getattr(self._ds, name)


# ─────────────────────────────────────────────────────────────────────────────
#  HUNGARIAN-MATCHED CONCEPT ACCURACY  (identical to rq3_dim_sweep_hans7.py)
# ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def evaluate_concept_accuracy(model, loader, device,
                               concept_slices: Dict[str, slice]
                               ) -> Dict[str, float]:
    from scipy.optimize import linear_sum_assignment
    model.eval()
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

        out         = model(imgs)
        pred_logits = out["pred_logits"]       # {concept: [B, K, n_c]}
        b           = imgs.shape[0]
        k           = next(iter(pred_logits.values())).shape[1]

        cost = torch.zeros(b, k, concepts.shape[1], device=device)
        for c, sl in concept_slices.items():
            gt = concepts[..., sl].float()
            lg = pred_logits[c]
            m  = gt.shape[1]
            cost += F.binary_cross_entropy_with_logits(
                lg.unsqueeze(2).expand(-1, -1, m, -1),
                gt.unsqueeze(1).expand(-1, k, -1, -1),
                reduction="none",
            ).sum(-1)

        for i in range(b):
            n_real = int(c_mask[i].sum().item())
            if n_real == 0:
                continue
            ci       = cost[i, :, :n_real].cpu().numpy()
            row, col = linear_sum_assignment(ci)
            for c, sl in concept_slices.items():
                pl_arg = pred_logits[c][i, row].argmax(-1)
                gt_arg = concepts[i, col, sl].argmax(-1)
                correct[c] += int((pl_arg == gt_arg).sum().item())
                total[c]   += n_real

    return {c: (correct[c] / total[c] if total[c] > 0 else 0.0)
            for c in concept_slices}


# ─────────────────────────────────────────────────────────────────────────────
#  CHECKPOINT SCANNER
# ─────────────────────────────────────────────────────────────────────────────
def scan_checkpoints(snapshots_root: str, epoch: int = 100) -> List[str]:
    """Recursively find all checkpoint_ep{epoch:03d}.pt files."""
    pattern = f"checkpoint_ep{epoch:03d}.pt"
    found = []
    for root, _, files in os.walk(snapshots_root):
        for f in files:
            if f == pattern:
                found.append(os.path.join(root, f))
    found.sort()
    print(f"[scan] found {len(found)} checkpoints (ep={epoch}) "
          f"under {snapshots_root}")
    return found


# ─────────────────────────────────────────────────────────────────────────────
#  MODEL LOADER
# ─────────────────────────────────────────────────────────────────────────────
def load_checkpoint(ckpt_path: str, device: torch.device,
                    num_slots: int = 10) -> Tuple[object, Dict]:
    """
    Load a D-OCB checkpoint and return (model, metadata).

    IMPORTANT: DDA may have redistributed dimensions during training.
    The checkpoint stores both:
      initial_dims  — equal-split dims passed at the start of training
      subspace_dims — FINAL dims after DDA (these match the saved weights)

    We create the model with initial_dims=subspace_dims (the final state)
    so that weight tensor shapes match the state dict exactly.
    """
    assert ARCH is not None, "_import_arch() must be called first."
    ckpt = torch.load(ckpt_path, map_location=device,
                      weights_only=False)

    final_dims = ckpt["subspace_dims"]          # dict {concept: int}
    total_latent = sum(final_dims.values())

    # Override the global constant so the assertion inside __init__ passes.
    ARCH.TOTAL_LATENT = total_latent

    model = ARCH.DynamicOCB_SlotVAE(
        num_slots=num_slots,
        backbone_type="cnn",
        initial_dims=final_dims,        # ← use FINAL dims, not original
    ).to(device)

    # Strict=False in case optional buffers changed; check manually.
    missing, unexpected = model.load_state_dict(
        ckpt["model_state_dict"], strict=False)
    if missing:
        print(f"  [load] WARN: missing keys in state_dict: {missing[:5]}")
    if unexpected:
        print(f"  [load] WARN: unexpected keys: {unexpected[:5]}")

    model.eval()

    # ── Metadata ─────────────────────────────────────────────────────────
    initial_dims = ckpt.get("initial_dims", final_dims)
    d0_initial   = int(list(initial_dims.values())[0])  # all equal at start
    n_params     = sum(p.numel() for p in model.parameters())

    meta = {
        "ckpt_path":      ckpt_path,
        "tag":            ckpt.get("tag",
                          os.path.basename(os.path.dirname(ckpt_path))),
        "epoch":          int(ckpt.get("epoch", 100)),
        "label_ratio":    float(ckpt.get("label_ratio", 0.0)),
        "label_ratio_pct": int(round(float(ckpt.get("label_ratio", 0.0))*100)),
        "use_dda":        bool(ckpt.get("use_dda", False)),
        "d0_initial":     d0_initial,
        "initial_dims":   initial_dims,
        "final_dims":     final_dims,
        "n_params":       n_params,
        "n_params_M":     round(n_params / 1e6, 3),
        "model_size_mb":  round(n_params * 4 / 1e6, 2),  # float32
        "n_reallocs":     int(ckpt.get("n_reallocs", 0)
                              if "n_reallocs" in ckpt else 0),
    }
    return model, meta


# ─────────────────────────────────────────────────────────────────────────────
#  BUILD A SPLIT LOADER
# ─────────────────────────────────────────────────────────────────────────────
def build_split_loader(data_root: str, split: str,
                       batch_size: int, num_slots: int,
                       num_workers: int) -> DataLoader:
    """
    Build a DataLoader for a CLEVR-Hans7 split with label_ratio=1.0
    (every sample is treated as labelled → full evaluation coverage).
    """
    import torchvision.transforms as T
    img_dir, scenes_json = resolve_hans7_paths(
        data_root=data_root, scenes_arg=None, split=split)

    tfm = T.Compose([T.Resize((64, 64)), T.ToTensor()])
    ds = ARCH.CLEVRDatasetWithLabels(
        img_dir=img_dir, scenes_json=scenes_json,
        transform=tfm, max_objects=num_slots,
        label_ratio=1.0,          # ← evaluate ALL samples
    )
    ds = SafeDatasetWrapper(ds)
    return DataLoader(ds, batch_size=batch_size, shuffle=False,
                      num_workers=num_workers,
                      collate_fn=ARCH.collate_fn, drop_last=False)


# ─────────────────────────────────────────────────────────────────────────────
#  SINGLE CHECKPOINT EVALUATION
# ─────────────────────────────────────────────────────────────────────────────
def evaluate_one_checkpoint(ckpt_path: str,
                             train_loader: DataLoader,
                             test_loader:  DataLoader,
                             device: torch.device,
                             num_slots: int) -> Optional[Dict]:
    """Load checkpoint, evaluate on train and test, return result row."""
    print(f"\n{'─'*70}")
    print(f"  Evaluating: {ckpt_path}")
    try:
        model, meta = load_checkpoint(ckpt_path, device, num_slots)
    except Exception as e:
        print(f"  FAILED to load: {e}")
        traceback.print_exc()
        return None

    concept_slices = ARCH.CONCEPT_SLICES

    print(f"  tag={meta['tag']}  d0={meta['d0_initial']}  "
          f"rho={meta['label_ratio_pct']}%  DDA={'on' if meta['use_dda'] else 'off'}  "
          f"size={meta['model_size_mb']:.1f} MB  "
          f"final_dims={meta['final_dims']}")

    # ── Train split ───────────────────────────────────────────────────────
    print("  → evaluating train split ...")
    train_accs = evaluate_concept_accuracy(model, train_loader, device,
                                           concept_slices)
    train_mean = float(np.mean(list(train_accs.values())))
    print(f"     train: {{{', '.join(f'{c}: {v*100:.1f}' for c,v in train_accs.items())}}}  "
          f"mean={train_mean*100:.1f}%")

    # ── Test split ────────────────────────────────────────────────────────
    print("  → evaluating test split ...")
    test_accs = evaluate_concept_accuracy(model, test_loader, device,
                                          concept_slices)
    test_mean = float(np.mean(list(test_accs.values())))
    print(f"     test:  {{{', '.join(f'{c}: {v*100:.1f}' for c,v in test_accs.items())}}}  "
          f"mean={test_mean*100:.1f}%")

    # ── OOD gap ───────────────────────────────────────────────────────────
    ood_mean = (train_mean - test_mean) * 100      # in percentage points
    print(f"     OOD gap (train−test mean): {ood_mean:+.1f} pp")

    # Free GPU memory before the next checkpoint.
    del model
    torch.cuda.empty_cache()

    row = {
        **meta,
        # Train
        **{f"train_acc_{c}": round(train_accs[c]*100, 2) for c in CONCEPTS},
        "train_mean_acc": round(train_mean*100, 2),
        # Test
        **{f"test_acc_{c}":  round(test_accs[c]*100, 2)  for c in CONCEPTS},
        "test_mean_acc":  round(test_mean*100, 2),
        # OOD gaps per concept + mean
        **{f"ood_gap_{c}": round((train_accs[c]-test_accs[c])*100, 2)
           for c in CONCEPTS},
        "ood_gap_mean": round(ood_mean, 2),
        # JSON-serialise dicts for CSV
        "final_dims_json":   json.dumps(meta["final_dims"]),
        "initial_dims_json": json.dumps(meta["initial_dims"]),
    }
    return row


# ─────────────────────────────────────────────────────────────────────────────
#  CSV WRITER
# ─────────────────────────────────────────────────────────────────────────────
ORDERED_COLS = [
    "tag", "d0_initial", "label_ratio_pct", "use_dda",
    "n_params_M", "model_size_mb",
    "train_acc_size", "train_acc_shape", "train_acc_color", "train_acc_material",
    "train_mean_acc",
    "test_acc_size",  "test_acc_shape",  "test_acc_color",  "test_acc_material",
    "test_mean_acc",
    "ood_gap_size",   "ood_gap_shape",   "ood_gap_color",   "ood_gap_material",
    "ood_gap_mean",
    "final_dims_json", "initial_dims_json", "ckpt_path",
]

def write_csv(rows: List[Dict], path: str) -> None:
    if not rows:
        print("[csv] No rows to write.")
        return
    # Use ORDERED_COLS first, then any extra keys not in the list.
    extra = [k for k in rows[0].keys() if k not in ORDERED_COLS]
    fieldnames = ORDERED_COLS + extra
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})
    print(f"[csv] wrote {len(rows)} rows → {path}")


# ─────────────────────────────────────────────────────────────────────────────
#  FIGURE 1 — Test accuracy vs d0  (3 panels, DDA vs no-DDA)
# ─────────────────────────────────────────────────────────────────────────────
def plot_test_accuracy(rows: List[Dict], output_dir: str) -> None:
    """
    3-panel figure (one per supervision ratio).  Each panel:
      X = d0 initial (log scale, actual tick labels)
      Y = mean test-split concept accuracy (%)
      Blue solid  = DDA on
      Red  dashed = DDA off
    Per-concept lines drawn as thin background lines behind the mean.
    """
    # Filter to equal-dim sweep only (skip overgrowth rows).
    eq_rows = [r for r in rows
               if _is_equal_dim_row(r)]
    if not eq_rows:
        print("[fig1] No equal-dim rows to plot.")
        return

    rhos = sorted({int(r["label_ratio_pct"]) for r in eq_rows})
    d0s  = sorted({int(r["d0_initial"])       for r in eq_rows})

    fig, axes = plt.subplots(1, len(rhos), figsize=(5.5*len(rhos), 5),
                             sharey=True)
    if len(rhos) == 1:
        axes = [axes]

    for ax, rho in zip(axes, rhos):
        for use_dda, color, ls, lw, zlabel, z in [
            (True,  DDA_COLOR,   "-",  2.4, "DDA on",  3),
            (False, NODDA_COLOR, "--", 2.0, "DDA off", 2),
        ]:
            subset = [r for r in eq_rows
                      if int(r["label_ratio_pct"]) == rho
                      and str(r["use_dda"]).lower() in
                          ("true","1") == use_dda]
            if not subset:
                # fallback: match "True"/"False" strings
                subset = [r for r in eq_rows
                          if int(r["label_ratio_pct"]) == rho
                          and _parse_bool(r["use_dda"]) == use_dda]
            pts = sorted(subset, key=lambda r: int(r["d0_initial"]))
            if not pts:
                continue

            xs = [int(p["d0_initial"]) for p in pts]
            ys = [float(p["test_mean_acc"]) for p in pts]

            # Thin per-concept lines in the background.
            for c in CONCEPTS:
                yc = [float(p[f"test_acc_{c}"]) for p in pts]
                ax.plot(xs, yc, color=color, linewidth=0.6,
                        linestyle=ls, alpha=0.35, zorder=1)

            # Bold mean line on top.
            ax.plot(xs, ys, color=color, linewidth=lw, linestyle=ls,
                    marker="o", markersize=8, label=zlabel, zorder=z,
                    markeredgecolor="white", markeredgewidth=0.8)

            # Annotate each point with accuracy value.
            for x, y in zip(xs, ys):
                ax.annotate(f"{y:.1f}",
                            xy=(x, y), xytext=(0, 7),
                            textcoords="offset points",
                            ha="center", fontsize=7.5,
                            color=color, fontweight="bold")

        ax.set_xscale("log")
        ax.set_xticks(d0s)
        ax.set_xticklabels([str(d) for d in d0s], fontsize=9.5)
        ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax.tick_params(axis="both", labelsize=9.5)
        ax.set_xlabel("Initial dim per concept  (d₀)", fontsize=11)
        ax.set_title(f"Supervision ρ = {rho}%",
                     fontsize=12, fontweight="bold", pad=8)
        ax.grid(True, alpha=0.25, which="both", linestyle=":")
        ax.set_ylim(0, 110)
        ax.legend(fontsize=9.5, loc="lower right", framealpha=0.9)
        # Remove top and right spines.
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Mean concept accuracy — TEST split (%)", fontsize=11)
    fig.suptitle(
        "CLEVR-Hans7  |  Test-Split Concept Accuracy vs Latent Dimension\n"
        "CNN backbone  •  equal per-concept initialisation  •  bold line = mean, thin = per-concept",
        fontsize=12, fontweight="bold", y=1.03)
    plt.tight_layout(rect=[0, 0, 1, 1])
    out = os.path.join(output_dir, "fig_test_accuracy.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig1] saved → {out}")


# ─────────────────────────────────────────────────────────────────────────────
#  FIGURE 2 — OOD gap heatmap  (DDA ON | DDA OFF side by side)
# ─────────────────────────────────────────────────────────────────────────────
def plot_ood_gap(rows: List[Dict], output_dir: str) -> None:
    """
    Two annotated heatmaps:
      Left  : OOD gap (train − test mean accuracy) for DDA on
      Right : OOD gap (train − test mean accuracy) for DDA off

    Rows  = d0 values (ascending from top)
    Cols  = supervision ratios (1% / 5% / 15%)
    Colour: green (≈0 gap, great OOD generalisation) → red (large gap, shortcuts)
    Also adds a difference panel: gap_noDDA − gap_DDA (where blue = DDA reduces gap)
    """
    eq_rows = [r for r in rows if _is_equal_dim_row(r)]
    if not eq_rows:
        print("[fig2] No equal-dim rows to plot.")
        return

    d0s  = sorted({int(r["d0_initial"])       for r in eq_rows})
    rhos = sorted({int(r["label_ratio_pct"])  for r in eq_rows})

    def _build(use_dda_val: bool) -> np.ndarray:
        M = np.full((len(d0s), len(rhos)), np.nan)
        for r in eq_rows:
            if _parse_bool(r["use_dda"]) != use_dda_val:
                continue
            ri = d0s.index(int(r["d0_initial"]))
            ci = rhos.index(int(r["label_ratio_pct"]))
            M[ri, ci] = float(r["ood_gap_mean"])
        return M

    M_dda   = _build(True)
    M_nodda = _build(False)
    M_diff  = M_nodda - M_dda       # positive = DDA reduces gap (good)

    # Unified colour scale across all three panels.
    vmax_gap  = np.nanmax([M_dda, M_nodda])
    vmax_gap  = max(vmax_gap, 5.0)     # minimum range of 5pp for readability
    vmax_diff = max(np.nanmax(np.abs(M_diff)), 3.0)

    rho_labels = [f"{r}%" for r in rhos]
    d0_labels  = [str(d) for d in d0s]

    fig, axes = plt.subplots(1, 3, figsize=(5.5*3, max(4, 0.75*len(d0s)+2.5)))

    for ax, M, title, cmap, vmin, vmax, fmt in [
        (axes[0], M_dda,  "DDA ON",            "YlOrRd",  0, vmax_gap,  ".1f"),
        (axes[1], M_nodda,"DDA OFF",            "YlOrRd",  0, vmax_gap,  ".1f"),
        (axes[2], M_diff, "Gap reduction\n(no-DDA − DDA)",
                                               "RdBu",    -vmax_diff, vmax_diff, "+.1f"),
    ]:
        mask = np.isnan(M)
        # Replace NaN with 0 for display; seaborn mask handles blanking.
        M_disp = np.where(mask, 0, M)
        sns.heatmap(
            M_disp, ax=ax,
            annot=True, fmt=fmt, annot_kws={"size": 9.5, "weight": "bold"},
            xticklabels=rho_labels, yticklabels=d0_labels,
            cmap=cmap, vmin=vmin, vmax=vmax,
            linewidths=0.5, linecolor="white",
            mask=mask,
            cbar_kws={"label": "Accuracy gap (pp)", "shrink": 0.82},
        )
        ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
        ax.set_xlabel("Supervision ratio ρ", fontsize=10.5)
        ax.set_ylabel("Initial dim per concept  d₀", fontsize=10.5)
        ax.tick_params(axis="both", labelsize=9.5)

    fig.suptitle(
        "CLEVR-Hans7  |  OOD Generalisation Gap  (train acc − test acc,  pp)\n"
        "Left & centre: raw gap per setting  •  Right: how much DDA reduces the gap  "
        "(blue = DDA helps, red = DDA hurts)",
        fontsize=11.5, fontweight="bold", y=1.03)
    plt.tight_layout(rect=[0, 0, 1, 1])
    out = os.path.join(output_dir, "fig_ood_gap.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig2] saved → {out}")


# ─────────────────────────────────────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def _parse_bool(v) -> bool:
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ("true", "1", "yes")


def _is_equal_dim_row(r: Dict) -> bool:
    """True when this row came from an equal-dim DDA/noDDA sweep
    (not color-overgrowth or other irregular configs)."""
    try:
        init = r.get("initial_dims")
        if isinstance(init, str):
            init = json.loads(init)
        if isinstance(init, dict):
            vals = list(init.values())
            return len(set(vals)) == 1       # all equal → equal-dim sweep
        # Fallback: tag must start with DDA_ or noDDA_
        return r.get("tag", "").startswith(("DDA_", "noDDA_"))
    except Exception:
        return False


def _print_summary_table(rows: List[Dict]) -> None:
    eq = sorted(
        [r for r in rows if _is_equal_dim_row(r)],
        key=lambda r: (int(r["d0_initial"]), int(r["label_ratio_pct"]),
                       not _parse_bool(r["use_dda"])))
    if not eq:
        print("[summary] No equal-dim rows found.")
        return
    hdr = (f"{'d0':>6} {'rho':>5} {'DDA':>5}  {'size_mb':>8} "
           f"  train%  test%  gap(pp)  "
           f"| siz  shp  col  mat")
    print("\n" + "="*len(hdr))
    print(hdr)
    print("="*len(hdr))
    for r in eq:
        dda_s = "on" if _parse_bool(r["use_dda"]) else "off"
        print(
            f"{int(r['d0_initial']):>6} {int(r['label_ratio_pct']):>4}%"
            f" {dda_s:>5}  {float(r['model_size_mb']):>8.1f}"
            f"  {float(r['train_mean_acc']):>6.1f}"
            f"  {float(r['test_mean_acc']):>5.1f}"
            f"  {float(r['ood_gap_mean']):>+7.1f}"
            f"  | {float(r['test_acc_size']):>4.0f}"
            f" {float(r['test_acc_shape']):>4.0f}"
            f" {float(r['test_acc_color']):>4.0f}"
            f" {float(r['test_acc_material']):>4.0f}"
        )
    print("="*len(hdr))


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(
        description="Evaluate D-OCB dim-sweep checkpoints on train & test splits.")
    ap.add_argument("--snapshots_root", required=True,
                    help="Root directory to scan for checkpoint_ep100.pt files.\n"
                         "e.g. /path/to/rq3_dim_sweep_results_NEW/snapshots")
    ap.add_argument("--data_root", required=True,
                    help="CLEVR-Hans7 root containing train/ and test/ subdirs.")
    ap.add_argument("--arch_module", required=True,
                    help="Path to dynamic_abstract_1_patched.py (or importable name).")
    ap.add_argument("--output_dir", default="./eval_output")
    ap.add_argument("--epoch",       type=int, default=100,
                    help="Checkpoint epoch to load (default 100).")
    ap.add_argument("--batch_size",  type=int, default=64,
                    help="Eval batch size. 64 is usually fine; reduce if OOM.")
    ap.add_argument("--num_slots",   type=int, default=10)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--force_rebuild_scenes", action="store_true")
    ap.add_argument("--resume_csv",  default=None,
                    help="Path to a partially-completed eval_results.csv. "
                         "Checkpoints already in it will be skipped.")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[main] device = {device}")
    print(f"[main] importing arch from {args.arch_module}")
    _import_arch(args.arch_module)

    # ── Resume: load already-evaluated tags ──────────────────────────────
    done_paths: set = set()
    rows: List[Dict] = []
    csv_path = os.path.join(args.output_dir, "eval_results.csv")
    if args.resume_csv and os.path.isfile(args.resume_csv):
        with open(args.resume_csv) as f:
            for row in csv.DictReader(f):
                rows.append(row)
                done_paths.add(row.get("ckpt_path", ""))
        print(f"[main] resuming: {len(rows)} rows already in CSV")

    # ── Build data loaders (shared across all checkpoints) ───────────────
    # Building loaders once here is much faster than rebuilding per checkpoint.
    # We use label_ratio=1.0 so EVERY scene is treated as labelled for eval.
    print("\n[main] building TRAIN loader (this merges JSONs once if needed)...")
    train_loader = build_split_loader(
        args.data_root, split="train",
        batch_size=args.batch_size,
        num_slots=args.num_slots,
        num_workers=args.num_workers)

    print("\n[main] building TEST loader ...")
    test_loader = build_split_loader(
        args.data_root, split="test",
        batch_size=args.batch_size,
        num_slots=args.num_slots,
        num_workers=args.num_workers)

    # ── Scan and evaluate ─────────────────────────────────────────────────
    ckpt_paths = scan_checkpoints(args.snapshots_root, epoch=args.epoch)
    if not ckpt_paths:
        print(f"[main] ERROR: no checkpoint_ep{args.epoch:03d}.pt files found "
              f"under {args.snapshots_root}")
        sys.exit(1)

    n_skip = 0
    for i, ckpt_path in enumerate(ckpt_paths):
        if ckpt_path in done_paths:
            print(f"[main] skipping (already evaluated): {ckpt_path}")
            n_skip += 1
            continue
        print(f"\n[main] {i+1-n_skip}/{len(ckpt_paths)-n_skip}  ← {ckpt_path}")
        row = evaluate_one_checkpoint(
            ckpt_path, train_loader, test_loader, device, args.num_slots)
        if row is None:
            print(f"  [main] SKIP (load/eval failed): {ckpt_path}")
            continue
        rows.append(row)
        # Write after every checkpoint so partial results are saved.
        write_csv(rows, csv_path)

    if not rows:
        print("[main] No results collected. Check paths and checkpoints.")
        sys.exit(1)

    # ── Summary table to stdout ───────────────────────────────────────────
    print("\n")
    _print_summary_table(rows)

    # ── Figures ───────────────────────────────────────────────────────────
    print("\n[main] generating figures ...")
    plot_test_accuracy(rows, args.output_dir)
    plot_ood_gap(rows,       args.output_dir)

    print(f"\n[main] done.  All outputs at: {args.output_dir}")
    print(f"         CSV  → {csv_path}")
    print(f"         Fig1 → {os.path.join(args.output_dir, 'fig_test_accuracy.png')}")
    print(f"         Fig2 → {os.path.join(args.output_dir, 'fig_ood_gap.png')}")


if __name__ == "__main__":
    main()