"""
==============================================================================
 train_clevr_hans3.py  -  CLEVR-Hans3 training driver for DynamicOCB-SlotVAE
==============================================================================

 Mirror of `dynamic_abstract_1.py`, specialised for the CLEVR-Hans3 dataset
 layout described in the user's screenshots:

     /home/Data/Unified_latent/MORE BASELINES/CLEVR-Hans3/
         train/
             images/                         <- PNGs
             scenes/                         <- per-image scene JSONs
             CLEVR_HANS_scenes_train.json    <- combined scene file
             CLEVR_HANS_scenes_train_classid_0.json
             CLEVR_HANS_scenes_train_classid_1.json
             CLEVR_HANS_scenes_train_classid_2.json
         val/   (same layout)
         test/  (same layout)

 Why this file exists separately
 -------------------------------
 The vision architecture (DynamicOCB_SlotVAE), losses, DDA, evaluation,
 plotting, ladder rungs (R5..R9) and Shield Tapering are all reused
 verbatim from `dynamic_abstract_1.py` -- we import them rather than
 duplicate ~4800 lines.

 What differs from plain CLEVR
 -----------------------------
   * Each scene has a `class_id` field in {0, 1, 2} (the Hans class).
   * The combined scene file is named `CLEVR_HANS_scenes_<split>.json`
     instead of `CLEVR_<split>_scenes.json`.
   * The dataset returns the class_id as the 6th tuple element so
     downstream ILP code can use it (this is what makes this script
     useful for the stage-2 rule-induction step).
   * Optional: train/val/test splits exist as separate directories,
     so we no longer need the random 90/10 split.

 Architecture and supervision matrix
 -----------------------------------
   Same as `dynamic_abstract_1.py`:
       backbones    in {cnn, resnet, dino}
       label_ratios in {0.01, 0.05, 0.15}
       rungs        in {R5, R6, R7, R8, R9, R9_v3legacy}
   The resulting 6 (CNN/DINO x 1/5/15%) checkpoints are the artefacts
   the downstream `Clevr_HANS_PIPELINE.py` consumes.

 Run-dir naming
 --------------
 Run directories are named identically to `dynamic_abstract_1.py`:
     DynOCB_<backbone>_label<ratio>_<rung>_<rand>
 so `Compare_ours_vs_r4.py` and any other downstream tool that matches
 on the DynOCB_* prefix sees them transparently.

 Usage
 -----
   python train_clevr_hans3.py \
       --data_root  "/home/Data/Unified_latent/MORE BASELINES/CLEVR-Hans3" \
       --Result_dir ./clevr_hans3_runs \
       --backbone   cnn \
       --label_ratio 0.05 \
       --rung       R9 \
       --num_epochs 200

 Or sweep the full 6-cell matrix in one shell script (see bottom of file
 for an example loop).

==============================================================================
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import DataLoader

# ----------------------------------------------------------------------------
# Import everything we are reusing from the original CLEVR driver.
# This file lives next to `dynamic_abstract_1.py` in your repo, so a flat
# import works.  If you keep it elsewhere, set PYTHONPATH or use --src_dir.
# ----------------------------------------------------------------------------
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from dynamic_abstract_1 import (
    # --- Config and presets ----------------------------------------------
    ExperimentConfig, GammaSchedule, make_rung_config,
    _default_equal_split_dims,
    # --- Vocabulary and slicing ------------------------------------------
    CONCEPT_MAP, NUM_CONCEPTS, CONCEPT_ORDER, CONCEPT_SLICES,
    SUBSPACE_DIMS, LATENT_DIM, LATENT_PARTITIONS,
    get_subspace_start, get_subspace_slice,
    # --- Utilities --------------------------------------------------------
    set_seed, build_grid, collate_fn,
    # --- Loss / training --------------------------------------------------
    ocb_loss_v2, evaluate_model, calculate_and_save_metrics,
    # --- Model -----------------------------------------------------------
    DynamicOCB_SlotVAE,
    # --- DDA -------------------------------------------------------------
    DynamicDimensionAllocator, snapshot_dda_diagnostics,
    # --- RIP and theorem-based pieces -----------------------------------
    # (re-exported from geometry_preserving_compression via dynamic_abstract_1)
    # --- Phase helpers ---------------------------------------------------
    _get_phase, get_phase_hp, PHASE_BOUNDARIES, REALLOC_STEP,
    # --- Plotting and diagnostics ---------------------------------------
    plot_accuracy_report, plot_latent_correlation,
    plot_reallocation_history, plot_utilisation_heatmap,
    plot_losses, plot_snr_report, visualize_latent_space_by_concept,
    save_reconstruction_comparison,
)

# The RIP sparsity loss is provided via geometry_preserving_compression,
# which dynamic_abstract_1 imports at top-level.  Re-import here for clarity.
from geometry_preserving_compression import RIPSparsityLoss


# ============================================================================
#  CLEVR-Hans3 DATASET
# ============================================================================
#
# Mirrors CLEVRDatasetWithLabels exactly but:
#   (a) reads CLEVR_HANS_scenes_<split>.json (or per-class file if requested),
#   (b) returns `class_id` as a 6th tuple element,
#   (c) keeps the per-object attribute encoding identical so the vision
#       backbone / loss code is unchanged.
#
# The CLEVR-Hans3 combined JSON has the standard CLEVR structure
# (`{"scenes": [ {...}, ... ]}`), with each scene carrying:
#       image_filename, image_index, objects, class_id
# Per-image JSONs in scenes/ are not used by this dataset class -- the
# combined file is faster to load and has the same content.

class CLEVRHans3Dataset(torch.utils.data.Dataset):
    """CLEVR-Hans3 dataset compatible with DynamicOCB-SlotVAE training.

    Yields tuples (image, concepts, coords, c_mask, is_labeled, class_id),
    where the first five elements are identical to CLEVRDatasetWithLabels
    and class_id is an int tensor in {0, 1, 2}.

    The label_ratio determines what fraction of scenes have their
    per-object attribute supervision exposed to the model (mirrors the
    weak-supervision regime used in the CLEVR driver).  class_id is
    ALWAYS returned (it is the cheap, image-level label used for the
    downstream rule-induction stage); only the per-object attributes
    are gated by label_ratio.
    """

    def __init__(
            self,
            img_dir: str,
            scenes_json: str,
            transform,
            max_objects: int,
            label_ratio: float = 1.0,
            class_filter: Optional[int] = None,
    ):
        super().__init__()
        self.img_dir = img_dir
        self.transform = transform
        self.max_objects = max_objects

        with open(scenes_json, 'r') as f:
            blob = json.load(f)
        scenes = blob['scenes']

        # Optionally restrict to one Hans class (for class-conditional
        # debug runs; the main pipeline trains on all three classes).
        if class_filter is not None:
            scenes = [s for s in scenes if int(s.get('class_id', -1)) == class_filter]

        self.scenes = scenes
        self.image_paths = [
            os.path.join(self.img_dir, s['image_filename']) for s in self.scenes
        ]

        # Same weak-supervision flag as the original dataset:
        # randomly mark a `label_ratio` fraction as "labeled".  The vision
        # model uses this flag to decide whether to apply the per-object
        # Hungarian-matched concept loss on this image.
        self.has_label = torch.zeros(len(self.scenes), dtype=torch.bool)
        n_labels = int(len(self.scenes) * label_ratio)
        idx = random.sample(range(len(self.scenes)), min(n_labels, len(self.scenes)))
        self.has_label[idx] = True

    def __len__(self):
        return len(self.scenes)

    def encode_single_concept(self, obj) -> torch.Tensor:
        """Match the encoding in CLEVRDatasetWithLabels.encode_single_concept."""
        vec = torch.zeros(NUM_CONCEPTS)
        vec[CONCEPT_MAP[f"size:{obj['size']}"]] = 1
        vec[CONCEPT_MAP[f"shape:{obj['shape']}"]] = 1
        vec[CONCEPT_MAP[f"color:{obj['color']}"]] = 1
        vec[CONCEPT_MAP[f"material:{obj['material']}"]] = 1
        return vec

    def __getitem__(self, idx):
        scene = self.scenes[idx]
        image = Image.open(self.image_paths[idx]).convert('RGB')
        iw, ih = image.size

        concepts = torch.zeros(self.max_objects, NUM_CONCEPTS)
        coords = torch.zeros(self.max_objects, 2)
        c_mask = torch.zeros(self.max_objects, dtype=torch.bool)
        is_labeled = self.has_label[idx]
        class_id = int(scene.get('class_id', -1))

        if is_labeled:
            objects = scene['objects']
            n_obj = min(len(objects), self.max_objects)
            c_mask[:n_obj] = True
            for i in range(n_obj):
                concepts[i] = self.encode_single_concept(objects[i])
                px = objects[i]['pixel_coords']
                coords[i, 0] = (px[0] / iw) * 2 - 1
                coords[i, 1] = (px[1] / ih) * 2 - 1

        return (
            self.transform(image),
            concepts,
            coords,
            c_mask,
            is_labeled,
            torch.tensor(class_id, dtype=torch.long),
        )

    def get_high_res_image(self, idx):
        img = Image.open(self.image_paths[idx]).convert('RGB')
        return img.resize((480, 320), Image.Resampling.LANCZOS)


def collate_fn_hans(batch):
    """Collate that preserves the 6-tuple signature including class_id."""
    images, concepts, coords, masks, flags, class_ids = zip(*batch)
    return (
        torch.stack(images),
        torch.stack(concepts),
        torch.stack(coords),
        torch.stack(masks),
        torch.stack(flags),
        torch.stack(class_ids),
    )


# ============================================================================
#  Path resolution for the CLEVR-Hans3 directory layout
# ============================================================================
#
# CLEVR-Hans3 follows the same convention as Stammer et al.'s release:
#   <data_root>/<split>/images/
#   <data_root>/<split>/CLEVR_HANS_scenes_<split>.json
# We resolve those here so the CLI only takes a single --data_root.

def resolve_hans_paths(data_root: str, split: str) -> Tuple[str, str]:
    """Return (images_dir, combined_scenes_json) for the given split.

    `split` is one of 'train' | 'val' | 'test'.

    Raises FileNotFoundError with a helpful message if the expected
    layout isn't present -- this is the most common configuration error.
    """
    root = Path(data_root)
    split_dir = root / split
    if not split_dir.is_dir():
        raise FileNotFoundError(
            f"CLEVR-Hans3 split directory not found: {split_dir}\n"
            f"Expected layout:\n"
            f"  {root}/\n"
            f"      train/  val/  test/\n"
            f"        images/                      <- PNGs\n"
            f"        CLEVR_HANS_scenes_<split>.json")

    images_dir = split_dir / 'images'
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images dir not found: {images_dir}")

    scenes_json = split_dir / f'CLEVR_HANS_scenes_{split}.json'
    if not scenes_json.is_file():
        # Fall back: in some releases the file is named without the split suffix
        alt = split_dir / 'CLEVR_HANS_scenes.json'
        if alt.is_file():
            scenes_json = alt
        else:
            raise FileNotFoundError(
                f"Combined scenes JSON not found: {scenes_json} "
                f"(also tried {alt})")

    return str(images_dir), str(scenes_json)


# ============================================================================
#  TRAINING DRIVER  (specialisation of run_dynamic_experiment for CLEVR-Hans3)
# ============================================================================
#
# This function is intentionally a near-copy of
# `run_dynamic_experiment` in dynamic_abstract_1.py.  We re-implement it
# rather than monkey-patching the original so that:
#   (a) the dataset construction uses our CLEVRHans3Dataset (not the
#       random 90/10 split of plain CLEVR -- Hans3 ships an explicit val
#       split that we should respect),
#   (b) checkpoints include the `class_id` distribution per epoch, which
#       is useful sanity-checking that the supervision masking did not
#       accidentally skew class balance.
#
# Every step that is functionally identical to the original is wrapped
# in a comment "[mirror of dynamic_abstract_1.run_dynamic_experiment]" so
# you can audit the diff with confidence.

from collections import defaultdict
from tqdm import tqdm
import math
import torch.utils.data as tud


def run_clevr_hans_experiment(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ---- ExperimentConfig (mirror of dynamic_abstract_1) -----------------
    cfg: ExperimentConfig = getattr(args, 'cfg', None) or ExperimentConfig(
        backbone=getattr(args, 'backbone', 'cnn'),
        label_ratio=getattr(args, 'label_ratio', 0.01),
        num_epochs=getattr(args, 'num_epochs', 200),
        seed=getattr(args, 'seed', 42),
        realloc_interval=getattr(args, 'realloc_interval', 5),
        use_dda=True,
        use_phase_schedule=True,
    )
    gamma_schedule = cfg.gamma_schedule()

    # ---- Run id and log dir (matches Compare_ours_vs_r4 regex) -----------
    rung_tag = cfg.run_id_suffix()
    run_id = (f"DynOCB_{cfg.backbone}_label{cfg.label_ratio:.3f}"
              f"_{rung_tag}_{random.randint(1000, 9999)}")
    log_dir = os.path.join(args.Result_dir, run_id)
    os.makedirs(log_dir, exist_ok=True)

    # Persist cfg + a Hans-specific manifest
    cfg_path = os.path.join(log_dir, "experiment_config.json")
    with open(cfg_path, 'w') as f:
        json.dump({k: (v if not isinstance(v, dict) else dict(v))
                   for k, v in vars(cfg).items()}, f, indent=2, default=str)
    with open(os.path.join(log_dir, "dataset_manifest.json"), 'w') as f:
        json.dump({
            'dataset': 'CLEVR-Hans3',
            'data_root': args.data_root,
            'splits_used': ['train', 'val'],
            'class_filter': args.class_filter,
        }, f, indent=2)

    print(f"\n{'=' * 65}")
    print(f" CLEVR-Hans3 DynamicOCB-SlotVAE  -  {run_id}")
    print(f" Device:           {device}")
    print(f" Backbone:         {cfg.backbone}")
    print(f" Label ratio:      {cfg.label_ratio * 100:.1f}%")
    print(f" Rung tag:         {rung_tag}")
    print(f" DDA enabled:      {cfg.use_dda}")
    print(f" Phase schedule:   {cfg.use_phase_schedule}")
    print(f" Class filter:     {args.class_filter}")
    print(f"{'=' * 65}\n")

    # ---- Base HP block (mirror of dynamic_abstract_1) --------------------
    BASE_HP = {
        'num_epochs': cfg.num_epochs,
        'image_size': (64, 64) if cfg.backbone == 'cnn' else (224, 224),
        'batch_size': 64,
        'lr': 4e-4,
        'num_slots': 10,
        'max_objects': 10,
        'w_recon': 1.0, 'w_concept': 8.0, 'w_coord': 5.0, 'w_presence': 5.0,
        'w_l2': 0.5, 'w_ib': 0.01, 'w_ia': 0.005, 'w_orth': 0.02,
        'color_concept_w': 3.0, 'color_orth_mult': 1.0,
        'w_color_centroid': 0.0, 'lr_phase_mult': 1.0,
        'focal_gamma': 2.0, 'presence_pos_weight': 2.5,
        'calib_steps': 300, 'warmup_steps': 120,
    }

    # ---- Dataset / loaders ----------------------------------------------
    # We use the explicit train/val splits that CLEVR-Hans3 ships, not the
    # random 90/10 split the plain-CLEVR driver does.  This matches what
    # Stammer et al. 2021 and downstream evaluations expect.
    train_imgs, train_scenes = resolve_hans_paths(args.data_root, 'train')
    val_imgs, val_scenes = resolve_hans_paths(args.data_root, 'val')

    transform = transforms.Compose([
        transforms.Resize(BASE_HP['image_size']),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])

    train_ds = CLEVRHans3Dataset(
        train_imgs, train_scenes, transform,
        max_objects=BASE_HP['max_objects'],
        label_ratio=cfg.label_ratio,
        class_filter=args.class_filter,
    )
    val_ds = CLEVRHans3Dataset(
        val_imgs, val_scenes, transform,
        max_objects=BASE_HP['max_objects'],
        label_ratio=1.0,  # validation always uses full labels
        class_filter=args.class_filter,
    )

    train_loader = DataLoader(
        train_ds, BASE_HP['batch_size'], shuffle=True,
        num_workers=16, pin_memory=True,
        collate_fn=collate_fn_hans, drop_last=True)
    val_loader = DataLoader(
        val_ds, BASE_HP['batch_size'], shuffle=False,
        num_workers=16, pin_memory=True,
        collate_fn=collate_fn_hans)

    # Labeled subset for calibration -- same trick as plain CLEVR driver
    labeled_indices = [i for i, flag in enumerate(train_ds.has_label) if bool(flag)]
    if labeled_indices:
        labeled_subset = tud.Subset(train_ds, labeled_indices)
        labeled_loader = DataLoader(
            labeled_subset,
            min(64, len(labeled_subset)),
            shuffle=True, num_workers=16, pin_memory=True,
            collate_fn=collate_fn_hans)
    else:
        labeled_loader = train_loader

    # ---- Compatibility shim: existing model/loss code expects 5-tuples ---
    # ocb_loss_v2 and evaluate_model expect (img, concepts, coords, mask, is_labeled).
    # Our dataset returns 6-tuples (extra class_id at the end).  We wrap the
    # loaders in a thin iterator that drops the 6th element for the
    # vision-training path while still keeping it for our own logging.
    #
    # This is the cleanest way to keep `dynamic_abstract_1` untouched
    # while letting downstream code (predicate_export, ILP) see class_id.
    def strip_class_id(loader):
        for batch in loader:
            yield batch[:5], batch[5]  # (5-tuple-for-model, class_id_tensor)

    # ---- Model -----------------------------------------------------------
    decoder_res = (8, 8) if cfg.backbone == 'cnn' else (28, 28)
    initial_dims = cfg.initial_dims if cfg.initial_dims is not None \
        else _default_equal_split_dims()
    model = DynamicOCB_SlotVAE(
        num_slots=BASE_HP['num_slots'],
        backbone_type=cfg.backbone,
        initial_dims=initial_dims,
        decoder_resolution=decoder_res,
    ).to(device)

    # calibrate_sigmas expects the 5-tuple form -- build a quick 5-tuple
    # wrapper loader for it.
    class _StripClassIdLoader:
        def __init__(self, inner):
            self.inner = inner

        def __iter__(self):
            for batch in self.inner:
                yield batch[:5]

        def __len__(self):
            return len(self.inner)

    model.calibrate_sigmas(
        _StripClassIdLoader(labeled_loader), device,
        n_steps=BASE_HP['calib_steps'], lr=3e-3)

    # ---- Optimizer / Scheduler (mirror) ---------------------------------
    def _make_optimizer(lr_val):
        return torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=lr_val, weight_decay=1e-4)

    def _make_scheduler_warmup_cosine(opt, total_epochs, warmup_steps=500):
        total_steps = total_epochs * len(train_loader)

        def lr_lambda(step):
            if step < warmup_steps: return step / warmup_steps
            return 0.5 * (1 + math.cos(math.pi * (step - warmup_steps)
                                       / max(total_steps - warmup_steps, 1)))

        return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    optimizer = _make_optimizer(BASE_HP['lr'])
    scheduler = _make_scheduler_warmup_cosine(optimizer, BASE_HP['num_epochs'])

    # ---- DDA + RIP (mirror) ---------------------------------------------
    dda = DynamicDimensionAllocator(
        realloc_interval=args.realloc_interval,
        slope_window=max(args.realloc_interval, 5),
        stag_thresh=0.005, acc_margin=0.10,
        min_stagnant_epochs=2, realloc_step=REALLOC_STEP,
        cooldown_epochs=args.realloc_interval, warmup_gate=30)
    rip_loss_fn = RIPSparsityLoss(lambda_rip=0.01)

    # ---- Logging ---------------------------------------------------------
    metrics_path = os.path.join(log_dir, "validation_metrics.json")
    realloc_log = os.path.join(log_dir, "reallocation_log.json")
    class_dist_log = os.path.join(log_dir, "class_distribution.json")
    history = defaultdict(list)
    acc_history = {c: [] for c in CONCEPT_ORDER}
    util_history = []
    event_epochs = []

    current_phase = 1
    phase_log_path = os.path.join(log_dir, "phase_log.json")
    phase_log: List[Dict] = []

    LOSS_KEYS = ['w_recon', 'w_concept', 'w_coord', 'w_presence',
                 'w_l2', 'w_ib', 'w_ia', 'w_orth',
                 'color_concept_w', 'color_orth_mult', 'w_color_centroid',
                 'focal_gamma', 'presence_pos_weight']

    # Track how many labeled images of each class made it into training
    train_class_counts = defaultdict(int)
    for i, flag in enumerate(train_ds.has_label):
        if bool(flag):
            train_class_counts[int(train_ds.scenes[i].get('class_id', -1))] += 1
    print(f" Labeled class distribution: {dict(train_class_counts)}")

    # ---- Training loop ---------------------------------------------------
    for epoch in range(BASE_HP['num_epochs']):
        epoch_1idx = epoch + 1

        gamma_t = gamma_schedule(epoch)
        if cfg.log_gamma_each_epoch:
            history['gamma'].append(float(gamma_t))

        # Phase transition (mirror)
        if cfg.use_phase_schedule:
            new_phase = _get_phase(epoch_1idx)
            if new_phase != current_phase:
                print(f"\n  *** PHASE {new_phase} at epoch {epoch_1idx} ***\n")
                phase_log.append({'epoch': epoch_1idx, 'phase': new_phase})
                with open(phase_log_path, 'w') as f:
                    json.dump(phase_log, f, indent=2)
                if new_phase == 3:
                    new_lr = BASE_HP['lr'] * 0.5
                    optimizer = _make_optimizer(new_lr)
                    remaining = PHASE_BOUNDARIES['phase3_end'] - epoch_1idx + 1
                    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                        optimizer, T_max=remaining * len(train_loader), eta_min=1e-5)
                elif new_phase == 4:
                    new_lr = BASE_HP['lr'] * 0.1
                    optimizer = _make_optimizer(new_lr)
                    remaining = BASE_HP['num_epochs'] - epoch_1idx + 1
                    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                        optimizer, T_max=remaining * len(train_loader), eta_min=1e-6)
                current_phase = new_phase

        hp = get_phase_hp(epoch_1idx, BASE_HP) if cfg.use_phase_schedule else dict(BASE_HP)
        hp['gamma'] = gamma_t
        hp['gradient_shield_enabled'] = cfg.use_gradient_shield
        hp['protected_concept'] = cfg.protected_concept

        model.train()
        ep_losses = defaultdict(list)
        ep_class_seen = defaultdict(int)

        pbar = tqdm(
            train_loader,
            desc=f"Ep {epoch_1idx}/{BASE_HP['num_epochs']} "
                 f"Ph{current_phase} dims={dict(model.subspace_dims)}")

        for batch in pbar:
            images, concepts, coords, c_mask, is_labeled, class_id = batch
            images, concepts = images.to(device), concepts.to(device)
            coords, c_mask = coords.to(device), c_mask.to(device)
            is_labeled = is_labeled.to(device)

            for cid in class_id.tolist():
                ep_class_seen[int(cid)] += 1

            optimizer.zero_grad()
            out = model(images)
            loss, comp = ocb_loss_v2(
                out, images, concepts, coords, c_mask, is_labeled,
                model.log_sigmas, model.subspace_dims,
                **{k: hp[k] for k in LOSS_KEYS},
                rip_loss_fn=rip_loss_fn,
                current_phase=current_phase,
            )
            loss.backward()
            model.apply_warmup_mask()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            pbar.set_postfix({
                'loss': f"{comp['total']:.3f}",
                'conc': f"{comp['concept']:.3f}",
            })
            for k, v in comp.items():
                ep_losses[k].append(v)

        for k, vlist in ep_losses.items():
            history[k].append(float(np.mean(vlist)))

        # ---- Validation (need to strip class_id for evaluate_model) ------
        val_strip = _StripClassIdLoader(val_loader)
        loss_hp_val = {k: hp[k] for k in LOSS_KEYS}
        val_comp = evaluate_model(model, val_strip, device, loss_hp_val)
        for k, v in val_comp.items():
            history[f'val_{k}'].append(v)

        epoch_metrics = calculate_and_save_metrics(
            model, val_strip, device, epoch_1idx, metrics_path)
        if epoch_metrics:
            ca = epoch_metrics.get('concept_accuracies', {})
            for c in CONCEPT_ORDER:
                if c in ca:
                    acc_history[c].append(ca[c])
            dda.record_accuracy(ca)

        # Persist this epoch's class distribution (sanity-check that
        # supervision masking did not skew class balance over epochs).
        with open(class_dist_log, 'a') as f:
            f.write(json.dumps({
                'epoch': epoch_1idx,
                'class_distribution': dict(ep_class_seen),
            }) + "\n")

        print(f"Ep {epoch_1idx:3d} Ph{current_phase} | "
              f"loss={history['total'][-1]:.4f}  "
              f"conc={history['concept'][-1]:.4f}  "
              f"val_conc={history['val_concept'][-1]:.4f}  "
              f"γ={gamma_t:.3f}")

        # ---- DDA decision (mirror) ---------------------------------------
        if cfg.use_dda:
            utils = dda._effective_ranks(model, val_strip, device)
            util_history.append(utils)
            pre_diag = None
            if cfg.diagnostic_mode:
                pre_diag = snapshot_dda_diagnostics(model, val_strip, device)
            new_dims = dda.decide(model, epoch_1idx, val_strip, device)
            if new_dims is not None:
                changed = model.reallocate(new_dims, warmup_steps=BASE_HP['warmup_steps'])
                if changed:
                    realloc_lr = hp.get('lr', BASE_HP['lr']) * 0.5
                    optimizer = _make_optimizer(realloc_lr)
                    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                        optimizer, T_0=10, eta_min=1e-5)
                    event_epochs.append(epoch_1idx)

                    if cfg.diagnostic_mode and pre_diag is not None:
                        post_diag = snapshot_dda_diagnostics(model, val_strip, device)
                        if dda.events:
                            last_ev = dda.events[-1]
                            last_ev.effective_rank_before = {
                                c: pre_diag[c]['effective_rank'] for c in CONCEPT_ORDER}
                            last_ev.effective_rank_after = {
                                c: post_diag[c]['effective_rank'] for c in CONCEPT_ORDER}
                            last_ev.discriminative_rank_before = {
                                c: pre_diag[c]['discriminative_rank'] for c in CONCEPT_ORDER}
                            last_ev.discriminative_rank_after = {
                                c: post_diag[c]['discriminative_rank'] for c in CONCEPT_ORDER}
                            last_ev.linear_probe_acc_before = {
                                c: pre_diag[c]['linear_probe_acc'] for c in CONCEPT_ORDER}
                            last_ev.linear_probe_acc_after = {
                                c: post_diag[c]['linear_probe_acc'] for c in CONCEPT_ORDER}

                    with open(realloc_log, 'w') as f:
                        json.dump([{
                            'epoch': ev.epoch,
                            'old_dims': ev.old_dims, 'new_dims': ev.new_dims,
                            'decisions': ev.decisions,
                            'slopes': {k: round(v, 5) for k, v in ev.slopes.items()},
                            'utilisations': {k: round(v, 4) for k, v in ev.utilisations.items()},
                            'effective_rank_before': ev.effective_rank_before,
                            'effective_rank_after': ev.effective_rank_after,
                            'discriminative_rank_before': ev.discriminative_rank_before,
                            'discriminative_rank_after': ev.discriminative_rank_after,
                            'linear_probe_acc_before': ev.linear_probe_acc_before,
                            'linear_probe_acc_after': ev.linear_probe_acc_after,
                        } for ev in dda.events], f, indent=2)
        else:
            utils = dda._effective_ranks(model, val_strip, device)
            util_history.append(utils)

        if cfg.log_gamma_each_epoch and (epoch_1idx % 5 == 0
                                         or epoch == BASE_HP['num_epochs'] - 1):
            with open(os.path.join(log_dir, "gamma_log.json"), 'w') as f:
                json.dump({
                    'gamma_schedule': {
                        'kind': cfg.gamma_kind,
                        'gamma_init': cfg.gamma_init,
                        'gamma_final': cfg.gamma_final,
                    },
                    'history': history.get('gamma', []),
                }, f, indent=2)

        # ---- Periodic checkpoint + visualisations ------------------------
        if epoch_1idx % args.eval_freq == 0 or epoch == BASE_HP['num_epochs'] - 1:
            model.eval()
            # grab a small batch for reconstruction visualisation
            try:
                val_batch = next(iter(val_loader))
                val_images = val_batch[0][:8].to(device)
                save_reconstruction_comparison(
                    model, val_images,
                    os.path.join(log_dir, f"recon_epoch_{epoch_1idx}.png"))
            except Exception as e:
                print(f"  [warn] recon vis failed: {e}")

            try:
                for c in CONCEPT_ORDER:
                    visualize_latent_space_by_concept(
                        model, val_strip, device,
                        save_path=os.path.join(log_dir, f"tsne_{c}_epoch_{epoch_1idx}.png"),
                        color_by=c)
                plot_latent_correlation(
                    model, val_strip, device,
                    save_path=os.path.join(log_dir, f"corr_epoch_{epoch_1idx}.png"))
                plot_snr_report(
                    model, val_strip, device,
                    save_path=os.path.join(log_dir, f"snr_epoch_{epoch_1idx}.png"))
                plot_accuracy_report(
                    model, val_strip, device,
                    save_path=os.path.join(log_dir, f"acc_epoch_{epoch_1idx}.png"))
                plot_losses(
                    dict(history),
                    save_path=os.path.join(log_dir, f"losses_epoch_{epoch_1idx}.png"))
                plot_reallocation_history(
                    dda.events, acc_history,
                    save_path=os.path.join(log_dir, f"realloc_history_epoch_{epoch_1idx}.png"))
                plot_utilisation_heatmap(
                    util_history, event_epochs,
                    save_path=os.path.join(log_dir, f"utilisation_epoch_{epoch_1idx}.png"))
            except Exception as e:
                print(f"  [warn] plotting failed: {e}")

            # Checkpoint carries everything downstream stages need:
            #   - model_state for predicate_export.py / ILP
            #   - subspace_dims for the dynamic projection
            #   - realloc_events for diagnostics
            #   - dataset = 'CLEVR-Hans3' so loaders don't get confused
            torch.save({
                'epoch': epoch_1idx,
                'phase': current_phase,
                'model_state': model.state_dict(),
                'subspace_dims': dict(model.subspace_dims),
                'realloc_events': [vars(ev) for ev in dda.events],
                'dataset': 'CLEVR-Hans3',
                'backbone': cfg.backbone,
                'label_ratio': cfg.label_ratio,
            }, os.path.join(log_dir, f"checkpoint_epoch_{epoch_1idx}.pth"))

    print(f"\n[Done] CLEVR-Hans3 results saved to {log_dir}")
    print(f"Total reallocation events: {len(dda.events)}")
    if dda.events:
        print(f"Final dim allocation: {dict(model.subspace_dims)}")


# ============================================================================
#  ENTRY POINT
# ============================================================================

def _build_parser() -> argparse.ArgumentParser:
    """Argument schema mirrors dynamic_abstract_1.py with three deltas:

    - --data_root replaces --data_dir/--scenes_file (Hans3 has a fixed layout)
    - --class_filter lets you restrict training to ONE Hans class
      (useful for debugging / per-class ILP pipelines)
    - --num_epochs default left at 200 for parity
    """
    p = argparse.ArgumentParser(
        description='DynamicOCB-SlotVAE on CLEVR-Hans3 (mirror of dynamic_abstract_1)')

    # ── Dataset / IO -------------------------------------------------------
    p.add_argument('--data_root', type=str, required=True,
                   help='CLEVR-Hans3 root containing train/, val/, test/')
    p.add_argument('--Result_dir', type=str, required=True)
    p.add_argument('--class_filter', type=int, default=None,
                   choices=[0, 1, 2],
                   help='Train on a single Hans class only (default: all 3)')
    p.add_argument('--backbone', type=str, default='cnn',
                   choices=['cnn', 'resnet', 'dino'])
    p.add_argument('--label_ratio', type=float, default=0.01)
    p.add_argument('--eval_freq', type=int, default=5)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--num_epochs', type=int, default=200)

    # ── Ladder rung (passthrough to make_rung_config) ---------------------
    p.add_argument('--rung', type=str, default=None,
                   choices=['R5', 'R6', 'R7', 'R8', 'R9', 'R9_v3legacy'])
    for flag in ('use_block_diag', 'use_meta_init', 'use_hyperspherical_proxies',
                 'use_gradient_shield', 'use_dda', 'use_phase_schedule',
                 'use_rip_sparsity', 'use_centroid_loss'):
        p.add_argument(f'--{flag}', action='store_true', default=None)
    for flag in ('no_block_diag', 'no_meta_init', 'no_gradient_shield',
                 'no_phase_schedule', 'no_dda'):
        p.add_argument(f'--{flag}', action='store_true')

    # ── Shield Tapering ---------------------------------------------------
    p.add_argument('--gamma_kind', type=str, default='constant',
                   choices=['constant', 'linear', 'cosine', 'exp'])
    p.add_argument('--gamma_init', type=float, default=1.0)
    p.add_argument('--gamma_final', type=float, default=1.0)
    p.add_argument('--protected_concept', type=str, default='color',
                   choices=CONCEPT_ORDER)

    # ── DDA / diagnostics -------------------------------------------------
    p.add_argument('--diagnostic_mode', action='store_true')
    p.add_argument('--realloc_interval', type=int, default=5)
    p.add_argument('--dda_warmup_gate', type=int, default=30)

    return p


def main():
    parser = _build_parser()
    args = parser.parse_args()

    # ---- Build cfg from rung preset + overrides (mirror of __main__) ----
    if args.rung is not None:
        cfg = make_rung_config(
            args.rung,
            backbone=args.backbone, label_ratio=args.label_ratio,
            num_epochs=args.num_epochs, seed=args.seed,
            gamma_kind=args.gamma_kind,
            gamma_init=args.gamma_init,
            gamma_final=args.gamma_final,
            protected_concept=args.protected_concept,
            diagnostic_mode=args.diagnostic_mode,
            realloc_interval=args.realloc_interval,
            dda_warmup_gate=args.dda_warmup_gate,
        )
    else:
        cfg = ExperimentConfig(
            backbone=args.backbone, label_ratio=args.label_ratio,
            num_epochs=args.num_epochs, seed=args.seed,
            gamma_kind=args.gamma_kind,
            gamma_init=args.gamma_init,
            gamma_final=args.gamma_final,
            protected_concept=args.protected_concept,
            diagnostic_mode=args.diagnostic_mode,
            realloc_interval=args.realloc_interval,
            dda_warmup_gate=args.dda_warmup_gate,
        )

    for flag in ('use_block_diag', 'use_meta_init', 'use_hyperspherical_proxies',
                 'use_gradient_shield', 'use_dda', 'use_phase_schedule',
                 'use_rip_sparsity', 'use_centroid_loss'):
        val = getattr(args, flag)
        if val is not None:
            setattr(cfg, flag, bool(val))
    if args.no_block_diag:      cfg.use_block_diag = False
    if args.no_meta_init:       cfg.use_meta_init = False
    if args.no_gradient_shield: cfg.use_gradient_shield = False
    if args.no_phase_schedule:  cfg.use_phase_schedule = False
    if args.no_dda:             cfg.use_dda = False

    args.cfg = cfg

    print("\n" + "=" * 65)
    print("  CLEVR-HANS3 EXPERIMENT CONFIG")
    print("=" * 65)
    for k, v in vars(cfg).items():
        print(f"   {k:32s} = {v}")
    print(f"   {'data_root':32s} = {args.data_root}")
    print(f"   {'class_filter':32s} = {args.class_filter}")
    print("=" * 65 + "\n")

    set_seed(args.seed)
    run_clevr_hans_experiment(args)


if __name__ == '__main__':
    main()
