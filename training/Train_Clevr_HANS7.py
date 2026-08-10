"""
==============================================================================
train_clevr_hans7.py  —  DynamicOCB-SlotVAE on CLEVR-Hans7
==============================================================================

Near-identical mirror of train_clevr_hans3.py (Clevr_HANS.py) with:
  • 7-class dataset  (class_id ∈ {0…6})
  • Updated class descriptions embedded as a manifest
  • --class_filter extended to {0..6}
  • Sweep CLI:  --backbones cnn dino  --label_ratios 0.01 0.05 0.15 0.25 0.50 0.75

CLEVR-Hans7 class rules (Stammer et al. 2021 extended release)
---------------------------------------------------------------
  0  Large cube  +  large cylinder               (= Hans3 class 0, confounded)
  1  Small metal cube  +  small sphere            (= Hans3 class 1, confounded)
  2  Large blue sphere  +  small yellow sphere    (= Hans3 class 2, confounded)
  3  Small cyan object in front of two red objects
       confounder: cyan object is always a small CUBE in train/val;
       in test it can be any shape/size.
  4  ≥5 small objects; among them exactly one green, one brown, one purple.
       No confounder.
  5  Three spheres in LEFT half  (class-5a, 90%)
       OR three spheres LEFT + three metal cylinders RIGHT  (class-5b, 10%)
  6  Three metal cylinders in RIGHT half   (same rule as 5b alone)

Dataset layout expected (identical to Hans3):
    <data_root>/train/  val/  test/
        images/
        CLEVR_HANS_scenes_<split>.json   ← combined JSON, class_id ∈ 0..6

Usage
-----
  # Single run
  python train_clevr_hans7.py \\
    --data_root /path/to/CLEVR-Hans7 \\
    --Result_dir ./hans7_runs \\
    --backbone cnn --label_ratio 0.05 --rung R9

  # Full sweep (all backbone × supervision combinations)
  python train_clevr_hans7.py \\
    --data_root /path/to/CLEVR-Hans7 \\
    --Result_dir ./hans7_runs \\
    --sweep \\
    --backbones cnn dino \\
    --label_ratios 0.01 0.05 0.15 0.25 0.50 0.75 \\
    --rung R9
==============================================================================
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Import everything from dynamic_abstract_1 (unchanged)
# ---------------------------------------------------------------------------
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from dynamic_abstract_1_patched import (
    ExperimentConfig, GammaSchedule, make_rung_config,
    _default_equal_split_dims,
    CONCEPT_MAP, NUM_CONCEPTS, CONCEPT_ORDER, CONCEPT_SLICES,
    SUBSPACE_DIMS, LATENT_DIM, LATENT_PARTITIONS,
    get_subspace_start, get_subspace_slice,
    set_seed, build_grid, collate_fn,
    ocb_loss_v2, evaluate_model, calculate_and_save_metrics,
    DynamicOCB_SlotVAE,
    DynamicDimensionAllocator, snapshot_dda_diagnostics,
    _get_phase, get_phase_hp, PHASE_BOUNDARIES, REALLOC_STEP,
    plot_accuracy_report, plot_latent_correlation,
    plot_reallocation_history, plot_utilisation_heatmap,
    plot_losses, plot_snr_report, visualize_latent_space_by_concept,
    save_reconstruction_comparison,
)
from geometry_preserving_compression import RIPSparsityLoss
import torch.utils.data as tud

# ---------------------------------------------------------------------------
# Hans7 class metadata (for manifest / logging)
# ---------------------------------------------------------------------------
HANS7_CLASS_DESCRIPTIONS = {
    0: "Large cube + large cylinder (confounded: cube is gray in train/val)",
    1: "Small metal cube + small sphere (confounded: sphere is metal in train/val)",
    2: "Large blue sphere + small yellow sphere (confounded: see Hans3-C2)",
    3: "Small cyan object in front of 2 red objects "
       "(confounded: cyan is always a small CUBE in train/val)",
    4: "≥5 small objects with ≥1 green, ≥1 brown, ≥1 purple (no confounder)",
    5: "3 spheres in LEFT half (90%) OR 3 spheres LEFT + 3 metal cylinders RIGHT (10%)",
    6: "3 metal cylinders in RIGHT half of image",
}
N_CLASSES = 7

# ==============================================================================
#  DATASET
# ==============================================================================

class CLEVRHans7Dataset(torch.utils.data.Dataset):
    """
    CLEVR-Hans7 dataset compatible with DynamicOCB-SlotVAE training.

    Identical to CLEVRHans3Dataset except:
      • class_id ∈ {0..6}
      • --class_filter extended to 0..6
      • JSON key remains 'class_id' (Hans7 release uses same format as Hans3)

    Yields 6-tuples:
      (image, concepts, coords, c_mask, is_labeled, class_id)
    """

    def __init__(self, img_dir: str, scenes_json: str, transform,
                 max_objects: int, label_ratio: float = 1.0,
                 class_filter: Optional[int] = None):
        super().__init__()
        self.img_dir     = img_dir
        self.transform   = transform
        self.max_objects = max_objects

        with open(scenes_json) as f:
            blob = json.load(f)
        scenes = blob.get('scenes', blob) if isinstance(blob, dict) else blob

        if class_filter is not None:
            scenes = [s for s in scenes
                      if int(s.get('class_id', -1)) == class_filter]

        # ── Validate images before building the dataset ─────────────────────
        # Corrupt or truncated files cause OSError in DataLoader workers and
        # crash the entire training run.  We verify each file once at init
        # (cheap: just opens the header) and silently skip bad entries.
        valid_scenes = []
        valid_paths  = []
        n_bad = 0
        for sc in scenes:
            path = os.path.join(img_dir, sc['image_filename'])
            try:
                with Image.open(path) as im:
                    im.verify()          # checks header only, very fast
                valid_scenes.append(sc)
                valid_paths.append(path)
            except Exception:
                n_bad += 1
        if n_bad:
            print(f"  [Hans7] WARNING: {n_bad} corrupt / unreadable images "
                  f"skipped out of {len(scenes)} scenes.")

        self.scenes      = valid_scenes
        self.image_paths = valid_paths

        if not self.scenes:
            raise ValueError(
                f"No valid images found in {img_dir}. "
                f"All {len(scenes)} images were unreadable.")

        self.has_label = torch.zeros(len(self.scenes), dtype=torch.bool)
        n_labels = int(len(self.scenes) * label_ratio)
        idx = random.sample(range(len(self.scenes)),
                            min(n_labels, len(self.scenes)))
        self.has_label[idx] = True

    def __len__(self):
        return len(self.scenes)

    def _encode_object(self, obj) -> torch.Tensor:
        vec = torch.zeros(NUM_CONCEPTS)
        for attr in ('size', 'shape', 'color', 'material'):
            key = f"{attr}:{obj.get(attr,'')}"
            if key in CONCEPT_MAP:
                vec[CONCEPT_MAP[key]] = 1.0
        return vec

    def __getitem__(self, idx):
        scene = self.scenes[idx]
        try:
            image = Image.open(self.image_paths[idx]).convert('RGB')
        except Exception as e:
            # Return a black image so the batch doesn't crash.
            # (Should not happen after the init-time validation pass,
            # but guards against race conditions on NFS/slow storage.)
            print(f"  [Hans7] __getitem__ fallback for idx={idx}: {e}")
            image = Image.new('RGB', (128, 128), color=0)
        iw, ih     = image.size
        concepts   = torch.zeros(self.max_objects, NUM_CONCEPTS)
        coords     = torch.zeros(self.max_objects, 2)
        c_mask     = torch.zeros(self.max_objects, dtype=torch.bool)
        is_labeled = self.has_label[idx]
        class_id   = int(scene.get('class_id', -1))

        if is_labeled:
            objs  = scene.get('objects', [])
            n_obj = min(len(objs), self.max_objects)
            c_mask[:n_obj] = True
            for i in range(n_obj):
                concepts[i] = self._encode_object(objs[i])
                px = objs[i].get('pixel_coords', [0, 0, 0])
                coords[i, 0] = (px[0] / iw) * 2 - 1
                coords[i, 1] = (px[1] / ih) * 2 - 1

        return (self.transform(image), concepts, coords, c_mask,
                is_labeled, torch.tensor(class_id, dtype=torch.long))


def collate_fn_hans7(batch):
    images, concepts, coords, masks, flags, class_ids = zip(*batch)
    return (torch.stack(images), torch.stack(concepts), torch.stack(coords),
            torch.stack(masks),  torch.stack(flags),   torch.stack(class_ids))


# ==============================================================================
#  PATH HELPERS
# ==============================================================================

def resolve_hans7_paths(data_root: str, split: str) -> Tuple[str, str]:
    """Return (images_dir, scenes_json) for the given split."""
    root      = Path(data_root)
    split_dir = root / split
    if not split_dir.is_dir():
        raise FileNotFoundError(
            f"Split dir not found: {split_dir}\n"
            f"Expected: {root}/train/  val/  test/")

    images_dir = split_dir / 'images'
    if not images_dir.is_dir():
        raise FileNotFoundError(f"images/ not found in {split_dir}")

    # Try several known naming patterns
    for name in [
        f'CLEVR_HANS_scenes_{split}.json',
        f'CLEVR_HANS7_scenes_{split}.json',
        f'clevr_hans7_scenes_{split}.json',
        'scenes.json',
    ]:
        p = split_dir / name
        if p.is_file():
            return str(images_dir), str(p)

    # Last resort: any json without "classid" in its name
    candidates = sorted(split_dir.glob('*.json'))
    combined   = [c for c in candidates if 'classid' not in c.name.lower()]
    if combined:
        return str(images_dir), str(combined[0])

    raise FileNotFoundError(
        f"No combined scenes JSON found in {split_dir}.\n"
        f"Files present: {[c.name for c in candidates]}")


# ==============================================================================
#  TRAINING FUNCTION
# ==============================================================================

class _StripClassId:
    """Thin wrapper that drops the 6th (class_id) element for model/loss code."""
    def __init__(self, loader):
        self.inner = loader

    def __iter__(self):
        for batch in self.inner:
            yield batch[:5]

    def __len__(self):
        return len(self.inner)


def run_hans7_experiment(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ── Config ──────────────────────────────────────────────────────────────
    cfg: ExperimentConfig = getattr(args, 'cfg', None) or ExperimentConfig(
        backbone=args.backbone,
        label_ratio=args.label_ratio,
        num_epochs=args.num_epochs,
        seed=args.seed,
        realloc_interval=args.realloc_interval,
        use_dda=True,
        use_phase_schedule=True,
    )

    rung_tag = cfg.run_id_suffix()
    run_id   = (f"DynOCB_{cfg.backbone}_label{cfg.label_ratio:.3f}"
                f"_{rung_tag}_{random.randint(1000, 9999)}")
    log_dir  = os.path.join(args.Result_dir, run_id)
    os.makedirs(log_dir, exist_ok=True)

    # ── Save manifests ───────────────────────────────────────────────────────
    with open(os.path.join(log_dir, "experiment_config.json"), 'w') as f:
        json.dump({k: (dict(v) if isinstance(v, dict) else v)
                   for k, v in vars(cfg).items()}, f, indent=2, default=str)
    with open(os.path.join(log_dir, "dataset_manifest.json"), 'w') as f:
        json.dump({
            'dataset': 'CLEVR-Hans7',
            'n_classes': N_CLASSES,
            'class_descriptions': HANS7_CLASS_DESCRIPTIONS,
            'data_root': args.data_root,
            'class_filter': args.class_filter,
        }, f, indent=2)

    print(f"\n{'='*65}")
    print(f"  CLEVR-Hans7  DynamicOCB-SlotVAE  —  {run_id}")
    print(f"  Backbone:    {cfg.backbone}")
    print(f"  Supervision: {cfg.label_ratio*100:.1f}%")
    print(f"  DDA:         {cfg.use_dda}")
    print(f"  Classes:     {N_CLASSES}  filter={args.class_filter}")
    print(f"{'='*65}\n")

    # ── Base hyper-parameters (same as Hans3 driver) ─────────────────────────
    BASE_HP = {
        'num_epochs':  cfg.num_epochs,
        'image_size':  (64, 64) if cfg.backbone == 'cnn' else (224, 224),
        'batch_size':  64,
        'lr':          4e-4,
        'num_slots':   10,
        'max_objects': 10,
        'w_recon': 1.0, 'w_concept': 8.0, 'w_coord': 5.0, 'w_presence': 5.0,
        'w_l2': 0.5, 'w_ib': 0.01, 'w_ia': 0.005, 'w_orth': 0.02,
        'color_concept_w': 3.0, 'color_orth_mult': 1.0,
        'w_color_centroid': 0.0, 'lr_phase_mult': 1.0,
        'focal_gamma': 2.0, 'presence_pos_weight': 2.5,
        'calib_steps': 300, 'warmup_steps': 120,
    }
    LOSS_KEYS = ['w_recon', 'w_concept', 'w_coord', 'w_presence',
                 'w_l2', 'w_ib', 'w_ia', 'w_orth',
                 'color_concept_w', 'color_orth_mult', 'w_color_centroid',
                 'focal_gamma', 'presence_pos_weight']

    # ── Datasets ─────────────────────────────────────────────────────────────
    train_imgs, train_json = resolve_hans7_paths(args.data_root, 'train')
    val_imgs,   val_json   = resolve_hans7_paths(args.data_root, 'val')

    transform = transforms.Compose([
        transforms.Resize(BASE_HP['image_size']),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])

    train_ds = CLEVRHans7Dataset(
        train_imgs, train_json, transform,
        max_objects=BASE_HP['max_objects'],
        label_ratio=cfg.label_ratio,
        class_filter=args.class_filter,
    )
    val_ds = CLEVRHans7Dataset(
        val_imgs, val_json, transform,
        max_objects=BASE_HP['max_objects'],
        label_ratio=1.0,
        class_filter=args.class_filter,
    )

    train_loader = DataLoader(
        train_ds, BASE_HP['batch_size'], shuffle=True,
        num_workers=16, pin_memory=True,
        collate_fn=collate_fn_hans7, drop_last=True)
    val_loader = DataLoader(
        val_ds, BASE_HP['batch_size'], shuffle=False,
        num_workers=16, pin_memory=True,
        collate_fn=collate_fn_hans7)

    labeled_indices = [i for i, f in enumerate(train_ds.has_label) if bool(f)]
    if labeled_indices:
        labeled_loader = DataLoader(
            tud.Subset(train_ds, labeled_indices),
            min(64, len(labeled_indices)), shuffle=True,
            num_workers=16, pin_memory=True, collate_fn=collate_fn_hans7)
    else:
        labeled_loader = train_loader

    val_strip = _StripClassId(val_loader)

    # Log labeled class distribution
    train_class_counts: Dict[int, int] = defaultdict(int)
    for i, flag in enumerate(train_ds.has_label):
        if bool(flag):
            train_class_counts[int(train_ds.scenes[i].get('class_id', -1))] += 1
    print(f"  Labeled class distribution: {dict(sorted(train_class_counts.items()))}")

    # ── Model ────────────────────────────────────────────────────────────────
    decoder_res  = (8, 8) if cfg.backbone == 'cnn' else (28, 28)
    initial_dims = (cfg.initial_dims if getattr(cfg, 'initial_dims', None) is not None
                    else _default_equal_split_dims())
    model = DynamicOCB_SlotVAE(
        num_slots=BASE_HP['num_slots'],
        backbone_type=cfg.backbone,
        initial_dims=initial_dims,
        decoder_resolution=decoder_res,
    ).to(device)

    model.calibrate_sigmas(
        _StripClassId(labeled_loader), device,
        n_steps=BASE_HP['calib_steps'], lr=3e-3)

    # ── Optimizer / Scheduler ─────────────────────────────────────────────────
    def _make_optimizer(lr_val):
        return torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=lr_val, weight_decay=1e-4)

    def _make_scheduler(opt, total_epochs):
        total_steps = total_epochs * len(train_loader)
        ws = BASE_HP['warmup_steps']

        def lr_lambda(step):
            if step < ws: return step / ws
            return 0.5 * (1 + math.cos(
                math.pi * (step - ws) / max(total_steps - ws, 1)))

        return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    optimizer = _make_optimizer(BASE_HP['lr'])
    scheduler = _make_scheduler(optimizer, BASE_HP['num_epochs'])

    # ── DDA + RIP ─────────────────────────────────────────────────────────────
    dda = DynamicDimensionAllocator(
        realloc_interval=args.realloc_interval,
        slope_window=max(args.realloc_interval, 5),
        stag_thresh=0.005, acc_margin=0.10,
        min_stagnant_epochs=2, realloc_step=REALLOC_STEP,
        cooldown_epochs=args.realloc_interval, warmup_gate=30)
    rip_loss_fn = RIPSparsityLoss(lambda_rip=0.01)

    # ── Logging ───────────────────────────────────────────────────────────────
    metrics_path  = os.path.join(log_dir, "validation_metrics.json")
    realloc_log   = os.path.join(log_dir, "reallocation_log.json")
    class_dist_log= os.path.join(log_dir, "class_distribution.json")
    phase_log_path= os.path.join(log_dir, "phase_log.json")
    history       = defaultdict(list)
    acc_history   = {c: [] for c in CONCEPT_ORDER}
    util_history  = []
    event_epochs  = []
    current_phase = 1
    phase_log: List[Dict] = []

    # ── Training loop (mirror of Clevr_HANS.py) ───────────────────────────────
    for epoch in range(BASE_HP['num_epochs']):
        epoch_1idx = epoch + 1

        gamma_t = cfg.gamma_schedule()(epoch)
        if cfg.log_gamma_each_epoch:
            history['gamma'].append(float(gamma_t))

        # Phase transition
        if cfg.use_phase_schedule:
            new_phase = _get_phase(epoch_1idx)
            if new_phase != current_phase:
                print(f"\n  *** PHASE {new_phase} @ epoch {epoch_1idx} ***\n")
                phase_log.append({'epoch': epoch_1idx, 'phase': new_phase})
                with open(phase_log_path, 'w') as f:
                    json.dump(phase_log, f, indent=2)
                if new_phase == 3:
                    optimizer = _make_optimizer(BASE_HP['lr'] * 0.5)
                    remaining = PHASE_BOUNDARIES['phase3_end'] - epoch_1idx + 1
                    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                        optimizer, T_max=remaining * len(train_loader), eta_min=1e-5)
                elif new_phase == 4:
                    optimizer = _make_optimizer(BASE_HP['lr'] * 0.1)
                    remaining = BASE_HP['num_epochs'] - epoch_1idx + 1
                    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                        optimizer, T_max=remaining * len(train_loader), eta_min=1e-6)
                current_phase = new_phase

        hp = get_phase_hp(epoch_1idx, BASE_HP) if cfg.use_phase_schedule else dict(BASE_HP)
        hp['gamma'] = gamma_t
        hp['gradient_shield_enabled'] = cfg.use_gradient_shield
        hp['protected_concept'] = cfg.protected_concept

        # ── Train epoch ──────────────────────────────────────────────────────
        model.train()
        ep_losses: Dict[str, list] = defaultdict(list)
        ep_class_seen: Dict[int, int] = defaultdict(int)

        pbar = tqdm(train_loader,
                    desc=f"Ep {epoch_1idx}/{BASE_HP['num_epochs']} "
                         f"Ph{current_phase} dims={dict(model.subspace_dims)}")

        for batch in pbar:
            images, concepts, coords, c_mask, is_labeled, class_id = batch
            images, concepts = images.to(device), concepts.to(device)
            coords, c_mask   = coords.to(device), c_mask.to(device)
            is_labeled       = is_labeled.to(device)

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

            pbar.set_postfix({'loss': f"{comp['total']:.3f}",
                              'conc': f"{comp['concept']:.3f}"})
            for k, v in comp.items():
                ep_losses[k].append(v)

        for k, vlist in ep_losses.items():
            history[k].append(float(np.mean(vlist)))

        # ── Validation ───────────────────────────────────────────────────────
        val_comp     = evaluate_model(model, val_strip, device,
                                       {k: hp[k] for k in LOSS_KEYS})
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

        # Class distribution log
        with open(class_dist_log, 'a') as f:
            f.write(json.dumps({'epoch': epoch_1idx,
                                'class_distribution': dict(ep_class_seen)}) + "\n")

        print(f"Ep {epoch_1idx:3d} Ph{current_phase} | "
              f"loss={history['total'][-1]:.4f}  "
              f"conc={history['concept'][-1]:.4f}  "
              f"val_conc={history.get('val_concept', [0])[-1]:.4f}  "
              f"γ={gamma_t:.3f}")

        # ── DDA ───────────────────────────────────────────────────────────────
        if cfg.use_dda:
            utils = dda._effective_ranks(model, val_strip, device)
            util_history.append(utils)
            pre_diag = None
            if cfg.diagnostic_mode:
                pre_diag = snapshot_dda_diagnostics(model, val_strip, device)
            new_dims = dda.decide(model, epoch_1idx, val_strip, device)
            if new_dims is not None:
                # ── Safety guard: verify conservation before calling reallocate ──
                # dda.decide() already attempts to fix conservation internally,
                # but if it returns dims that don't sum to TOTAL_LATENT we catch
                # it here instead of letting the assertion crash training.
                dim_sum = sum(new_dims.values())
                if dim_sum != sum(model.subspace_dims.values()):
                    expected_total = sum(model.subspace_dims.values())
                    if dim_sum != expected_total:
                        print(f"  [DDA guard] dim sum={dim_sum} != expected {expected_total}; ")
                else:
                    try:
                        changed = model.reallocate(new_dims,
                                                   warmup_steps=BASE_HP['warmup_steps'])
                        if changed:
                            optimizer = _make_optimizer(hp.get('lr', BASE_HP['lr']) * 0.5)
                            scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                                optimizer, T_0=10, eta_min=1e-5)
                            event_epochs.append(epoch_1idx)
                    except AssertionError as e:
                        print(f"  [DDA guard] reallocate() assertion: {e}; "
                              f"skipping reallocation.")
            with open(realloc_log, 'w') as f:
                json.dump([{
                    'epoch': ev.epoch,
                    'old_dims': ev.old_dims, 'new_dims': ev.new_dims,
                    'decisions': ev.decisions,
                    'slopes': {k: round(v, 5) for k, v in ev.slopes.items()},
                } for ev in dda.events], f, indent=2)

        # ── Periodic checkpoint & plots ───────────────────────────────────────
        if epoch_1idx % args.eval_freq == 0 or epoch == BASE_HP['num_epochs'] - 1:
            model.eval()
            try:
                val_batch  = next(iter(val_loader))
                val_images = val_batch[0][:8].to(device)
                save_reconstruction_comparison(
                    model, val_images,
                    os.path.join(log_dir, f"recon_epoch_{epoch_1idx}.png"))
            except Exception as e:
                print(f"  [warn] recon vis: {e}")

            try:
                for c in CONCEPT_ORDER:
                    visualize_latent_space_by_concept(
                        model, val_strip, device,
                        save_path=os.path.join(log_dir,
                                               f"tsne_{c}_epoch_{epoch_1idx}.png"),
                        color_by=c)
                plot_latent_correlation(model, val_strip, device,
                    save_path=os.path.join(log_dir, f"corr_epoch_{epoch_1idx}.png"))
                plot_snr_report(model, val_strip, device,
                    save_path=os.path.join(log_dir, f"snr_epoch_{epoch_1idx}.png"))
                plot_accuracy_report(model, val_strip, device,
                    save_path=os.path.join(log_dir, f"acc_epoch_{epoch_1idx}.png"))
                plot_losses(dict(history),
                    save_path=os.path.join(log_dir, f"losses_epoch_{epoch_1idx}.png"))
                plot_reallocation_history(dda.events, acc_history,
                    save_path=os.path.join(log_dir,
                                           f"realloc_history_epoch_{epoch_1idx}.png"))
                plot_utilisation_heatmap(util_history, event_epochs,
                    save_path=os.path.join(log_dir,
                                           f"utilisation_epoch_{epoch_1idx}.png"))
            except Exception as e:
                print(f"  [warn] plotting: {e}")

            # ── Checkpoint ────────────────────────────────────────────────────
            torch.save({
                'epoch':          epoch_1idx,
                'phase':          current_phase,
                'model_state':    model.state_dict(),
                'subspace_dims':  dict(model.subspace_dims),
                'realloc_events': [vars(ev) for ev in dda.events],
                'dataset':        'CLEVR-Hans7',
                'backbone_type':  cfg.backbone,
                'label_ratio':    cfg.label_ratio,
                'n_classes':      N_CLASSES,
            }, os.path.join(log_dir, f"checkpoint_epoch_{epoch_1idx}.pth"))

    print(f"\n[Done] CLEVR-Hans7 results saved to {log_dir}")
    if dda.events:
        print(f"Final dim allocation: {dict(model.subspace_dims)}")


# ==============================================================================
#  CLI
# ==============================================================================

def _build_parser():
    p = argparse.ArgumentParser(
        description='DynamicOCB-SlotVAE on CLEVR-Hans7',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    # ── Dataset / IO ──────────────────────────────────────────────────────────
    p.add_argument('--data_root',   type=str, required=True,
                   help='CLEVR-Hans7 root containing train/ val/ test/')
    p.add_argument('--Result_dir',  type=str, required=True)
    p.add_argument('--class_filter',type=int, default=None,
                   choices=list(range(N_CLASSES)),
                   help='Train on a single class only (default: all 7)')

    # ── Single-run options ────────────────────────────────────────────────────
    p.add_argument('--backbone',    type=str, default='cnn',
                   choices=['cnn', 'resnet', 'dino'])
    p.add_argument('--label_ratio', type=float, default=0.01,
                   help='Fraction of images with concept supervision')
    p.add_argument('--rung',        type=str, default='R9',
                   choices=['R5','R6','R7','R8','R9','R9_v3legacy'])
    p.add_argument('--num_epochs',  type=int, default=200)
    p.add_argument('--seed',        type=int, default=88)
    p.add_argument('--eval_freq',   type=int, default=5)
    p.add_argument('--realloc_interval', type=int, default=5)
    p.add_argument('--diagnostic_mode', action='store_true')

    # ── Sweep mode ────────────────────────────────────────────────────────────
    p.add_argument('--sweep',       action='store_true',
                   help='Run the full backbone × supervision grid')
    p.add_argument('--backbones',   nargs='+',
                   default=['cnn', 'dino'],
                   choices=['cnn', 'resnet', 'dino'])
    p.add_argument('--label_ratios', nargs='+', type=float,
                   default=[0.01, 0.05, 0.15, 0.25, 0.50, 0.75],
                   help='Supervision fractions for the sweep')

    # ── Gamma schedule ────────────────────────────────────────────────────────
    p.add_argument('--gamma_kind',  type=str, default='constant',
                   choices=['constant','linear','cosine','exp'])
    p.add_argument('--gamma_init',  type=float, default=1.0)
    p.add_argument('--gamma_final', type=float, default=1.0)
    p.add_argument('--protected_concept', type=str, default='color',
                   choices=CONCEPT_ORDER)

    # ── Toggles (mirror of Clevr_HANS.py) ─────────────────────────────────────
    for flag in ('use_block_diag','use_meta_init','use_hyperspherical_proxies',
                 'use_gradient_shield','use_dda','use_phase_schedule',
                 'use_rip_sparsity','use_centroid_loss'):
        p.add_argument(f'--{flag}', action='store_true', default=None)
    for flag in ('no_block_diag','no_meta_init','no_gradient_shield',
                 'no_phase_schedule','no_dda'):
        p.add_argument(f'--{flag}', action='store_true')

    return p


def _build_cfg(args):
    if args.rung is not None:
        cfg = make_rung_config(
            args.rung, backbone=args.backbone, label_ratio=args.label_ratio,
            num_epochs=args.num_epochs, seed=args.seed,
            gamma_kind=args.gamma_kind, gamma_init=args.gamma_init,
            gamma_final=args.gamma_final,
            protected_concept=args.protected_concept,
            diagnostic_mode=args.diagnostic_mode,
            realloc_interval=args.realloc_interval,
        )
    else:
        cfg = ExperimentConfig(
            backbone=args.backbone, label_ratio=args.label_ratio,
            num_epochs=args.num_epochs, seed=args.seed,
            gamma_kind=args.gamma_kind, gamma_init=args.gamma_init,
            gamma_final=args.gamma_final,
            protected_concept=args.protected_concept,
            diagnostic_mode=args.diagnostic_mode,
            realloc_interval=args.realloc_interval,
        )

    for flag in ('use_block_diag','use_meta_init','use_hyperspherical_proxies',
                 'use_gradient_shield','use_dda','use_phase_schedule',
                 'use_rip_sparsity','use_centroid_loss'):
        val = getattr(args, flag, None)
        if val is not None:
            setattr(cfg, flag, bool(val))
    if getattr(args, 'no_block_diag',      False): cfg.use_block_diag      = False
    if getattr(args, 'no_meta_init',        False): cfg.use_meta_init        = False
    if getattr(args, 'no_gradient_shield',  False): cfg.use_gradient_shield  = False
    if getattr(args, 'no_phase_schedule',   False): cfg.use_phase_schedule   = False
    if getattr(args, 'no_dda',              False): cfg.use_dda              = False
    return cfg


def main():
    args = _build_parser().parse_args()
    set_seed(args.seed)

    if args.sweep:
        # ── Grid sweep ───────────────────────────────────────────────────────
        print(f"\nSweep: {len(args.backbones)} backbones × "
              f"{len(args.label_ratios)} supervision levels = "
              f"{len(args.backbones)*len(args.label_ratios)} runs\n")
        for backbone in args.backbones:
            for lr in args.label_ratios:
                print(f"\n{'─'*55}")
                print(f"  backbone={backbone}  label_ratio={lr:.2f}")
                print(f"{'─'*55}")
                args.backbone    = backbone
                args.label_ratio = lr
                args.cfg         = _build_cfg(args)
                run_hans7_experiment(args)
    else:
        # ── Single run ───────────────────────────────────────────────────────
        args.cfg = _build_cfg(args)
        print("\nConfig:")
        for k, v in vars(args.cfg).items():
            print(f"  {k:32s} = {v}")
        run_hans7_experiment(args)


if __name__ == '__main__':
    main()