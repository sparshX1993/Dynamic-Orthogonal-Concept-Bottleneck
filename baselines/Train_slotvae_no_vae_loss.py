"""
TRAIN_SLOTVAE_NO_VAE_LOSS.py
=============================
Ablation training script: SlotVAE architecture WITHOUT the VAE loss.

Motivation
----------
The full SlotVAE training objective (paper Eq. 3) is:

    L_tot = L_recon + β·L_KL + δ·L_attribute + γ·L_presence + λ·L_coord

The first two terms (L_recon + β·L_KL) form the "VAE loss" — together they
provide:
  • generative pressure (decoder forces slots to encode pixels), and
  • KL regularization (slot latents pushed toward N(0,I), which the paper
    argues prevents posterior collapse in data-scarce regimes).

This script trains the *exact same Slot-Attention architecture* (encoder →
SlotAttention → to_mu → concept heads) but with **β = 0, recon coefficient = 0,
and no reparameterization noise at training time**. The model degenerates to a
deterministic Slot-Attention concept extractor with NO generative bottleneck.

This isolates the contribution of the variational/generative terms from the
contribution of Slot Attention itself.

What gets dropped
-----------------
  ✗ L_recon  (Spatial Broadcast Decoder is REMOVED entirely — saves memory)
  ✗ L_KL     (β = 0)
  ✗ Reparameterization sampling at training time (z = mu directly, no noise)

What stays
----------
  ✓ Encoder + soft positional embedding
  ✓ SlotAttention module (3 iters, K=10 slots)
  ✓ to_mu projection (kept for checkpoint compatibility with eval script)
  ✓ Concept predictors (size, shape, color, material)
  ✓ Coord + presence predictors
  ✓ Hungarian matching loss (concept BCE + coord MSE + presence BCE)

Backbone choices
----------------
  cnn     — 5-layer CNN encoder (matches Vanilla CNN depth, 64×64 input)
  resnet  — ResNet50 (224×224 input, mean/std=0.5 to match SlotVAE convention)
  dino    — frozen DINOv2 ViT-S/14 patch tokens (224×224, ImageNet stats)

Usage
-----
  # Single experiment
  python TRAIN_SLOTVAE_NO_VAE_LOSS.py \
      --data_dir   /path/to/CLEVR/images/train \
      --scenes_file /path/to/CLEVR/scenes/CLEVR_train_scenes.json \
      --result_dir ./slotvae_NoVAE_results \
      --backbone cnn \
      --label_ratio 0.01 \
      --seed 42

  # All 15 experiments (3 backbones × 5 supervision levels)
  python TRAIN_SLOTVAE_NO_VAE_LOSS.py \
      --data_dir   /path/to/CLEVR/images/train \
      --scenes_file /path/to/CLEVR/scenes/CLEVR_train_scenes.json \
      --result_dir ./slotvae_NoVAE_results \
      --run_all_experiments

Checkpoint compatibility
------------------------
The output checkpoints are saved with the SAME key naming as the standard
SlotVAE training (slot_attention.*, to_mu.weight, concept_predictors.*,
coord_predictor.*, existence_predictor.*) so they can be loaded by the
existing compare_vanilla_vs_slotvae_clevr.py evaluator. To evaluate them,
point --slotvae_*_dir at the result_dir produced by this script.
"""

import os
import json
import math
import random
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split
from PIL import Image
from tqdm import tqdm
from scipy.optimize import linear_sum_assignment

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# =============================================================================
#  CONCEPT VOCABULARY  (identical to VANILLA_BASELINES_CLEVR.py and SlotVAE eval)
# =============================================================================

LATENT_PARTITIONS = {
    'size':     2,
    'shape':    3,
    'color':    8,
    'material': 2,
}

CONCEPT_MAP = {
    'size:small': 0,    'size:large': 1,
    'shape:cube': 2,    'shape:sphere': 3,    'shape:cylinder': 4,
    'color:red': 5,     'color:blue': 6,      'color:green': 7,
    'color:yellow': 8,  'color:purple': 9,    'color:cyan': 10,
    'color:brown': 11,  'color:gray': 12,
    'material:rubber': 13, 'material:metal': 14,
}
NUM_CONCEPTS = len(CONCEPT_MAP)

SUPERVISION_LEVELS = [0.01, 0.15, 0.25, 0.50, 0.75]
BACKBONE_TYPES     = ['cnn', 'resnet', 'dino']


# =============================================================================
#  REPRODUCIBILITY
# =============================================================================

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =============================================================================
#  DATASET — identical to VANILLA_BASELINES_CLEVR.py
# =============================================================================

class CLEVRDatasetWithLabels(torch.utils.data.Dataset):
    def __init__(self, img_dir, scenes_json, transform, max_objects, label_ratio=1.0):
        super().__init__()
        self.img_dir     = img_dir
        self.transform   = transform
        self.max_objects = max_objects

        with open(scenes_json, 'r') as f:
            self.scenes = json.load(f)['scenes']

        self.image_paths = [os.path.join(self.img_dir, s['image_filename']) for s in self.scenes]

        self.has_label = torch.zeros(len(self.scenes), dtype=torch.bool)
        n_labels = max(1, int(len(self.scenes) * label_ratio))
        label_idx = random.sample(range(len(self.scenes)), n_labels)
        self.has_label[label_idx] = True

    def __len__(self):
        return len(self.scenes)

    def _encode_object(self, obj):
        vec = torch.zeros(NUM_CONCEPTS)
        vec[CONCEPT_MAP[f"size:{obj['size']}"]]         = 1
        vec[CONCEPT_MAP[f"shape:{obj['shape']}"]]       = 1
        vec[CONCEPT_MAP[f"color:{obj['color']}"]]       = 1
        vec[CONCEPT_MAP[f"material:{obj['material']}"]] = 1
        return vec

    def __getitem__(self, idx):
        scene = self.scenes[idx]
        image = Image.open(self.image_paths[idx]).convert('RGB')
        img_w, img_h = image.size

        concepts     = torch.zeros(self.max_objects, NUM_CONCEPTS)
        coords       = torch.zeros(self.max_objects, 2)
        concept_mask = torch.zeros(self.max_objects, dtype=torch.bool)
        is_labeled   = self.has_label[idx]

        if is_labeled:
            objects = scene['objects']
            n = min(len(objects), self.max_objects)
            concept_mask[:n] = True
            for i in range(n):
                concepts[i] = self._encode_object(objects[i])
                px = objects[i]['pixel_coords']
                coords[i, 0] = (px[0] / img_w) * 2 - 1
                coords[i, 1] = (px[1] / img_h) * 2 - 1

        return self.transform(image), concepts, coords, concept_mask, is_labeled


def collate_fn(batch):
    images, concepts, coords, masks, flags = zip(*batch)
    return (torch.stack(images), torch.stack(concepts), torch.stack(coords),
            torch.stack(masks), torch.tensor(flags, dtype=torch.bool))


# =============================================================================
#  SLOT ATTENTION + SOFT POSITIONAL EMBEDDING
#  (mirrors SlotAttention class in compare_vanilla_vs_slotvae_clevr.py)
# =============================================================================

class SoftPositionEmbed(nn.Module):
    def __init__(self, hidden_size, resolution):
        super().__init__()
        self.embedding = nn.Parameter(torch.randn(1, hidden_size, *resolution))

    def forward(self, x):
        return x + self.embedding


class SlotAttention(nn.Module):
    """
    Standard Slot Attention (Locatello et al., 2020), 3-iter binding.
    Identical to the module loaded by the existing comparison evaluator.
    """
    def __init__(self, num_slots, dim, iters=3, eps=1e-8, hidden_dim=128):
        super().__init__()
        self.num_slots = num_slots
        self.iters     = iters
        self.eps       = eps
        self.dim       = dim
        self.slots_mu_init = nn.Parameter(torch.randn(1, num_slots, dim))
        self.gru = nn.GRUCell(dim, dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim), nn.ReLU(True), nn.Linear(hidden_dim, dim))
        self.norm_input         = nn.LayerNorm(dim)
        self.norm_slots_pre_gru = nn.LayerNorm(dim)

    def forward(self, inputs):
        b, n, d = inputs.shape
        slots   = self.slots_mu_init.expand(b, -1, -1)
        inputs  = self.norm_input(inputs)
        for _ in range(self.iters):
            prev  = slots
            dots  = torch.einsum('bkd,bnd->bkn', slots, inputs)
            attn  = F.softmax(dots, dim=1) + self.eps
            attn  = attn / attn.sum(dim=-1, keepdim=True)
            upd   = torch.einsum('bkn,bnd->bkd', attn, inputs)
            upd   = self.gru(upd.reshape(-1, d), prev.reshape(-1, d)).reshape(b, self.num_slots, d)
            slots = self.mlp(self.norm_slots_pre_gru(upd)) + upd
        return slots


# =============================================================================
#  SLOTVAE-NO-VAE MODEL
#  Architecture mirrors ConceptualMixtureVAE (eval script) but:
#    - decoder is REMOVED (no L_recon)
#    - to_logvar is removed (no reparameterization)
#    - to_mu is kept and used deterministically (z = mu, no noise)
# =============================================================================

class SlotAttnNoVAE(nn.Module):
    def __init__(self, num_slots: int = 10, backbone_type: str = 'cnn',
                 hidden_dim: int = 64, head_hidden: int = 64, sa_hidden: int = 128):
        super().__init__()
        self.num_slots     = num_slots
        self.hidden_dim    = hidden_dim
        self.head_hidden   = head_hidden
        self.backbone_type = backbone_type

        # ── Backbone-specific feature extractor ─────────────────────────────
        if backbone_type == 'dino':
            self.backbone = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
            for p in self.backbone.parameters():
                p.requires_grad = False
            self.input_proj        = nn.Linear(384, hidden_dim)
            self.enc_pos_embedding = SoftPositionEmbed(hidden_dim, (16, 16))

        elif backbone_type == 'resnet':
            resnet = models.resnet50(pretrained=True)
            self.backbone          = nn.Sequential(*list(resnet.children())[:-2])
            self.input_proj        = nn.Conv2d(2048, hidden_dim, kernel_size=1)
            self.enc_pos_embedding = SoftPositionEmbed(hidden_dim, (7, 7))

        else:  # cnn — 5-layer encoder, 64×64 input, output spatial 4×4
            # Layer-by-layer: 64 → 32 → 16 → 8 → 4 (one stride=1, four stride=2)
            self.encoder_net = nn.Sequential(
                nn.Conv2d(3,          hidden_dim, 5, 1, 2), nn.ReLU(True),
                nn.Conv2d(hidden_dim, hidden_dim, 5, 2, 2), nn.ReLU(True),
                nn.Conv2d(hidden_dim, hidden_dim, 5, 2, 2), nn.ReLU(True),
                nn.Conv2d(hidden_dim, hidden_dim, 5, 2, 2), nn.ReLU(True),
                nn.Conv2d(hidden_dim, hidden_dim, 5, 2, 2), nn.ReLU(True),
            )
            self.enc_pos_embedding = SoftPositionEmbed(hidden_dim, (4, 4))

        # ── Slot Attention ──────────────────────────────────────────────────
        self.slot_attention = SlotAttention(
            num_slots=num_slots, dim=hidden_dim, iters=3, hidden_dim=sa_hidden
        )

        # ── Deterministic latent projection (NO sampling, NO logvar) ────────
        # `to_mu` is kept so the resulting checkpoint is structurally
        # compatible with the existing eval pipeline. We do NOT instantiate
        # to_logvar or reparameterize at training time → no KL term either.
        self.to_mu = nn.Linear(hidden_dim, hidden_dim)

        # ── Prediction heads ────────────────────────────────────────────────
        hh = head_hidden
        self.concept_predictors = nn.ModuleDict({
            name: nn.Sequential(
                nn.Linear(hidden_dim, hh), nn.ReLU(True),
                nn.Linear(hh, dim)
            )
            for name, dim in LATENT_PARTITIONS.items()
        })
        self.coord_predictor = nn.Sequential(
            nn.Linear(hidden_dim, hh), nn.ReLU(True),
            nn.Linear(hh, 2), nn.Tanh()
        )
        self.existence_predictor = nn.Sequential(
            nn.Linear(hidden_dim, hh), nn.ReLU(True),
            nn.Linear(hh, 1)
        )

    def _extract_tokens(self, x):
        """Returns flattened spatial tokens [B, N, hidden_dim]."""
        if self.backbone_type == 'dino':
            with torch.no_grad():
                feats = self.backbone.forward_features(x)['x_norm_patchtokens']
            x_proj   = self.input_proj(feats)              # [B, N, hidden]
            b, n, c  = x_proj.shape
            h = w    = int(math.sqrt(n))
            x_map    = x_proj.transpose(1, 2).reshape(b, c, h, w)
        elif self.backbone_type == 'resnet':
            x_map    = self.input_proj(self.backbone(x))   # [B, hidden, 7, 7]
        else:
            x_map    = self.encoder_net(x)                 # [B, hidden, 4, 4]

        x_pos    = self.enc_pos_embedding(x_map)
        x_flat   = x_pos.flatten(2).permute(0, 2, 1)       # [B, N, hidden]
        return x_flat

    def forward(self, x):
        x_flat = self._extract_tokens(x)
        slots  = self.slot_attention(x_flat)               # [B, K, hidden]
        mu     = self.to_mu(slots)                         # deterministic — no noise

        concept_outputs = {
            name: pred(mu) for name, pred in self.concept_predictors.items()
        }

        return {
            'slots':                slots,
            'mu':                   mu,
            'pred_logits':          concept_outputs,
            'pred_coords':          self.coord_predictor(mu),
            'pred_presence_logits': self.existence_predictor(mu).squeeze(-1),
        }


def build_no_vae_model(backbone_type: str, num_slots: int = 10,
                       hidden_dim: int = 64) -> nn.Module:
    if backbone_type not in BACKBONE_TYPES:
        raise ValueError(f"Unknown backbone: {backbone_type}")
    return SlotAttnNoVAE(num_slots=num_slots, backbone_type=backbone_type,
                         hidden_dim=hidden_dim)


# =============================================================================
#  HUNGARIAN MATCHING LOSS  (identical to VANILLA_BASELINES_CLEVR.py)
# =============================================================================

def hungarian_matching_loss(pred_logits_dict, targets, concept_mask,
                            pred_coords, true_coords, pred_presence_logits):
    """
    Per-batch Hungarian alignment of K predicted slots to up to M GT objects,
    then BCE on concepts + MSE on coords + BCE on presence.
    """
    b, k, _ = pred_logits_dict['size'].shape
    m       = targets.shape[1]

    if b == 0:
        zero = pred_coords.sum() * 0.0
        return zero, zero, zero

    with torch.no_grad():
        def _bce_cost(logits, target_slice):
            return F.binary_cross_entropy_with_logits(
                logits.unsqueeze(2).expand(-1, -1, m, -1),
                target_slice.float().unsqueeze(1).expand(-1, k, -1, -1),
                reduction='none'
            ).sum(dim=-1)

        cost = (
            _bce_cost(pred_logits_dict['size'],     targets[..., 0:2])
          + _bce_cost(pred_logits_dict['shape'],    targets[..., 2:5])
          + _bce_cost(pred_logits_dict['color'],    targets[..., 5:13])
          + _bce_cost(pred_logits_dict['material'], targets[..., 13:15])
          + torch.cdist(pred_coords, true_coords, p=2)
        )

    concept_loss = coord_loss = presence_loss = 0.0
    for i in range(b):
        n_real      = int(concept_mask[i].sum().item())
        pres_target = torch.zeros(k, device=targets.device)

        if n_real > 0:
            row_ind, col_ind = linear_sum_assignment(cost[i, :, :n_real].cpu().numpy())
            pres_target[row_ind] = 1.0

            concept_loss += (
                F.binary_cross_entropy_with_logits(pred_logits_dict['size'][i][row_ind],     targets[i][col_ind, 0:2].float())
              + F.binary_cross_entropy_with_logits(pred_logits_dict['shape'][i][row_ind],    targets[i][col_ind, 2:5].float())
              + F.binary_cross_entropy_with_logits(pred_logits_dict['color'][i][row_ind],    targets[i][col_ind, 5:13].float())
              + F.binary_cross_entropy_with_logits(pred_logits_dict['material'][i][row_ind], targets[i][col_ind, 13:15].float())
            )
            coord_loss += F.mse_loss(pred_coords[i][row_ind], true_coords[i][col_ind])

        presence_loss += F.binary_cross_entropy_with_logits(pred_presence_logits[i], pres_target)

    return concept_loss / b, coord_loss / b, presence_loss / b


def no_vae_loss(out, concepts, coords, concept_mask, is_labeled,
                delta=10.0, gamma=5.0, lambda_coord=5.0):
    """
    Total training objective. Note: explicitly NO L_recon, NO L_KL.
    Equation (vs. paper Eq. 3):
        L_tot = δ·L_attribute + γ·L_presence + λ·L_coord
              (β = 0, recon coefficient = 0)
    """
    labeled = is_labeled.bool()
    dummy   = sum(p.sum() * 0 for p in
                  [out['pred_logits']['size'], out['pred_coords'], out['pred_presence_logits']])
    concept_loss = coord_loss = presence_loss = dummy * 0.0

    if labeled.sum() > 0:
        sliced = {k: v[labeled] for k, v in out['pred_logits'].items()}
        concept_loss, coord_loss, presence_loss = hungarian_matching_loss(
            sliced, concepts[labeled], concept_mask[labeled],
            out['pred_coords'][labeled], coords[labeled],
            out['pred_presence_logits'][labeled]
        )

    total = delta * concept_loss + lambda_coord * coord_loss + gamma * presence_loss

    return total, {
        'total':    total.item(),
        'concept':  concept_loss.item() if torch.is_tensor(concept_loss) else float(concept_loss),
        'coord':    coord_loss.item()   if torch.is_tensor(coord_loss)   else float(coord_loss),
        'presence': presence_loss.item() if torch.is_tensor(presence_loss) else float(presence_loss),
    }


# =============================================================================
#  EVALUATION  (identical conventions to VANILLA_BASELINES_CLEVR.py)
# =============================================================================

@torch.no_grad()
def get_matched_predictions(model, dataloader, device):
    model.eval()
    matched_preds  = {k: [] for k in LATENT_PARTITIONS}
    matched_labels = []
    pred_coords_l, true_coords_l = [], []

    for images, concepts, coords, concept_mask, is_labeled in dataloader:
        images, concepts, coords, concept_mask, is_labeled = (
            t.to(device) for t in (images, concepts, coords, concept_mask, is_labeled)
        )
        labeled_idx = is_labeled.bool()
        if labeled_idx.sum() == 0:
            continue

        out         = model(images[labeled_idx])
        gt_concepts = concepts[labeled_idx]
        gt_coords   = coords[labeled_idx]
        gt_mask     = concept_mask[labeled_idx]
        B           = labeled_idx.sum().item()

        for i in range(B):
            n_real = int(gt_mask[i].sum().item())
            if n_real == 0:
                continue
            dists  = torch.cdist(
                out['pred_coords'][i].unsqueeze(0),
                gt_coords[i, :n_real].unsqueeze(0)
            ).squeeze(0)
            row_ind, col_ind = linear_sum_assignment(dists.cpu().numpy())

            pred_coords_l.append(out['pred_coords'][i, row_ind])
            true_coords_l.append(gt_coords[i, col_ind])
            matched_labels.append(gt_concepts[i, col_ind])
            for name in LATENT_PARTITIONS:
                matched_preds[name].append(out['pred_logits'][name][i, row_ind])

    if not matched_labels:
        return None
    return {
        'pred_logits':    {k: torch.cat(v, dim=0).cpu() for k, v in matched_preds.items()},
        'matched_labels': torch.cat(matched_labels, dim=0).cpu(),
        'pred_coords':    torch.cat(pred_coords_l,  dim=0).cpu(),
        'true_coords':    torch.cat(true_coords_l,  dim=0).cpu(),
    }


def compute_accuracies(matched):
    p = matched['pred_logits']
    l = matched['matched_labels']
    acc = {
        'size':     (p['size'].argmax(-1)     == l[:, 0:2].argmax(-1)).float().mean().item(),
        'shape':    (p['shape'].argmax(-1)    == l[:, 2:5].argmax(-1)).float().mean().item(),
        'color':    (p['color'].argmax(-1)    == l[:, 5:13].argmax(-1)).float().mean().item(),
        'material': (p['material'].argmax(-1) == l[:, 13:15].argmax(-1)).float().mean().item(),
    }
    coord_mae = F.l1_loss(matched['pred_coords'], matched['true_coords']).item()
    return acc, coord_mae


# =============================================================================
#  TRAINING LOOP
# =============================================================================

def run_experiment(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    label_pct = int(args.label_ratio * 100)
    run_id    = f"SlotNoVAE_{args.backbone.upper()}_label_{label_pct:02d}pct_{random.randint(1000, 9999)}"
    log_dir   = os.path.join(args.result_dir, run_id)
    os.makedirs(log_dir, exist_ok=True)
    print(f"\n{'='*70}")
    print(f"  Experiment : {run_id}")
    print(f"  Device     : {device}")
    print(f"  Backbone   : {args.backbone}")
    print(f"  Label ratio: {args.label_ratio} ({label_pct}%)")
    print(f"  Loss       : δ·L_attribute + γ·L_presence + λ·L_coord  (NO KL, NO recon)")
    print(f"  Log dir    : {log_dir}")
    print(f"{'='*70}\n")

    hp = {
        'num_epochs':   args.num_epochs,
        'image_size':   (64, 64),
        'batch_size':   64,
        'lr':           4e-4,
        'num_slots':    10,
        'hidden_dim':   64,
        'delta':        10.0,
        'gamma':        5.0,
        'lambda_coord': 5.0,
        'max_objects':  10,
        'eval_freq':    args.eval_freq,
    }
    if args.backbone in ('dino', 'resnet'):
        hp['image_size'] = (224, 224)

    # ── Transforms ─────────────────────────────────────────────────────────
    # Match the normalization conventions used by the existing comparison
    # evaluator so checkpoints from this script can be evaluated directly.
    #   CNN          → mean/std = 0.5
    #   ResNet       → mean/std = 0.5  (matches SLOT_VAE_DINOV2.py convention)
    #   DINOv2       → ImageNet stats, BICUBIC resize
    if args.backbone == 'dino':
        transform = transforms.Compose([
            transforms.Resize(hp['image_size'], interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
    else:
        transform = transforms.Compose([
            transforms.Resize(hp['image_size']),
            transforms.ToTensor(),
            transforms.Normalize([0.5]*3, [0.5]*3),
        ])

    full_dataset = CLEVRDatasetWithLabels(
        args.data_dir, args.scenes_file, transform,
        max_objects=hp['max_objects'], label_ratio=args.label_ratio,
    )
    train_size = int(0.9 * len(full_dataset))
    val_size   = len(full_dataset) - train_size
    train_ds, val_ds = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, hp['batch_size'], shuffle=True,
                              num_workers=8, pin_memory=True,
                              collate_fn=collate_fn, drop_last=True)
    val_loader   = DataLoader(val_ds,   hp['batch_size'], shuffle=False,
                              num_workers=8, pin_memory=True, collate_fn=collate_fn)

    # ── Model & Optimizer ──────────────────────────────────────────────────
    model = build_no_vae_model(args.backbone, num_slots=hp['num_slots'],
                               hidden_dim=hp['hidden_dim']).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable parameters: {n_params:,}\n")
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=hp['lr']
    )

    loss_keys   = ['total', 'concept', 'coord', 'presence']
    history     = {k: [] for k in loss_keys + [f'val_{k}' for k in loss_keys]}
    acc_history = {c: [] for c in ['size', 'shape', 'color', 'material']}

    # ── Training ───────────────────────────────────────────────────────────
    for epoch in range(hp['num_epochs']):
        model.train()
        ep_losses = {k: [] for k in loss_keys}

        # Same warm-up convention as Vanilla baseline: first 5 epochs without
        # concept supervision, so the slot attention can settle on a useful
        # decomposition before being pushed by labels.
        warmup    = epoch < 5
        eff_delta = 0.0 if warmup else hp['delta']
        eff_gamma = 0.0 if warmup else hp['gamma']

        pbar = tqdm(train_loader,
                    desc=f"[{run_id}] Epoch {epoch+1:03d}/{hp['num_epochs']} "
                         f"{'(warmup)' if warmup else ''}")

        for images, concepts, coords, concept_mask, is_labeled in pbar:
            images, concepts, coords, concept_mask, is_labeled = (
                t.to(device) for t in (images, concepts, coords, concept_mask, is_labeled)
            )
            optimizer.zero_grad()
            out = model(images)
            loss, comp = no_vae_loss(out, concepts, coords, concept_mask, is_labeled,
                                     delta=eff_delta, gamma=eff_gamma,
                                     lambda_coord=hp['lambda_coord'])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            for k in loss_keys:
                ep_losses[k].append(comp[k])
            pbar.set_postfix({k: f"{comp[k]:.3f}" for k in loss_keys})

        for k in loss_keys:
            history[k].append(float(np.mean(ep_losses[k])))

        # Validation
        model.eval()
        val_losses = {k: [] for k in loss_keys}
        with torch.no_grad():
            for images, concepts, coords, concept_mask, is_labeled in val_loader:
                images, concepts, coords, concept_mask, is_labeled = (
                    t.to(device) for t in (images, concepts, coords, concept_mask, is_labeled)
                )
                out = model(images)
                _, comp = no_vae_loss(out, concepts, coords, concept_mask, is_labeled,
                                      delta=eff_delta, gamma=eff_gamma,
                                      lambda_coord=hp['lambda_coord'])
                for k in loss_keys:
                    val_losses[k].append(comp[k])
        for k in loss_keys:
            history[f'val_{k}'].append(float(np.mean(val_losses[k])))

        print(f"  → Epoch {epoch+1:03d} | "
              f"train_total={history['total'][-1]:.4f} | "
              f"val_total={history['val_total'][-1]:.4f} | "
              f"concept={history['concept'][-1]:.4f} | "
              f"coord={history['coord'][-1]:.4f}")

        # Periodic full evaluation + checkpoint
        if (epoch + 1) % hp['eval_freq'] == 0 or epoch == hp['num_epochs'] - 1:
            matched = get_matched_predictions(model, val_loader, device)
            if matched is not None:
                acc, mae = compute_accuracies(matched)
                for c in acc_history:
                    acc_history[c].append(acc[c])
                print(f"  Accuracies : {acc}")
                print(f"  Coord MAE  : {mae:.4f}")

                metrics_path = os.path.join(log_dir, 'validation_metrics.json')
                try:
                    data = json.load(open(metrics_path))
                except (FileNotFoundError, json.JSONDecodeError):
                    data = []
                data.append({
                    'epoch':              epoch + 1,
                    'concept_accuracies': {k: round(v, 4) for k, v in acc.items()},
                    'coordinate_mae':     round(mae, 4),
                })
                json.dump(data, open(metrics_path, 'w'), indent=4)

            torch.save({
                'epoch':       epoch + 1,
                'model_state': model.state_dict(),
                'optimizer':   optimizer.state_dict(),
                'history':     history,
                'acc_history': acc_history,
                'hp':          hp,
                'ablation':    'NO_VAE_LOSS',  # tag for downstream tools
            }, os.path.join(log_dir, f'checkpoint_epoch_{epoch+1:03d}.pth'))

            _plot_curves(history, acc_history, log_dir, run_id)

    # ── Final summary ──────────────────────────────────────────────────────
    final = get_matched_predictions(model, val_loader, device)
    summary = {}
    if final is not None:
        acc, mae = compute_accuracies(final)
        summary = {'accuracies': acc, 'coord_mae': mae}
        print(f"\n{'='*70}")
        print(f"  FINAL — {run_id}")
        print(f"  Accuracies : {acc}")
        print(f"  Coord MAE  : {mae:.4f}")
        print(f"{'='*70}\n")

    json.dump({'run_id': run_id, 'hp': hp, 'ablation': 'NO_VAE_LOSS', **summary},
              open(os.path.join(log_dir, 'final_summary.json'), 'w'), indent=4)
    return summary


def _plot_curves(history, acc_history, log_dir, run_id):
    """Loss curves + accuracy curves (compact two-panel figure)."""
    fig, axs = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    fig.suptitle(f'{run_id}  (No KL, No Recon)', fontsize=12)

    ax = axs[0]
    epochs = range(1, len(history['total']) + 1)
    for k, lab in [('total', 'Total'), ('concept', 'Concept'),
                   ('coord', 'Coord'), ('presence', 'Presence')]:
        ax.plot(epochs, history[k],         label=f'train {lab}')
        ax.plot(epochs, history[f'val_{k}'], '--', label=f'val {lab}')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Loss')
    ax.legend(fontsize=7, ncol=2); ax.grid(alpha=0.3)
    ax.set_title('Losses')

    ax = axs[1]
    for c, vals in acc_history.items():
        if vals:
            ax.plot(range(1, len(vals) + 1), vals, marker='o', label=c)
    ax.set_xlabel('Eval point'); ax.set_ylabel('Accuracy')
    ax.set_ylim(0, 1.05); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    ax.set_title('Concept accuracy on val')

    plt.savefig(os.path.join(log_dir, 'training_curves.png'), dpi=120)
    plt.close()


# =============================================================================
#  BATCH RUNNER — all 15 experiments
# =============================================================================

def run_all_experiments(args):
    results = []
    for backbone in BACKBONE_TYPES:
        for ratio in SUPERVISION_LEVELS:
            print(f"\n{'#'*70}")
            print(f"#  BACKBONE={backbone.upper()}  |  LABEL_RATIO={ratio:.2f} ({int(ratio*100)}%)")
            print(f"#  Ablation: SlotVAE WITHOUT VAE loss")
            print(f"{'#'*70}")
            set_seed(args.seed)
            args.backbone    = backbone
            args.label_ratio = ratio
            summary = run_experiment(args)
            summary['backbone']    = backbone
            summary['label_ratio'] = ratio
            results.append(summary)

    rows = []
    for r in results:
        row = {'backbone': r.get('backbone', ''), 'label_ratio': r.get('label_ratio', '')}
        if 'accuracies' in r:
            row.update(r['accuracies'])
        row['coord_mae'] = r.get('coord_mae', float('nan'))
        rows.append(row)
    df = pd.DataFrame(rows)
    csv_path = os.path.join(args.result_dir, 'NO_VAE_all_experiments_summary.csv')
    df.to_csv(csv_path, index=False)
    print(f"\n  Consolidated results saved to: {csv_path}")
    print(df.to_string(index=False))


# =============================================================================
#  ENTRY POINT
# =============================================================================

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='SlotVAE ablation: train Slot-Attention concept model WITHOUT the VAE loss.'
    )
    parser.add_argument('--data_dir',    type=str, required=True,
                        help='CLEVR images directory (e.g. .../images/train)')
    parser.add_argument('--scenes_file', type=str, required=True,
                        help='CLEVR scenes JSON (e.g. .../CLEVR_train_scenes.json)')
    parser.add_argument('--result_dir',  type=str, required=True,
                        help='Output directory for checkpoints and figures')
    parser.add_argument('--backbone',    type=str, default='cnn',
                        choices=BACKBONE_TYPES,
                        help='Backbone (ignored if --run_all_experiments)')
    parser.add_argument('--label_ratio', type=float, default=0.01,
                        help='Fraction of labeled data (e.g. 0.01 = 1%%)')
    parser.add_argument('--num_epochs',  type=int,   default=100)
    parser.add_argument('--eval_freq',   type=int,   default=5)
    parser.add_argument('--seed',        type=int,   default=42)
    parser.add_argument('--run_all_experiments', action='store_true',
                        help='Run all 15 experiments (3 backbones × 5 supervision levels)')

    args = parser.parse_args()
    os.makedirs(args.result_dir, exist_ok=True)

    if args.run_all_experiments:
        run_all_experiments(args)
    else:
        set_seed(args.seed)
        run_experiment(args)