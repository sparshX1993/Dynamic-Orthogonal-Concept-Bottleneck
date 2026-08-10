"""
TRAIN_VANILLA_PLUS_SLOTATTENTION.py
====================================
Companion ablation to VANILLA_BASELINES_CLEVR.py.

This script trains the EXACT same set of vanilla backbones (CNN, ResNet50,
DINOv2) but inserts a Slot Attention module between the backbone's spatial
features and the per-slot concept heads. Everything else — concept vocabulary,
weak-supervision scheme, Hungarian matching loss, hyperparameters, evaluation
protocol — is left identical so this run can be compared apples-to-apples
against the vanilla baseline.

Why
---
The current paper compares:
  Vanilla       : encoder → GAP → split into K slot heads
  SlotVAE       : encoder → SlotAttention → mu/logvar (KL) → concept heads + recon

That comparison conflates two effects:
  (a) the structural prior of Slot Attention (one-slot-per-object binding)
  (b) the variational/generative regularization (KL + reconstruction)

This script gives you the missing intermediate model:
  Vanilla+SA   : encoder → SlotAttention → concept heads
                 (no VAE bottleneck, no reconstruction)

Together with VANILLA_BASELINES_CLEVR.py and the SlotVAE training, this lets
you decompose the gain you report in the paper:
  Δ from slot attention alone  =  (Vanilla+SA)  −  Vanilla
  Δ from VAE on top of slots   =  SlotVAE       −  (Vanilla+SA)

Architecture details
--------------------
We deliberately KEEP the structure of VANILLA_BASELINES_CLEVR.py so the diff
is minimal:
  - Same encoders (CNN-5layer / pretrained ResNet50 / frozen DINOv2 ViT-S/14)
  - Same VanillaConceptHead module per-slot
  - Same training loss (Hungarian + concept BCE + coord MSE + presence BCE)
  - Same warm-up (5 epochs without concept supervision)

The only change is HOW the K slot vectors are produced:
  Vanilla        : GAP → flat → Linear(hidden, K*slot_dim) → reshape  (no attention)
  Vanilla+SA     : preserve spatial features → SoftPosEmbed → SlotAttention → K slots

Usage
-----
  # Single experiment
  python TRAIN_VANILLA_PLUS_SLOTATTENTION.py \
      --data_dir   /path/to/CLEVR/images/train \
      --scenes_file /path/to/CLEVR/scenes/CLEVR_train_scenes.json \
      --result_dir ./vanilla_plus_SA_results \
      --backbone cnn --label_ratio 0.01

  # All 15 experiments
  python TRAIN_VANILLA_PLUS_SLOTATTENTION.py \
      --data_dir   /path/to/CLEVR/images/train \
      --scenes_file /path/to/CLEVR/scenes/CLEVR_train_scenes.json \
      --result_dir ./vanilla_plus_SA_results \
      --run_all_experiments

Checkpoint compatibility
------------------------
Checkpoints are saved with the SAME folder naming convention as the existing
vanilla baselines (VanillaSA<BACKBONE>_label_<pct>pct_<seed>/) so they are
discoverable by the existing comparison evaluator with a small additional
patch — see the bottom of this docstring for the one-line change to
compare_vanilla_vs_slotvae_clevr.py:find_vanilla_checkpoint if you want to
plot Vanilla+SA alongside Vanilla and SlotVAE.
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
#  CONCEPT VOCABULARY  (identical to VANILLA_BASELINES_CLEVR.py)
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
#  DATASET — verbatim from VANILLA_BASELINES_CLEVR.py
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
#  SLOT ATTENTION + SOFT POSITIONAL EMBEDDING  (verbatim from SlotVAE script)
# =============================================================================

class SoftPositionEmbed(nn.Module):
    def __init__(self, hidden_size, resolution):
        super().__init__()
        self.embedding = nn.Parameter(torch.randn(1, hidden_size, *resolution))

    def forward(self, x):
        return x + self.embedding


class SlotAttention(nn.Module):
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
#  CONCEPT HEAD  (verbatim from VANILLA_BASELINES_CLEVR.py)
# =============================================================================

class VanillaConceptHead(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128):
        super().__init__()
        self.concept_heads = nn.ModuleDict({
            name: nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(),
                                nn.Linear(hidden, dim))
            for name, dim in LATENT_PARTITIONS.items()
        })
        self.coord_head = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, 2), nn.Tanh())
        self.presence_head = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x):
        return (
            {name: head(x) for name, head in self.concept_heads.items()},
            self.coord_head(x),
            self.presence_head(x).squeeze(-1),
        )


# =============================================================================
#  VANILLA + SLOT ATTENTION MODELS
#  Each model = vanilla backbone + soft pos embed + slot attention + per-slot heads
# =============================================================================

class _SlotAttnHeadMixin:
    """Shared logic for collecting per-slot predictions across the K slots."""
    def _collect(self, slots, num_slots):
        all_concept = {name: [] for name in LATENT_PARTITIONS}
        all_coords, all_pres = [], []
        for k in range(num_slots):
            c, co, p = self.slot_heads[k](slots[:, k])
            for n in LATENT_PARTITIONS:
                all_concept[n].append(c[n])
            all_coords.append(co); all_pres.append(p)
        return {
            'slots':                slots,
            'pred_logits':          {n: torch.stack(v, 1) for n, v in all_concept.items()},
            'pred_coords':          torch.stack(all_coords, 1),
            'pred_presence_logits': torch.stack(all_pres,   1),
        }


class VanillaCNN_SA(nn.Module, _SlotAttnHeadMixin):
    """
    5-layer CNN encoder (matches VanillaCNN depth) → spatial tokens →
    SoftPositionEmbed → SlotAttention → K slot heads.

    Key difference vs VanillaCNN: the AdaptiveAvgPool2d is REMOVED so the
    spatial structure is preserved for SlotAttention to bind objects.
    """
    def __init__(self, num_slots: int = 10, hidden_dim: int = 128, slot_dim: int = 128,
                 sa_hidden: int = 128):
        super().__init__()
        self.num_slots = num_slots
        self.slot_dim  = slot_dim

        # Same conv stack as VanillaCNN, WITHOUT the GAP at the end.
        # Input 64×64 → after one stride-1 + four stride-2 convs → 4×4.
        self.encoder = nn.Sequential(
            nn.Conv2d(3,          hidden_dim, 5, 1, 2), nn.ReLU(True),
            nn.Conv2d(hidden_dim, hidden_dim, 5, 2, 2), nn.ReLU(True),
            nn.Conv2d(hidden_dim, hidden_dim, 5, 2, 2), nn.ReLU(True),
            nn.Conv2d(hidden_dim, hidden_dim, 5, 2, 2), nn.ReLU(True),
            nn.Conv2d(hidden_dim, hidden_dim, 5, 2, 2), nn.ReLU(True),
        )
        self.enc_pos_embedding = SoftPositionEmbed(hidden_dim, (4, 4))

        # Project encoder channels (hidden_dim) onto slot_dim if they differ.
        self.proj = (nn.Linear(hidden_dim, slot_dim) if hidden_dim != slot_dim
                     else nn.Identity())

        self.slot_attention = SlotAttention(num_slots, slot_dim, iters=3, hidden_dim=sa_hidden)
        self.slot_heads = nn.ModuleList([
            VanillaConceptHead(slot_dim) for _ in range(num_slots)
        ])
        self.latent_dim = slot_dim

    def forward(self, x):
        feat   = self.encoder(x)                      # [B, H, 4, 4]
        feat   = self.enc_pos_embedding(feat)
        tokens = feat.flatten(2).permute(0, 2, 1)     # [B, 16, H]
        tokens = self.proj(tokens)
        slots  = self.slot_attention(tokens)          # [B, K, slot_dim]
        return self._collect(slots, self.num_slots)


class VanillaResNet_SA(nn.Module, _SlotAttnHeadMixin):
    """
    Pretrained ResNet50 → 1×1 conv to project 2048→slot_dim → SoftPosEmbed →
    SlotAttention → K slot heads.

    The ResNet body is kept fine-tunable (matching VanillaResNet default).
    """
    def __init__(self, num_slots: int = 10, slot_dim: int = 128,
                 sa_hidden: int = 128, freeze_backbone: bool = False):
        super().__init__()
        self.num_slots = num_slots
        self.slot_dim  = slot_dim

        resnet = models.resnet50(pretrained=True)
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])  # → [B, 2048, 7, 7]
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        self.input_proj        = nn.Conv2d(2048, slot_dim, kernel_size=1)
        self.enc_pos_embedding = SoftPositionEmbed(slot_dim, (7, 7))
        self.slot_attention    = SlotAttention(num_slots, slot_dim, iters=3, hidden_dim=sa_hidden)
        self.slot_heads        = nn.ModuleList([
            VanillaConceptHead(slot_dim) for _ in range(num_slots)
        ])
        self.latent_dim = slot_dim

    def forward(self, x):
        feat   = self.input_proj(self.backbone(x))    # [B, slot_dim, 7, 7]
        feat   = self.enc_pos_embedding(feat)
        tokens = feat.flatten(2).permute(0, 2, 1)     # [B, 49, slot_dim]
        slots  = self.slot_attention(tokens)
        return self._collect(slots, self.num_slots)


class VanillaDINO_SA(nn.Module, _SlotAttnHeadMixin):
    """
    Frozen DINOv2 ViT-S/14 patch tokens (256 × 384 for 224×224 input) →
    Linear projection → SoftPosEmbed (16×16) → SlotAttention → K slot heads.

    Uses patch tokens (NOT the CLS token) so SlotAttention has spatial
    structure to work with. This is the key architectural step the original
    VanillaDINO is missing.
    """
    def __init__(self, num_slots: int = 10, slot_dim: int = 128,
                 sa_hidden: int = 128, version: str = 'dinov2_vits14'):
        super().__init__()
        self.num_slots = num_slots
        self.slot_dim  = slot_dim

        print(f"Loading DINOv2 ({version}) — freezing backbone weights...")
        self.dino = torch.hub.load('facebookresearch/dinov2', version)
        for p in self.dino.parameters():
            p.requires_grad = False

        dino_dim = 384 if 'vits' in version else 768
        self.input_proj        = nn.Linear(dino_dim, slot_dim)
        self.enc_pos_embedding = SoftPositionEmbed(slot_dim, (16, 16))
        self.slot_attention    = SlotAttention(num_slots, slot_dim, iters=3, hidden_dim=sa_hidden)
        self.slot_heads        = nn.ModuleList([
            VanillaConceptHead(slot_dim) for _ in range(num_slots)
        ])
        self.latent_dim = slot_dim

    def forward(self, x):
        with torch.no_grad():
            feats = self.dino.forward_features(x)['x_norm_patchtokens']  # [B, 256, 384]
        x_proj  = self.input_proj(feats)             # [B, 256, slot_dim]
        b, n, c = x_proj.shape
        h = w   = int(math.sqrt(n))
        x_map   = x_proj.transpose(1, 2).reshape(b, c, h, w)
        x_map   = self.enc_pos_embedding(x_map)
        tokens  = x_map.flatten(2).permute(0, 2, 1)
        slots   = self.slot_attention(tokens)
        return self._collect(slots, self.num_slots)


def build_vanilla_sa_model(backbone_type: str, num_slots: int = 10) -> nn.Module:
    if backbone_type == 'cnn':
        return VanillaCNN_SA(num_slots=num_slots)
    if backbone_type == 'resnet':
        return VanillaResNet_SA(num_slots=num_slots)
    if backbone_type == 'dino':
        return VanillaDINO_SA(num_slots=num_slots)
    raise ValueError(f"Unknown backbone: {backbone_type}")


# =============================================================================
#  HUNGARIAN MATCHING LOSS  (verbatim from VANILLA_BASELINES_CLEVR.py)
# =============================================================================

def hungarian_matching_loss(pred_logits_dict, targets, concept_mask,
                            pred_coords, true_coords, pred_presence_logits):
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


def vanilla_sa_loss(out, concepts, coords, concept_mask, is_labeled,
                    delta=10.0, gamma=5.0, lambda_coord=5.0):
    """
    Same total objective as VANILLA_BASELINES_CLEVR.py:
        L_tot = δ·L_attribute + γ·L_presence + λ·L_coord
    No KL, no reconstruction — only the supervised concept terms (under
    Hungarian matching) plus coord and presence.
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
        out = model(images[labeled_idx])
        gt_concepts = concepts[labeled_idx]
        gt_coords   = coords[labeled_idx]
        gt_mask     = concept_mask[labeled_idx]
        B           = labeled_idx.sum().item()
        for i in range(B):
            n_real = int(gt_mask[i].sum().item())
            if n_real == 0:
                continue
            dists = torch.cdist(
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
    # Folder naming: VanillaSA<BACKBONE>_label_<pct>pct_<seed>
    # Distinct from VanillaCNN_/VanillaRESNET_/VanillaDINO_ used by the original
    # vanilla baselines so both sets can live in the same vanilla_dir.
    bk_tag    = {'cnn': 'CNN', 'resnet': 'RESNET', 'dino': 'DINO'}[args.backbone]
    run_id    = f"VanillaSA{bk_tag}_label_{label_pct:02d}pct_{random.randint(1000, 9999)}"
    log_dir   = os.path.join(args.result_dir, run_id)
    os.makedirs(log_dir, exist_ok=True)

    print(f"\n{'='*70}")
    print(f"  Experiment : {run_id}")
    print(f"  Device     : {device}")
    print(f"  Backbone   : {args.backbone}  (Vanilla architecture + Slot Attention)")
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
        'delta':        10.0,
        'gamma':        5.0,
        'lambda_coord': 5.0,
        'max_objects':  10,
        'eval_freq':    args.eval_freq,
    }
    if args.backbone in ('dino', 'resnet'):
        hp['image_size'] = (224, 224)
        print(f"  → Using 224×224 input for {args.backbone}")

    # Match VANILLA_BASELINES_CLEVR.py normalization (mean/std=0.5 across all
    # backbones) so the resulting checkpoints are evaluated under the same
    # transform pipeline as the existing vanilla baselines.
    transform = transforms.Compose([
        transforms.Resize(hp['image_size']),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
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

    # ── Model ─────────────────────────────────────────────────────────────
    model = build_vanilla_sa_model(args.backbone, num_slots=hp['num_slots']).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable parameters: {n_params:,}\n")
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=hp['lr']
    )

    loss_keys   = ['total', 'concept', 'coord', 'presence']
    history     = {k: [] for k in loss_keys + [f'val_{k}' for k in loss_keys]}
    acc_history = {c: [] for c in ['size', 'shape', 'color', 'material']}

    # ── Training (5-epoch warm-up, identical to VANILLA_BASELINES_CLEVR.py) ──
    for epoch in range(hp['num_epochs']):
        model.train()
        ep_losses = {k: [] for k in loss_keys}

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
            loss, comp = vanilla_sa_loss(out, concepts, coords, concept_mask, is_labeled,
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
                _, comp = vanilla_sa_loss(out, concepts, coords, concept_mask, is_labeled,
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
                'ablation':    'VANILLA_PLUS_SLOT_ATTENTION',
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
    json.dump({'run_id': run_id, 'hp': hp, 'ablation': 'VANILLA_PLUS_SLOT_ATTENTION', **summary},
              open(os.path.join(log_dir, 'final_summary.json'), 'w'), indent=4)
    return summary


def _plot_curves(history, acc_history, log_dir, run_id):
    fig, axs = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    fig.suptitle(f'{run_id}  (Vanilla + Slot Attention, no VAE)', fontsize=12)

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
#  BATCH RUNNER
# =============================================================================

def run_all_experiments(args):
    results = []
    for backbone in BACKBONE_TYPES:
        for ratio in SUPERVISION_LEVELS:
            print(f"\n{'#'*70}")
            print(f"#  BACKBONE={backbone.upper()}  |  LABEL_RATIO={ratio:.2f} ({int(ratio*100)}%)")
            print(f"#  Ablation: Vanilla + Slot Attention (no VAE)")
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
    csv_path = os.path.join(args.result_dir, 'VanillaSA_all_experiments_summary.csv')
    df.to_csv(csv_path, index=False)
    print(f"\n  Consolidated results saved to: {csv_path}")
    print(df.to_string(index=False))


# =============================================================================
#  ENTRY POINT
# =============================================================================

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Vanilla baselines + Slot Attention (no VAE) — companion ablation '
                    'to VANILLA_BASELINES_CLEVR.py.'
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