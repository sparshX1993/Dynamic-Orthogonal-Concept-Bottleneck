"""
==============================================================================
 dynamic_abstract.py  --  FULLY SELF-CONTAINED (no local imports)
==============================================================================
 Merges OCB_SLOT_VAE (base), OCB_SLOT_VAE_V2 fixes, and DynamicOCB into
 one file, eliminating the circular import error.

 KEY CHANGES (v3 — 4-Phase Color Strategy):
 ───────────────────────────────────────────
 • 4-Phase training schedule targeting better color accuracy at 1% supervision
     Phase 1  ep   1– 30 : Stabilise (equal 32D init, DDA warmup gate)
     Phase 2  ep  30– 80 : Compress color to 24D sweet-spot, cap color at 32D
     Phase 3  ep  80–150 : Lock color dims, amplify supervision signal
                           (w_concept_color 3→5, w_concept 8→12, LR halved)
     Phase 4  ep 150–200 : Fine-tune — cosine anneal to near-zero, frozen DDA
 • color_centroid_separation_loss — contrastive centroid push for 8-class color
 • subspace_orthogonality_loss upgraded to weight color block 3× more
 • Phase-aware DIM_BOUNDS: color ceiling capped at 32 in Phase 2, lifted to 40
   in Phase 3+ so the model cannot accidentally re-grow into the bad 48–56D zone
 • num_epochs bumped to 200, LR schedule spans full 200 epochs

 USAGE
 -----
   python dynamic_abstract.py \
     --data_dir  /home/Data/Dataset/CLEVR_v1.0/images/train \
     --scenes_file /home/Data/Dataset/CLEVR_v1.0/scenes/CLEVR_train_scenes.json \
     --Result_dir ./abstract_RES_DYNAMOO \
     --backbone cnn
==============================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import math
import numpy as np
import json
import os
import random
from PIL import Image
import argparse
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader, random_split
import torchvision.transforms as transforms
from tqdm import tqdm
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import copy
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import copy
from collections import defaultdict, deque

# ==============================================================================
#  THEOREM-BASED GEOMETRY-PRESERVING COMPRESSION  (replaces SVD throughout)
# ==============================================================================
from geometry_preserving_compression import (
    jl_compress_weight,
    jl_compress_block,
    transfer_from_jl,
    lda_color_projection,
    apply_lda_projection_to_manager,
    RIPSparsityLoss,
    spca_color_rank,
    WHITNEY_COLOR_FLOOR,
    WHITNEY_FLOORS,
    patch_dim_bounds_with_whitney,
    patch_model_with_theorems,
)
# ==============================================================================


# ==============================================================================
#  EXPERIMENT CONFIG  (v4 — Ladder-Rung + Shield Tapering)
# ==============================================================================
#
#  This Config dataclass replaces the implicit "everything-on" defaults that
#  used to live in run_dynamic_experiment().  Each boolean toggle expresses
#  ONE ladder rung from RQ2; combinations express the full ablation ladder.
#
#  IMPORTANT: phase-schedule is now OFF by default.  The previous 4-Phase
#  Color Strategy is still implemented (PHASE_BOUNDARIES, _get_phase, etc.)
#  but gated behind cfg.use_phase_schedule.  To reproduce the v3 paper
#  result (Box-Out config), pass --use_phase_schedule --gamma_init 1.0.
#
#  Shield Tapering (γ) ties together gradient-shield strength and the
#  PCGrad-style protection used by curriculum_ocb_loss / pcgrad_training_step
#  (see CCD_CLEVR_meta_init.project_conflicting_gradients which already
#  accepts a gamma parameter).
# ==============================================================================

@dataclass
class GammaSchedule:
    """
    Shield Tapering schedule γ(t) ∈ [0, 1].

    γ=1.0  — full PCGrad protection of the protected concept(s)
              (reproduces Box-Out: color sustains, shape collapses).
    γ=0.0  — no protection, plain joint training.
    Intermediate γ navigates the Pareto frontier between color and shape
    accuracy under weak supervision.
    """
    kind:       str   = 'constant'   # 'constant' | 'linear' | 'cosine' | 'exp'
    gamma_init: float = 1.0          # γ at epoch 0
    gamma_final: float = 1.0         # γ at epoch num_epochs - 1
    total_epochs: int = 200

    def __call__(self, epoch: int) -> float:
        if self.total_epochs <= 1:
            return self.gamma_init
        t = max(0, min(self.total_epochs - 1, epoch)) / (self.total_epochs - 1)
        if self.kind == 'constant':
            return float(self.gamma_init)
        if self.kind == 'linear':
            return float(self.gamma_init + (self.gamma_final - self.gamma_init) * t)
        if self.kind == 'cosine':
            # half-cosine from gamma_init to gamma_final
            return float(self.gamma_final
                         + 0.5 * (self.gamma_init - self.gamma_final)
                         * (1 + math.cos(math.pi * t)))
        if self.kind == 'exp':
            # exponential decay from gamma_init toward gamma_final
            k = 5.0
            decay = math.exp(-k * t)
            return float(self.gamma_final
                         + (self.gamma_init - self.gamma_final) * decay)
        raise ValueError(f"Unknown gamma schedule kind: {self.kind}")


@dataclass
class ExperimentConfig:
    """
    Single source of truth for which ladder rung this run represents.

    Ladder rungs (R1–R9 in the paper, RQ2):
      R1 Vanilla                                 (NOT representable here; use
                                                  pobcbm_baseline.py)
      R2 Vanilla + Slot Attention                (use Train_Vanilla_with_SA.py)
      R3 SlotVAE-NoVAE                           (use Train_slotvae_no_vae_loss.py)
      R4 SlotVAE (full)                          (use Train_slotvae_no_vae_loss.py
                                                  with KL/recon re-enabled)
      R5 SlotVAE + Block-Diagonal                use_block_diag=True, all else False
      R6 R5 + MetaInit                           use_block_diag=True, use_meta_init=True
      R7 R6 + Hyperspherical Proxies             ... use_hyperspherical_proxies=True
      R8 R7 + Shield Tapering γ=0.5              ... use_gradient_shield=True, gamma_init=0.5
      R9 R8 with γ=1.0  (Box-Out / paper-v3)     ... gamma_init=1.0

    Phase schedule (4-phase) is independent of rungs and OFF by default.
    """
    # ── Architectural toggles (one flag per ladder rung component) ──────────
    use_block_diag:              bool = True
    use_meta_init:               bool = False
    use_hyperspherical_proxies:  bool = False
    use_gradient_shield:         bool = False    # turns on PCGrad-style γ shield
    use_dda:                     bool = False    # dynamic dimension allocation
    use_phase_schedule:          bool = False    # legacy 4-phase color strategy
    use_rip_sparsity:            bool = False    # RIP sparsity loss (theorem 3)
    use_centroid_loss:           bool = False    # color centroid separation

    # ── Shield Tapering schedule (only used if use_gradient_shield=True) ────
    gamma_kind:        str   = 'constant'        # 'constant' | 'linear' | 'cosine' | 'exp'
    gamma_init:        float = 1.0
    gamma_final:       float = 1.0
    protected_concept: str   = 'color'           # which concept the shield protects

    # ── Diagnostic / instrumentation flags ──────────────────────────────────
    diagnostic_mode:   bool = False              # snapshot embeddings on realloc
    log_gamma_each_epoch: bool = True            # write γ to metrics JSON

    # ── DDA configuration (only used if use_dda=True) ───────────────────────
    realloc_interval: int = 5
    dda_warmup_gate:  int = 30

    # ── Training schedule ───────────────────────────────────────────────────
    num_epochs:   int   = 200
    batch_size:   int   = 64
    lr:           float = 4e-4
    backbone:     str   = 'cnn'                  # 'cnn' | 'resnet' | 'dino'
    label_ratio:  float = 0.01

    # ── Concept budget ──────────────────────────────────────────────────────
    initial_dims: Optional[Dict[str, int]] = None  # None → equal 32D split

    # ── Bookkeeping ─────────────────────────────────────────────────────────
    seed:        int = 42
    rung_label:  str = ''                        # e.g. 'R7' — used for run id

    def gamma_schedule(self) -> GammaSchedule:
        return GammaSchedule(
            kind=self.gamma_kind,
            gamma_init=self.gamma_init,
            gamma_final=self.gamma_final,
            total_epochs=self.num_epochs,
        )

    def run_id_suffix(self) -> str:
        parts = [self.rung_label] if self.rung_label else []
        if self.use_gradient_shield:
            parts.append(f"g{self.gamma_init:.2f}-{self.gamma_kind}")
        if self.use_phase_schedule:
            parts.append("4phase")
        if self.use_dda:
            parts.append("dda")
        return "_".join(parts) if parts else "base"


# Standard ladder-rung presets — each is a fully specified ExperimentConfig
# minus the dataset args.  Used by ladder_runner.py and reproducible from CLI.
def _default_equal_split_dims() -> Dict[str, int]:
    """
    Build a default equal-split allocation that respects the current
    module-level TOTAL_LATENT.

    Important: TOTAL_LATENT is overwritten later in this file (from 128 to
    304) by the section that defines DynamicOCB_SlotVAE.  That means a
    hard-coded `{c: 32}` allocation is wrong at the point where
    DynamicOCB_SlotVAE.__init__ is called.  This helper resolves the
    correct value lazily at call time so the budget always matches.

    Strategy: floor-divide TOTAL_LATENT by the number of concepts; place
    any remainder on `color` (the highest-cardinality concept).
    Round each per-concept dim down to a multiple of 4 first to keep
    block-diagonal weight matrices aligned, then push the residual onto
    color so the sum equals TOTAL_LATENT exactly.
    """
    # Read TOTAL_LATENT at call time, not at module-load time
    total = globals().get('TOTAL_LATENT', 128)
    n     = len(CONCEPT_ORDER)
    base  = (total // n) // 4 * 4          # multiple of 4
    dims  = {c: base for c in CONCEPT_ORDER}
    residual = total - base * n
    # Place residual on color (largest expected concept)
    dims['color'] += residual
    assert sum(dims.values()) == total, \
        f"_default_equal_split_dims: {dims} sums to {sum(dims.values())} != {total}"
    return dims


def make_rung_config(rung: str, **overrides) -> ExperimentConfig:
    """
    Build a canonical ExperimentConfig for a named ladder rung.
    'overrides' lets callers tweak num_epochs / backbone / label_ratio /
    seed / etc. without rewriting the whole spec.
    """
    presets = {
        'R5': dict(  # SlotVAE + Block-Diagonal Projection (no MetaInit)
            use_block_diag=True,
            use_meta_init=False,
            use_hyperspherical_proxies=False,
            use_gradient_shield=False,
            use_phase_schedule=False,
            use_dda=False,
            rung_label='R5',
        ),
        'R6': dict(  # + MetaInit
            use_block_diag=True,
            use_meta_init=True,
            use_hyperspherical_proxies=False,
            use_gradient_shield=False,
            use_phase_schedule=False,
            use_dda=False,
            rung_label='R6',
        ),
        'R7': dict(  # + Hyperspherical Proxies
            use_block_diag=True,
            use_meta_init=True,
            use_hyperspherical_proxies=True,
            use_gradient_shield=False,
            use_phase_schedule=False,
            use_dda=False,
            rung_label='R7',
        ),
        'R8': dict(  # + Shield Tapering γ=0.5 (Pareto navigator)
            use_block_diag=True,
            use_meta_init=True,
            use_hyperspherical_proxies=True,
            use_gradient_shield=True,
            gamma_kind='constant',
            gamma_init=0.5,
            gamma_final=0.5,
            use_phase_schedule=False,
            use_dda=False,
            rung_label='R8',
        ),
        'R9': dict(  # Box-Out: γ=1.0 (paper v3 result)
            use_block_diag=True,
            use_meta_init=True,
            use_hyperspherical_proxies=True,
            use_gradient_shield=True,
            gamma_kind='constant',
            gamma_init=1.0,
            gamma_final=1.0,
            use_phase_schedule=False,
            use_dda=False,
            rung_label='R9',
        ),
        # Legacy paper-v3 (with phase schedule and DDA) — kept for reproduction
        'R9_v3legacy': dict(
            use_block_diag=True,
            use_meta_init=True,
            use_hyperspherical_proxies=True,
            use_gradient_shield=True,
            gamma_init=1.0,
            use_phase_schedule=True,
            use_dda=True,
            use_rip_sparsity=True,
            use_centroid_loss=True,
            rung_label='R9v3',
        ),
    }
    if rung not in presets:
        raise ValueError(
            f"Unknown rung '{rung}'. Available: {sorted(presets.keys())}")
    cfg_kwargs = presets[rung]
    cfg_kwargs.update(overrides)
    return ExperimentConfig(**cfg_kwargs)


# ==============================================================================


# ==============================================================================
#  GLOBAL CONSTANTS (identical to baseline for drop-in compatibility)
# ==============================================================================

# Concept subspace dimensionality.
# Asymmetric allocation: colour (8 classes, high variance) gets 64 dims;
# shape (3 classes) gets 32; binary concepts get 16 each.
SUBSPACE_DIMS = {
    'size':     16,   # 2  classes  — binary, low complexity
    'shape':    32,   # 3  classes  — geometric, medium complexity
    'color':    64,   # 8  classes  — high variance (lighting, shading)
    'material': 16,   # 2  classes  — binary, low complexity
}
LATENT_DIM = sum(SUBSPACE_DIMS.values())   # 128 total, matches baseline

# Number of output classes per concept head
LATENT_PARTITIONS = {
    'size':     2,
    'shape':    3,
    'color':    8,
    'material': 2,
}

# Global concept index map (unchanged from baseline)
CONCEPT_MAP = {
    'size:small': 0,  'size:large': 1,
    'shape:cube': 2,  'shape:sphere': 3, 'shape:cylinder': 4,
    'color:red':  5,  'color:blue':   6, 'color:green':    7,
    'color:yellow': 8, 'color:purple': 9, 'color:cyan':   10,
    'color:brown': 11, 'color:gray':  12,
    'material:rubber': 13, 'material:metal': 14,
}
IDX_TO_CONCEPT  = {v: k for k, v in CONCEPT_MAP.items()}
NUM_CONCEPTS    = len(CONCEPT_MAP)
CONCEPT_NAMES   = [k for k, v in sorted(CONCEPT_MAP.items(), key=lambda item: item[1])]

# Byte-offsets of each concept in the 15-dim one-hot target vector
CONCEPT_SLICES = {
    'size':     slice(0,  2),
    'shape':    slice(2,  5),
    'color':    slice(5,  13),
    'material': slice(13, 15),
}

# Ordered list used for subspace slicing into z (must match SUBSPACE_DIMS order)
CONCEPT_ORDER = ['size', 'shape', 'color', 'material']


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
    torch.backends.cudnn.benchmark     = False


def build_grid(resolution):
    h, w   = resolution
    grid   = torch.meshgrid(
        torch.linspace(-1.0, 1.0, h),
        torch.linspace(-1.0, 1.0, w),
        indexing="ij",
    )
    grid   = torch.stack(grid, dim=-1)
    pos_emb = torch.cat([grid, 1 - grid], dim=-1).permute(2, 0, 1).contiguous()
    return pos_emb


def get_subspace_start(concept_name: str) -> int:
    """Returns the start index of concept_name inside the 128-dim z vector."""
    start = 0
    for c in CONCEPT_ORDER:
        if c == concept_name:
            return start
        start += SUBSPACE_DIMS[c]
    raise ValueError(f"Unknown concept: {concept_name}")


def get_subspace_slice(concept_name: str) -> slice:
    start = get_subspace_start(concept_name)
    return slice(start, start + SUBSPACE_DIMS[concept_name])


# ==============================================================================
#  SECTION 0: DATASET (unchanged from baseline)
# ==============================================================================

class CLEVRDatasetWithLabels(torch.utils.data.Dataset):
    def __init__(self, img_dir, scenes_json, transform, max_objects, label_ratio=1.0):
        super().__init__()
        self.img_dir      = img_dir
        self.transform    = transform
        self.max_objects  = max_objects
        with open(scenes_json, 'r') as f:
            self.scenes = json.load(f)['scenes']
        self.image_paths  = [os.path.join(self.img_dir, s['image_filename']) for s in self.scenes]
        self.has_label    = torch.zeros(len(self.scenes), dtype=torch.bool)
        n_labels          = int(len(self.scenes) * label_ratio)
        label_indices     = random.sample(range(len(self.scenes)), min(n_labels, len(self.scenes)))
        self.has_label[label_indices] = True

    def __len__(self):
        return len(self.scenes)

    def encode_single_concept(self, obj):
        vec = torch.zeros(NUM_CONCEPTS)
        vec[CONCEPT_MAP[f"size:{obj['size']}"]]         = 1
        vec[CONCEPT_MAP[f"shape:{obj['shape']}"]]       = 1
        vec[CONCEPT_MAP[f"color:{obj['color']}"]]       = 1
        vec[CONCEPT_MAP[f"material:{obj['material']}"]] = 1
        return vec

    def __getitem__(self, idx):
        scene      = self.scenes[idx]
        image      = Image.open(self.image_paths[idx]).convert('RGB')
        iw, ih     = image.size
        concepts   = torch.zeros(self.max_objects, NUM_CONCEPTS)
        coords     = torch.zeros(self.max_objects, 2)
        c_mask     = torch.zeros(self.max_objects, dtype=torch.bool)
        is_labeled = self.has_label[idx]
        if is_labeled:
            objects  = scene['objects']
            n_obj    = min(len(objects), self.max_objects)
            c_mask[:n_obj] = True
            for i in range(n_obj):
                concepts[i] = self.encode_single_concept(objects[i])
                px = objects[i]['pixel_coords']
                coords[i, 0] = (px[0] / iw) * 2 - 1
                coords[i, 1] = (px[1] / ih) * 2 - 1
        return self.transform(image), concepts, coords, c_mask, is_labeled

    def get_high_res_image(self, idx):
        img = Image.open(self.image_paths[idx]).convert('RGB')
        return img.resize((480, 320), Image.Resampling.LANCZOS)


def collate_fn(batch):
    images, concepts, coords, masks, flags = zip(*batch)
    return (torch.stack(images), torch.stack(concepts), torch.stack(coords),
            torch.stack(masks), torch.tensor(flags, dtype=torch.bool))


# ==============================================================================
#  SECTION 1: ARCHITECTURAL BUILDING BLOCKS
# ==============================================================================

# --------------------------------------------------------------------------
# 1a. Soft Position Embedding (unchanged)
# --------------------------------------------------------------------------
class SoftPositionEmbed(nn.Module):
    def __init__(self, hidden_size, resolution):
        super().__init__()
        self.embedding = nn.Parameter(torch.randn(1, hidden_size, *resolution))

    def forward(self, x):
        return x + self.embedding


# --------------------------------------------------------------------------
# 1b. Slot Attention (unchanged)
# --------------------------------------------------------------------------
class SlotAttention(nn.Module):
    def __init__(self, num_slots, dim, iters=3, eps=1e-8, hidden_dim=128):
        super().__init__()
        self.num_slots  = num_slots
        self.iters      = iters
        self.eps        = eps
        self.dim        = dim
        self.slots_mu   = nn.Parameter(torch.randn(1, num_slots, dim))
        self.gru        = nn.GRUCell(dim, dim)
        self.mlp        = nn.Sequential(
            nn.Linear(dim, hidden_dim), nn.ReLU(True), nn.Linear(hidden_dim, dim)
        )
        self.norm_input = nn.LayerNorm(dim)
        self.norm_slots = nn.LayerNorm(dim)

    def forward(self, inputs):
        b, n, d = inputs.shape
        slots   = self.slots_mu.expand(b, -1, -1)
        inputs  = self.norm_input(inputs)
        for _ in range(self.iters):
            prev    = slots
            dots    = torch.einsum('bkd,bnd->bkn', slots, inputs)
            attn    = F.softmax(dots, dim=1) + self.eps
            attn    = attn / attn.sum(dim=-1, keepdim=True)
            updates = torch.einsum('bkn,bnd->bkd', attn, inputs)
            slots   = self.gru(
                updates.reshape(-1, d), prev.reshape(-1, d)
            ).reshape(b, self.num_slots, d)
            slots   = self.mlp(self.norm_slots(slots)) + slots
        return slots


# --------------------------------------------------------------------------
# 1c. Block-Diagonal Linear Projection  ← ACTION 1
#
#   Replaces nn.Linear(128, 128) with a weight matrix that is STRUCTURALLY
#   block-diagonal.  Each concept subspace is generated by its own isolated
#   weight block; gradients from the colour head CANNOT propagate into the
#   weights responsible for the size subspace.
#
#   W_block = diag(W_size, W_shape, W_color, W_material)
#
#   Implementation: one nn.Linear per concept, applied to a pre-partitioned
#   slice of the incoming slot representation.  The input is first split into
#   four non-overlapping chunks (using fixed equal-sized windows in the 128-dim
#   hidden slot vector), then each chunk passes through its own linear block.
# --------------------------------------------------------------------------
class _StaticBlockDiagonalProjection(nn.Module):
    """
    Block-diagonal linear layer: maps [B, K, D_in] → [B, K, D_out]
    where D_in == D_out == LATENT_DIM == 128.

    Input to each block is a contiguous slice of the hidden slot vector
    (split into 4 equal parts of size 32).  Each block projects its
    32-dim slice to its concept-specific output dimensionality.
    """
    INPUT_CHUNK = 32   # hidden_dim (128) / 4 concepts

    def __init__(self, hidden_dim: int = 128):
        super().__init__()
        assert hidden_dim % 4 == 0, "hidden_dim must be divisible by 4"
        self.chunk = hidden_dim // 4
        # Each concept block maps INPUT_CHUNK → SUBSPACE_DIMS[c]
        self.blocks = nn.ModuleDict({
            c: nn.Linear(self.chunk, SUBSPACE_DIMS[c], bias=True)
            for c in CONCEPT_ORDER
        })

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """
        h: [B, K, 128]  — output of SlotAttention
        returns z_clean: [B, K, 128]  — concatenated concept subspaces
        """
        chunks = h.split(self.chunk, dim=-1)           # 4 × [B, K, 32]
        out    = [self.blocks[c](chunks[i]) for i, c in enumerate(CONCEPT_ORDER)]
        return torch.cat(out, dim=-1)                  # [B, K, 128]


# --------------------------------------------------------------------------
# 1d. Spatial Broadcast Decoder with Interaction Asymmetry  ← ACTIONS 2 & 4
#
#   Two key modifications vs baseline:
#   (i)  The decoder receives z_detach = z.detach(), severing reconstruction
#        gradients from encoder concept subspaces.
#   (ii) The decoder's mask attention is exposed so that the IA loss can be
#        computed outside.
# --------------------------------------------------------------------------
class SpatialBroadcastDecoder(nn.Module):
    def __init__(self, slot_dim, hidden_dim, initial_resolution=(8, 8)):
        super().__init__()
        self.initial_resolution = initial_resolution
        # +4 for positional grid
        self.decoder_cnn = nn.Sequential(
            nn.ConvTranspose2d(slot_dim + 4, hidden_dim, 5, stride=2, padding=2, output_padding=1), nn.ReLU(True),
            nn.ConvTranspose2d(hidden_dim, hidden_dim, 5, stride=2, padding=2, output_padding=1), nn.ReLU(True),
            nn.ConvTranspose2d(hidden_dim, hidden_dim, 5, stride=2, padding=2, output_padding=1), nn.ReLU(True),
            nn.ConvTranspose2d(hidden_dim, 4, 3, stride=1, padding=1),    # 3 RGB + 1 mask logit
        )
        self.register_buffer('pos_grid', build_grid(initial_resolution))

    def forward(self, slots_detached: torch.Tensor):
        """
        slots_detached: [B, K, slot_dim]  — already detached from encoder graph
        Returns:
            recon_combined: [B, 3, H, W]
            masks:          [B, K, 1, H, W]   (softmax across K, for IA loss)
        """
        b, K, d = slots_detached.shape
        x       = slots_detached.view(b * K, d, 1, 1)
        x       = x.expand(-1, -1, *self.initial_resolution)
        pos     = self.pos_grid.unsqueeze(0).expand(b * K, -1, -1, -1)
        x       = torch.cat([x, pos], dim=1)
        out     = self.decoder_cnn(x)                    # [B*K, 4, H, W]
        H, W    = out.shape[-2:]
        out     = out.view(b, K, 4, H, W)
        recons  = out[:, :, :3]                          # [B, K, 3, H, W]
        masks   = out[:, :, 3:4].softmax(dim=1)          # [B, K, 1, H, W]
        recon_combined = (recons * masks).sum(dim=1)     # [B, 3, H, W]
        return recon_combined, recons, masks


# ==============================================================================
#  SECTION 2: MAIN MODEL — OCB_SlotVAE
# ==============================================================================

class OCB_SlotVAE(nn.Module):
    """
    Orthogonal Concept Bottleneck Slot-VAE.

    Key differences vs ConceptualMixtureVAE (baseline):
    • to_mu / to_logvar  →  BlockDiagonalProjection (to_z_clean)
    • Reparameterisation with FIXED per-concept σ_c (not learned)
    • Decoder receives z.detach()  (Gradient Stop — Action 2)
    • forward() returns masks for IA loss computation
    • Sigma calibration phase: quick few-shot log_sigma optimisation
    """

    # Default log-sigma initialisations (will be calibrated from 1% data)
    DEFAULT_LOG_SIGMAS = {
        'size':     math.log(0.15),   # binary — tolerates more noise
        'shape':    math.log(0.10),
        'color':    math.log(0.06),   # 8 classes — tight floor
        'material': math.log(0.12),
    }

    def __init__(self, num_slots: int = 10, backbone_type: str = 'dino',
                 decoder_resolution=None):
        super().__init__()
        self.num_slots  = num_slots
        self.hidden_dim = 128
        self.backbone_type = backbone_type
        # Auto-derive decoder resolution from backbone if not specified:
        #   CNN uses 64×64 images  → initial (8,8)  → output 64×64
        #   DINO/ResNet use 224×224 → initial (28,28) → output 224×224
        if decoder_resolution is None:
            decoder_resolution = (8, 8) if backbone_type == 'cnn' else (28, 28)

        # ------------------------------------------------------------------ #
        # 1. ENCODER BACKBONE
        # ------------------------------------------------------------------ #
        if backbone_type == 'dino':
            print("[OCB] Loading DINOv2 backbone (frozen)...")
            self.backbone   = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
            for p in self.backbone.parameters():
                p.requires_grad = False
            self.input_proj = nn.Linear(384, self.hidden_dim)
            self.enc_pos    = SoftPositionEmbed(self.hidden_dim, (16, 16))

        elif backbone_type == 'resnet':
            print("[OCB] Loading ResNet50 backbone (frozen)...")
            import torchvision
            resnet          = torchvision.models.resnet50(pretrained=True)
            self.backbone   = nn.Sequential(*list(resnet.children())[:-2])
            for p in self.backbone.parameters():
                p.requires_grad = False
            self.input_proj = nn.Conv2d(2048, self.hidden_dim, kernel_size=1)
            self.enc_pos    = SoftPositionEmbed(self.hidden_dim, (7, 7))

        else:   # lightweight CNN (for fast ablation)
            print("[OCB] Loading standard CNN backbone...")
            self.enc = nn.Sequential(
                nn.Conv2d(3, self.hidden_dim, 5, stride=1, padding=2), nn.ReLU(True),
                nn.Conv2d(self.hidden_dim, self.hidden_dim, 5, stride=2, padding=2), nn.ReLU(True),
                nn.Conv2d(self.hidden_dim, self.hidden_dim, 5, stride=2, padding=2), nn.ReLU(True),
                nn.Conv2d(self.hidden_dim, self.hidden_dim, 5, stride=2, padding=2), nn.ReLU(True),
            )
            self.enc_pos = SoftPositionEmbed(self.hidden_dim, (8, 8))

        # ------------------------------------------------------------------ #
        # 2. SLOT ATTENTION
        # ------------------------------------------------------------------ #
        self.slot_attention = SlotAttention(num_slots, self.hidden_dim,
                                            iters=3, hidden_dim=128)

        # ------------------------------------------------------------------ #
        # 3. BLOCK-DIAGONAL LATENT PROJECTION  ← Action 1
        #
        #    Replaces to_mu + to_logvar with a causally isolated projection.
        # ------------------------------------------------------------------ #
        self.to_z_clean = BlockDiagonalProjection(self.hidden_dim)

        # ------------------------------------------------------------------ #
        # 4. FIXED NOISE FLOORS (per-concept σ_c)  ← Action 1 / UL paradigm
        #
        #    Stored as log_sigmas so calibration can be done in log-space.
        #    After calibration they are detached and frozen as buffers.
        # ------------------------------------------------------------------ #
        self.log_sigmas = nn.ParameterDict({
            c: nn.Parameter(torch.tensor(v), requires_grad=True)
            for c, v in self.DEFAULT_LOG_SIGMAS.items()
        })
        self._sigmas_calibrated = False

        # ------------------------------------------------------------------ #
        # 5. DECODER (with detached input)  ← Action 2
        # ------------------------------------------------------------------ #
        self.decoder = SpatialBroadcastDecoder(
            slot_dim=LATENT_DIM, hidden_dim=self.hidden_dim,
            initial_resolution=decoder_resolution,
        )

        # ------------------------------------------------------------------ #
        # 6. PREDICTION HEADS
        #    Each head reads ONLY its own concept subspace.
        # ------------------------------------------------------------------ #
        self.concept_heads = nn.ModuleDict()
        for c, n_classes in LATENT_PARTITIONS.items():
            d_in = SUBSPACE_DIMS[c]
            self.concept_heads[c] = nn.Sequential(
                nn.LayerNorm(d_in),
                nn.Linear(d_in, d_in * 2),
                nn.GELU(),
                nn.Linear(d_in * 2, n_classes),
            )

        self.existence_head = nn.Sequential(
            nn.Linear(LATENT_DIM, 64), nn.ReLU(True), nn.Linear(64, 1)
        )
        self.coord_head = nn.Sequential(
            nn.Linear(LATENT_DIM, 64), nn.ReLU(True), nn.Linear(64, 2), nn.Tanh()
        )

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        """Returns feature map or sequence, shape [B, N, C]."""
        if self.backbone_type == 'dino':
            feats   = self.backbone.forward_features(x)['x_norm_patchtokens']
            proj    = self.input_proj(feats)               # [B, N, 128]
            b, n, c = proj.shape
            hw      = int(math.sqrt(n))
            feat_map = proj.transpose(1, 2).reshape(b, c, hw, hw)
        elif self.backbone_type == 'resnet':
            feat_map = self.input_proj(self.backbone(x))
        else:
            feat_map = self.enc(x)
        # Add positional embedding and flatten
        feat_map = self.enc_pos(feat_map)
        return feat_map.flatten(2).permute(0, 2, 1)         # [B, N, C]

    def _inject_noise(self, z_clean: torch.Tensor) -> torch.Tensor:
        """
        Fixed-noise injection:  z = z_clean + σ_c * ε
        σ_c varies per concept subspace but is FIXED (not learned per-sample).
        """
        if not self.training:
            return z_clean
        noisy_parts = []
        for c in CONCEPT_ORDER:
            sl    = get_subspace_slice(c)
            sigma = torch.exp(self.log_sigmas[c])
            eps   = torch.randn_like(z_clean[..., sl])
            noisy_parts.append(z_clean[..., sl] + sigma * eps)
        return torch.cat(noisy_parts, dim=-1)

    def _concept_logits(self, z: torch.Tensor) -> dict:
        """
        Run each concept head on its isolated subspace.
        z: [B, K, 128]
        """
        return {
            c: self.concept_heads[c](z[..., get_subspace_slice(c)])
            for c in CONCEPT_ORDER
        }

    # ------------------------------------------------------------------ #
    # Forward pass
    # ------------------------------------------------------------------ #
    def forward(self, x: torch.Tensor) -> dict:
        # 1. Encode
        tokens = self._encode(x)                           # [B, N, 128]

        # 2. Slot attention → deterministic slot representations
        slots = self.slot_attention(tokens)                # [B, K, 128]

        # 3. Block-diagonal projection → clean latent
        z_clean = self.to_z_clean(slots)                   # [B, K, 128]

        # 4. Fixed noise injection  (σ_c per concept subspace)
        z = self._inject_noise(z_clean)                    # [B, K, 128]

        # 5. Decoder gets DETACHED z  ← Gradient Stop (Action 2)
        z_detached              = z.detach()
        recon_combined, _, masks = self.decoder(z_detached)

        # 6. Prediction heads operate on NOISY z (with gradient)
        pred_logits  = self._concept_logits(z)             # {c: [B,K,n_c]}
        existence    = self.existence_head(z).squeeze(-1)  # [B, K]
        pred_coords  = self.coord_head(z)                  # [B, K, 2]

        return {
            'recon_combined':      recon_combined,   # [B, 3, H, W]
            'masks':               masks,            # [B, K, 1, H, W]  for IA loss
            'z_clean':             z_clean,          # [B, K, 128]  for L2 reg + IB
            'z':                   z,                # [B, K, 128]  (noisy)
            'pred_logits':         pred_logits,
            'pred_coords':         pred_coords,
            'pred_presence_logits': existence,
            # compat keys for legacy eval functions:
            'mu':      z_clean,
            'logvar':  None,
        }

    # ------------------------------------------------------------------ #
    # Sigma calibration  ← few-shot phase (Action 1 calibration procedure)
    # ------------------------------------------------------------------ #
    @torch.enable_grad()
    def calibrate_sigmas(self, labeled_loader, device, n_steps: int = 200,
                         lr: float = 3e-3):
        """
        Runs a quick optimisation of log_sigmas using the 1% labeled subset.
        Minimises per-concept cross-entropy on Hungarian-matched slots.
        After calibration, log_sigmas are frozen (detached).
        """
        if self._sigmas_calibrated:
            return
        print("[OCB] Starting sigma calibration on labeled subset...")
        opt    = torch.optim.Adam(self.log_sigmas.parameters(), lr=lr)
        self.train()
        step   = 0
        while step < n_steps:
            for images, concepts, coords, c_mask, is_labeled in labeled_loader:
                labeled_idx = is_labeled.bool()
                if labeled_idx.sum() == 0:
                    continue
                images   = images[labeled_idx].to(device)
                concepts = concepts[labeled_idx].to(device)
                c_mask   = c_mask[labeled_idx].to(device)
                coords   = coords[labeled_idx].to(device)

                with torch.no_grad():
                    tokens = self._encode(images)
                    slots  = self.slot_attention(tokens)
                    z_c    = self.to_z_clean(slots)

                # re-inject noise with current (gradient-tracked) sigmas
                z  = self._inject_noise(z_c)
                pl = self._concept_logits(z)
                pc = self.coord_head(z)

                loss = _compute_concept_loss_only(pl, concepts, c_mask, pc, coords)
                opt.zero_grad()
                loss.backward()
                opt.step()
                step += 1
                if step >= n_steps:
                    break

        # Freeze sigmas
        for p in self.log_sigmas.parameters():
            p.requires_grad_(False)
        self._sigmas_calibrated = True
        vals = {c: round(torch.exp(self.log_sigmas[c]).item(), 4) for c in CONCEPT_ORDER}
        print(f"[OCB] Calibrated sigmas: {vals}  (now frozen)")




# ==============================================================================
#  SECTION 3: LOSS FUNCTIONS
# ==============================================================================

# --------------------------------------------------------------------------
# 3a. Hungarian Matching (GPU-parallel cost, CPU solve)
# --------------------------------------------------------------------------
def _build_cost_matrix(pred_logits: dict, targets: torch.Tensor,
                       pred_coords: torch.Tensor, true_coords: torch.Tensor):
    """
    Builds the [B, K, M] assignment cost matrix.
    All tensors on same device.
    """
    b, k, _ = pred_logits['size'].shape
    m       = targets.shape[1]

    # Expand for broadcasting: [B, K, M, n_classes]
    def bce_cost(logits, gt):
        return F.binary_cross_entropy_with_logits(
            logits.unsqueeze(2).expand(-1, -1, m, -1),
            gt.unsqueeze(1).expand(-1, k, -1, -1).float(),
            reduction='none',
        ).sum(-1)

    cost = (bce_cost(pred_logits['size'],     targets[..., CONCEPT_SLICES['size']])
          + bce_cost(pred_logits['shape'],    targets[..., CONCEPT_SLICES['shape']])
          + bce_cost(pred_logits['color'],    targets[..., CONCEPT_SLICES['color']])
          + bce_cost(pred_logits['material'], targets[..., CONCEPT_SLICES['material']])
          + torch.cdist(pred_coords, true_coords, p=2))
    return cost   # [B, K, M]


def hungarian_matching_loss(pred_logits: dict, targets: torch.Tensor,
                            concept_mask: torch.Tensor,
                            pred_coords: torch.Tensor, true_coords: torch.Tensor,
                            pred_presence: torch.Tensor):
    """
    Computes concept, coordinate, and presence losses via Hungarian matching.
    Returns (concept_loss, coord_loss, presence_loss) — all scalar tensors.
    """
    b = targets.shape[0]
    if b == 0:
        z = torch.tensor(0.0, device=targets.device)
        return z, z, z

    k = pred_logits['size'].shape[1]

    with torch.no_grad():
        cost_matrix = _build_cost_matrix(pred_logits, targets, pred_coords, true_coords)

    c_loss = p_loss = coord_l = torch.tensor(0.0, device=targets.device)

    for i in range(b):
        n_real          = int(concept_mask[i].sum().item())
        presence_target = torch.zeros(k, device=targets.device)

        if n_real > 0:
            cost_np         = cost_matrix[i, :, :n_real].cpu().numpy()
            row_ind, col_ind = linear_sum_assignment(cost_np)
            presence_target[row_ind] = 1.0

            # Concept losses for matched pairs
            for cname, sl in CONCEPT_SLICES.items():
                c_loss = c_loss + F.binary_cross_entropy_with_logits(
                    pred_logits[cname][i][row_ind],
                    targets[i][col_ind, sl].float(),
                )
            coord_l = coord_l + F.mse_loss(
                pred_coords[i][row_ind], true_coords[i][col_ind]
            )

        p_loss = p_loss + F.binary_cross_entropy_with_logits(
            pred_presence[i], presence_target
        )

    return c_loss / b, coord_l / b, p_loss / b


# --------------------------------------------------------------------------
# 3b. L2 Subspace Regularisation  (replaces KL)
# --------------------------------------------------------------------------
def interaction_asymmetry_loss(masks: torch.Tensor,
                               lambda_ia: float = 0.01) -> torch.Tensor:
    """
    masks: [B, K, 1, H, W]  — already softmax-normalised over K
    Computes pairwise product penalty summed over spatial locations.
    """
    b, K, _, H, W = masks.shape
    # Collapse channel dim: [B, K, H*W]
    m = masks.squeeze(2).view(b, K, H * W)     # [B, K, L]

    # Efficient pairwise: ||m||^2_F - ||m^2||  gives  Σ_{j≠k} A_{j}*A_{k}
    # per location, summed over locations.
    # sum_j sum_{k≠j} A_j * A_k = (Σ_j A_j)^2 - Σ_j A_j^2
    sum_sq  = m.sum(dim=1).pow(2)              # [B, L]
    sq_sum  = m.pow(2).sum(dim=1)              # [B, L]
    ia_per_loc = (sum_sq - sq_sum).clamp(min=0.0)
    return lambda_ia * ia_per_loc.mean()


# --------------------------------------------------------------------------
# 3e. Full combined loss function
# --------------------------------------------------------------------------
def ocb_loss_function(
    out: dict,
    original: torch.Tensor,
    concepts: torch.Tensor,
    coords: torch.Tensor,
    concept_mask: torch.Tensor,
    is_labeled: torch.Tensor,
    log_sigmas: nn.ParameterDict,
    # Loss weights
    w_recon:    float = 1.0,
    w_concept:  float = 8.0,
    w_coord:    float = 5.0,
    w_presence: float = 3.0,
    w_l2:       float = 0.5,
    w_ib:       float = 0.01,
    w_ia:       float = 0.005,
) -> tuple:
    """
    Returns (total_loss, loss_component_dict).
    """
    device = original.device

    # ---- 1. Reconstruction (Decoder leaky-detached, so minimal gradient to encoder)
    recon_loss = F.mse_loss(out['recon_combined'], original)

    # ---- FIX 2: Gate L2 / IB by label density --------------------------------
    # On fully unlabelled batches, applying full-strength L2 and IB drives
    # z_clean to zero, destroying the colour manifold (8-class, needs geometric
    # spacing).  Scale them by the batch label fraction so they are suppressed
    # when there is no supervision signal.  A floor of 0.05 prevents the latent
    # space from growing unboundedly during fully-unlabelled epochs.
    labeled_mask = is_labeled.bool()
    label_frac   = labeled_mask.float().mean().clamp(min=0.0, max=1.0)
    reg_gate     = (label_frac + 0.05).clamp(max=1.0)

    # ---- 2. L2 subspace regularisation (scaled by reg_gate)
    l2_loss = l2_subspace_reg(out['z_clean'], log_sigmas, model_dims=None, alpha=w_l2) * reg_gate

    # ---- 3. Subspace IB proxy (scaled by reg_gate)
    ib_loss = subspace_ib_loss(out['z_clean'], w_ib) * reg_gate

    # ---- 4. Interaction Asymmetry
    ia_loss = interaction_asymmetry_loss(out['masks'], lambda_ia=w_ia)

    # ---- 5. Supervised concept / coord / presence losses
    c_loss  = torch.tensor(0.0, device=device)
    co_loss = torch.tensor(0.0, device=device)
    p_loss  = torch.tensor(0.0, device=device)

    # labeled_mask already defined above for reg_gate — reuse it
    if labeled_mask.sum() > 0:
        lpl  = {k: v[labeled_mask] for k, v in out['pred_logits'].items()}
        c_loss, co_loss, p_loss = hungarian_matching_loss(
            lpl,
            concepts[labeled_mask],
            concept_mask[labeled_mask],
            out['pred_coords'][labeled_mask],
            coords[labeled_mask],
            out['pred_presence_logits'][labeled_mask],
        )

    total = (w_recon    * recon_loss
           + w_concept  * c_loss
           + w_coord    * co_loss
           + w_presence * p_loss
           + l2_loss
           + ib_loss
           + ia_loss)

    components = {
        'total':    total.item(),
        'recon':    recon_loss.item(),
        'l2_reg':   l2_loss.item(),
        'ib':       ib_loss.item(),
        'ia':       ia_loss.item(),
        'concept':  c_loss.item() if isinstance(c_loss, torch.Tensor) else c_loss,
        'coord':    co_loss.item() if isinstance(co_loss, torch.Tensor) else co_loss,
        'presence': p_loss.item() if isinstance(p_loss, torch.Tensor) else p_loss,
    }
    return total, components


# --------------------------------------------------------------------------
# Calibration helper  (concept loss only, no decoder)
# --------------------------------------------------------------------------
def _compute_concept_loss_only(pred_logits: dict, targets: torch.Tensor,
                                concept_mask: torch.Tensor,
                                pred_coords: torch.Tensor,
                                true_coords: torch.Tensor) -> torch.Tensor:
    b = targets.shape[0]
    if b == 0:
        return torch.tensor(0.0)
    loss_total = torch.tensor(0.0, device=targets.device)
    K = pred_logits['size'].shape[1]

    with torch.no_grad():
        cost = _build_cost_matrix(pred_logits, targets, pred_coords, true_coords)

    for i in range(b):
        n_real = int(concept_mask[i].sum().item())
        if n_real == 0:
            continue
        row_ind, col_ind = linear_sum_assignment(cost[i, :, :n_real].cpu().numpy())
        for cname, sl in CONCEPT_SLICES.items():
            loss_total = loss_total + F.binary_cross_entropy_with_logits(
                pred_logits[cname][i][row_ind],
                targets[i][col_ind, sl].float(),
            )
    return loss_total / b



# ==============================================================================
#  CONSTANTS
# ==============================================================================

SUBSPACE_DIMS_DEFAULT: Dict[str, int] = {
    'size':     16,
    'shape':    32,
    'color':    64,
    'material': 16,
}
REALLOC_STEP   = 8
TOTAL_LATENT   = 128

# Per-concept loss multipliers
# v3.1 NOTE: These are now all 1.0 by default. Previously color=3.0 and
# shape=1.5 encoded a static color-favouring bias that SURVIVED the Π-driven
# curriculum — even after shape was introduced, color's CE gradient was ~2×
# shape's because of these multipliers. With balanced defaults, the curriculum
# (via hp['concept_weights']) is now the ONLY voice deciding per-concept
# weight, giving the protocol full control.
#
# To reproduce the v2/v3 color-biased behaviour, pass
# concept_loss_weights_override={'color':3.0, 'shape':1.5, ...}
# to ocb_loss_v2 or set CONCEPT_LOSS_WEIGHTS back to the legacy values.
CONCEPT_LOSS_WEIGHTS: Dict[str, float] = {
    'size': 1.0, 'shape': 1.0, 'color': 1.0, 'material': 1.0,
}
# Legacy values kept as a reference (can be restored per-experiment via the
# override mechanism described above).
_LEGACY_CONCEPT_LOSS_WEIGHTS: Dict[str, float] = {
    'size': 1.0, 'shape': 1.5, 'color': 3.0, 'material': 1.0,
}
# Label smoothing per concept (color benefits most)
LABEL_SMOOTHING: Dict[str, float] = {
    'size': 0.05, 'shape': 0.05, 'color': 0.10, 'material': 0.05,
}

# ==============================================================================
#  4-PHASE TRAINING SCHEDULE
# ==============================================================================
#
#  Phase 1  ep   1– 30 : Stabilise  — equal 32D init, DDA warmup gate active,
#                         base loss weights, color DDA ceiling = 32D (prevents
#                         early over-allocation before signal is reliable)
#  Phase 2  ep  30– 80 : Compress   — DDA shrink-first pushes color toward 24D
#                         sweet-spot, color DDA ceiling hard-capped at 32D so
#                         the allocator cannot re-grow into the harmful 48-56D zone
#  Phase 3  ep  80–150 : Amplify    — color dims locked at current value (DDA
#                         disabled for color), w_concept raised 8→12, color
#                         concept weight raised 3→5, LR halved, orth weight
#                         for color raised (color_orth_multiplier = 3)
#  Phase 4  ep 150–200 : Fine-tune  — DDA fully disabled, LR cosine → near-zero,
#                         backbone encoder frozen if using CNN, heads-only update
#
PHASE_BOUNDARIES = {
    'phase1_end':  30,
    'phase2_end':  80,
    'phase3_end':  150,
}

# Phase-aware DIM_BOUNDS — swapped in by _get_phase_dim_bounds() each epoch
#
# IMPORTANT: these ceilings were originally tuned for TOTAL_LATENT=128 (32 each).
# When TOTAL_LATENT was rewritten to 304, the ceilings were NOT rescaled — the
# DDA's per-concept clamping then produced sub-304 allocations and the model's
# reallocate() assertion fired.
#
# Fix: rescaled ceilings so max(sum(bounds_max)) > TOTAL_LATENT with ~20%
# slack for DDA maneuvering.  The RELATIVE shape (color > others) is preserved
# from the v3 tuning, just at the larger budget.
#
# Equal start at TOTAL_LATENT=304 is 76 per concept.  Ceilings widened so DDA
# can shrink color (which is what 1% supervision triggers) without trapping
# the residual elsewhere.
DIM_BOUNDS_PHASE1 = {'size': (16,96), 'shape': (16,96), 'color': (16,128), 'material': (16,96)}  # max sum: 416
DIM_BOUNDS_PHASE2 = {'size': (16,96), 'shape': (16,96), 'color': (20,112), 'material': (16,96)}  # max sum: 400
DIM_BOUNDS_PHASE3 = {'size': (16,96), 'shape': (16,96), 'color': (20,120), 'material': (16,96)}  # max sum: 408
DIM_BOUNDS_PHASE4 = {'size': (16,96), 'shape': (16,96), 'color': (20,120), 'material': (16,96)}  # max sum: 408

# ── THEOREM 5 (Whitney Embedding): patch all phase bounds so no concept can
#    ever shrink below its topological minimum (2*(n_classes-1) dimensions).
#    For colour (8 classes): floor = 2*(8-1) = 14 → rounded to 16.
#    This guarantees the 8-class simplex is never crumpled.
DIM_BOUNDS_PHASE1 = patch_dim_bounds_with_whitney(DIM_BOUNDS_PHASE1)
DIM_BOUNDS_PHASE2 = patch_dim_bounds_with_whitney(DIM_BOUNDS_PHASE2)
DIM_BOUNDS_PHASE3 = patch_dim_bounds_with_whitney(DIM_BOUNDS_PHASE3)
DIM_BOUNDS_PHASE4 = patch_dim_bounds_with_whitney(DIM_BOUNDS_PHASE4)

# Default (used outside of run_dynamic_experiment, e.g. V2 harness)
DIM_BOUNDS = DIM_BOUNDS_PHASE1


def _get_phase(epoch: int) -> int:
    """Returns the current training phase (1-4) given epoch (1-indexed)."""
    if epoch <= PHASE_BOUNDARIES['phase1_end']:
        return 1
    elif epoch <= PHASE_BOUNDARIES['phase2_end']:
        return 2
    elif epoch <= PHASE_BOUNDARIES['phase3_end']:
        return 3
    else:
        return 4


def _get_phase_dim_bounds(epoch: int) -> Dict[str, tuple]:
    """Returns the correct DIM_BOUNDS dict for the current phase."""
    phase = _get_phase(epoch)
    return {1: DIM_BOUNDS_PHASE1, 2: DIM_BOUNDS_PHASE2,
            3: DIM_BOUNDS_PHASE3, 4: DIM_BOUNDS_PHASE4}[phase]


def get_phase_hp(epoch: int, base_hp: dict) -> dict:
    """
    Returns a copy of base_hp with phase-specific overrides applied.

    Phase 1: base weights unchanged.
    Phase 2: base weights unchanged; DDA dim-bounds managed separately.
    Phase 3: w_concept 8→12, color concept weight 3→5, w_orth 0.02→0.04,
             color_orth_multiplier 1→3, centroid loss enabled, LR halved.
    Phase 4: Phase 3 weights retained; DDA disabled (handled externally).
    """
    hp = dict(base_hp)
    phase = _get_phase(epoch)

    if phase >= 3:
        hp['w_concept']        = 12.0   # 8  → 12
        hp['color_concept_w']  = 5.0    # 3  → 5   (inside loss fn)
        hp['w_orth']           = 0.04   # 0.02 → 0.04
        hp['color_orth_mult']  = 3.0    # color block weighted 3× in orth loss
        hp['w_color_centroid'] = 0.10   # centroid separation loss (new)
        hp['lr_phase_mult']    = 0.5    # applied once at phase transition

    return hp


def subspace_slice(concept: str,
                   dims: Dict[str, int] = SUBSPACE_DIMS_DEFAULT) -> slice:
    start = 0
    for c in CONCEPT_ORDER:
        if c == concept:
            return slice(start, start + dims[c])
        start += dims[c]
    raise ValueError(concept)


# ==============================================================================
#  FIX 1 — FOCAL LOSS FOR PRESENCE HEAD
# ==============================================================================

def focal_bce_loss(logits: torch.Tensor, targets: torch.Tensor,
                   gamma: float = 2.0, pos_weight: float = 2.5) -> torch.Tensor:
    """
    Sigmoid focal loss for binary presence prediction.
    γ=2 down-weights easy negatives (empty slots) so the positive
    (occupied slot) signal gets proportionally more gradient.

    pos_weight compensates for the class imbalance: ~40% occupied slots
    in CLEVR vs 60% empty → without weighting, the head collapses to
    predicting "always absent" (base rate = 61.97%).
    """
    bce   = F.binary_cross_entropy_with_logits(
        logits, targets, reduction='none',
        pos_weight=torch.tensor(pos_weight, device=logits.device))
    p_t   = torch.exp(-bce)
    focal = (1 - p_t) ** gamma * bce
    return focal.mean()


# ==============================================================================
#  FIX 2 — EFFECTIVE RANK UTILISATION METRIC
# ==============================================================================

def effective_rank(Z: np.ndarray) -> float:
    """
    Effective rank of a matrix Z [N, d].

    EffRank = exp( H(p) )  where  p_i = s_i / sum(s)  (normalised singular vals)
    H(p) = -sum(p * log(p))  (Shannon entropy of singular value spectrum)

    Properties:
      • EffRank = 1   → all variance in a single direction (collapsed)
      • EffRank = d   → perfectly uniform spectrum (random / isotropic)
      • Normalised EffRank = EffRank / d  ∈ (0, 1]

    Interpretation for DDA:
      • High normalised EffRank (→1) = isotropic noise = subspace NOT semantically
        used, just random.  DDA should SHRINK.
      • Low normalised EffRank (→0) = most variance in few dims = subspace IS
        semantically focused.  If accuracy is also low, it's capacity-starved
        → DDA should GROW.
    """
    Z = Z - Z.mean(axis=0, keepdims=True)
    try:
        _, s, _ = np.linalg.svd(Z, full_matrices=False)
    except np.linalg.LinAlgError:
        return 0.5

    s = s[s > 1e-10]
    if len(s) == 0:
        return 0.0

    p   = s / (s.sum() + 1e-12)
    H   = -np.sum(p * np.log(p + 1e-12))
    er  = float(np.exp(H))
    d   = Z.shape[1]
    return er / d   # normalised to [0,1]


# ==============================================================================
#  FIX 3 — WITHIN-SUBSPACE ORTHOGONALITY LOSS
# ==============================================================================

def subspace_orthogonality_loss(z_clean: torch.Tensor,
                                 dims: Dict[str, int],
                                 lambda_orth: float = 0.02,
                                 color_orth_mult: float = 1.0,
                                 active_concepts: Optional[List[str]] = None
                                 ) -> torch.Tensor:
    """
    Penalises off-diagonal correlations WITHIN each concept subspace.

    For each concept c with subspace Z_c ∈ R^{N×d_c}:
      L_orth_c = w_c * || off_diag(Z_c^T Z_c / N) ||_F^2

    color_orth_mult: extra multiplier applied ONLY to the color block.
      In Phase 3+, set to 3.0 — forces the color subspace to develop
      multiple independent discriminative directions rather than collapsing
      to a shared manifold, which is the primary failure mode at 24D.

    Without this, even with the block-diagonal projection, all color dims
    can collapse to the same direction, giving effectively 1 degree of
    freedom for 8-class discrimination.

    v3.1 addition: `active_concepts` restricts the penalty to concepts
    that have already entered the curriculum. Before a concept is
    introduced its subspace holds noise; decorrelating noise serves no
    purpose and only consumes gradient budget. Pass None to apply the
    penalty to all concepts (legacy behaviour).
    """
    b, K, total = z_clean.shape
    Z = z_clean.reshape(b * K, total)   # [N, 128]

    loss  = torch.tensor(0.0, device=z_clean.device)
    start = 0
    for c in CONCEPT_ORDER:
        d   = dims[c]
        Z_c = Z[:, start:start + d]   # [N, d_c]
        start += d

        # v3.1 — skip concepts that have not entered the curriculum yet.
        if active_concepts is not None and c not in active_concepts:
            continue

        N   = Z_c.shape[0]
        Z_c = Z_c - Z_c.mean(dim=0, keepdim=True)
        cov = (Z_c.T @ Z_c) / (N - 1 + 1e-8)
        eye = torch.eye(d, device=z_clean.device)
        off_diag = cov * (1 - eye)
        concept_weight = color_orth_mult if c == 'color' else 1.0
        loss = loss + concept_weight * off_diag.pow(2).sum() / (d * (d - 1) + 1e-8)

    return lambda_orth * loss


# ==============================================================================
#  COLOR CENTROID SEPARATION LOSS  (Phase 3+)
# ==============================================================================

def color_centroid_separation_loss(
    z_clean: torch.Tensor,
    pred_logits: dict,
    targets: torch.Tensor,
    concept_mask: torch.Tensor,
    is_labeled: torch.Tensor,
    dims: Dict[str, int],
    margin: float = 1.0,
    weight: float = 0.10,
) -> torch.Tensor:
    """
    Class-conditional centroid separation loss for the color subspace.

    For each pair of color classes (i, j), penalises when the L2 distance
    between their mean z_color vectors falls below `margin`:

        L_centroid = Σ_{i<j}  max(0,  margin  −  ||μ_i − μ_j||₂)²

    This directly addresses the 8-class separation problem that dimension
    engineering alone cannot solve at 1% supervision:
    • It does NOT require more dimensions — it reshapes the geometry of the
      existing subspace so the 8 class directions are pushed apart.
    • Only runs on labeled samples (is_labeled mask), so it has no effect on
      the 99% unlabeled majority — it amplifies every labeled color sample.
    • The margin of 1.0 is in z-space units.  With sigma_color ≈ 0.06 and
      typical z magnitudes of ~0.3, this enforces ~3σ class separation.

    Returns 0.0 if fewer than 2 distinct color classes are present in the batch.
    """
    labeled = is_labeled.bool()
    if labeled.sum() < 2:
        return torch.tensor(0.0, device=z_clean.device)

    # Extract color subspace for labeled samples only
    # z_clean: [B, K, total_dim]  — take labeled samples, then flatten slots
    z_labeled = z_clean[labeled]       # [B_lab, K, total]
    tgt_lab   = targets[labeled]       # [B_lab, max_obj, 15]
    cmask_lab = concept_mask[labeled]  # [B_lab, max_obj]

    # Compute color start offset
    color_start = sum(dims[c] for c in CONCEPT_ORDER if c != 'color'
                      and CONCEPT_ORDER.index(c) < CONCEPT_ORDER.index('color'))
    # Correct: iterate in order
    c_start = 0
    for c in CONCEPT_ORDER:
        if c == 'color':
            break
        c_start += dims[c]
    c_end = c_start + dims['color']

    # Collect (z_color_vector, color_class_idx) pairs via Hungarian matching
    # Use a simplified assignment: for each labeled sample, match objects to slots
    # by taking the top-K assigned slots from the concept_mask
    color_vecs: List[torch.Tensor] = []
    color_cls:  List[int]          = []

    b_lab = z_labeled.shape[0]
    for i in range(b_lab):
        n_real = int(cmask_lab[i].sum().item())
        if n_real == 0:
            continue
        # Use ground-truth color class for each real object
        for obj_idx in range(n_real):
            col_oh = tgt_lab[i, obj_idx, CONCEPT_SLICES['color']]  # [8]
            if col_oh.sum() < 0.5:
                continue
            cls_idx = col_oh.argmax().item()
            # Use the corresponding slot — approximate by taking slot with
            # highest color prediction confidence for this class
            slot_logits = pred_logits['color'][labeled][i]  # [K, 8]
            best_slot   = slot_logits[:, cls_idx].argmax().item()
            z_vec = z_labeled[i, best_slot, c_start:c_end]  # [d_color]
            color_vecs.append(z_vec)
            color_cls.append(int(cls_idx))

    if len(color_vecs) < 2:
        return torch.tensor(0.0, device=z_clean.device)

    # Compute per-class centroids
    centroids: Dict[int, torch.Tensor] = {}
    for vec, cls in zip(color_vecs, color_cls):
        if cls not in centroids:
            centroids[cls] = []
        centroids[cls].append(vec)
    for cls in centroids:
        centroids[cls] = torch.stack(centroids[cls]).mean(0)  # [d_color]

    cls_keys = sorted(centroids.keys())
    if len(cls_keys) < 2:
        return torch.tensor(0.0, device=z_clean.device)

    # Pairwise margin loss
    sep_loss = torch.tensor(0.0, device=z_clean.device)
    n_pairs  = 0
    for ii in range(len(cls_keys)):
        for jj in range(ii + 1, len(cls_keys)):
            ci = cls_keys[ii]; cj = cls_keys[jj]
            dist = (centroids[ci] - centroids[cj]).norm(p=2)
            sep_loss = sep_loss + F.relu(margin - dist).pow(2)
            n_pairs += 1

    if n_pairs == 0:
        return torch.tensor(0.0, device=z_clean.device)

    return weight * sep_loss / n_pairs

# ==============================================================================
#  HYBRID COLOR MANIFOLD LOSS  (HLS-style: Center Loss + Centroid Separation)
#  Based on: Cheng et al., "Hybrid-loss supervision for deep neural network",
#  Neurocomputing 388 (2020) 78-89.
#
#  Architecture fit for D-OCB:
#  ─────────────────────────────────────────────────────────────────────────────
#  The original HLS paper combines Softmax + Center Loss + Weighted Loss on a
#  SHARED FC layer so all three gradients act on the same weight simultaneously.
#  We inherit that exact spirit here: both the Center Loss and the Separation
#  Loss act on the SAME z_color slice through a single forward pass.
#
#  Key differences from the batch-only centroid approach:
#  1. GLOBAL EMA centroids — at 1% supervision a single batch may contain only
#     1–2 labeled colors.  Batch-computed centroids are too noisy to push apart.
#     We maintain per-class running means with exponential decay (alpha=0.99).
#  2. DDA-aware slicing — the color subspace shrinks/grows via SVD reallocation.
#     The centroid tensor is always sliced to [:, :active_dim] before the loss.
#  3. SVD projection at reallocation — when the DDA shrinks the color subspace
#     the centroid matrix is projected through the same truncated-SVD basis so
#     centroids remain meaningful in the new geometry.
# ==============================================================================

class EMAColorCentroidManager:
    """
    Maintains exponential moving-average (EMA) centroids for each of the 8 CLEVR
    color classes in the color concept subspace.

    Designed for extreme weak supervision (1%): batch-level centroids are too
    noisy to push apart.  The EMA integrates evidence across many batches.

    Args:
        num_classes:  number of color classes (8 for CLEVR)
        max_color_dim: maximum possible color subspace dimensionality
                       (104 for Hard-First config; 64 for Easy-First).
                       The buffer is always allocated at max size and sliced.
        alpha:        EMA decay factor.  0.99 = slow, stable integration.
                      Lower values (0.9) respond faster but are noisier.
    """

    def __init__(self, num_classes: int = 8, max_color_dim: int = 104,
                 alpha: float = 0.99):
        self.num_classes   = num_classes
        self.max_color_dim = max_color_dim
        self.alpha         = alpha

        # Orthogonal init: start with well-separated centroids so Separation
        # Loss is already pulling against a geometrically distinct starting
        # point rather than random collapsed noise.
        raw = torch.randn(num_classes, max_color_dim)
        Q, _ = torch.linalg.qr(raw.T)          # Q: [max_dim, num_classes]
        self._centroids = Q.T.contiguous()       # [num_classes, max_dim]

        # count[c] = number of EMA updates class c has received; used to detect
        # unseen classes (count == 0 means centroid is still the random init)
        self._count = torch.zeros(num_classes, dtype=torch.long)

    @property
    def device(self):
        return self._centroids.device

    def to(self, device):
        self._centroids = self._centroids.to(device)
        self._count     = self._count.to(device)
        return self

    def get_active(self, active_dim: int) -> torch.Tensor:
        """Returns centroids sliced to the currently active color dim.
        Shape: [num_classes, active_dim]"""
        return self._centroids[:, :active_dim]

    @torch.no_grad()
    def update(self, color_vecs: torch.Tensor, color_labels: torch.Tensor):
        """
        Update EMA centroids from a batch of labeled color vectors.

        Args:
            color_vecs:   [N, active_dim]  — z_color for labeled objects
            color_labels: [N]              — integer color class index (0–7)
        """
        if color_vecs.shape[0] == 0:
            return
        active_dim = color_vecs.shape[1]

        for cls in range(self.num_classes):
            mask = (color_labels == cls)
            if mask.sum() == 0:
                continue
            batch_mean = color_vecs[mask].mean(0)          # [active_dim]
            old        = self._centroids[cls, :active_dim] # [active_dim]

            if self._count[cls] == 0:
                # First observation: initialise directly, skip EMA for this class
                self._centroids[cls, :active_dim] = batch_mean
            else:
                self._centroids[cls, :active_dim] = (
                    self.alpha * old + (1.0 - self.alpha) * batch_mean)
            self._count[cls] += 1

    @torch.no_grad()
    def apply_lda_projection(self, new_dim: int,
                              within_class_cov: Optional[torch.Tensor] = None,
                              eps: float = 1e-6):
        """
        THEOREM 2 — Fisher's LDA Shrinkage.

        Replaces apply_svd_projection().  Projects centroids through the
        LDA basis that MAXIMISES the between-class / within-class scatter ratio
        instead of the SVD basis (which maximises total variance, dominated by
        the 99 % unlabelled reconstruction noise).

        The 8 colour class centroids remain maximally separated in the new
        lower-dimensional space — SVD cannot guarantee this.

        Args:
            new_dim:            target colour subspace dimensionality
            within_class_cov:   optional [old_dim, old_dim] within-class
                                covariance from labeled data; if None, uses
                                a ridge-regularised diagonal approximation.
            eps:                ridge coefficient for S_W stability
        """
        apply_lda_projection_to_manager(self, new_dim,
                                         within_class_cov=within_class_cov,
                                         eps=eps)

    # Keep old name as alias for backward compatibility with any call sites
    def apply_svd_projection(self, V_k: torch.Tensor):
        """
        Legacy alias — redirects to apply_lda_projection().
        V_k is accepted but ignored; LDA recomputes the projection from
        the current EMA centroids, which is more discriminative.
        """
        new_dim = V_k.shape[0]
        print(f"[EMACenter] apply_svd_projection() redirected to LDA: {V_k.shape[1]}D → {new_dim}D")
        self.apply_lda_projection(new_dim)


class HybridColorManifoldLoss(nn.Module):
    """
    Hybrid Manifold Loss for the D-OCB color subspace.

    Implements the HLS philosophy (Cheng et al. 2020): two complementary loss
    functions acting on the SAME latent representation simultaneously —
    both gradients update the same color subspace weights in one pass.

      L_hybrid = lambda_center * L_center  +  lambda_sep * L_separation

    Component 1 — Center Loss (intra-class compactness):
      Pulls each labeled color vector tightly to its global EMA centroid.
      L_center = (1/N) * sum_i || z_i - mu_{y_i} ||^2
      Gradient: dL/dz_i = z_i - mu_{y_i}  (same as Wen et al. 2016)
      Effect: forces the sparse 1% labeled examples to snap into dense clusters.

    Component 2 — Centroid Separation Loss (inter-class margin):
      Pushes all 8 EMA centroids at least `margin` apart in L2.
      L_sep = (1/P) * sum_{i<j} max(0, margin - ||mu_i - mu_j||_2)^2
      This creates "gravitational wells" that future labeled examples fall into.

    DDA compatibility:
      Both losses receive `active_dim` and slice the centroid tensor accordingly.
      The centroid manager is NOT a model parameter — it lives outside the model
      so it survives DDA reallocation without being rebuilt.

    Args:
        num_classes:   8 for CLEVR color
        margin:        minimum L2 distance required between different centroids
        center_weight: lambda_center  (Center Loss scale)
        sep_weight:    lambda_sep     (Separation Loss scale)
    """

    def __init__(self, num_classes: int = 8, margin: float = 2.0,
                 center_weight: float = 0.1, sep_weight: float = 1.0):
        super().__init__()
        self.num_classes   = num_classes
        self.margin        = margin
        self.center_weight = center_weight
        self.sep_weight    = sep_weight

    def forward(self,
                features:  torch.Tensor,   # [N, active_dim]
                labels:    torch.Tensor,   # [N]  int64 color class
                centroids: torch.Tensor,   # [num_classes, active_dim]
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            features:  Labeled color latent vectors for this batch.
            labels:    Integer color class indices.
            centroids: Global EMA centroids (already sliced to active_dim).

        Returns:
            (total_loss, center_loss, sep_loss)
        """
        device = features.device

        # ── 1. Center Loss (Intra-class compactness) ──────────────────────────
        if features.shape[0] > 0:
            batch_centroids = centroids[labels]       # [N, active_dim]
            center_loss = F.mse_loss(features, batch_centroids, reduction='mean')
        else:
            center_loss = torch.tensor(0.0, device=device)

        # ── 2. Centroid Separation Loss (Inter-class margin) ──────────────────
        # Pairwise squared L2 distances between all class centroids
        # centroids: [C, D]
        # diff[i,j] = centroids[i] - centroids[j]
        diff          = centroids.unsqueeze(1) - centroids.unsqueeze(0)  # [C,C,D]
        dist_sq       = diff.pow(2).sum(dim=-1)                          # [C,C]

        # Margin penalty on SQUARED distance (consistent with Wen et al. formulation)
        penalty       = torch.clamp(self.margin - dist_sq, min=0.0)

        # Mask diagonal (self-distance = 0, would always trigger penalty)
        diag_mask     = torch.eye(self.num_classes, device=device).bool()
        sep_loss      = penalty[~diag_mask].mean()

        # ── 3. Combine ────────────────────────────────────────────────────────
        total = self.center_weight * center_loss + self.sep_weight * sep_loss

        return total, center_loss, sep_loss


def extract_color_vecs_and_labels(
    z_clean:      torch.Tensor,       # [B, K, total_dim]
    pred_logits:  Dict[str, torch.Tensor],
    targets:      torch.Tensor,       # [B, max_obj, 15]
    concept_mask: torch.Tensor,       # [B, max_obj]
    is_labeled:   torch.Tensor,       # [B]
    dims:         Dict[str, int],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Extracts color subspace vectors and integer labels for ALL labeled objects
    in the batch via best-slot assignment.

    Returns:
        color_vecs:   [N_labeled_objects, d_color]
        color_labels: [N_labeled_objects]  int64
    Returns empty tensors if no labeled objects found.
    """
    labeled = is_labeled.bool()
    if labeled.sum() == 0:
        d = dims['color']
        dev = z_clean.device
        return torch.zeros(0, d, device=dev), torch.zeros(0, dtype=torch.long, device=dev)

    z_lab     = z_clean[labeled]           # [B_lab, K, total]
    tgt_lab   = targets[labeled]           # [B_lab, max_obj, 15]
    cmask_lab = concept_mask[labeled]      # [B_lab, max_obj]
    logit_lab = pred_logits['color'][labeled]  # [B_lab, K, 8]

    # Compute color subspace start offset
    c_start = 0
    for c in CONCEPT_ORDER:
        if c == 'color':
            break
        c_start += dims[c]
    c_end = c_start + dims['color']

    color_vecs_list:   List[torch.Tensor] = []
    color_labels_list: List[int]          = []

    for i in range(z_lab.shape[0]):
        n_real = int(cmask_lab[i].sum().item())
        for obj_idx in range(n_real):
            oh = tgt_lab[i, obj_idx, CONCEPT_SLICES['color']]   # [8]
            if oh.sum() < 0.5:
                continue
            cls_idx  = int(oh.argmax().item())
            # Best-slot: slot with highest logit for this class
            best_k   = int(logit_lab[i, :, cls_idx].argmax().item())
            color_vecs_list.append(z_lab[i, best_k, c_start:c_end])
            color_labels_list.append(cls_idx)

    if not color_vecs_list:
        d = dims['color']
        dev = z_clean.device
        return torch.zeros(0, d, device=dev), torch.zeros(0, dtype=torch.long, device=dev)

    vecs   = torch.stack(color_vecs_list)                             # [N, d_color]
    labels = torch.tensor(color_labels_list, dtype=torch.long,
                          device=z_clean.device)                       # [N]
    return vecs, labels



class BlockDiagonalProjection(nn.Module):
    """
    Strictly block-diagonal projection for causal concept isolation.

    The 128-dim slot vector is PARTITIONED into non-overlapping chunks whose
    sizes EXACTLY equal the target subspace dims (16/32/64/16).  Each concept
    block is a nn.Linear that reads ONLY its own slice — gradients from the
    color head CANNOT propagate into the weights responsible for size/shape.

    This is the critical architectural requirement identified in the review:
    reading the full 128-dim slot for every head (even with separate linear
    layers) entangles all concept gradients.  Partitioning the INPUT enforces
    true structural isolation.

    When hidden_dim == sum(subspace_dims) == 128: input chunk == output dim
    for each concept (e.g. color block: Linear(64, 64)).
    When hidden_dim != sum (shouldn't happen with defaults): falls back to
    proportional partition rounded to 4-alignment.
    """
    def __init__(self, hidden_dim: int, subspace_dims: Dict[str, int]):
        super().__init__()
        self.hidden_dim    = hidden_dim
        self.subspace_dims = dict(subspace_dims)
        self._rebuild()

    def _compute_input_chunks(self) -> Dict[str, int]:
        total = sum(self.subspace_dims.values())
        if total == self.hidden_dim:
            # Perfect alignment: input chunk == output dim.
            # Each concept block reads EXACTLY the latent dims it will produce.
            # This is the ideal block-diagonal structure.
            return dict(self.subspace_dims)
        # Fallback: proportional partition (shouldn't trigger with default dims)
        raw   = {c: (self.subspace_dims[c] / total) * self.hidden_dim
                 for c in CONCEPT_ORDER}
        chunks = {c: max(4, round(raw[c] / 4) * 4) for c in CONCEPT_ORDER}
        diff   = self.hidden_dim - sum(chunks.values())
        biggest = max(CONCEPT_ORDER, key=lambda c: self.subspace_dims[c])
        chunks[biggest] = max(4, chunks[biggest] + diff)
        return chunks

    def _rebuild(self):
        self.input_chunks = self._compute_input_chunks()
        self.blocks = nn.ModuleDict({
            c: nn.Linear(self.input_chunks[c], self.subspace_dims[c], bias=True)
            for c in CONCEPT_ORDER
        })

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        chunks = h.split([self.input_chunks[c] for c in CONCEPT_ORDER], dim=-1)
        return torch.cat([self.blocks[c](chunks[i])
                          for i, c in enumerate(CONCEPT_ORDER)], dim=-1)

    @torch.no_grad()
    def transfer_from(self, old: 'BlockDiagonalProjection',
                      warmup_mask: Dict[str, Optional[torch.Tensor]]):
        # ── THEOREM 1 (Johnson-Lindenstrauss): replace SVD truncation with ──────
        # distance-preserving Gaussian random projection.  JL is oblivious to
        # the dominant unsupervised variance; it preserves pairwise L2 distances
        # between the 8 EMA colour centroids regardless of lighting/shading noise.
        transfer_from_jl(old, self, warmup_mask, concept_order=CONCEPT_ORDER)


# ==============================================================================
#  IMPROVED CONCEPT HEADS  (LayerNorm + residual MLP)
# ==============================================================================

def make_concept_head(d_in: int, n_classes: int) -> nn.Module:
    """
    Improved concept head: LN → Linear → GELU → Linear → LN → Linear.
    The extra depth helps with 8-class color discrimination.
    """
    hidden = max(d_in * 2, 32)
    return nn.Sequential(
        nn.LayerNorm(d_in),
        nn.Linear(d_in, hidden),
        nn.GELU(),
        nn.Dropout(0.1),
        nn.Linear(hidden, hidden // 2),
        nn.GELU(),
        nn.Linear(hidden // 2, n_classes),
    )


def make_presence_head(total_dim: int) -> nn.Module:
    """
    Deeper presence head to avoid base-rate collapse.
    Uses skip connection so gradient always flows.
    """
    return nn.Sequential(
        nn.LayerNorm(total_dim),
        nn.Linear(total_dim, 128),
        nn.GELU(),
        nn.Dropout(0.1),
        nn.Linear(128, 64),
        nn.GELU(),
        nn.Linear(64, 1),
    )


# ==============================================================================
#  IMPROVED LOSS WITH ALL FIXES
# ==============================================================================

def smoothed_bce(logits: torch.Tensor, targets: torch.Tensor,
                 smoothing: float = 0.05) -> torch.Tensor:
    """BCE with label smoothing: targets → targets*(1-ε) + ε/2."""
    soft = targets * (1 - smoothing) + 0.5 * smoothing
    return F.binary_cross_entropy_with_logits(logits, soft.float())


def hungarian_matching_loss_v2(
    pred_logits: dict, targets: torch.Tensor,
    concept_mask: torch.Tensor,
    pred_coords: torch.Tensor, true_coords: torch.Tensor,
    pred_presence: torch.Tensor,
    concept_loss_weights: Dict[str, float] = CONCEPT_LOSS_WEIGHTS,
    label_smoothing: Dict[str, float] = LABEL_SMOOTHING,
    focal_gamma: float = 2.0,
    presence_pos_weight: float = 2.5,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Enhanced Hungarian matching loss with:
    - Per-concept loss weights (color 3×)
    - Label smoothing per concept
    - Focal loss for presence (fixes base-rate collapse)
    """
    b = targets.shape[0]
    if b == 0:
        z = torch.tensor(0.0, device=targets.device)
        return z, z, z

    k = pred_logits['size'].shape[1]

    with torch.no_grad():
        cost = _build_cost_matrix(pred_logits, targets, pred_coords, true_coords)

    c_loss = coord_l = p_loss = torch.tensor(0.0, device=targets.device)

    for i in range(b):
        n_real          = int(concept_mask[i].sum().item())
        presence_target = torch.zeros(k, device=targets.device)

        if n_real > 0:
            row_ind, col_ind = linear_sum_assignment(
                cost[i, :, :n_real].cpu().numpy())
            presence_target[row_ind] = 1.0

            for cname, sl in CONCEPT_SLICES.items():
                w = concept_loss_weights[cname]
                s = label_smoothing[cname]
                c_loss = c_loss + w * smoothed_bce(
                    pred_logits[cname][i][row_ind],
                    targets[i][col_ind, sl],
                    smoothing=s,
                )

            coord_l = coord_l + F.mse_loss(
                pred_coords[i][row_ind], true_coords[i][col_ind])

        # Focal BCE for presence (fixes base-rate collapse)
        p_loss = p_loss + focal_bce_loss(
            pred_presence[i], presence_target,
            gamma=focal_gamma, pos_weight=presence_pos_weight)

    return c_loss / b, coord_l / b, p_loss / b


def l2_subspace_reg(z_clean: torch.Tensor,
                    log_sigmas: nn.ParameterDict,
                    dims: Dict[str, int] = None,
                    alpha: float = 0.5,
                    model_dims: Dict[str, int] = None) -> torch.Tensor:
    dims  = dims or model_dims or SUBSPACE_DIMS
    reg   = torch.tensor(0.0, device=z_clean.device)
    start = 0
    for c in CONCEPT_ORDER:
        d       = dims[c]
        sigma_sq = torch.exp(2 * log_sigmas[c].detach())
        reg      = reg + (z_clean[..., start:start+d].pow(2).mean() / sigma_sq)
        start   += d
    return alpha * reg


def subspace_ib_loss(z_clean: torch.Tensor, beta: float = 0.01) -> torch.Tensor:
    return beta * z_clean.pow(2).mean()


def ocb_loss_v2(
    out: dict, original: torch.Tensor,
    concepts: torch.Tensor, coords: torch.Tensor,
    concept_mask: torch.Tensor, is_labeled: torch.Tensor,
    log_sigmas: nn.ParameterDict,
    dims: Dict[str, int],
    # Loss weights
    w_recon: float = 1.0, w_concept: float = 8.0, w_coord: float = 5.0,
    w_presence: float = 5.0,
    w_l2: float = 0.5,  w_ib: float = 0.01, w_ia: float = 0.005,
    w_orth: float = 0.02,
    # Phase-3+ color-specific amplifiers (default = Phase 1/2 neutral values)
    color_concept_w: float = 3.0,     # per-concept weight for color head loss
    color_orth_mult: float = 1.0,     # extra multiplier on color block in orth loss
    w_color_centroid: float = 0.0,    # legacy centroid separation loss weight
    # Hybrid Color Manifold Loss (HLS-style Center + Separation) args
    # Pass hybrid_loss_fn=None to disable (default — backward compatible).
    hybrid_loss_fn: Optional['HybridColorManifoldLoss'] = None,
    centroid_manager: Optional['EMAColorCentroidManager'] = None,
    w_hybrid_center: float = 0.1,     # Center Loss weight within hybrid loss
    w_hybrid_sep:    float = 1.0,     # Separation Loss weight within hybrid loss
    w_hybrid_total:  float = 0.0,     # outer scale for the combined hybrid loss
    # Presence focal params
    focal_gamma: float = 2.0, presence_pos_weight: float = 2.5,
    # THEOREM 3 — RIP sparsity loss (drives colour toward sparse signal so
    # JL projection is RIP-compliant at reallocation time)
    rip_loss_fn: Optional['RIPSparsityLoss'] = None,
    current_phase: int = 1,
    # v3.1: allow the orchestrator to supply a FULL replacement dict for
    # per-concept CE weights. When None (default), the legacy behaviour
    # applies: start from CONCEPT_LOSS_WEIGHTS, override color only.
    # When a dict, it fully replaces the per-concept weights going into
    # Hungarian matching, giving the Π-driven curriculum control over
    # every concept instead of just color.
    concept_loss_weights_override: Optional[Dict[str, float]] = None,
    # v3.1: concepts that have entered the curriculum so far. If supplied,
    # the within-block decorrelation loss (subspace_orthogonality_loss) is
    # applied ONLY to these concepts. This avoids decorrelating the noise
    # in subspaces of concepts that have no supervision signal yet, which
    # wastes gradient budget and — in the presence of slot attention —
    # can subtly steer slot features away from the geometric cues those
    # subspaces will later need to classify.
    active_concepts: Optional[List[str]] = None,
) -> Tuple[torch.Tensor, dict]:

    recon_loss = F.mse_loss(out['recon_combined'], original)

    labeled       = is_labeled.bool()
    label_frac    = labeled.float().mean().clamp(min=0.0, max=1.0)
    reg_gate      = (label_frac + 0.05).clamp(max=1.0)

    l2_loss    = l2_subspace_reg(out['z_clean'], log_sigmas, dims, w_l2)    * reg_gate
    ib_loss    = subspace_ib_loss(out['z_clean'], w_ib)                     * reg_gate
    ia_loss    = interaction_asymmetry_loss(out['masks'], w_ia)
    # Pass color_orth_mult so Phase 3 triples the penalty on the color block.
    # v3.1: also pass active_concepts so inactive subspaces (noise) aren't
    # penalised for lack of decorrelation.
    orth_loss  = subspace_orthogonality_loss(
        out['z_clean'], dims, w_orth,
        color_orth_mult=color_orth_mult,
        active_concepts=active_concepts) * reg_gate

    c_loss  = torch.tensor(0.0, device=original.device)
    co_loss = torch.tensor(0.0, device=original.device)
    p_loss  = torch.tensor(0.0, device=original.device)

    # Build per-concept weight dict.
    # v3.1: if an override dict is supplied, use it verbatim — this gives
    # the Π-driven curriculum full control over each concept's CE weight.
    # Otherwise keep legacy behaviour: start from CONCEPT_LOSS_WEIGHTS,
    # override only color with color_concept_w.
    if concept_loss_weights_override is not None:
        concept_loss_weights_phase = dict(concept_loss_weights_override)
        # Still allow color_concept_w to further multiply color's weight if
        # explicitly set (so the legacy color-amp CLI knob keeps working).
        if color_concept_w != 3.0:   # non-default → user explicitly asked for it
            concept_loss_weights_phase['color'] = float(color_concept_w)
    else:
        concept_loss_weights_phase = dict(CONCEPT_LOSS_WEIGHTS)
        concept_loss_weights_phase['color'] = color_concept_w

    labeled = is_labeled.bool()
    if labeled.sum() > 0:
        lpl = {k: v[labeled] for k, v in out['pred_logits'].items()}
        c_loss, co_loss, p_loss = hungarian_matching_loss_v2(
            lpl, concepts[labeled], concept_mask[labeled],
            out['pred_coords'][labeled], coords[labeled],
            out['pred_presence_logits'][labeled],
            concept_loss_weights=concept_loss_weights_phase,
            focal_gamma=focal_gamma, presence_pos_weight=presence_pos_weight,
        )

    # Centroid separation loss — only active when w_color_centroid > 0 (Phase 3+)
    centroid_loss = torch.tensor(0.0, device=original.device)
    if w_color_centroid > 0.0:
        centroid_loss = color_centroid_separation_loss(
            out['z_clean'], out['pred_logits'], concepts, concept_mask,
            is_labeled, dims, margin=1.0, weight=w_color_centroid,
        )

    # ── Hybrid Color Manifold Loss (HLS-style Center + Separation) ────────────
    # Activated when w_hybrid_total > 0 AND both hybrid_loss_fn and
    # centroid_manager are provided.  The two components act simultaneously on
    # the same z_color slice, matching the HLS shared-FC philosophy.
    hybrid_loss      = torch.tensor(0.0, device=original.device)
    hybrid_center_v  = torch.tensor(0.0, device=original.device)
    hybrid_sep_v     = torch.tensor(0.0, device=original.device)

    if (w_hybrid_total > 0.0
            and hybrid_loss_fn is not None
            and centroid_manager is not None):
        # Extract labeled color vectors + integer labels from this batch
        color_vecs, color_labels = extract_color_vecs_and_labels(
            out['z_clean'], out['pred_logits'], concepts, concept_mask,
            is_labeled, dims)

        if color_vecs.shape[0] > 0:
            active_dim = dims['color']
            # Slice centroids to the current DDA-active dimensionality
            active_centroids = centroid_manager.get_active(active_dim).to(original.device)

            # Update EMA centroids (no_grad — purely a running statistic)
            centroid_manager.update(color_vecs.detach(), color_labels)

            # Set per-component weights on the loss module for this call
            hybrid_loss_fn.center_weight = w_hybrid_center
            hybrid_loss_fn.sep_weight    = w_hybrid_sep

            total_h, hybrid_center_v, hybrid_sep_v = hybrid_loss_fn(
                color_vecs, color_labels, active_centroids)
            hybrid_loss = w_hybrid_total * total_h

    # ── THEOREM 3 — RIP Sparsity Loss ─────────────────────────────────────────
    # Drives colour subspace toward structural sparsity during Phase A/B so that
    # the subsequent JL compression (Theorem 1) is RIP-compliant and cannot
    # destroy the 8-class colour geometry.  Active only in phases 1 & 2.
    rip_loss = torch.tensor(0.0, device=original.device)
    if rip_loss_fn is not None:
        rip_loss = rip_loss_fn(out['z_clean'], dims,
                               current_phase=current_phase,
                               active_phases=[1, 2])

    total = (w_recon * recon_loss + w_concept * c_loss + w_coord * co_loss
           + w_presence * p_loss + l2_loss + ib_loss + ia_loss + orth_loss
           + centroid_loss + hybrid_loss + rip_loss)

    return total, {
        'total':         total.item(),
        'recon':         recon_loss.item(),
        'l2':            l2_loss.item(),
        'ib':            ib_loss.item(),
        'ia':            ia_loss.item(),
        'orth':          orth_loss.item(),
        'rip':           rip_loss.item() if isinstance(rip_loss, torch.Tensor) else 0.0,
        'centroid':      centroid_loss.item() if isinstance(centroid_loss, torch.Tensor) else centroid_loss,
        'hybrid':        hybrid_loss.item()   if isinstance(hybrid_loss,  torch.Tensor) else 0.0,
        'hybrid_center': hybrid_center_v.item() if isinstance(hybrid_center_v, torch.Tensor) else 0.0,
        'hybrid_sep':    hybrid_sep_v.item()    if isinstance(hybrid_sep_v,    torch.Tensor) else 0.0,
        'concept':  c_loss.item()  if isinstance(c_loss,  torch.Tensor) else c_loss,
        'coord':    co_loss.item() if isinstance(co_loss, torch.Tensor) else co_loss,
        'presence': p_loss.item()  if isinstance(p_loss,  torch.Tensor) else p_loss,
    }


# ==============================================================================
#  MAIN MODEL — OCB_SlotVAE_V2
# ==============================================================================

class OCB_SlotVAE_V2(nn.Module):
    """
    Fixed OCB SlotVAE addressing all four diagnosed failures.
    Compatible with dynamic reallocation (same reallocate() interface).
    """

    DEFAULT_LOG_SIGMAS = {
        'size': math.log(0.15), 'shape': math.log(0.10),
        'color': math.log(0.06), 'material': math.log(0.12),
    }

    def __init__(self, num_slots: int = 10, backbone_type: str = 'dino',
                 subspace_dims: Optional[Dict[str, int]] = None,
                 decoder_resolution: Optional[Tuple[int,int]] = None):
        super().__init__()
        self.num_slots         = num_slots
        self.hidden_dim        = 128
        self.backbone_type     = backbone_type
        if decoder_resolution is None:
            decoder_resolution = (8, 8) if backbone_type == 'cnn' else (28, 28)
        self.decoder_resolution = decoder_resolution
        self.subspace_dims     = dict(subspace_dims or SUBSPACE_DIMS_DEFAULT)
        assert sum(self.subspace_dims.values()) == TOTAL_LATENT

        self._build_backbone()
        self.slot_attention = SlotAttention(num_slots, 128, iters=3, hidden_dim=128)
        self.to_z_clean     = BlockDiagonalProjection(128, self.subspace_dims)
        self.log_sigmas     = nn.ParameterDict({
            c: nn.Parameter(torch.tensor(v), requires_grad=True)
            for c, v in self.DEFAULT_LOG_SIGMAS.items()
        })
        self._build_decoder(decoder_resolution)
        self._build_heads()
        self.warmup_dims:           Dict[str, Optional[torch.Tensor]] = {c: None for c in CONCEPT_ORDER}
        self.warmup_steps_remaining: int = 0
        self._sigmas_calibrated:     bool = False

    def _build_backbone(self):
        if self.backbone_type == 'dino':
            self.backbone   = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
            for p in self.backbone.parameters(): p.requires_grad = False
            self.input_proj = nn.Linear(384, 128)
            self.enc_pos    = SoftPositionEmbed(128, (16, 16))
        elif self.backbone_type == 'resnet':
            import torchvision
            resnet          = torchvision.models.resnet50(pretrained=True)
            self.backbone   = nn.Sequential(*list(resnet.children())[:-2])
            for p in self.backbone.parameters(): p.requires_grad = False
            self.input_proj = nn.Conv2d(2048, 128, kernel_size=1)
            self.enc_pos    = SoftPositionEmbed(128, (7, 7))
        else:
            self.enc = nn.Sequential(
                nn.Conv2d(3,128,5,1,2), nn.ReLU(True),
                nn.Conv2d(128,128,5,2,2), nn.ReLU(True),
                nn.Conv2d(128,128,5,2,2), nn.ReLU(True),
                nn.Conv2d(128,128,5,2,2), nn.ReLU(True),
            )
            self.enc_pos = SoftPositionEmbed(128, (8,8))

    def _build_decoder(self, res):
        self.decoder = SpatialBroadcastDecoder(
            slot_dim=TOTAL_LATENT, hidden_dim=128, initial_resolution=res)

    def _build_heads(self):
        self.concept_heads = nn.ModuleDict({
            c: make_concept_head(self.subspace_dims[c], n)
            for c, n in LATENT_PARTITIONS.items()
        })
        self.existence_head = make_presence_head(TOTAL_LATENT)
        self.coord_head     = nn.Sequential(
            nn.Linear(TOTAL_LATENT, 64), nn.ReLU(True), nn.Linear(64, 2), nn.Tanh())

    def _encode(self, x):
        if self.backbone_type == 'dino':
            feat = self.backbone.forward_features(x)['x_norm_patchtokens']
            proj = self.input_proj(feat)
            b,n,c = proj.shape; hw = int(math.sqrt(n))
            feat  = proj.transpose(1,2).reshape(b,c,hw,hw)
        elif self.backbone_type == 'resnet':
            feat = self.input_proj(self.backbone(x))
        else:
            feat = self.enc(x)
        return self.enc_pos(feat).flatten(2).permute(0,2,1)

    def _inject_noise(self, z_clean):
        if not self.training: return z_clean
        parts, start = [], 0
        for c in CONCEPT_ORDER:
            d = self.subspace_dims[c]
            sigma = torch.exp(self.log_sigmas[c])
            sub   = z_clean[..., start:start+d]
            parts.append(sub + sigma * torch.randn_like(sub))
            start += d
        return torch.cat(parts, dim=-1)

    def _concept_logits(self, z):
        result, start = {}, 0
        for c in CONCEPT_ORDER:
            d = self.subspace_dims[c]
            result[c] = self.concept_heads[c](z[..., start:start+d])
            start += d
        return result

    def forward(self, x, leaky_alpha: float = 0.05):
        tokens  = self._encode(x)
        slots   = self.slot_attention(tokens)
        z_clean = self.to_z_clean(slots)
        z       = self._inject_noise(z_clean)
        # FIX 1 — Leaky Gradient Stop (see DynamicOCB_SlotVAE.forward for details)
        z_for_decoder   = z.detach() * (1.0 - leaky_alpha) + z * leaky_alpha
        recon, _, masks = self.decoder(z_for_decoder)
        return {
            'recon_combined':       recon,
            'masks':                masks,
            'z_clean':              z_clean,
            'z':                    z,
            'pred_logits':          self._concept_logits(z),
            'pred_coords':          self.coord_head(z),
            'pred_presence_logits': self.existence_head(z).squeeze(-1),
            'mu':                   z_clean,
            'logvar':               None,
        }

    def apply_warmup_mask(self):
        if self.warmup_steps_remaining <= 0: return
        with torch.no_grad():
            for c, mask in self.warmup_dims.items():
                if mask is None: continue
                b = self.to_z_clean.blocks[c]
                if b.weight.grad is not None: b.weight.grad[mask] = 0
                if b.bias.grad   is not None: b.bias.grad[mask]   = 0
        self.warmup_steps_remaining -= 1
        if self.warmup_steps_remaining == 0:
            self.warmup_dims = {c: None for c in CONCEPT_ORDER}

    @torch.no_grad()
    def reallocate(self, new_dims: Dict[str, int], warmup_steps: int = 100) -> bool:
        if new_dims == self.subspace_dims: return False
        assert sum(new_dims.values()) == TOTAL_LATENT
        device = next(self.parameters()).device
        print(f"\n[V2] REALLOCATION: {dict(self.subspace_dims)} → {dict(new_dims)}")

        old_proj   = copy.deepcopy(self.to_z_clean)
        old_heads  = copy.deepcopy(self.concept_heads)
        old_exist  = copy.deepcopy(self.existence_head)
        old_coord  = copy.deepcopy(self.coord_head)
        old_dims   = dict(self.subspace_dims)

        self.subspace_dims = dict(new_dims)
        new_warmup = {c: None for c in CONCEPT_ORDER}

        # Rebuild & transfer projection
        self.to_z_clean = BlockDiagonalProjection(128, self.subspace_dims).to(device)
        self.to_z_clean.transfer_from(old_proj, new_warmup)

        # Rebuild concept heads (transfer first linear only)
        self.concept_heads = nn.ModuleDict()
        for c, n_cls in LATENT_PARTITIONS.items():
            head = make_concept_head(new_dims[c], n_cls).to(device)
            # Best-effort weight copy for the first projection layer
            old_first = old_heads[c][1]   # Linear(d_old, hidden_old)
            new_first = head[1]           # Linear(d_new, hidden_new)
            _safe_copy_linear(old_first, new_first)
            self.concept_heads[c] = head

        # Rebuild existence + coord heads (reinitialise — small enough to be fast)
        self.existence_head = make_presence_head(TOTAL_LATENT).to(device)
        self.coord_head     = nn.Sequential(
            nn.Linear(TOTAL_LATENT,64), nn.ReLU(True), nn.Linear(64,2), nn.Tanh()
        ).to(device)
        _safe_copy_linear(old_exist[1], self.existence_head[1])
        _safe_copy_linear(old_coord[0], self.coord_head[0])

        self.warmup_dims            = new_warmup
        self.warmup_steps_remaining = warmup_steps
        print(f"[V2] Reallocation complete. Warmup: {warmup_steps} steps.")
        return True

    @torch.enable_grad()
    def calibrate_sigmas(self, loader, device, n_steps=300, lr=3e-3):
        if self._sigmas_calibrated: return
        print("[V2] Calibrating sigma floors on labeled subset...")
        opt = torch.optim.Adam(self.log_sigmas.parameters(), lr=lr)
        self.train(); step = 0
        while step < n_steps:
            for imgs, concepts, coords, c_mask, is_labeled in loader:
                lx = is_labeled.bool()
                if lx.sum() == 0: continue
                imgs     = imgs[lx].to(device)
                concepts = concepts[lx].to(device)
                c_mask   = c_mask[lx].to(device)
                coords   = coords[lx].to(device)
                with torch.no_grad():
                    tokens = self._encode(imgs)
                    slots  = self.slot_attention(tokens)
                    z_c    = self.to_z_clean(slots)
                z    = self._inject_noise(z_c)
                loss = _compute_concept_loss_only(
                    self._concept_logits(z), concepts, c_mask, self.coord_head(z), coords)
                opt.zero_grad(); loss.backward(); opt.step()
                step += 1
                if step >= n_steps: break
        for p in self.log_sigmas.parameters(): p.requires_grad_(False)
        self._sigmas_calibrated = True
        vals = {c: round(torch.exp(self.log_sigmas[c]).item(),4) for c in CONCEPT_ORDER}
        print(f"[V2] Calibrated σ: {vals}")


def _safe_copy_linear(src: nn.Linear, dst: nn.Linear):
    with torch.no_grad():
        r = min(src.weight.shape[0], dst.weight.shape[0])
        c = min(src.weight.shape[1], dst.weight.shape[1])
        dst.weight[:r, :c].copy_(src.weight[:r, :c])
        if dst.bias is not None and src.bias is not None:
            dst.bias[:r].copy_(src.bias[:r])


# ==============================================================================
#  FIXED DDA — effective rank + 30-epoch warmup gate
# ==============================================================================

@dataclass
class ReallocEvent:
    """
    Records a single reallocation decision for logging and plotting.

    v4 (RQ4 — DDA failure analysis): now carries pre/post diagnostic metrics
    captured ONLY when ExperimentConfig.diagnostic_mode is True.  The metrics
    document the "SVD transfer destroys discriminative subspace" claim:

      effective_rank_before/after  — entropy-based (current DDA signal).
      discriminative_rank_before/after — min components needed to recover
        90% of pre-transfer linear-probe accuracy on the labeled subset.
        Standard DDA looks fine on effective_rank but DIES on discriminative
        rank — that gap is the whole RQ4 story.
      linear_probe_acc_before/after — labeled-data accuracy from a sklearn
        LogisticRegression fit on the concept subspace.
    """
    epoch:        int
    old_dims:     Dict[str, int]
    new_dims:     Dict[str, int]
    decisions:    Dict[str, str]
    slopes:       Dict[str, float]
    utilisations: Dict[str, float]

    # ── RQ4 diagnostic snapshots (populated only when diagnostic_mode=True) ──
    effective_rank_before:     Optional[Dict[str, float]] = None
    effective_rank_after:      Optional[Dict[str, float]] = None
    discriminative_rank_before: Optional[Dict[str, int]]  = None
    discriminative_rank_after:  Optional[Dict[str, int]]  = None
    linear_probe_acc_before:    Optional[Dict[str, float]] = None
    linear_probe_acc_after:     Optional[Dict[str, float]] = None


class DynamicDimensionAllocator:
    """
    Accuracy-Driven Dimension Redistributor (ADDR) — Shrink-First Edition.

    Core insight from experimental evidence
    ────────────────────────────────────────
    Growing a concept's dims does NOT reliably improve its accuracy:
      • log4 (color 32→24 dims):  color acc 33.6% → 37.7%  (+4.1pp) WORKS
      • log5 (color 32→96 dims):  color acc 24.5% → 22.1%  (-2.4pp) FAILS
      • log5 (color at 96 dims):  color acc plateaus 33-37% — same as at 24 dims
      • Growing to 96 dims CRUSHED size/material to 8 dims, destabilising them

    The color problem is NOT a capacity problem.  Giving 75% of all dims to color
    while starving other concepts hurts overall model quality without proportionate
    color gains.  The fix is a shrink-first probe with response tracking.

    Decision logic — Shrink-First with Response Tracking
    ─────────────────────────────────────────────────────
    For each stagnant receiver (low acc, below mean, flat slope):

      Phase 1 — PROBE SHRINK:
        Reduce receiver dims by step. Give freed dims to a high-acc donor.
        Observe for trial_window epochs.
        If acc improves > response_thresh: SHRINK WORKED — keep shrinking.
        (Counterintuitive but data-proven: compression forces discriminative learning)

      Phase 2 — SWITCH TO GROW if shrink failed:
        If acc did not improve: shrink failed — give dims FROM donors TO receiver.

    Hard bounds updated from evidence:
      • ALL floors = 16 (prevents 8-dim collapse that degraded size at ep40 in log6)
      • color ceiling = 64 (96 dims gave WORSE results than 24 dims)
    """

    def __init__(self,
                 realloc_interval:    int   = 10,
                 slope_window:        int   = 5,
                 stag_thresh:         float = 0.005,
                 acc_margin:          float = 0.10,
                 min_stagnant_epochs: int   = 2,
                 realloc_step:        int   = REALLOC_STEP,
                 cooldown_epochs:     int   = 10,
                 warmup_gate:         int   = 30,
                 high_acc_floor:      float = 0.85,
                 trial_window:        int   = 10,
                 response_thresh:     float = 0.02):
        self.interval             = realloc_interval
        self.window               = slope_window
        self.stag_thresh          = stag_thresh
        self.acc_margin           = acc_margin
        self.min_stagnant_epochs  = min_stagnant_epochs
        self.step                 = realloc_step
        self.cooldown_epochs      = cooldown_epochs
        self.warmup_gate          = warmup_gate
        self.high_acc_floor       = high_acc_floor
        self.trial_window         = trial_window
        self.response_thresh      = response_thresh

        self.acc_history       = {c: deque(maxlen=slope_window + 4) for c in CONCEPT_ORDER}
        self.below_mean_streak = {c: 0 for c in CONCEPT_ORDER}
        self.cooldown          = 0
        self.events: List[ReallocEvent] = []

        # Per-concept trial state for shrink-first protocol
        self._trial: Dict[str, dict] = {
            c: {'phase': None, 'start_acc': 0.0, 'epoch': 0, 'direction': None}
            for c in CONCEPT_ORDER
        }

    def record_accuracy(self, accs: dict):
        if not accs:
            return
        vals = {c: accs[c] for c in CONCEPT_ORDER if c in accs}
        if not vals:
            return
        mean = float(np.mean(list(vals.values())))
        for c in CONCEPT_ORDER:
            if c in accs:
                self.acc_history[c].append(accs[c])
                self.below_mean_streak[c] = (
                    self.below_mean_streak[c] + 1 if accs[c] < mean else 0)

    def _slope(self, c: str) -> Optional[float]:
        h = list(self.acc_history[c])
        if len(h) < max(self.window, 3):
            return None
        x = np.arange(len(h), dtype=float)
        return float(np.polyfit(x, np.array(h), 1)[0])

    @torch.no_grad()
    def _effective_ranks(self, model, loader, device) -> Dict[str, float]:
        """
        Compute per-concept utilisation (effective rank, normalised to [0,1]).

        THEOREM 4 — Information Bottleneck / Supervised PCA:
          For the colour subspace specifically, we replace the standard
          effective_rank() (which measures I(Z_c; X) — total reconstruction
          variance, dominated by unsupervised lighting noise) with spca_color_rank()
          (which measures an approximation of I(Z_c; Y) — mutual information with
          the 8 colour class labels).

          This means the DDA's shrink/grow decisions for colour are guided by
          DISCRIMINATIVE utilisation rather than reconstruction utilisation.
          A colour subspace that perfectly separates 8 classes will look
          "low utilisation" to standard PCA (low total variance = compact clusters)
          but "high utilisation" to SPCA (high between-class / within-class ratio).

        For all other concepts (size, shape, material) standard effective_rank()
        is retained since they have fewer classes and less separation complexity.
        """
        model.eval()
        z_list,     collected   = [], 0
        labels_list              = []   # colour labels for labeled samples
        has_label_list           = []

        for batch in loader:
            if collected >= 1200:
                break
            imgs       = batch[0].to(device)
            concepts   = batch[1]           # [B, max_obj, 15] — on CPU
            is_labeled = batch[4]           # [B] bool
            with torch.no_grad():
                tokens = model._encode(imgs)
                slots  = model.slot_attention(tokens)
                z_c    = model.to_z_clean(slots)
            b, k, d = z_c.shape
            z_np = z_c.reshape(b * k, d).cpu().numpy()
            z_list.append(z_np)
            collected += b * k

            # Collect colour labels for labeled samples (slot-level: repeat
            # per slot so indexing aligns with z_list rows)
            for i in range(b):
                if is_labeled[i]:
                    # Use first real object's colour label (approximate)
                    obj_idx = 0
                    color_oh = concepts[i, obj_idx, CONCEPT_SLICES['color']]
                    cls = int(color_oh.argmax().item()) if color_oh.sum() > 0 else -1
                else:
                    cls = -1
                # Repeat for all K slots in this image
                labels_list.extend([cls] * k)
            has_label_list.extend(is_labeled.tolist())

        if not z_list:
            return {c: 0.5 for c in CONCEPT_ORDER}

        Z          = np.concatenate(z_list, axis=0)     # [N*K, total_dim]
        labels_arr = np.array(labels_list, dtype=np.int32)

        er, start = {}, 0
        for c in CONCEPT_ORDER:
            d = model.subspace_dims[c]
            Z_c = Z[:, start:start + d]
            if c == 'color':
                # THEOREM 4: SPCA for colour — discriminative I(Z_c; Y) metric
                er[c] = spca_color_rank(Z_c, labels_arr,
                                        n_classes=LATENT_PARTITIONS['color'],
                                        alpha=0.7)
            else:
                # Standard effective rank for simpler concepts
                er[c] = effective_rank(Z_c)
            start += d
        return er

    def decide(self, model, epoch: int,
               loader, device) -> Optional[Dict[str, int]]:
        """
        Shrink-first protocol:
          1. First time a concept is stagnant → probe SHRINK (compress it).
          2. After trial_window epochs, evaluate response.
             Improved? Keep shrinking. Failed? Switch to GROW.
        Freed dims always go to/from the highest-accuracy donor available.

        Phase-aware behaviour:
          Phase 1 (ep ≤ 30): DDA is gated out by warmup_gate.
          Phase 2 (ep 30–80): DDA active; color ceiling capped at 32D via
            DIM_BOUNDS_PHASE2 so the allocator cannot re-grow into the 48–56D zone.
          Phase 3 (ep 80–150): color is LOCKED — removed from both receivers
            and donors so its allocation is frozen while amplified supervision
            does the heavy lifting.
          Phase 4 (ep > 150): DDA fully disabled (caller returns None early).
        """
        # ── Timing gates ─────────────────────────────────────────────────────
        if epoch < self.warmup_gate:
            return None
        # Phase 4: DDA fully disabled
        if _get_phase(epoch) >= 4:
            print(f"[ADDR] Phase 4 — DDA disabled.")
            return None
        if epoch % self.interval != 0:
            return None
        if self.cooldown > 0:
            self.cooldown -= 1
            print(f"[ADDR] Cooldown: {self.cooldown} epochs remaining.")
            return None

        slopes = {c: self._slope(c) for c in CONCEPT_ORDER}
        if any(s is None for s in slopes.values()):
            print("[ADDR] Insufficient history — skipping.")
            return None

        last_acc = {c: list(self.acc_history[c])[-1]
                    for c in CONCEPT_ORDER if self.acc_history[c]}
        if len(last_acc) < len(CONCEPT_ORDER):
            return None
        mean_acc  = float(np.mean(list(last_acc.values())))
        eff_ranks = self._effective_ranks(model, loader, device)
        current   = dict(model.subspace_dims)

        # Use phase-aware bounds so color ceiling is respected per phase
        phase_bounds = _get_phase_dim_bounds(epoch)
        phase        = _get_phase(epoch)

        print(f"\n[ADDR] @ epoch {epoch}  phase={phase}  mean_acc={mean_acc:.3f}")
        for c in CONCEPT_ORDER:
            t = self._trial[c]
            print(f"  {c:8s}  acc={last_acc[c]:.3f}  slope={slopes[c]:+.4f}"
                  f"  streak={self.below_mean_streak[c]}"
                  f"  er={eff_ranks[c]:.3f}  dim={current[c]}"
                  f"  trial={t['phase'] or 'none'}/{t['direction'] or '-'}")

        if all(last_acc[c] >= self.high_acc_floor for c in CONCEPT_ORDER):
            print(f"[ADDR] All >= {self.high_acc_floor:.0%} — no action.")
            return None

        BASE_RATE = {'size': 0.50, 'shape': 0.333, 'color': 0.125, 'material': 0.50}

        # In Phase 3, color dims are LOCKED — exclude from receivers and donors
        color_locked = (phase >= 3)
        if color_locked:
            print(f"[ADDR] Phase 3: color dims locked at {current['color']}D.")

        # Identify receivers: stagnant and below mean
        receivers = []
        for c in CONCEPT_ORDER:
            if color_locked and c == 'color':
                continue   # color locked in Phase 3
            below_mean  = last_acc[c] < mean_acc - self.acc_margin
            stagnant    = (self.below_mean_streak[c] >= self.min_stagnant_epochs
                           and abs(slopes[c]) < self.stag_thresh)
            near_random = last_acc[c] < BASE_RATE[c] + 0.05
            if below_mean and (stagnant or near_random):
                receivers.append(c)

        # Donors: well above mean, have spare dims; color excluded if locked
        donors = [c for c in CONCEPT_ORDER
                  if (not (color_locked and c == 'color'))
                  and last_acc[c] > mean_acc + self.acc_margin
                  and current[c] > phase_bounds[c][0]]

        print(f"  Donors={donors}  Receivers={receivers}"
              f"{'  [color LOCKED]' if color_locked else ''}")

        if not receivers:
            print("[ADDR] No stagnant receivers.")
            return None

        new_dims   = dict(current)
        decisions  = {c: 'HOLD' for c in CONCEPT_ORDER}
        any_change = False

        # Concepts that must NEVER receive a shrink-first probe when they are
        # identified as receivers.  Color has 8 classes (highest cardinality)
        # and is the primary confounded concept in CLEVR-Hans.  Compressing it
        # when it is already struggling makes accuracy worse, not better.
        # Grow-protected concepts go directly to GROW on first identification,
        # and stay on GROW even if the trial fails (they never flip to shrink).
        GROW_PROTECTED = {'color'}

        for c in receivers:
            t = self._trial[c]

            # ── Evaluate ongoing trial ────────────────────────────────────────
            if t['phase'] is not None:
                elapsed   = epoch - t['epoch']
                acc_gain  = last_acc[c] - t['start_acc']
                print(f"  [{c}] Trial: dir={t['direction']} elapsed={elapsed}"
                      f" acc_gain={acc_gain:+.3f} (need {self.response_thresh})")

                if elapsed < self.trial_window:
                    print(f"  [{c}] Waiting ({elapsed}/{self.trial_window} epochs)...")
                    continue

                # Evaluate: did it work?
                if acc_gain >= self.response_thresh:
                    direction = t['direction']   # keep same direction
                    print(f"  [{c}] SUCCESS — continue {direction.upper()}")
                else:
                    if c in GROW_PROTECTED:
                        # Grow-protected: never flip to shrink even after failure.
                        # Reset the trial window and keep pushing for growth.
                        direction = 'grow'
                        print(f"  [{c}] FAILED but grow-protected — resetting GROW trial")
                    else:
                        direction = 'grow' if t['direction'] == 'shrink' else 'shrink'
                        print(f"  [{c}] FAILED — switching to {direction.upper()}")

                t['direction'] = direction
                t['epoch']     = epoch
                t['start_acc'] = last_acc[c]

            else:
                # ── Start fresh probe ─────────────────────────────────────────
                # Grow-protected concepts bypass the shrink-first probe entirely
                # and start directly on GROW.  All other concepts use the
                # shrink-first protocol (empirically: compression often forces
                # more discriminative representation learning).
                if c in GROW_PROTECTED:
                    direction      = 'grow'
                    t['phase']     = 'grow_trial'
                    t['direction'] = 'grow'
                    t['epoch']     = epoch
                    t['start_acc'] = last_acc[c]
                    print(f"  [{c}] NEW grow-first probe (grow-protected, acc={last_acc[c]:.3f})")
                else:
                    direction      = 'shrink'
                    t['phase']     = 'shrink_trial'
                    t['direction'] = 'shrink'
                    t['epoch']     = epoch
                    t['start_acc'] = last_acc[c]
                    print(f"  [{c}] NEW shrink-first probe (acc={last_acc[c]:.3f})")

            # ── Apply direction ───────────────────────────────────────────────
            dmin, dmax = phase_bounds[c]

            if direction == 'shrink' and new_dims[c] - self.step >= dmin:
                new_dims[c] -= self.step
                decisions[c]  = 'SHRINK'
                # Give freed dims to highest-acc donor with headroom
                best_donor = next(
                    (d for d in sorted(donors, key=lambda d: last_acc[d], reverse=True)
                     if new_dims[d] + self.step <= phase_bounds[d][1]), None)
                if best_donor:
                    new_dims[best_donor] += self.step
                    decisions[best_donor] = 'GROW'
                else:
                    # No donor — give to largest non-receiver with headroom
                    others = [x for x in CONCEPT_ORDER
                               if x != c and x not in receivers
                               and new_dims[x] + self.step <= phase_bounds[x][1]]
                    if others:
                        adj = max(others, key=lambda x: last_acc[x])
                        new_dims[adj] += self.step
                        decisions[adj]  = 'GROW'
                print(f"  SHRINK {c}: {current[c]}→{new_dims[c]}")
                any_change = True

            elif direction == 'grow' and new_dims[c] + self.step <= dmax:
                # Take from highest-acc donor
                best_donor = next(
                    (d for d in sorted(donors, key=lambda d: last_acc[d], reverse=True)
                     if new_dims[d] - self.step >= phase_bounds[d][0]), None)
                if best_donor:
                    new_dims[best_donor] -= self.step
                    decisions[best_donor] = 'SHRINK'
                    new_dims[c]          += self.step
                    decisions[c]          = 'GROW'
                    print(f"  GROW {c}: {current[c]}→{new_dims[c]}"
                          f" (from {best_donor}: {current[best_donor]}→{new_dims[best_donor]})")
                    any_change = True
                else:
                    print(f"  [{c}] GROW wanted but no donor spare — HOLD")
            else:
                at = 'floor' if direction == 'shrink' else 'ceiling'
                print(f"  [{c}] {direction.upper()} blocked: dim={new_dims[c]} at {at}")

        # ── Conservation + bounds (HARDENED) ─────────────────────────────────
        # Old logic: clamped per-concept first, then tried to fix the sum by
        # adjusting ONE concept by the entire diff — which re-clamped and
        # silently produced a sub-TOTAL_LATENT allocation that crashed
        # model.reallocate().
        #
        # New logic:
        #   1. Clamp per-concept bounds first.
        #   2. Compute conservation diff = TOTAL_LATENT - sum(new_dims).
        #   3. Redistribute the diff in REALLOC_STEP increments, preferring
        #      concepts whose DDA decision agrees with the direction of
        #      redistribution (don't grow a SHRINK target, don't shrink a
        #      GROW target).  This preserves the DDA's intent.
        #   4. Abort the reallocation if conservation can't reach
        #      TOTAL_LATENT exactly — better than returning broken dims.
        for c in CONCEPT_ORDER:
            dmin, dmax = phase_bounds[c]
            new_dims[c] = max(dmin, min(dmax, new_dims[c]))

        # Use the RUNTIME value of TOTAL_LATENT (globals() lookup) so that if
        # TOTAL_LATENT was changed after this class was defined (e.g. from 128
        # to 304 when DynamicOCB_SlotVAE is instantiated), we always balance
        # against the correct budget, not the module-load-time value.
        _runtime_total = globals().get('TOTAL_LATENT', TOTAL_LATENT)
        total = sum(new_dims.values())
        diff  = _runtime_total - total

        max_passes = 40
        passes = 0
        while diff != 0 and passes < max_passes:
            passes += 1
            if diff > 0:
                # Need to ADD dims somewhere.  Prefer concepts NOT marked
                # SHRINK (preserves probe intent).  Fall back to any concept
                # with headroom if no neutral candidate exists.
                neutral = [c for c in CONCEPT_ORDER
                           if new_dims[c] < phase_bounds[c][1]
                           and decisions.get(c) != 'SHRINK']
                cands = neutral or [c for c in CONCEPT_ORDER
                                    if new_dims[c] < phase_bounds[c][1]]
                if not cands:
                    break
                adj = max(cands, key=lambda c: phase_bounds[c][1] - new_dims[c])
                step = min(diff, self.step, phase_bounds[adj][1] - new_dims[adj])
                new_dims[adj] += step
                diff -= step
            else:
                # Need to REMOVE dims.  Prefer concepts NOT marked GROW.
                neutral = [c for c in CONCEPT_ORDER
                           if new_dims[c] > phase_bounds[c][0]
                           and decisions.get(c) != 'GROW']
                cands = neutral or [c for c in CONCEPT_ORDER
                                    if new_dims[c] > phase_bounds[c][0]]
                if not cands:
                    break
                adj = max(cands, key=lambda c: new_dims[c] - phase_bounds[c][0])
                step = min(-diff, self.step, new_dims[adj] - phase_bounds[adj][0])
                new_dims[adj] -= step
                diff += step

        if sum(new_dims.values()) != _runtime_total:
            print(f"  [conservation] FAILED to reach {_runtime_total} "
                  f"(got {sum(new_dims.values())}, diff={diff}). "
                  f"Bounds too tight; skipping reallocation.")
            return None
        elif passes > 1:
            print(f"  [conservation] balanced via {passes}-pass redistribution")

        if not any_change or new_dims == current:
            print("[ADDR] No effective change.")
            return None

        print(f"  Final: {dict(new_dims)}  total={sum(new_dims.values())}")
        self.events.append(ReallocEvent(
            epoch=epoch, old_dims=current, new_dims=dict(new_dims),
            decisions=decisions, slopes=dict(slopes), utilisations=eff_ranks))
        self.cooldown = self.cooldown_epochs
        return new_dims

# ==============================================================================
#  RQ4 DIAGNOSTICS — Discriminative-Rank Collapse Detection
# ==============================================================================
#
#  These helpers capture the SVD-destruction-of-discriminative-subspace
#  evidence the paper's negative-result section needs.
#
#  Standard effective_rank (entropy-based, in section 1) measures how
#  variance is spread across components.  SVD-based transfer PRESERVES this
#  measure: a noisy isotropic subspace and a clean discriminative one can
#  look identical to effective_rank.  The labeled-data signal lives in
#  low-variance directions that SVD truncates first.
#
#  discriminative_rank: min k such that the top-k SVD components of the
#  labeled-data projection retain ≥ acc_target × pre-transfer accuracy.
#
#  linear_probe_acc: sklearn LogisticRegression accuracy on the labeled
#  subset of the concept subspace.  Comparable before/after transfer.
# ==============================================================================

@torch.no_grad()
def _collect_labeled_subspace_embeddings(model, loader, device,
                                         concept: str,
                                         max_samples: int = 1000):
    """
    Collect labeled-sample embeddings for one concept's subspace, along
    with their class labels.  Used by discriminative_rank() and
    linear_probe_accuracy().

    Returns (Z, y) where Z is [N, d_c] and y is [N] of integer class labels.
    Falls back to (None, None) if too few labeled samples are available.
    """
    model.eval()
    z_chunks, y_chunks = [], []
    collected = 0

    for batch in loader:
        if collected >= max_samples:
            break
        imgs, concepts, coords, c_mask, is_labeled = batch
        idx = is_labeled.bool()
        if idx.sum() == 0:
            continue
        imgs     = imgs[idx].to(device)
        concepts = concepts[idx].to(device)
        c_mask   = c_mask[idx].to(device)
        coords   = coords[idx].to(device)

        out  = model(imgs)
        # Hungarian-match slots to real objects so labels align
        try:
            cost = _build_cost_matrix(out['pred_logits'], concepts,
                                      out['pred_coords'], coords)
        except Exception:
            continue

        # extract subspace slice for this concept
        if hasattr(model, 'subspace_dims'):
            dims = model.subspace_dims
        else:
            dims = SUBSPACE_DIMS_DEFAULT
        start = 0
        for c in CONCEPT_ORDER:
            if c == concept:
                break
            start += dims[c]
        sl = slice(start, start + dims[concept])

        B = imgs.shape[0]
        for i in range(B):
            n = int(c_mask[i].sum().item())
            if n == 0:
                continue
            try:
                ri, ci = linear_sum_assignment(cost[i, :, :n].cpu().numpy())
            except Exception:
                continue
            z_match = out['z_clean'][i, ri][:, sl].detach().cpu()  # [n, d_c]
            label_oh = concepts[i, ci, CONCEPT_SLICES[concept]].detach().cpu()
            labels   = label_oh.argmax(dim=-1)
            valid    = label_oh.sum(dim=-1) > 0
            if valid.sum() == 0:
                continue
            z_chunks.append(z_match[valid])
            y_chunks.append(labels[valid])
            collected += int(valid.sum().item())

    if not z_chunks:
        return None, None

    Z = torch.cat(z_chunks, dim=0).numpy()
    y = torch.cat(y_chunks, dim=0).numpy()
    return Z, y


def linear_probe_accuracy(Z, y, n_splits: int = 3) -> float:
    """
    Fit a multinomial logistic regression on (Z, y) and return mean
    cross-validated accuracy.  This is the canonical "is the labeled
    signal still here" measurement.

    Returns -1.0 if fewer than 2 classes are present or sample count
    is too small.
    """
    if Z is None or y is None or len(np.unique(y)) < 2 or len(y) < 20:
        return -1.0
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    clf = LogisticRegression(max_iter=2000, multi_class='auto',
                             solver='lbfgs', C=1.0)
    try:
        scores = cross_val_score(clf, Z, y,
                                 cv=min(n_splits, max(2, len(y) // 10)),
                                 scoring='accuracy', n_jobs=1)
        return float(scores.mean())
    except Exception as e:
        print(f"[linear_probe] warning: {e}")
        return -1.0


def discriminative_rank(Z, y, target_frac: float = 0.90,
                        max_k: Optional[int] = None) -> int:
    """
    Compute the minimum number of top SVD components needed for a linear
    probe to recover target_frac × full-rank accuracy.

    This is the KEY metric for RQ4.  SVD-based DDA transfer preserves
    effective_rank but throws away the low-variance discriminative
    directions that 1% supervision carved out — so discriminative_rank
    will balloon (require ALL components, even though they no longer
    carry usable signal) or collapse to a meaningless 1-2 (because the
    signal is gone entirely).

    Returns -1 if the computation cannot be performed.
    """
    if Z is None or y is None or len(np.unique(y)) < 2 or len(y) < 30:
        return -1
    from sklearn.linear_model import LogisticRegression

    Z_c = Z - Z.mean(axis=0, keepdims=True)
    try:
        U, S, Vh = np.linalg.svd(Z_c, full_matrices=False)
    except np.linalg.LinAlgError:
        return -1

    d_max = max_k or Z.shape[1]
    d_max = min(d_max, len(S))

    # Full-rank reference accuracy
    full = linear_probe_accuracy(Z, y)
    if full <= 0:
        return -1
    target = target_frac * full

    # Project onto top-k components, fit probe, sweep k
    for k in range(1, d_max + 1):
        Z_k = (U[:, :k] * S[:k])   # [N, k]
        acc_k = linear_probe_accuracy(Z_k, y)
        if acc_k >= target:
            return k
    return d_max   # never reached target — full rank required


@torch.no_grad()
def snapshot_dda_diagnostics(model, loader, device,
                             concepts: Optional[List[str]] = None) -> Dict:
    """
    Capture all RQ4 diagnostic metrics for the given model state.

    Returns dict keyed by concept with sub-keys:
      'effective_rank', 'discriminative_rank', 'linear_probe_acc', 'n_labeled'.

    Intended call sites:
      - Before reallocation: snapshot_dda_diagnostics(model_old, ...)
      - After reallocation:  snapshot_dda_diagnostics(model_new, ...)
      - Store both inside ReallocEvent for plotting.
    """
    concepts = concepts or CONCEPT_ORDER
    out = {}
    for c in concepts:
        Z, y = _collect_labeled_subspace_embeddings(model, loader, device, c)
        if Z is None:
            out[c] = {'effective_rank': -1.0,
                      'discriminative_rank': -1,
                      'linear_probe_acc': -1.0,
                      'n_labeled': 0}
            continue
        er = effective_rank(Z)
        lp = linear_probe_accuracy(Z, y)
        dr = discriminative_rank(Z, y, target_frac=0.90)
        out[c] = {'effective_rank': float(er),
                  'discriminative_rank': int(dr),
                  'linear_probe_acc': float(lp),
                  'n_labeled': int(len(y))}
    return out


# ==============================================================================
#  RQ3 DIAGNOSTICS — Cross-Concept Sensitivity Jacobian
# ==============================================================================
#
#  Theorem 1 says: block-diagonal projection forces ∂y_i / ∂h_j = 0  for
#  i ≠ j  AT THE PROJECTION LAYER.  This helper measures the OBSERVATIONAL
#  analogue — does intervening on subspace j change prediction y_i?
#
#  Note (per roadmap): Theorem 1 is structurally about the PROJECTION layer.
#  The upstream encoder remains entangled — Shared Representation
#  Entanglement is the whole motivation for the gradient interventions.
#  This metric measures only the projection-level isolation, which is what
#  Theorem 1 actually claims.  Reviewers will catch over-claims, so the
#  paper's framing should say so explicitly.
# ==============================================================================

@torch.no_grad()
def cross_concept_sensitivity_jacobian(model, loader, device,
                                       perturbation: str = 'swap',
                                       n_batches: int = 5,
                                       noise_scale: float = 1.0) -> np.ndarray:
    """
    Compute the 4×4 cross-concept sensitivity matrix Δ[j→i] =
      mean over batch of  |softmax(head_i(z_clean)) - softmax(head_i(z_intervened))|

    Args:
        model:        OCB_SlotVAE or DynamicOCB_SlotVAE
        loader:       DataLoader yielding the standard 5-tuple
        device:       torch device
        perturbation: 'swap' (replace subspace j with a permuted batch sample)
                      or 'noise' (add Gaussian noise scaled by subspace std)
        n_batches:    how many batches to average over
        noise_scale:  multiplier on the empirical std for 'noise' perturbation

    Returns:
        np.ndarray of shape [len(CONCEPT_ORDER), len(CONCEPT_ORDER)] —
        rows index the SOURCE subspace (the one we intervene on),
        columns index the TARGET prediction head (whose output we measure).
        Diagonal entries are sanity checks (should be LARGE).
        Off-diagonal entries are leakage (should be NEAR ZERO for block-diag).
    """
    model.eval()
    if hasattr(model, 'subspace_dims'):
        dims = dict(model.subspace_dims)
    else:
        dims = SUBSPACE_DIMS_DEFAULT

    # Subspace start offsets
    starts = {}
    s = 0
    for c in CONCEPT_ORDER:
        starts[c] = s
        s += dims[c]

    n_concepts = len(CONCEPT_ORDER)
    deltas = np.zeros((n_concepts, n_concepts), dtype=np.float64)
    counts = np.zeros((n_concepts, n_concepts), dtype=np.int64)

    batch_iter = iter(loader)
    for _ in range(n_batches):
        try:
            batch = next(batch_iter)
        except StopIteration:
            break

        imgs = batch[0].to(device)
        if imgs.shape[0] < 2:
            continue

        out_clean = model(imgs)
        z_clean   = out_clean['z_clean']                # [B, K, D]
        logits_clean = out_clean['pred_logits']         # dict of [B, K, n_c]

        # Convert clean logits to softmax probs once per concept
        probs_clean = {c: F.softmax(logits_clean[c], dim=-1) for c in CONCEPT_ORDER}

        # Iterate over each source concept to intervene on
        for src_idx, src in enumerate(CONCEPT_ORDER):
            d_src   = dims[src]
            sl_src  = slice(starts[src], starts[src] + d_src)
            z_pert  = z_clean.clone()

            if perturbation == 'swap':
                # Permute the batch dim and overwrite source subspace
                perm = torch.randperm(imgs.shape[0], device=device)
                z_pert[..., sl_src] = z_clean[perm][..., sl_src]
            else:   # 'noise'
                std = z_clean[..., sl_src].std() + 1e-6
                z_pert[..., sl_src] = (z_clean[..., sl_src]
                                       + noise_scale * std
                                       * torch.randn_like(z_clean[..., sl_src]))

            # Re-run prediction heads ONLY (skip recon decoder)
            for tgt_idx, tgt in enumerate(CONCEPT_ORDER):
                d_tgt  = dims[tgt]
                sl_tgt = slice(starts[tgt], starts[tgt] + d_tgt)
                head   = model.concept_heads[tgt]
                logit_pert = head(z_pert[..., sl_tgt])
                prob_pert  = F.softmax(logit_pert, dim=-1)
                delta = (prob_pert - probs_clean[tgt]).abs().mean().item()
                deltas[src_idx, tgt_idx] += delta
                counts[src_idx, tgt_idx] += 1

    counts = np.maximum(counts, 1)
    return deltas / counts


def jacobian_to_dataframe(matrix: np.ndarray):
    """Convenience wrapper: 4×4 numpy → labeled pandas DataFrame for CSV/plot."""
    import pandas as pd
    return pd.DataFrame(matrix,
                        index=[f"intervene:{c}" for c in CONCEPT_ORDER],
                        columns=[f"head:{c}" for c in CONCEPT_ORDER])


# ==============================================================================
#  EVALUATION & DIAGNOSTICS
# ==============================================================================

@torch.no_grad()
def get_matched_predictions(model, loader, device):
    model.eval()
    agg = {c: [] for c in CONCEPT_ORDER}
    all_labels, all_mus, all_pc, all_tc = [], [], [], []
    all_pl, all_pt = [], []

    for imgs, concepts, coords, c_mask, is_labeled in loader:
        idx = is_labeled.bool()
        if idx.sum() == 0: continue
        imgs     = imgs[idx].to(device)
        concepts = concepts[idx].to(device)
        coords   = coords[idx].to(device)
        c_mask   = c_mask[idx].to(device)

        out = model(imgs)
        b, K = imgs.shape[0], model.num_slots

        with torch.no_grad():
            cost = _build_cost_matrix(out['pred_logits'], concepts, out['pred_coords'], coords)

        for i in range(b):
            n = int(c_mask[i].sum().item())
            if n == 0: continue
            ri, ci = linear_sum_assignment(cost[i,:,:n].cpu().numpy())
            for c in CONCEPT_ORDER:
                agg[c].append(out['pred_logits'][c][i,ri].cpu())
            all_labels.append(concepts[i,ci].cpu())
            all_mus.append(out['z_clean'][i,ri].cpu())
            all_pc.append(out['pred_coords'][i,ri].cpu())
            all_tc.append(coords[i,ci].cpu())
            pt = torch.zeros(K)
            pt[ri] = 1.0
            all_pl.append(out['pred_presence_logits'][i].cpu())
            all_pt.append(pt)

    if not all_labels: return None
    return (torch.cat(all_mus),
            {c: torch.cat(agg[c]) for c in CONCEPT_ORDER},
            torch.cat(all_pc), torch.cat(all_labels), torch.cat(all_tc),
            None, torch.cat(all_pl), torch.cat(all_pt))


@torch.no_grad()
def calculate_and_save_metrics(model, loader, device, epoch, path):
    model.eval()
    data = get_matched_predictions(model, loader, device)
    if data is None: return {}
    _, preds, pc, labels, tc, _, pl, pt = data

    acc = {}
    for c, sl in CONCEPT_SLICES.items():
        acc[c] = (preds[c].argmax(-1) == labels[:,sl].argmax(-1)).float().mean().item()

    # Presence accuracy (not frozen at base rate any more — verify!)
    pres_pred = (torch.sigmoid(pl) > 0.5).float()
    acc['presence'] = (pres_pred == pt).float().mean().item()

    metrics = {
        'epoch': epoch,
        'concept_accuracies': {k: round(v,4) for k,v in acc.items()},
        'mean_concept_accuracy': round(np.mean([acc[c] for c in CONCEPT_ORDER]), 4),
        'coordinate_mae': round(F.l1_loss(pc, tc).item(), 4),
    }
    print(f"  [Metrics] {metrics}")
    try:
        with open(path) as f: hist = json.load(f)
    except: hist = []
    hist.append(metrics)
    with open(path,'w') as f: json.dump(hist, f, indent=4)
    return metrics


@torch.no_grad()
def evaluate_model(model, loader, device, hp):
    model.eval()
    totals = defaultdict(list)
    for imgs, concepts, coords, c_mask, is_labeled in loader:
        imgs=imgs.to(device); concepts=concepts.to(device); coords=coords.to(device)
        c_mask=c_mask.to(device); is_labeled=is_labeled.to(device)
        out = model(imgs)
        _, comp = ocb_loss_v2(out, imgs, concepts, coords, c_mask, is_labeled,
                               model.log_sigmas, model.subspace_dims, **hp)
        for k,v in comp.items(): totals[k].append(v)
    return {k: float(np.mean(v)) for k,v in totals.items()}


def plot_accuracy_report(model, loader, device, save_path):
    data = get_matched_predictions(model, loader, device)
    if data is None: return
    _, preds, _, labels, *_ = data
    fig, ax = plt.subplots(figsize=(9,5))
    acc_vals = []
    for c, sl in CONCEPT_SLICES.items():
        acc_vals.append((preds[c].argmax(-1)==labels[:,sl].argmax(-1)).float().mean().item()*100)
    colors = ['#4e79a7','#f28e2b','#e15759','#76b7b2']
    bars = ax.bar([c.capitalize() for c in CONCEPT_ORDER], acc_vals, color=colors)
    ax.set_ylim(0,105); ax.set_ylabel('Accuracy (%)')
    ax.set_title('Per-Concept Accuracy')
    ax.axhline(100/8, color='red', linestyle='--', label='Color random (12.5%)', linewidth=1)
    ax.legend()
    for bar, v in zip(bars, acc_vals):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
                f'{v:.1f}%', ha='center', va='bottom', fontsize=9)
    plt.tight_layout(); plt.savefig(save_path); plt.close()


def plot_latent_correlation(model, loader, device, save_path):
    data = get_matched_predictions(model, loader, device)
    if data is None: return
    mus = data[0].numpy()
    corr = np.abs(np.corrcoef(mus.T))
    fig, ax = plt.subplots(figsize=(10,9))
    sns.heatmap(corr, vmin=0, vmax=1, cmap='viridis',
                xticklabels=False, yticklabels=False, square=True, ax=ax)
    sizes = [model.subspace_dims[c] for c in CONCEPT_ORDER]
    bounds = np.cumsum(sizes)[:-1]
    for b in bounds:
        ax.axhline(b, color='red', lw=1.2); ax.axvline(b, color='red', lw=1.2)
    mid = np.array([0]+list(bounds))
    mid = (mid + np.append(bounds, 128)) / 2
    ax.set_xticks(mid); ax.set_xticklabels(
        [f'{c}\n[{model.subspace_dims[c]}d]' for c in CONCEPT_ORDER], fontsize=8)
    ax.set_yticks(mid); ax.set_yticklabels(
        [f'{c}\n[{model.subspace_dims[c]}d]' for c in CONCEPT_ORDER], fontsize=8)
    ax.set_title('|Correlation| Matrix of z_clean')
    plt.tight_layout(); plt.savefig(save_path, dpi=130); plt.close()


def plot_comprehensive_dashboard(model, loader, device, dda, acc_history,
                                  util_history, history, epoch, save_path):
    """
    Single combined figure: accuracy curves + allocation bars + loss curves
    + effective rank heatmap + correlation matrix snapshot.
    """
    fig = plt.figure(figsize=(22, 16))
    gs  = matplotlib.gridspec.GridSpec(3, 3, figure=fig, hspace=0.40, wspace=0.35)

    colours = {'size':'#4e79a7','shape':'#f28e2b','color':'#e15759','material':'#76b7b2'}

    # ── Panel 1: Accuracy curves ──────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, :2])
    for c in CONCEPT_ORDER:
        if acc_history[c]:
            ax1.plot(acc_history[c], label=c.capitalize(), color=colours[c], lw=2)
    for ev in dda.events:
        ax1.axvline(ev.epoch, color='gray', ls='--', alpha=0.5)
    ax1.axhline(1/8, color='red', ls=':', lw=1, label='Color random')
    ax1.set_ylabel('Accuracy'); ax1.set_title('Concept Accuracy Over Training')
    ax1.legend(fontsize=8); ax1.set_ylim(0, 1.05); ax1.grid(alpha=0.3)

    # ── Panel 2: Current accuracy bar chart ───────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 2])
    data = get_matched_predictions(model, loader, device)
    if data:
        _, preds, _, labels, *_ = data
        vals = [(preds[c].argmax(-1)==labels[:,CONCEPT_SLICES[c]].argmax(-1))
                .float().mean().item()*100 for c in CONCEPT_ORDER]
        bars = ax2.bar([c[:3].capitalize() for c in CONCEPT_ORDER], vals,
                       color=[colours[c] for c in CONCEPT_ORDER])
        ax2.set_ylim(0,105); ax2.set_ylabel('%')
        ax2.set_title(f'Accuracy @ Ep {epoch}')
        for bar, v in zip(bars, vals):
            ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
                     f'{v:.0f}', ha='center', va='bottom', fontsize=8)

    # ── Panel 3: Loss curves ──────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, :2])
    for k, style in [('concept','-'),('presence','--'),('recon',':')]:
        if history[k]:
            ax3.plot(history[k], label=k, ls=style)
    ax3.set_ylabel('Loss'); ax3.set_title('Training Losses')
    ax3.legend(fontsize=8); ax3.grid(alpha=0.3)

    # ── Panel 4: Effective rank heatmap ───────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 2])
    if util_history:
        data_er = np.array([[h[c] for c in CONCEPT_ORDER] for h in util_history])
        sns.heatmap(data_er.T, ax=ax4, vmin=0, vmax=1, cmap='RdYlGn',
                    xticklabels=max(1,len(util_history)//10),
                    yticklabels=CONCEPT_ORDER)
        for ep in [ev.epoch for ev in dda.events]:
            if ep < data_er.shape[0]: ax4.axvline(ep, color='blue', lw=1.5)
        ax4.set_title('Effective Rank (0=focused, 1=random)')

    # ── Panel 5: Dim allocation history ───────────────────────────────────────
    ax5 = fig.add_subplot(gs[2, :2])
    if dda.events:
        seq = [dda.events[0].old_dims] + [ev.new_dims for ev in dda.events]
        ep_labels = [f"Start"] + [f"Ep{ev.epoch}" for ev in dda.events]
        x = np.arange(len(ep_labels)); bot = np.zeros(len(ep_labels))
        for c in CONCEPT_ORDER:
            vals = [d[c] for d in seq]
            ax5.bar(x, vals, 0.6, bottom=bot, label=c.capitalize(), color=colours[c], alpha=0.85)
            for xi,(v,b) in enumerate(zip(vals,bot)):
                ax5.text(xi, b+v/2, str(v), ha='center', va='center',
                         fontsize=8, color='white', fontweight='bold')
            bot += np.array(vals, float)
        ax5.set_xticks(x); ax5.set_xticklabels(ep_labels, rotation=30, ha='right')
        ax5.set_ylabel('Dims'); ax5.set_title('Latent Allocation History')
        ax5.legend(fontsize=8); ax5.axhline(128, color='red', ls=':', lw=1.5)
        ax5.set_ylim(0, 150)
    else:
        ax5.text(0.5, 0.5, 'No reallocation events yet',
                 ha='center', va='center', transform=ax5.transAxes, fontsize=11)
        ax5.set_title('Latent Allocation History')

    # ── Panel 6: Current dim pie ───────────────────────────────────────────────
    ax6 = fig.add_subplot(gs[2, 2])
    dims = model.subspace_dims
    ax6.pie([dims[c] for c in CONCEPT_ORDER],
            labels=[f"{c}\n{dims[c]}d" for c in CONCEPT_ORDER],
            colors=[colours[c] for c in CONCEPT_ORDER],
            autopct='%1.0f%%', startangle=90)
    ax6.set_title(f'Current Allocation (Total={sum(dims.values())}d)')

    fig.suptitle(f'OCB SlotVAE V2 — Training Dashboard  (Epoch {epoch})', fontsize=14)
    plt.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"Dashboard saved to {save_path}")


def save_reconstruction_comparison(model, images, save_path):
    model.eval()
    with torch.no_grad():
        out   = model(images)
    recon = out['recon_combined'].cpu()
    orig  = images.cpu()
    n     = min(8, images.shape[0])
    def dn(t): return (t*0.5+0.5).clamp(0,1)
    fig, axes = plt.subplots(2, n, figsize=(n*2.2, 5))
    for i in range(n):
        axes[0,i].imshow(dn(orig[i]).permute(1,2,0).numpy()); axes[0,i].axis('off')
        axes[1,i].imshow(dn(recon[i]).permute(1,2,0).numpy()); axes[1,i].axis('off')
        if i==0: axes[0,i].set_title('Orig',fontsize=8); axes[1,i].set_title('Recon',fontsize=8)
    plt.tight_layout(); plt.savefig(save_path); plt.close()


# ==============================================================================
#  TRAINING HARNESS
# ==============================================================================

def run_experiment_v2(args):
    device  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    run_id  = (f"OCB_V2_{args.backbone}_label{args.label_ratio:.3f}"
               + (f"_dyn{args.realloc_interval}" if args.dynamic else "_static")
               + f"_{random.randint(1000,9999)}")
    log_dir = os.path.join(args.Result_dir, run_id)
    os.makedirs(log_dir, exist_ok=True)

    print(f"\n{'='*65}")
    print(f" OCB SlotVAE V2  —  {run_id}")
    print(f" Device:      {device}")
    print(f" Label ratio: {args.label_ratio*100:.1f}%")
    print(f" Dynamic:     {args.dynamic}")
    print(f"{'='*65}\n")

    # Loss hyperparameters (passed as **kwargs to ocb_loss_v2)
    loss_hp = dict(
        w_recon=1.0, w_concept=8.0, w_coord=5.0, w_presence=5.0,
        w_l2=0.5, w_ib=0.01, w_ia=0.005, w_orth=0.02,
        focal_gamma=2.0, presence_pos_weight=2.5,
    )
    train_hp = dict(
        num_epochs=120,
        image_size=(64,64) if args.backbone=='cnn' else (224,224),
        batch_size=64, lr=4e-4, num_slots=10, max_objects=10,
        calib_steps=400, warmup_steps=150,
    )

    transform = transforms.Compose([
        transforms.Resize(train_hp['image_size']),
        transforms.ToTensor(), transforms.Normalize([0.5],[0.5]),
    ])
    full_ds  = CLEVRDatasetWithLabels(
        args.data_dir, args.scenes_file, transform,
        max_objects=train_hp['max_objects'], label_ratio=args.label_ratio)
    train_sz = int(0.9*len(full_ds))
    train_ds, val_ds = random_split(full_ds, [train_sz, len(full_ds)-train_sz])

    train_loader = DataLoader(train_ds, train_hp['batch_size'], shuffle=True,
                              num_workers=16, pin_memory=True,
                              collate_fn=collate_fn, drop_last=True)
    val_loader   = DataLoader(val_ds, train_hp['batch_size'], shuffle=False,
                              num_workers=16 , pin_memory=True, collate_fn=collate_fn)

    labeled_idx = [i for i in train_ds.indices if full_ds.has_label[i]]
    if labeled_idx:
        labeled_subset = torch.utils.data.Subset(full_ds, labeled_idx)
        labeled_loader = DataLoader(labeled_subset, min(64,len(labeled_subset)),
                                    shuffle=True, num_workers=16,
                                    pin_memory=True, collate_fn=collate_fn)
    else:
        labeled_loader = train_loader

    decoder_res = (8, 8) if args.backbone == 'cnn' else (28, 28)
    model = OCB_SlotVAE_V2(
        num_slots=train_hp['num_slots'],
        backbone_type=args.backbone,
        subspace_dims=SUBSPACE_DIMS_DEFAULT,
        decoder_resolution=decoder_res,
    ).to(device)

    model.calibrate_sigmas(labeled_loader, device,
                           n_steps=train_hp['calib_steps'], lr=3e-3)

    # Decoupled optimiser: backbone/slot at lower LR, heads at higher LR
    slot_params  = list(model.slot_attention.parameters()) + list(model.to_z_clean.parameters())
    head_params  = (list(model.concept_heads.parameters())
                  + list(model.existence_head.parameters())
                  + list(model.coord_head.parameters()))
    try:
        proj_params = list(model.input_proj.parameters())
    except:
        proj_params = []

    optimizer = torch.optim.AdamW([
        {'params': slot_params + proj_params, 'lr': train_hp['lr'] * 0.5},
        {'params': head_params,               'lr': train_hp['lr']},
    ], weight_decay=1e-4)

    # Warmup + cosine schedule
    def lr_lambda(step):
        warmup = 500   # gradient steps
        if step < warmup: return step / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) /
                                    (train_hp['num_epochs'] * len(train_loader) - warmup)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    dda = DynamicDimensionAllocator(
        realloc_interval=args.realloc_interval,
        slope_window=args.realloc_interval,
        warmup_gate=30,
    ) if args.dynamic else None

    metrics_path  = os.path.join(log_dir, "validation_metrics.json")
    realloc_log   = os.path.join(log_dir, "reallocation_log.json")
    history       = defaultdict(list)
    acc_history   = {c: [] for c in CONCEPT_ORDER}
    util_history  = []

    for epoch in range(train_hp['num_epochs']):
        model.train()
        ep_losses = defaultdict(list)

        pbar = tqdm(train_loader,
                    desc=f"Ep {epoch+1}/{train_hp['num_epochs']} "
                         f"dims={dict(model.subspace_dims)}")

        for imgs, concepts, coords, c_mask, is_labeled in pbar:
            imgs       = imgs.to(device)
            concepts   = concepts.to(device)
            coords     = coords.to(device)
            c_mask     = c_mask.to(device)
            is_labeled = is_labeled.to(device)

            optimizer.zero_grad()
            out = model(imgs)
            loss, comp = ocb_loss_v2(
                out, imgs, concepts, coords, c_mask, is_labeled,
                model.log_sigmas, model.subspace_dims, **loss_hp)
            loss.backward()
            model.apply_warmup_mask()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            optimizer.step()
            scheduler.step()

            pbar.set_postfix({
                'loss': f"{comp['total']:.3f}",
                'conc': f"{comp['concept']:.3f}",
                'pres': f"{comp['presence']:.3f}",
            })
            for k,v in comp.items(): ep_losses[k].append(v)

        for k,vl in ep_losses.items(): history[k].append(np.mean(vl))

        # Validation
        val_comp = evaluate_model(model, val_loader, device, loss_hp)
        for k,v in val_comp.items(): history[f'val_{k}'].append(v)

        # Per-concept metrics
        epoch_metrics = calculate_and_save_metrics(
            model, val_loader, device, epoch+1, metrics_path)
        if epoch_metrics:
            ca = epoch_metrics.get('concept_accuracies', {})
            for c in CONCEPT_ORDER:
                if c in ca: acc_history[c].append(ca[c])
            if dda: dda.record_accuracy(ca)

        print(f"Ep {epoch+1:3d} | loss={history['total'][-1]:.4f} "
              f"concept={history['concept'][-1]:.4f} "
              f"pres={history['presence'][-1]:.4f} "
              f"val_conc={history['val_concept'][-1]:.4f}")

        # Effective rank tracking
        if dda:
            er = dda._effective_ranks(model, val_loader, device)
        else:
            # compute manually
            er = {c: 0.5 for c in CONCEPT_ORDER}
            data = get_matched_predictions(model, val_loader, device)
            if data:
                Z = data[0].numpy()
                start = 0
                for c in CONCEPT_ORDER:
                    d = model.subspace_dims[c]
                    er[c] = effective_rank(Z[:, start:start+d])
                    start += d
        util_history.append(er)
        print(f"       eff_ranks: {' '.join(f'{c[:3]}={v:.3f}' for c,v in er.items())}")

        # DDA decision
        if dda:
            new_dims = dda.decide(model, epoch+1, val_loader, device)
            if new_dims:
                changed = model.reallocate(new_dims, train_hp['warmup_steps'])
                if changed:
                    optimizer = torch.optim.AdamW(
                        filter(lambda p: p.requires_grad, model.parameters()),
                        lr=train_hp['lr'] * 0.3, weight_decay=1e-4)
                    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                        optimizer, T_0=15, eta_min=1e-5)
                    with open(realloc_log,'w') as f:
                        json.dump([{'epoch':ev.epoch,'old':ev.old_dims,'new':ev.new_dims,
                                    'decisions':ev.decisions,'slopes':{k:round(v,5) for k,v in ev.slopes.items()},
                                    'eff_ranks':{k:round(v,4) for k,v in ev.utilisations.items()}}
                                   for ev in dda.events], f, indent=2)

        # Periodic evaluation
        if (epoch+1) % args.eval_freq == 0 or epoch == train_hp['num_epochs']-1:
            model.eval()
            vb = next(iter(val_loader))
            save_reconstruction_comparison(
                model, vb[0][:8].to(device),
                os.path.join(log_dir, f"recon_ep{epoch+1}.png"))
            plot_accuracy_report(
                model, val_loader, device,
                os.path.join(log_dir, f"acc_ep{epoch+1}.png"))
            plot_latent_correlation(
                model, val_loader, device,
                os.path.join(log_dir, f"corr_ep{epoch+1}.png"))
            plot_comprehensive_dashboard(
                model, val_loader, device,
                dda or DynamicDimensionAllocator(),
                acc_history, util_history, dict(history), epoch+1,
                os.path.join(log_dir, f"dashboard_ep{epoch+1}.png"))
            torch.save({
                'epoch': epoch+1,
                'model_state': model.state_dict(),
                'subspace_dims': dict(model.subspace_dims),
                'acc_history': dict(acc_history),
            }, os.path.join(log_dir, f"ckpt_ep{epoch+1}.pth"))

    print(f"\n[Done] → {log_dir}")
    if dda and dda.events:
        print(f"Reallocation events: {len(dda.events)}")
        print(f"Final dims: {dict(model.subspace_dims)}")


# ==============================================================================
#  ENTRY POINT
# ==============================================================================


# ==============================================================================
#  SECTION 0: DYNAMIC SUBSPACE CONFIGURATION
# ==============================================================================

# Per-concept hard limits on dimension allocation
# Evidence-based bounds (updated from run analysis):
#   • floor of 16 for ALL concepts — prevents catastrophic collapse that
#     destabilises well-performing subspaces when used as donors
#   • color ceiling rescaled for TOTAL_LATENT=304 budget (was 64 at TOTAL=128)
#   • size/shape/material ceiling rescaled proportionally
#
# Max sum: 80 + 80 + 120 + 80 = 360 (gives DDA ~18% slack above TOTAL_LATENT)
DIM_BOUNDS = {
    'size':     (16, 96),     # (min, max) — 2 classes
    'shape':    (16, 96),     # 3 classes
    'color':    (16, 128),    # 8 classes — gets the most room
    'material': (16, 96),     # 2 classes
}
REALLOC_STEP    = 8    # dimensions transferred per reallocation event (must be multiple of 8 for alignment)
TOTAL_LATENT    = 304
# hard budget that can never be exceeded


def get_subspace_slice_dynamic(concept_name: str, dims: Dict[str, int]) -> slice:
    """Computes subspace slice given a dynamic dims dict."""
    start = 0
    for c in CONCEPT_ORDER:
        if c == concept_name:
            return slice(start, start + dims[c])
        start += dims[c]
    raise ValueError(f"Unknown concept: {concept_name}")


# ==============================================================================
#  SECTION 1: DYNAMIC BLOCK-DIAGONAL PROJECTION
# ==============================================================================

class DynamicBlockDiagonalProjection(nn.Module):
    """
    Strictly block-diagonal projection with dynamic resize support.

    The slot vector is PARTITIONED into non-overlapping chunks whose sizes
    EXACTLY equal the target subspace dims when hidden_dim == TOTAL_LATENT.
    This enforces true causal isolation: each concept block reads ONLY its own
    slice of the slot representation.  After DDA reallocation the partition
    automatically adjusts to match the new allocation (e.g. if color grows
    from 32→48 dims, its input chunk grows proportionally).

    Key invariant: sum(input_chunks) == hidden_dim == 128 always.
    """

    def __init__(self, hidden_dim: int, subspace_dims: Dict[str, int]):
        super().__init__()
        self.hidden_dim    = hidden_dim
        self.subspace_dims = dict(subspace_dims)
        self._build_blocks()

    def _compute_input_chunks(self) -> Dict[str, int]:
        """
        Input chunk = output dim when hidden_dim == total_output_dims.
        Falls back to proportional allocation (4-aligned) otherwise.
        """
        total_out = sum(self.subspace_dims.values())
        if total_out == self.hidden_dim:
            # Perfect alignment: each concept reads exactly its own subspace worth of input.
            return dict(self.subspace_dims)
        # Proportional fallback (e.g. if DDA creates a temporary mismatch)
        raw    = {c: (self.subspace_dims[c] / total_out) * self.hidden_dim
                  for c in CONCEPT_ORDER}
        chunks = {c: max(4, round(raw[c] / 4) * 4) for c in CONCEPT_ORDER}
        diff   = self.hidden_dim - sum(chunks.values())
        biggest = max(CONCEPT_ORDER, key=lambda c: self.subspace_dims[c])
        chunks[biggest] = max(4, chunks[biggest] + diff)
        return chunks

    def _build_blocks(self):
        self.input_chunks = self._compute_input_chunks()
        self.blocks = nn.ModuleDict({
            c: nn.Linear(self.input_chunks[c], self.subspace_dims[c], bias=True)
            for c in CONCEPT_ORDER
        })

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """h: [B, K, hidden_dim]  →  z_clean: [B, K, sum(subspace_dims)]"""
        split_sizes = [self.input_chunks[c] for c in CONCEPT_ORDER]
        chunks      = h.split(split_sizes, dim=-1)
        out         = [self.blocks[c](chunks[i]) for i, c in enumerate(CONCEPT_ORDER)]
        return torch.cat(out, dim=-1)

    def transfer_weights_from(self,
                               old_proj: 'DynamicBlockDiagonalProjection',
                               new_dims: Dict[str, int],
                               warmup_mask: Dict[str, Optional[torch.Tensor]]):
        """
        Transfers weights from old_proj to self after a reallocation event.

        For each concept block:
          UNCHANGED : copy weights exactly.
          SHRUNK    : SVD the old weight matrix, keep top-k singular vectors.
          GROWN     : copy old weights into [:old_out, :old_in] slice;
                      new rows/cols initialised near-zero, flagged in warmup_mask.
        """
        with torch.no_grad():
            for c in CONCEPT_ORDER:
                old_block = old_proj.blocks[c]
                new_block = self.blocks[c]
                old_out, old_in = old_block.weight.shape   # [out, in]
                new_out, new_in = new_block.weight.shape

                if new_out == old_out and new_in == old_in:
                    # Unchanged — direct copy
                    new_block.weight.copy_(old_block.weight)
                    new_block.bias.copy_(old_block.bias)

                elif new_out < old_out:
                    # SHRUNK — SVD pruning on the output dimension
                    W = old_block.weight.cpu().float()   # [old_out, old_in]
                    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
                    # Keep top new_out singular vectors
                    U_k = U[:, :new_out]  # [old_out, new_out]
                    S_k = S[:new_out]  # [new_out]
                    Vh_k = Vh[:new_out, :]  # [new_out, old_in]
                    W_k = (U_k * S_k.unsqueeze(0)) @ Vh_k  # [old_out, old_in] → projected
                    W_k = W_k[:new_out, :]  # [new_out, old_in]
                    # Also trim input dim if changed
                    if new_in < old_in:
                        W_k = W_k[:, :new_in]
                    elif new_in > old_in:
                        pad = torch.zeros(new_out, new_in - old_in)
                        W_k = torch.cat([W_k, pad], dim=1)
                    new_block.weight.copy_(W_k.to(new_block.weight.device))
                    new_block.bias.copy_(old_block.bias[:new_out].to(new_block.bias.device))

                else:
                    # GROWN — copy old into top-left block, near-zero for new
                    new_block.weight.zero_()
                    # Determine copyable region
                    copy_out = min(old_out, new_out)
                    copy_in  = min(old_in,  new_in)
                    new_block.weight[:copy_out, :copy_in].copy_(
                        old_block.weight[:copy_out, :copy_in])
                    # New rows (output dims) initialised near-zero
                    if new_out > old_out:
                        nn.init.normal_(new_block.weight[old_out:], std=1e-4)
                        warmup_mask[c] = torch.arange(old_out, new_out)
                    # New input cols already zero (fine — they start silent)
                    new_block.bias[:copy_out].copy_(old_block.bias[:copy_out])
                    if new_out > old_out:
                        new_block.bias[old_out:].zero_()


# ==============================================================================
#  SECTION 2: DYNAMIC OCB MODEL
# ==============================================================================

class DynamicOCB_SlotVAE(nn.Module):
    """
    OCB_SlotVAE with Dynamic Dimension Allocation.

    The concept subspace sizes stored in self.subspace_dims can be changed
    mid-training by calling reallocate(new_dims).  All dependent modules
    (projection, concept heads, existence/coord heads reading from z) are
    rebuilt and weights are transferred according to the SVD/grow protocol.
    """

    DEFAULT_LOG_SIGMAS = {
        'size':     math.log(0.15),
        'shape':    math.log(0.10),
        'color':    math.log(0.06),
        'material': math.log(0.12),
    }

    def __init__(self, num_slots: int = 10, backbone_type: str = 'dino',
                 initial_dims: Optional[Dict[str, int]] = None,
                 decoder_resolution: Optional[Tuple[int, int]] = None):
        super().__init__()
        self.num_slots      = num_slots
        self.hidden_dim     = 128
        self.backbone_type  = backbone_type
        if decoder_resolution is None:
            decoder_resolution = (8, 8) if backbone_type == 'cnn' else (28, 28)
        self.decoder_resolution = decoder_resolution

        # Start with an equal allocation derived from TOTAL_LATENT.
        # TOTAL_LATENT is rewritten later in this file (128 → 304); never
        # hard-code a per-concept value here or the assertion below trips
        # whenever the project's budget changes.
        self.subspace_dims: Dict[str, int] = (
            initial_dims if initial_dims is not None
            else _default_equal_split_dims())
        assert sum(self.subspace_dims.values()) == TOTAL_LATENT, \
            f"Initial dims {self.subspace_dims} sum to " \
            f"{sum(self.subspace_dims.values())}, expected {TOTAL_LATENT}"

        self._build_encoder()
        self._build_slot_attention()
        self._build_projection()
        self._build_noise_floors()
        self._build_decoder(decoder_resolution)
        self._build_heads()

        # Warmup mask: per-concept indices of newly grown (frozen) dimensions
        self.warmup_dims: Dict[str, Optional[torch.Tensor]] = {c: None for c in CONCEPT_ORDER}
        self.warmup_steps_remaining: int = 0
        self._sigmas_calibrated = False

    # ------------------------------------------------------------------ #
    # Builder helpers — called at init AND after reallocation
    # ------------------------------------------------------------------ #

    def _build_encoder(self):
        if self.backbone_type == 'dino':
            print("[DynOCB] Loading DINOv2 backbone (frozen)...")
            self.backbone   = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
            for p in self.backbone.parameters(): p.requires_grad = False
            self.input_proj = nn.Linear(384, self.hidden_dim)
            self.enc_pos    = SoftPositionEmbed(self.hidden_dim, (16, 16))
        elif self.backbone_type == 'resnet':
            import torchvision
            resnet          = torchvision.models.resnet50(pretrained=True)
            self.backbone   = nn.Sequential(*list(resnet.children())[:-2])
            for p in self.backbone.parameters(): p.requires_grad = False
            self.input_proj = nn.Conv2d(2048, self.hidden_dim, kernel_size=1)
            self.enc_pos    = SoftPositionEmbed(self.hidden_dim, (7, 7))
        else:
            self.enc = nn.Sequential(
                nn.Conv2d(3, self.hidden_dim, 5, stride=1, padding=2), nn.ReLU(True),
                nn.Conv2d(self.hidden_dim, self.hidden_dim, 5, stride=2, padding=2), nn.ReLU(True),
                nn.Conv2d(self.hidden_dim, self.hidden_dim, 5, stride=2, padding=2), nn.ReLU(True),
                nn.Conv2d(self.hidden_dim, self.hidden_dim, 5, stride=2, padding=2), nn.ReLU(True),
            )
            self.enc_pos = SoftPositionEmbed(self.hidden_dim, (8, 8))

    def _build_slot_attention(self):
        self.slot_attention = SlotAttention(
            self.num_slots, self.hidden_dim, iters=3, hidden_dim=128)

    def _build_projection(self):
        self.to_z_clean = DynamicBlockDiagonalProjection(
            self.hidden_dim, self.subspace_dims)

    def _build_noise_floors(self):
        if not hasattr(self, 'log_sigmas'):
            self.log_sigmas = nn.ParameterDict({
                c: nn.Parameter(torch.tensor(v), requires_grad=True)
                for c, v in self.DEFAULT_LOG_SIGMAS.items()
            })

    def _build_decoder(self, resolution):
        current_latent = sum(self.subspace_dims.values())
        self.decoder = SpatialBroadcastDecoder(
            slot_dim=current_latent, hidden_dim=self.hidden_dim,
            initial_resolution=resolution)

    def _build_heads(self):
        """Build concept heads. Input dim per head = subspace_dims[c]."""
        self.concept_heads = nn.ModuleDict()
        for c, n_cls in LATENT_PARTITIONS.items():
            d = self.subspace_dims[c]
            self.concept_heads[c] = nn.Sequential(
                nn.LayerNorm(d),
                nn.Linear(d, d * 2), nn.GELU(),
                nn.Linear(d * 2, n_cls),
            )
        total = sum(self.subspace_dims.values())
        self.existence_head = nn.Sequential(
            nn.Linear(total, 64), nn.ReLU(True), nn.Linear(64, 1))
        self.coord_head = nn.Sequential(
            nn.Linear(total, 64), nn.ReLU(True), nn.Linear(64, 2), nn.Tanh())

    # ------------------------------------------------------------------ #
    # Dynamic Reallocation  ← THE CORE NEW MECHANISM
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def reallocate(self, new_dims: Dict[str, int],
                   warmup_steps: int = 100) -> bool:
        """
        Rebuilds projection and concept heads with new_dims.
        Transfers weights using SVD pruning (shrink) / near-zero init (grow).

        Returns True if reallocation was performed, False if new_dims == current.
        """
        if new_dims == self.subspace_dims:
            return False

        total = sum(new_dims.values())
        assert total == TOTAL_LATENT, \
            f"New dims must sum to {TOTAL_LATENT}, got {total}"

        device = next(self.parameters()).device
        print(f"\n[DynOCB] === REALLOCATION EVENT ===")
        print(f"  Old dims: {dict(self.subspace_dims)}")
        print(f"  New dims: {dict(new_dims)}")

        # --- Save old modules ---
        old_proj  = copy.deepcopy(self.to_z_clean)
        old_heads = copy.deepcopy(self.concept_heads)
        old_exist = copy.deepcopy(self.existence_head)
        old_coord = copy.deepcopy(self.coord_head)

        # --- Update dim registry ---
        self.subspace_dims = dict(new_dims)

        # --- Rebuild & transfer: Projection ---
        new_warmup = {c: None for c in CONCEPT_ORDER}
        self.to_z_clean = DynamicBlockDiagonalProjection(
            self.hidden_dim, self.subspace_dims).to(device)
        self.to_z_clean.transfer_weights_from(old_proj, new_dims, new_warmup)

        # --- Rebuild & transfer: Concept heads ---
        self.concept_heads = nn.ModuleDict()
        for c, n_cls in LATENT_PARTITIONS.items():
            d     = self.subspace_dims[c]
            d_old = old_proj.subspace_dims[c]
            head  = nn.Sequential(
                nn.LayerNorm(d),
                nn.Linear(d, d * 2), nn.GELU(),
                nn.Linear(d * 2, n_cls),
            ).to(device)
            # Transfer weights for the first linear layer (d_old → d mapping)
            old_lin = old_heads[c][1]   # old Linear(d_old, d_old*2)
            new_lin = head[1]           # new Linear(d, d*2)
            _transfer_linear(old_lin, new_lin, d_old, d)
            self.concept_heads[c] = head

        # --- Rebuild global heads (existence + coord) with total dim change ---
        total_new = sum(new_dims.values())
        total_old = sum(old_proj.subspace_dims.values())
        new_exist = nn.Sequential(
            nn.Linear(total_new, 64), nn.ReLU(True), nn.Linear(64, 1)).to(device)
        new_coord = nn.Sequential(
            nn.Linear(total_new, 64), nn.ReLU(True),
            nn.Linear(64, 2), nn.Tanh()).to(device)
        _transfer_linear(old_exist[0], new_exist[0], total_old, total_new)
        _transfer_linear(old_coord[0], new_coord[0], total_old, total_new)
        self.existence_head = new_exist
        self.coord_head     = new_coord

        # --- Rebuild decoder (slot_dim changed) ---
        self._build_decoder(self.decoder_resolution)
        self.decoder = self.decoder.to(device)

        # --- Warmup setup ---
        self.warmup_dims            = new_warmup
        self.warmup_steps_remaining = warmup_steps

        print(f"  Warmup: {warmup_steps} steps for grown dims")
        print(f"[DynOCB] === REALLOCATION COMPLETE ===\n")
        return True

    def apply_warmup_mask(self):
        """
        Called every gradient step during warmup.
        Zeros gradients of newly grown (uninformed) dimensions to prevent
        them from corrupting the loss before they receive useful signal.
        """
        if self.warmup_steps_remaining <= 0:
            return
        with torch.no_grad():
            for c, mask in self.warmup_dims.items():
                if mask is None:
                    continue
                block = self.to_z_clean.blocks[c]
                if block.weight.grad is not None:
                    block.weight.grad[mask] = 0.0
                if block.bias.grad is not None:
                    block.bias.grad[mask] = 0.0
        self.warmup_steps_remaining -= 1
        if self.warmup_steps_remaining == 0:
            self.warmup_dims = {c: None for c in CONCEPT_ORDER}

    # ------------------------------------------------------------------ #
    # Forward pass
    # ------------------------------------------------------------------ #

    def _encode(self, x):
        if self.backbone_type == 'dino':
            feats = self.backbone.forward_features(x)['x_norm_patchtokens']
            proj  = self.input_proj(feats)
            b, n, c = proj.shape
            hw    = int(math.sqrt(n))
            feat_map = proj.transpose(1, 2).reshape(b, c, hw, hw)
        elif self.backbone_type == 'resnet':
            feat_map = self.input_proj(self.backbone(x))
        else:
            feat_map = self.enc(x)
        feat_map = self.enc_pos(feat_map)
        return feat_map.flatten(2).permute(0, 2, 1)

    def _inject_noise(self, z_clean):
        if not self.training:
            return z_clean
        parts = []
        start = 0
        for c in CONCEPT_ORDER:
            d     = self.subspace_dims[c]
            sigma = torch.exp(self.log_sigmas[c])
            sub   = z_clean[..., start:start + d]
            parts.append(sub + sigma * torch.randn_like(sub))
            start += d
        return torch.cat(parts, dim=-1)

    def _concept_logits(self, z):
        start  = 0
        result = {}
        for c in CONCEPT_ORDER:
            d      = self.subspace_dims[c]
            result[c] = self.concept_heads[c](z[..., start:start + d])
            start += d
        return result

    def forward(self, x, leaky_alpha: float = 0.05):
        tokens  = self._encode(x)
        slots   = self.slot_attention(tokens)
        z_clean = self.to_z_clean(slots)
        z       = self._inject_noise(z_clean)

        # FIX 1 — "Leaky" Gradient Stop:
        # Instead of a hard detach (which starves the encoder of all gradient
        # signal on unlabelled batches), we allow a small fraction alpha of the
        # reconstruction gradient to flow back.  This keeps the latent manifold
        # expanded without letting pixel reconstruction hijack the semantic space.
        #   z_mixed = z.detach() * (1 - alpha) + z * alpha
        z_for_decoder            = z.detach() * (1.0 - leaky_alpha) + z * leaky_alpha
        recon_combined, _, masks = self.decoder(z_for_decoder)

        pred_logits  = self._concept_logits(z)
        existence    = self.existence_head(z).squeeze(-1)
        pred_coords  = self.coord_head(z)

        return {
            'recon_combined':       recon_combined,
            'masks':                masks,
            'z_clean':              z_clean,
            'z':                    z,
            'pred_logits':          pred_logits,
            'pred_coords':          pred_coords,
            'pred_presence_logits': existence,
            'mu':                   z_clean,
            'logvar':               None,
        }

    # ------------------------------------------------------------------ #
    # Sigma calibration (inherited behaviour)
    # ------------------------------------------------------------------ #
    @torch.enable_grad()
    def calibrate_sigmas(self, labeled_loader, device, n_steps=200, lr=3e-3):
        if self._sigmas_calibrated:
            return
        print("[DynOCB] Calibrating sigmas on labeled subset...")
        opt = torch.optim.Adam(self.log_sigmas.parameters(), lr=lr)
        self.train()
        step = 0
        while step < n_steps:
            for images, concepts, coords, c_mask, is_labeled in labeled_loader:
                labeled_idx = is_labeled.bool()
                if labeled_idx.sum() == 0:
                    continue
                images   = images[labeled_idx].to(device)
                concepts = concepts[labeled_idx].to(device)
                c_mask   = c_mask[labeled_idx].to(device)
                coords   = coords[labeled_idx].to(device)

                with torch.no_grad():
                    tokens  = self._encode(images)
                    slots   = self.slot_attention(tokens)
                    z_c     = self.to_z_clean(slots)

                z     = self._inject_noise(z_c)
                pl    = self._concept_logits(z)
                pc    = self.coord_head(z)
                loss  = _compute_concept_loss_only(pl, concepts, c_mask, pc, coords)
                opt.zero_grad()
                loss.backward()
                opt.step()
                step += 1
                if step >= n_steps:
                    break

        for p in self.log_sigmas.parameters():
            p.requires_grad_(False)
        self._sigmas_calibrated = True
        vals = {c: round(torch.exp(self.log_sigmas[c]).item(), 4) for c in CONCEPT_ORDER}
        print(f"[DynOCB] Calibrated sigmas: {vals}")


# ==============================================================================
#  SECTION 3: WEIGHT TRANSFER HELPERS
# ==============================================================================

def _transfer_linear(old_lin: nn.Linear, new_lin: nn.Linear,
                     old_dim: int, new_dim: int):
    """
    Transfers weights from old_lin to new_lin handling dimension changes.
    Growing: pad with near-zero.  Shrinking: SVD truncation.
    """
    with torch.no_grad():
        W_old = old_lin.weight.data   # [out, in_old]  or  [out_old, in]
        b_old = old_lin.bias.data if old_lin.bias is not None else None
        out_old, in_old = W_old.shape
        out_new, in_new = new_lin.weight.shape

        if in_new <= in_old and out_new <= out_old:
            # Pure shrink or no change
            new_lin.weight.copy_(W_old[:out_new, :in_new])
            if b_old is not None:
                new_lin.bias.copy_(b_old[:out_new])
        elif in_new > in_old or out_new > out_old:
            # Growing in at least one direction
            new_lin.weight.zero_()
            copy_out = min(out_old, out_new)
            copy_in  = min(in_old,  in_new)
            new_lin.weight[:copy_out, :copy_in].copy_(W_old[:copy_out, :copy_in])
            if out_new > out_old:
                nn.init.normal_(new_lin.weight[out_old:], std=1e-4)
            if b_old is not None:
                new_lin.bias[:copy_out].copy_(b_old[:copy_out])
                if out_new > out_old:
                    new_lin.bias[out_old:].zero_()
        else:
            new_lin.weight.zero_()
            new_lin.bias.zero_() if new_lin.bias is not None else None



def plot_reallocation_history(events: List[ReallocEvent],
                               acc_history: Dict[str, List[float]],
                               save_path: str):
    """
    Two-panel figure:
      Top: accuracy curves per concept over epochs with vertical lines at
           each reallocation event.
      Bottom: stacked bar chart showing latent allocation over time.
    """
    if not events:
        print("[Plot] No reallocation events to plot.")
        return

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10), sharex=False)
    colours = {'size': '#4e79a7', 'shape': '#f28e2b',
               'color': '#e15759', 'material': '#76b7b2'}

    # ---- Top panel: accuracy curves ----
    for c in CONCEPT_ORDER:
        if c in acc_history and acc_history[c]:
            ax1.plot(acc_history[c], label=c.capitalize(),
                     color=colours[c], linewidth=2)
    for ev in events:
        ax1.axvline(ev.epoch, color='gray', linestyle='--', alpha=0.5,
                    linewidth=1.2)
        ax1.text(ev.epoch + 0.1, 0.02,
                 '\n'.join(f"{c[0].upper()}{'+' if ev.decisions[c]=='GROW' else '-' if ev.decisions[c]=='SHRINK' else '='}"
                           for c in CONCEPT_ORDER),
                 fontsize=6, color='gray', transform=ax1.get_xaxis_transform())
    ax1.set_ylabel('Concept Accuracy')
    ax1.set_title('Concept Accuracy Over Training with Reallocation Events')
    ax1.legend(loc='upper left', fontsize=9)
    ax1.set_ylim(0, 1.05)
    ax1.grid(True, alpha=0.3)

    # ---- Bottom panel: allocation bar chart over events ----
    event_labels = [f"Ep {ev.epoch}" for ev in [
        ReallocEvent(0, _default_equal_split_dims(),
                     events[0].old_dims, {}, {}, {})] + events]
    all_dims_seq = [events[0].old_dims] + [ev.new_dims for ev in events]

    x       = np.arange(len(event_labels))
    width   = 0.6
    bottoms = np.zeros(len(event_labels))

    for c in CONCEPT_ORDER:
        vals = [d[c] for d in all_dims_seq]
        ax2.bar(x, vals, width, bottom=bottoms, label=c.capitalize(),
                color=colours[c], alpha=0.85)
        for xi, (v, b) in enumerate(zip(vals, bottoms)):
            ax2.text(xi, b + v / 2, str(v), ha='center', va='center',
                     fontsize=8, fontweight='bold', color='white')
        bottoms += np.array(vals, dtype=float)

    ax2.set_xticks(x)
    ax2.set_xticklabels(event_labels, rotation=30, ha='right')
    ax2.set_ylabel('Allocated Dimensions')
    ax2.set_title('Latent Space Allocation Over Reallocation Events')
    ax2.legend(loc='upper right', fontsize=9)
    ax2.axhline(TOTAL_LATENT, color='red', linestyle=':', linewidth=1.5,
                label=f'Budget = {TOTAL_LATENT}')
    ax2.set_ylim(0, TOTAL_LATENT + 16)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Reallocation history plot saved to {save_path}")


def plot_utilisation_heatmap(util_history: List[Dict[str, float]],
                              event_epochs: List[int],
                              save_path: str):
    """
    Heatmap of per-concept subspace utilisation over epochs.
    """
    if not util_history:
        return
    data   = np.array([[h[c] for c in CONCEPT_ORDER] for h in util_history])
    fig, ax = plt.subplots(figsize=(14, 4))
    sns.heatmap(data.T, ax=ax, vmin=0, vmax=1, cmap='RdYlGn',
                xticklabels=5, yticklabels=CONCEPT_ORDER)
    for ep in event_epochs:
        if ep < data.shape[0]:
            ax.axvline(ep, color='blue', linewidth=1.5, linestyle='--')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Concept')
    ax.set_title('Subspace Utilisation (PCA var ratio, top-50% dims)\nBlue lines = realloc events')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

def plot_losses(history: dict, save_path: str):
    keys = ['recon', 'concept', 'coord', 'presence', 'l2_reg', 'ib', 'ia']
    fig, axs = plt.subplots(3, 3, figsize=(22, 14), constrained_layout=True)
    fig.suptitle('OCB-SlotVAE Training Losses', fontsize=16)
    for ax, k in zip(axs.flat, keys):
        train_k = history.get(k, [])
        val_k   = history.get(f'val_{k}', [])
        ax.plot(train_k, label=f'Train {k}')
        if val_k:
            ax.plot(val_k, linestyle='--', label=f'Val {k}')
        ax.set_title(k.replace('_', ' ').capitalize())
        ax.legend(fontsize=7)
        ax.set_xlabel('Epoch')
    for ax in axs.flat[len(keys):]:
        ax.set_visible(False)
    plt.savefig(save_path)
    plt.close()


@torch.no_grad()
def plot_snr_report(model, dataloader, device, save_path):
    model.eval()
    data = get_matched_predictions(model, dataloader, device)
    if data is None:
        return
    mus = data[0]
    snr_vals, concept_names = [], []
    for c in CONCEPT_ORDER:
        sl      = get_subspace_slice(c)
        z_sub   = mus[:, sl]
        mag_sq  = z_sub.pow(2).mean().item()
        sigma_c = torch.exp(model.log_sigmas[c].detach()).item()
        snr     = mag_sq / (sigma_c ** 2)
        snr_vals.append(snr)
        concept_names.append(f"{c}\n(σ={sigma_c:.3f})")
    plt.figure(figsize=(8, 5))
    bars = plt.bar(concept_names, snr_vals,
                   color=['#4e79a7','#f28e2b','#e15759','#76b7b2'])
    plt.axhline(1.0, color='red', linestyle='--', label='SNR=1')
    plt.ylabel('SNR  ||z_c||² / σ_c²')
    plt.title('Per-Concept SNR')
    plt.legend()
    for bar, val in zip(bars, snr_vals):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.02,
                 f'{val:.1f}', ha='center', va='bottom', fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


@torch.no_grad()
def visualize_latent_space_by_concept(model, dataloader, device,
                                       save_path, color_by='color',
                                       num_samples=800):
    model.eval()
    data = get_matched_predictions(model, dataloader, device)
    if data is None:
        return
    mus, _, _, labels, _, _, _, _ = data
    if mus.shape[0] > num_samples:
        idx    = torch.randperm(mus.shape[0])[:num_samples]
        mus    = mus[idx]
        labels = labels[idx]
    sl   = CONCEPT_SLICES[color_by]
    cats = labels[:, sl].argmax(-1).numpy()
    names_map = {
        'color':    ['red','blue','green','yellow','purple','cyan','brown','gray'],
        'shape':    ['cube','sphere','cylinder'],
        'size':     ['small','large'],
        'material': ['rubber','metal'],
    }
    names  = names_map.get(color_by, [str(i) for i in range(10)])
    z_sub  = mus[:, get_subspace_slice(color_by)].numpy()
    perp   = min(30.0, float(z_sub.shape[0] - 1))
    from sklearn.manifold import TSNE
    emb = TSNE(n_components=2, perplexity=perp, init='pca',
               learning_rate='auto', random_state=42).fit_transform(z_sub)
    plt.figure(figsize=(10, 8))
    for ci, name in enumerate(names):
        mask = cats == ci
        if mask.any():
            plt.scatter(emb[mask, 0], emb[mask, 1], label=name, s=18, alpha=0.75)
    plt.title(f't-SNE of {color_by.capitalize()} Subspace')
    plt.legend(loc='best', fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

# ==============================================================================
#  SECTION 6: TRAINING HARNESS WITH DYNAMIC REALLOCATION
# ==============================================================================

def run_dynamic_experiment(args):
    device  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ── Backward-compat shim: callers that don't pass args.cfg get default cfg
    cfg: ExperimentConfig = getattr(args, 'cfg', None) or ExperimentConfig(
        backbone=getattr(args, 'backbone', 'cnn'),
        label_ratio=getattr(args, 'label_ratio', 0.01),
        num_epochs=getattr(args, 'num_epochs', 200),
        seed=getattr(args, 'seed', 42),
        realloc_interval=getattr(args, 'realloc_interval', 5),
        # Default behaviour for legacy callers: keep DDA + phases ON so
        # existing scripts that don't know about cfg still reproduce the v3
        # paper run.  New runs should construct an ExperimentConfig explicitly.
        use_dda=True,
        use_phase_schedule=True,
    )
    gamma_schedule = cfg.gamma_schedule()

    rung_tag = cfg.run_id_suffix()
    run_id  = (f"DynOCB_{cfg.backbone}_label{cfg.label_ratio:.3f}"
               f"_{rung_tag}_{random.randint(1000,9999)}")
    log_dir = os.path.join(args.Result_dir, run_id)
    os.makedirs(log_dir, exist_ok=True)

    # Persist cfg to disk for reproducibility
    cfg_path = os.path.join(log_dir, "experiment_config.json")
    with open(cfg_path, 'w') as f:
        json.dump({k: (v if not isinstance(v, dict) else dict(v))
                   for k, v in vars(cfg).items()}, f, indent=2, default=str)

    print(f"\n{'='*65}")
    print(f" DYNAMIC OCB SlotVAE v4 (Ladder-Rung) — {run_id}")
    print(f" Device:                {device}")
    print(f" Label ratio:           {cfg.label_ratio*100:.1f}%")
    print(f" Phase schedule:        {cfg.use_phase_schedule}")
    print(f" DDA enabled:           {cfg.use_dda}")
    print(f" Gradient shield (γ):   {cfg.use_gradient_shield} "
          f"({cfg.gamma_kind}: {cfg.gamma_init}→{cfg.gamma_final})")
    print(f" Diagnostic mode:       {cfg.diagnostic_mode}")
    if cfg.use_phase_schedule:
        print(f" Phase boundaries: {PHASE_BOUNDARIES}")
    print(f"{'='*65}\n")

    # ------------------------------------------------------------------ #
    # BASE Hyperparameters — Phase-specific overrides applied per epoch
    # via get_phase_hp().  Keys listed here are the Phase 1/2 defaults.
    # ------------------------------------------------------------------ #
    BASE_HP = {
        'num_epochs':           200,   # extended from 120 → 200
        'image_size':           (64, 64) if args.backbone == 'cnn' else (224, 224),
        'batch_size':           64,
        'lr':                   4e-4,
        'num_slots':            10,
        'max_objects':          10,
        # --- Loss weights (Phase 1/2 base values) ---
        'w_recon':              1.0,
        'w_concept':            8.0,
        'w_coord':              5.0,
        'w_presence':           5.0,
        'w_l2':                 0.5,
        'w_ib':                 0.01,
        'w_ia':                 0.005,
        'w_orth':               0.02,
        # --- Phase-3+ color amplifiers (neutral defaults here) ---
        'color_concept_w':      3.0,   # Phase 3 → 5.0
        'color_orth_mult':      1.0,   # Phase 3 → 3.0
        'w_color_centroid':     0.0,   # Phase 3 → 0.10
        'lr_phase_mult':        1.0,   # Phase 3 → 0.5  (applied once at transition)
        # --- Presence focal params ---
        'focal_gamma':          2.0,
        'presence_pos_weight':  2.5,
        # --- Training misc ---
        'calib_steps':          300,
        'warmup_steps':         120,
    }

    # ---- Dataset ----
    transform = transforms.Compose([
        transforms.Resize(BASE_HP['image_size']),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])
    full_ds   = CLEVRDatasetWithLabels(
        args.data_dir, args.scenes_file, transform,
        max_objects=BASE_HP['max_objects'], label_ratio=args.label_ratio)
    train_sz  = int(0.9 * len(full_ds))
    train_ds, val_ds = random_split(full_ds, [train_sz, len(full_ds) - train_sz])

    train_loader = DataLoader(train_ds, BASE_HP['batch_size'], shuffle=True,
                              num_workers=16, pin_memory=True,
                              collate_fn=collate_fn, drop_last=True)
    val_loader   = DataLoader(val_ds, BASE_HP['batch_size'], shuffle=False,
                              num_workers=16, pin_memory=True,
                              collate_fn=collate_fn)

    labeled_indices = [i for i in train_ds.indices if full_ds.has_label[i]]
    if labeled_indices:
        labeled_subset = torch.utils.data.Subset(full_ds, labeled_indices)
        labeled_loader = DataLoader(labeled_subset,
                                    min(64, len(labeled_subset)),
                                    shuffle=True, num_workers=16,
                                    pin_memory=True, collate_fn=collate_fn)
    else:
        labeled_loader = train_loader

    # ---- Model ----
    # decoder_resolution must match the input image size:
    #   CNN / ResNet input 64×64  → initial_resolution (8,8)  → decoder outputs 64×64
    #   DINO / ResNet input 224×224 → initial_resolution (28,28) → decoder outputs 224×224
    # 3 stride-2 ConvTranspose2d layers: output = initial_resolution × 8
    decoder_res = (8, 8) if args.backbone == 'cnn' else (28, 28)
    # initial_dims: use cfg.initial_dims if the caller set one, otherwise
    # fall back to the equal split derived from the live TOTAL_LATENT.
    initial_dims = cfg.initial_dims if cfg.initial_dims is not None \
        else _default_equal_split_dims()
    model = DynamicOCB_SlotVAE(
        num_slots=BASE_HP['num_slots'],
        backbone_type=args.backbone,
        initial_dims=initial_dims,
        decoder_resolution=decoder_res,
    ).to(device)

    model.calibrate_sigmas(labeled_loader, device,
                           n_steps=BASE_HP['calib_steps'], lr=3e-3)

    # ---- Optimizer (rebuilt on phase transitions and reallocations) ----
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

    # ---- DDA ----
    dda = DynamicDimensionAllocator(
        realloc_interval=args.realloc_interval,
        slope_window=max(args.realloc_interval, 5),
        stag_thresh=0.005,
        acc_margin=0.10,
        min_stagnant_epochs=2,
        realloc_step=REALLOC_STEP,
        cooldown_epochs=args.realloc_interval,
        warmup_gate=30)

    # ── THEOREM 3 (RIP Sparsity): drives colour subspace toward structural
    #    sparsity during Phase 1/2 so JL compression at reallocation time is
    #    RIP-compliant (Candès & Tao guarantee).
    rip_loss_fn = RIPSparsityLoss(lambda_rip=0.01)

    # ---- Logging ----
    metrics_path   = os.path.join(log_dir, "validation_metrics.json")
    realloc_log    = os.path.join(log_dir, "reallocation_log.json")
    history        = defaultdict(list)
    acc_history    = {c: [] for c in CONCEPT_ORDER}
    util_history   = []
    event_epochs   = []

    # Track phase transitions so we only apply the LR multiplier once
    current_phase  = 1
    phase_log_path = os.path.join(log_dir, "phase_log.json")
    phase_log      = []

    # ---- Loss keys forwarded to ocb_loss_v2 ----
    LOSS_KEYS = ['w_recon', 'w_concept', 'w_coord', 'w_presence',
                 'w_l2', 'w_ib', 'w_ia', 'w_orth',
                 'color_concept_w', 'color_orth_mult', 'w_color_centroid',
                 'focal_gamma', 'presence_pos_weight']

    # ---- Training Loop ----
    for epoch in range(BASE_HP['num_epochs']):
        epoch_1idx = epoch + 1   # 1-indexed epoch for phase logic

        # ── Shield Tapering: current γ for this epoch ───────────────────────
        # Logged to gamma_log.json each epoch so post-hoc plots can show γ
        # alongside concept accuracies (key plot for RQ1).
        gamma_t = gamma_schedule(epoch)   # 0-indexed for the schedule
        if cfg.log_gamma_each_epoch:
            history['gamma'].append(float(gamma_t))

        # ── Phase transition detection (only if cfg.use_phase_schedule) ─────
        if cfg.use_phase_schedule:
            new_phase = _get_phase(epoch_1idx)
            if new_phase != current_phase:
                print(f"\n{'='*55}")
                print(f"  *** ENTERING PHASE {new_phase} at epoch {epoch_1idx} ***")
                print(f"{'='*55}\n")
                phase_log.append({'epoch': epoch_1idx, 'phase': new_phase})
                with open(phase_log_path, 'w') as f:
                    json.dump(phase_log, f, indent=2)

                if new_phase == 3:
                    # Halve LR once at Phase 3 entry and rebuild cosine schedule
                    new_lr = BASE_HP['lr'] * 0.5
                    optimizer = _make_optimizer(new_lr)
                    # Cosine anneal from ep80 to ep150 (70 remaining epochs)
                    remaining = PHASE_BOUNDARIES['phase3_end'] - epoch_1idx + 1
                    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                        optimizer, T_max=remaining * len(train_loader), eta_min=1e-5)
                    print(f"  [Phase 3] LR halved to {new_lr:.2e}, "
                          f"cosine schedule for {remaining} epochs.")
                    print(f"  [Phase 3] color_concept_w 3→5, w_concept 8→12, "
                          f"w_orth 0.02→0.04, color_orth_mult 1→3, centroid ON.")

                elif new_phase == 4:
                    # Phase 4: very low LR, cosine anneal to near-zero
                    new_lr = BASE_HP['lr'] * 0.1
                    optimizer = _make_optimizer(new_lr)
                    remaining = BASE_HP['num_epochs'] - epoch_1idx + 1
                    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                        optimizer, T_max=remaining * len(train_loader), eta_min=1e-6)
                    print(f"  [Phase 4] LR set to {new_lr:.2e} with cosine → 1e-6 "
                          f"over {remaining} epochs. DDA disabled.")

                current_phase = new_phase

        # ── Get phase-specific hyperparameters (no-op if phases disabled) ───
        # When cfg.use_phase_schedule=False, current_phase stays at 1 and
        # get_phase_hp() returns BASE_HP unchanged.
        if cfg.use_phase_schedule:
            hp = get_phase_hp(epoch_1idx, BASE_HP)
        else:
            hp = dict(BASE_HP)
        # Inject current γ into hp so the loss / PCGrad path can read it
        hp['gamma'] = gamma_t
        hp['gradient_shield_enabled'] = cfg.use_gradient_shield
        hp['protected_concept'] = cfg.protected_concept

        model.train()
        ep_losses = defaultdict(list)

        pbar = tqdm(train_loader,
                    desc=f"Ep {epoch_1idx}/{BASE_HP['num_epochs']} "
                         f"Ph{current_phase} dims={dict(model.subspace_dims)}")

        for images, concepts, coords, c_mask, is_labeled in pbar:
            images     = images.to(device)
            concepts   = concepts.to(device)
            coords     = coords.to(device)
            c_mask     = c_mask.to(device)
            is_labeled = is_labeled.to(device)

            optimizer.zero_grad()
            out  = model(images)
            loss, comp = ocb_loss_v2(
                out, images, concepts, coords, c_mask, is_labeled,
                model.log_sigmas, model.subspace_dims,
                **{k: hp[k] for k in LOSS_KEYS},
                # THEOREM 3 (RIP): sparsity loss active in phases 1+2 only
                rip_loss_fn=rip_loss_fn,
                current_phase=current_phase,
            )
            loss.backward()
            model.apply_warmup_mask()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            pbar.set_postfix({
                'loss':  f"{comp['total']:.3f}",
                'conc':  f"{comp['concept']:.3f}",
                'cent':  f"{comp.get('centroid', 0.0):.4f}",
            })
            for k, v in comp.items():
                ep_losses[k].append(v)

        for k, vlist in ep_losses.items():
            history[k].append(np.mean(vlist))

        # ---- Validation ----
        loss_hp_val = {k: hp[k] for k in LOSS_KEYS}
        val_comp = evaluate_model(model, val_loader, device, loss_hp_val)
        for k, v in val_comp.items():
            history[f'val_{k}'].append(v)

        # ---- Per-concept accuracy for DDA ----
        epoch_metrics = calculate_and_save_metrics(
            model, val_loader, device, epoch_1idx, metrics_path)
        if epoch_metrics:
            ca = epoch_metrics.get('concept_accuracies', {})
            for c in CONCEPT_ORDER:
                if c in ca:
                    acc_history[c].append(ca[c])
            dda.record_accuracy(ca)

        print(f"Ep {epoch_1idx:3d} Ph{current_phase} | "
              f"loss={history['total'][-1]:.4f}  "
              f"concept={history['concept'][-1]:.4f}  "
              f"val_concept={history['val_concept'][-1]:.4f}  "
              f"γ={gamma_t:.3f}  "
              f"dims={dict(model.subspace_dims)}")

        # ---- DDA Decision (only if cfg.use_dda) -----------------------------
        # The roadmap's RQ4 negative-result analysis depends on running DDA
        # at low supervision; this branch is what produces the failure
        # evidence.  For ablation rungs (R5-R9 without DDA) this is skipped
        # entirely so dims stay fixed.
        if cfg.use_dda:
            utils = dda._effective_ranks(model, val_loader, device)
            util_history.append(utils)

            # ── RQ4: snapshot diagnostics BEFORE the realloc decision ───────
            pre_diag = None
            if cfg.diagnostic_mode:
                pre_diag = snapshot_dda_diagnostics(model, val_loader, device)

            new_dims = dda.decide(model, epoch_1idx, val_loader, device)
            if new_dims is not None:
                changed = model.reallocate(new_dims, warmup_steps=BASE_HP['warmup_steps'])
                if changed:
                    # Rebuild optimizer after reallocation at reduced LR
                    realloc_lr = hp['lr'] * 0.5 if 'lr' in hp else BASE_HP['lr'] * 0.5
                    optimizer = _make_optimizer(realloc_lr)
                    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                        optimizer, T_0=10, eta_min=1e-5)

                    event_epochs.append(epoch_1idx)

                    # ── RQ4: snapshot diagnostics AFTER the realloc ─────────
                    if cfg.diagnostic_mode and pre_diag is not None:
                        post_diag = snapshot_dda_diagnostics(
                            model, val_loader, device)
                        # Attach to the just-appended ReallocEvent
                        if dda.events:
                            last_ev = dda.events[-1]
                            last_ev.effective_rank_before = {
                                c: pre_diag[c]['effective_rank']
                                for c in CONCEPT_ORDER}
                            last_ev.effective_rank_after = {
                                c: post_diag[c]['effective_rank']
                                for c in CONCEPT_ORDER}
                            last_ev.discriminative_rank_before = {
                                c: pre_diag[c]['discriminative_rank']
                                for c in CONCEPT_ORDER}
                            last_ev.discriminative_rank_after = {
                                c: post_diag[c]['discriminative_rank']
                                for c in CONCEPT_ORDER}
                            last_ev.linear_probe_acc_before = {
                                c: pre_diag[c]['linear_probe_acc']
                                for c in CONCEPT_ORDER}
                            last_ev.linear_probe_acc_after = {
                                c: post_diag[c]['linear_probe_acc']
                                for c in CONCEPT_ORDER}
                        # Build the diagnostic summary outside the f-string
                        # (PEP 701 nesting is fine on 3.12 but the original f-string
                        # used the SAME quote level for the inner dict, which fails
                        # on 3.10/3.11 too — keep it portable.)
                        pre_post = {
                            c: (round(pre_diag[c]['linear_probe_acc'], 3),
                                round(post_diag[c]['linear_probe_acc'], 3))
                            for c in CONCEPT_ORDER
                        }
                        print(f"[RQ4 diag] ep{epoch_1idx}: pre→post linear-probe acc "
                              f"= {pre_post}")

                    with open(realloc_log, 'w') as f:
                        json.dump([{
                            'epoch': ev.epoch,
                            'old_dims': ev.old_dims, 'new_dims': ev.new_dims,
                            'decisions': ev.decisions,
                            'slopes': {k: round(v, 5) for k, v in ev.slopes.items()},
                            'utilisations': {k: round(v, 4) for k, v in ev.utilisations.items()},
                            'effective_rank_before':     ev.effective_rank_before,
                            'effective_rank_after':      ev.effective_rank_after,
                            'discriminative_rank_before': ev.discriminative_rank_before,
                            'discriminative_rank_after':  ev.discriminative_rank_after,
                            'linear_probe_acc_before':    ev.linear_probe_acc_before,
                            'linear_probe_acc_after':     ev.linear_probe_acc_after,
                        } for ev in dda.events], f, indent=2)
        else:
            # DDA disabled — keep dims fixed but still log effective ranks for
            # the ablation plots.  Computing them is cheap relative to a full
            # epoch and they're useful for visualising what utilisation looks
            # like when no reallocation is occurring.
            utils = dda._effective_ranks(model, val_loader, device)
            util_history.append(utils)

        # ---- γ schedule log (always written when log_gamma_each_epoch) -----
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

        # ---- Periodic visualisations ----
        if epoch_1idx % args.eval_freq == 0 or epoch == BASE_HP['num_epochs'] - 1:
            model.eval()
            val_batch  = next(iter(val_loader))
            val_images = val_batch[0][:8].to(device)

            save_reconstruction_comparison(
                model, val_images,
                os.path.join(log_dir, f"recon_epoch_{epoch_1idx}.png"))

            for c in CONCEPT_ORDER:
                visualize_latent_space_by_concept(
                    model, val_loader, device,
                    save_path=os.path.join(log_dir, f"tsne_{c}_epoch_{epoch_1idx}.png"),
                    color_by=c)

            plot_latent_correlation(
                model, val_loader, device,
                save_path=os.path.join(log_dir, f"corr_epoch_{epoch_1idx}.png"))

            plot_snr_report(
                model, val_loader, device,
                save_path=os.path.join(log_dir, f"snr_epoch_{epoch_1idx}.png"))

            plot_accuracy_report(
                model, val_loader, device,
                save_path=os.path.join(log_dir, f"acc_epoch_{epoch_1idx}.png"))

            plot_losses(dict(history),
                        save_path=os.path.join(log_dir, f"losses_epoch_{epoch_1idx}.png"))

            plot_reallocation_history(
                dda.events, acc_history,
                save_path=os.path.join(log_dir, f"realloc_history_epoch_{epoch_1idx}.png"))

            plot_utilisation_heatmap(
                util_history, event_epochs,
                save_path=os.path.join(log_dir, f"utilisation_epoch_{epoch_1idx}.png"))

            torch.save({
                'epoch':            epoch_1idx,
                'phase':            current_phase,
                'model_state':      model.state_dict(),
                'subspace_dims':    dict(model.subspace_dims),
                'realloc_events':   [vars(ev) for ev in dda.events],
            }, os.path.join(log_dir, f"checkpoint_epoch_{epoch_1idx}.pth"))

    print(f"\n[Done] Results saved to {log_dir}")
    print(f"Total reallocation events: {len(dda.events)}")
    if dda.events:
        print(f"Final dim allocation: {dict(model.subspace_dims)}")



# ==============================================================================
#  ENTRY POINT
# ==============================================================================

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Dynamic OCB-SlotVAE v4: Ladder-Rung + Shield Tapering')

    # ── Dataset and I/O ────────────────────────────────────────────────────
    parser.add_argument('--data_dir',          type=str, required=True)
    parser.add_argument('--scenes_file',       type=str, required=True)
    parser.add_argument('--Result_dir',        type=str, required=True)
    parser.add_argument('--backbone',          type=str, default='cnn',
                        choices=['cnn', 'resnet', 'dino'])
    parser.add_argument('--label_ratio',       type=float, default=0.01)
    parser.add_argument('--eval_freq',         type=int, default=1)
    parser.add_argument('--seed',              type=int, default=42)
    parser.add_argument('--num_epochs',        type=int, default=100)

    # ── Ladder-rung architectural toggles ──────────────────────────────────
    # Pass --rung to use a canonical preset (R5 … R9); the individual flags
    # below override the preset, so you can do --rung R7 --use_gradient_shield
    # to bolt the γ shield onto R7.  --rung is OPTIONAL; without it, the
    # individual flags determine the rung.
    parser.add_argument('--rung',              type=str, default=None,
                        choices=['R5', 'R6', 'R7', 'R8', 'R9', 'R9_v3legacy'],
                        help='Canonical ladder rung preset; flags below override')
    parser.add_argument('--use_block_diag',           action='store_true', default=None)
    parser.add_argument('--use_meta_init',            action='store_true', default=None)
    parser.add_argument('--use_hyperspherical_proxies', action='store_true', default=None)
    parser.add_argument('--use_gradient_shield',      action='store_true', default=None,
                        help='Turn on Shield Tapering γ shield (PCGrad-style protection)')
    parser.add_argument('--use_dda',                  action='store_true', default=None,
                        help='Turn on dynamic dimension allocation (legacy v3 path)')
    parser.add_argument('--use_phase_schedule',       action='store_true', default=None,
                        help='Turn on the 4-phase color strategy (legacy v3 path)')
    parser.add_argument('--use_rip_sparsity',         action='store_true', default=None)
    parser.add_argument('--use_centroid_loss',        action='store_true', default=None)

    # Negative twins so a preset can be selectively switched off:
    parser.add_argument('--no_block_diag',            action='store_true')
    parser.add_argument('--no_meta_init',             action='store_true')
    parser.add_argument('--no_gradient_shield',       action='store_true')
    parser.add_argument('--no_phase_schedule',        action='store_true')
    parser.add_argument('--no_dda',                   action='store_true')

    # ── Shield Tapering γ schedule ─────────────────────────────────────────
    parser.add_argument('--gamma_kind',        type=str, default='constant',
                        choices=['constant', 'linear', 'cosine', 'exp'])
    parser.add_argument('--gamma_init',        type=float, default=1.0,
                        help='γ at epoch 0; γ=1 reproduces Box-Out, γ=0 disables shield')
    parser.add_argument('--gamma_final',       type=float, default=1.0,
                        help='γ at the last epoch (used only by linear/cosine/exp)')
    parser.add_argument('--protected_concept', type=str, default='color',
                        choices=CONCEPT_ORDER)

    # ── Diagnostics ────────────────────────────────────────────────────────
    parser.add_argument('--diagnostic_mode',   action='store_true',
                        help='Snapshot embeddings + rank metrics on each realloc event')
    parser.add_argument('--realloc_interval',  type=int, default=5)
    parser.add_argument('--dda_warmup_gate',   type=int, default=30)

    args = parser.parse_args()

    # ── Build ExperimentConfig from CLI args ───────────────────────────────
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

    # Apply per-flag overrides (positive flags only override if user set them)
    for flag in ('use_block_diag', 'use_meta_init', 'use_hyperspherical_proxies',
                 'use_gradient_shield', 'use_dda', 'use_phase_schedule',
                 'use_rip_sparsity', 'use_centroid_loss'):
        val = getattr(args, flag)
        if val is not None:
            setattr(cfg, flag, bool(val))

    # Negative twins override last, so --rung R9 --no_phase_schedule works
    if args.no_block_diag:      cfg.use_block_diag      = False
    if args.no_meta_init:       cfg.use_meta_init       = False
    if args.no_gradient_shield: cfg.use_gradient_shield = False
    if args.no_phase_schedule:  cfg.use_phase_schedule  = False
    if args.no_dda:             cfg.use_dda             = False

    # Attach cfg to args so run_dynamic_experiment can read it.
    args.cfg = cfg

    print("\n" + "=" * 65)
    print("  EXPERIMENT CONFIG")
    print("=" * 65)
    for k, v in vars(cfg).items():
        print(f"   {k:32s} = {v}")
    print("=" * 65 + "\n")

    set_seed(args.seed)
    run_dynamic_experiment(args)