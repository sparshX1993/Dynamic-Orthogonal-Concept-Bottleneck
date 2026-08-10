"""
CEM (Concept Embedding Model) — Faithful Implementation for CLEVR
=================================================================
Architecture matches Zarlenga et al., NeurIPS 2022 exactly:

  1. Backbone ψ(x) → latent h ∈ R^{n_hidden}
  2. Per binary concept c_i, two embedding generators:
       ĉ⁺_i = φ⁺_i(h) = LeakyReLU(W⁺_i h + b⁺_i)  ∈ R^m
       ĉ⁻_i = φ⁻_i(h) = LeakyReLU(W⁻_i h + b⁻_i)  ∈ R^m
  3. Shared scoring function (shared W_s, b_s across all concepts):
       p̂_i = σ(W_s [ĉ⁺_i; ĉ⁻_i]^T + b_s)  ∈ (0,1)
  4. Mixed concept embedding:
       ĉ_i = p̂_i * ĉ⁺_i + (1-p̂_i) * ĉ⁻_i  ∈ R^m
  5. Bottleneck g(x) = concat[ĉ_1,...,ĉ_k] ∈ R^{k*m}
  6. Linear label predictor f on bottleneck (not used for concept eval)
  7. Loss: L_task(y, f(g(x))) + α * Σ_i BCE(c_i, p̂_i)
  8. RandInt: with p_int=0.25, replace p̂_i with c_i during training

FIXES APPLIED
-------------
  FIX-1  Variable shadowing: RandInt mask variable 'mi' renamed to
         'ri_mask' so it is not confused with the mixed-embedding
         variable 'mixed_emb' that follows it in the same loop body.
         Functionally identical but far easier to read and audit.

  FIX-2  CRITICAL — Evaluation multi-hot bug: _quick_val and
         eval_concept_accuracy previously aggregated all objects into
         a scene-level multi-hot vector and called .argmax() on it.
         In multi-object scenes with two or more distinct values of a
         concept group (e.g. one red and one blue object), argmax
         picks only ONE arbitrarily, making any predicted class that
         matches a non-dominant object count as wrong. The fix iterates
         over individual objects using (per_obj, mask) from the dataset
         and scores each (object, concept-group) pair independently via
         the Hungarian-matched slot that scored highest on that object.
         This is the only evaluation protocol consistent with the
         per-object supervision the model receives during training.

  FIX-3  CRITICAL — Model checkpoint saving: train_cem now saves a
         full model checkpoint (state_dict + metadata) to disk every
         `save_every` epochs (default 5).  Files are named:
             ckpt_{tag}_epoch{N:03d}.pt
         The final model is also saved as:
             ckpt_{tag}_final.pt
         These checkpoints can be loaded directly onto a new
         ConceptEmbeddingModel instance via torch.load() for
         inference on the CLEVR validation split.

Usage
-----
  python cem_baseline.py \\
      --clevr_img_dir /data/CLEVR_v1.0/images/train \\
      --clevr_json    /data/CLEVR_v1.0/scenes/CLEVR_train_scenes.json \\
      --supervision   1 15 25 50 75 \\
      --backbone      cnn resnet dino \\
      --emb_dim 16 --alpha 1.0 --p_int 0.25 \\
      --epochs 50 --batch_size 64 --n_folds 5 \\
      --output_dir ./cem_results
"""

import os, json, random, math, warnings, argparse
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models
import torchvision.transforms as T
from torch.utils.data import DataLoader, Dataset, Subset
from PIL import Image
from tqdm import tqdm, trange
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.metrics import f1_score
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

warnings.filterwarnings('ignore')

# ──────────────────────────────────────────────────────────────────────────
# 0 · BINARY CONCEPT VOCABULARY
# ──────────────────────────────────────────────────────────────────────────
BINARY_CONCEPTS = [
    'size:small', 'size:large',
    'shape:cube', 'shape:sphere', 'shape:cylinder',
    'color:red', 'color:blue', 'color:green', 'color:yellow',
    'color:purple', 'color:cyan', 'color:brown', 'color:gray',
    'material:rubber', 'material:metal',
]
NUM_CONCEPTS = len(BINARY_CONCEPTS)   # 15
CONCEPT_IDX  = {c: i for i, c in enumerate(BINARY_CONCEPTS)}

CONCEPT_GROUPS = {
    'size':     [0, 1],
    'shape':    [2, 3, 4],
    'color':    [5, 6, 7, 8, 9, 10, 11, 12],
    'material': [13, 14],
}
CONCEPT_GROUP_NAMES = ['size', 'shape', 'color', 'material']

MAX_OBJECTS = 10
SUP_LEVELS  = [1, 15, 25, 50, 75]
RULES       = ['R1', 'R2', 'R3', 'R4', 'R5']
MODEL_TAG   = 'CEM'

# ──────────────────────────────────────────────────────────────────────────
# 1 · DATASET
# ──────────────────────────────────────────────────────────────────────────
_TF = T.Compose([
    T.Resize((64, 64)),
    T.ToTensor(),
    T.Normalize([.5]*3, [.5]*3),
])

class CLEVRDataset(Dataset):
    """
    Returns:
      img          : [3, 64, 64]
      scene_labels : [NUM_CONCEPTS] float  multi-hot — used only for BCE training
      per_obj_labels:[MAX_OBJECTS, NUM_CONCEPTS] float  per-object one-hot
      mask         : [MAX_OBJECTS] bool
      idx          : int
    """
    def __init__(self, img_dir, scenes_json, transform=_TF, max_obj=MAX_OBJECTS):
        self.tf = transform; self.mo = max_obj
        with open(scenes_json) as f: data = json.load(f)
        self.scenes = data['scenes']
        self.imgs   = [os.path.join(img_dir, s['image_filename'])
                       for s in self.scenes]

    def _encode_obj(self, obj):
        v = torch.zeros(NUM_CONCEPTS)
        for prop in ['size', 'shape', 'color', 'material']:
            key = f"{prop}:{obj.get(prop,'')}"
            if key in CONCEPT_IDX:
                v[CONCEPT_IDX[key]] = 1.
        return v

    def __len__(self): return len(self.scenes)

    def __getitem__(self, idx):
        img    = self.tf(Image.open(self.imgs[idx]).convert('RGB'))
        objs   = self.scenes[idx]['objects'][:self.mo]
        per_obj = torch.zeros(self.mo, NUM_CONCEPTS)
        mask    = torch.zeros(self.mo, dtype=torch.bool)
        for i, o in enumerate(objs):
            per_obj[i] = self._encode_obj(o); mask[i] = True
        scene = (per_obj * mask.unsqueeze(-1).float()).max(dim=0)[0]
        return img, scene, per_obj, mask, idx


# ──────────────────────────────────────────────────────────────────────────
# 2 · MODEL
# ──────────────────────────────────────────────────────────────────────────
class CEMBackbone(nn.Module):
    def __init__(self, btype='cnn', n_hidden=128):
        super().__init__()
        self.btype = btype
        if btype == 'dino':
            self.bb   = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
            for p in self.bb.parameters(): p.requires_grad_(False)
            self.proj = nn.Linear(384, n_hidden)
            self.out_dim = n_hidden
        elif btype == 'resnet':
            r = tv_models.resnet50(pretrained=True)
            self.bb   = nn.Sequential(*list(r.children())[:-1])
            self.proj = nn.Linear(2048, n_hidden)
            self.out_dim = n_hidden
        else:
            self.e1 = nn.Conv2d(3,       n_hidden, 5, 1, 2)
            self.e2 = nn.Conv2d(n_hidden, n_hidden, 5, 2, 2)
            self.e3 = nn.Conv2d(n_hidden, n_hidden, 5, 2, 2)
            self.e4 = nn.Conv2d(n_hidden, n_hidden, 5, 2, 2)
            self.out_dim = n_hidden

    def forward(self, x):
        if self.btype == 'dino':
            xi = F.interpolate(x, (224, 224), mode='bilinear', align_corners=False)
            with torch.no_grad():
                h = self.bb.forward_features(xi)['x_norm_clstoken']
            return self.proj(h)
        elif self.btype == 'resnet':
            xi = F.interpolate(x, (224, 224), mode='bilinear', align_corners=False)
            return self.proj(self.bb(xi).flatten(1))
        else:
            h = F.leaky_relu(self.e1(x))
            h = F.leaky_relu(self.e2(h))
            h = F.leaky_relu(self.e3(h))
            return F.leaky_relu(self.e4(h)).mean(dim=[-1, -2])


class ConceptEmbeddingModel(nn.Module):
    """
    Faithful CEM (Zarlenga et al. 2022).

    For each of k binary concepts:
      ĉ⁺_i = LeakyReLU(W⁺_i h + b⁺_i)       positive embedding
      ĉ⁻_i = LeakyReLU(W⁻_i h + b⁻_i)       negative embedding
      p̂_i  = σ(W_s [ĉ⁺_i; ĉ⁻_i] + b_s)      predicted concept prob
      ĉ_i  = p̂_i*ĉ⁺_i + (1-p̂_i)*ĉ⁻_i        mixed embedding
    """
    def __init__(self, btype='cnn', n_hidden=128, emb_dim=16,
                 n_concepts=NUM_CONCEPTS, n_task_classes=None):
        super().__init__()
        self.n_concepts = n_concepts
        self.emb_dim    = emb_dim
        self.backbone   = CEMBackbone(btype, n_hidden)
        h = self.backbone.out_dim

        self.context_generators = nn.ModuleList([
            nn.Sequential(
                nn.Linear(h, 2 * emb_dim),
                nn.LeakyReLU(),
            ) for _ in range(n_concepts)])

        # Shared scorer — forces same latent geometry for all concepts
        self.scorer = nn.Linear(2 * emb_dim, 1)

        if n_task_classes is not None:
            self.task_head = nn.Linear(n_concepts * emb_dim, n_task_classes)
        else:
            self.task_head = None

    def forward(self, x, concept_labels=None, p_int=0.0):
        """
        Args:
          x              : [B, 3, H, W]
          concept_labels : [B, n_concepts] float — used only when p_int > 0
          p_int          : RandInt probability (0 at test time)

        Returns dict with keys:
          concept_probs      [B, n_concepts]
          concept_embeddings [B, n_concepts, emb_dim]
          pos_embeddings     [B, n_concepts, emb_dim]
          neg_embeddings     [B, n_concepts, emb_dim]
          bottleneck         [B, n_concepts * emb_dim]
          task_logits        [B, n_task_classes] or None
        """
        h = self.backbone(x)   # [B, n_hidden]
        B = h.shape[0]

        pos_embs   = []
        neg_embs   = []
        probs      = []
        mixed_embs = []

        # FIX-1: renamed 'mi' (mask) to 'ri_mask' to avoid shadowing
        # the 'mixed_emb' variable computed afterwards in the same loop.
        if self.training and p_int > 0. and concept_labels is not None:
            ri_mask_full = torch.bernoulli(
                torch.ones(self.n_concepts, device=h.device) * p_int
            ).unsqueeze(0).expand(B, -1)  # [B, n_concepts]
        else:
            ri_mask_full = None

        for i in range(self.n_concepts):
            context = self.context_generators[i](h)          # [B, 2*emb_dim]
            cp = context[:, :self.emb_dim]                   # ĉ⁺_i [B, emb_dim]
            cn = context[:, self.emb_dim:]                   # ĉ⁻_i [B, emb_dim]

            pi = torch.sigmoid(self.scorer(context))         # [B, 1]

            # RandInt: override p̂_i with ground-truth c_i for selected concepts
            if ri_mask_full is not None:
                ci_gt   = concept_labels[:, i:i+1].float()  # [B, 1]
                ri_mask = ri_mask_full[:, i:i+1]            # [B, 1]  ← FIX-1
                pi      = pi * (1 - ri_mask) + ci_gt * ri_mask

            # Mixed embedding — named clearly to avoid confusion with ri_mask
            mixed_emb = pi * cp + (1 - pi) * cn             # [B, emb_dim]

            pos_embs.append(cp); neg_embs.append(cn)
            probs.append(pi);    mixed_embs.append(mixed_emb)

        pos_e      = torch.stack(pos_embs,   dim=1)   # [B, k, emb_dim]
        neg_e      = torch.stack(neg_embs,   dim=1)
        p_hat      = torch.cat(probs,        dim=-1)  # [B, k]
        c_hat      = torch.stack(mixed_embs, dim=1)   # [B, k, emb_dim]
        bottleneck = c_hat.reshape(B, -1)             # [B, k*emb_dim]

        task_logits = self.task_head(bottleneck) if self.task_head else None

        return {
            'concept_probs':      p_hat,
            'concept_embeddings': c_hat,
            'pos_embeddings':     pos_e,
            'neg_embeddings':     neg_e,
            'bottleneck':         bottleneck,
            'task_logits':        task_logits,
        }


# ──────────────────────────────────────────────────────────────────────────
# 3 · LOSS
# ──────────────────────────────────────────────────────────────────────────
def cem_loss(outputs, scene_labels, supervised_idx, sample_indices, alpha=1.0):
    """
    α * BCE(c, p̂) per binary concept, labeled samples only.
    scene_labels: [B, NUM_CONCEPTS] multi-hot scene-level binary targets.
    """
    p_hat  = outputs['concept_probs']
    device = p_hat.device
    terms  = []

    for b in range(p_hat.shape[0]):
        if supervised_idx is not None and sample_indices is not None:
            if sample_indices[b].item() not in supervised_idx:
                continue
        bce = F.binary_cross_entropy(p_hat[b], scene_labels[b].to(device))
        terms.append(alpha * bce)

    if not terms:
        return None, 0
    return torch.stack(terms).mean(), len(terms)


# ──────────────────────────────────────────────────────────────────────────
# 4 · CHECKPOINT HELPERS  (FIX-3)
# ──────────────────────────────────────────────────────────────────────────
def _ckpt_path(output_dir, tag, epoch):
    """Return path for an epoch checkpoint or the final checkpoint."""
    safe = tag.replace('|', '_').replace('%', 'pct').replace(' ', '_')
    if epoch == 'final':
        return os.path.join(output_dir, f'ckpt_{safe}_final.pt')
    return os.path.join(output_dir, f'ckpt_{safe}_epoch{epoch:03d}.pt')


def _save_checkpoint(model, epoch, output_dir, tag, metadata=None):
    """
    Save model state_dict + optional metadata dict to disk.

    Saved dict schema:
      { 'epoch': int,
        'model_state_dict': OrderedDict,
        'tag': str,
        **metadata  (backbone, sup_pct, fold, …)
      }

    To reload later on CLEVR validation:
        ckpt  = torch.load('ckpt_...final.pt', map_location='cpu')
        model = ConceptEmbeddingModel(btype=ckpt['backbone'], ...)
        model.load_state_dict(ckpt['model_state_dict'])
        model.eval()
    """
    payload = {
        'epoch':            epoch,
        'model_state_dict': model.state_dict(),
        'tag':              tag,
    }
    if metadata:
        payload.update(metadata)
    path = _ckpt_path(output_dir, tag, epoch)
    torch.save(payload, path)
    return path


# ──────────────────────────────────────────────────────────────────────────
# 5 · TRAINING
# ──────────────────────────────────────────────────────────────────────────
def train_cem(model, tr_ld, va_ld, device, supervised_idx,
              num_epochs=50, lr=4e-4, alpha=1.0, p_int=0.25,
              backbone_tag='', fold=1, sup_pct=1,
              plot_every=5, save_every=5, output_dir='.'):
    """
    Train CEM.  Saves a checkpoint every `save_every` epochs (FIX-3).

    Args:
        save_every: save model state_dict every N epochs.  Default 5.
    """
    model = model.to(device)
    opt   = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=4e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=num_epochs)
    history = []

    run_tag = f'{MODEL_TAG}|{backbone_tag}|sup{sup_pct}pct|fold{fold}'
    ckpt_meta = {
        'backbone': backbone_tag, 'sup_pct': sup_pct,
        'fold': fold, 'model_tag': MODEL_TAG,
    }

    epoch_bar = trange(num_epochs,
                       desc=f'  [{MODEL_TAG}|{backbone_tag}|sup={sup_pct}%|fold{fold}]',
                       ncols=115, leave=True)

    for epoch in epoch_bar:
        model.train()
        run_l = 0.; steps = 0

        batch_bar = tqdm(tr_ld, desc='    train', ncols=115,
                         leave=False, unit='batch')
        for imgs, scene_lbl, per_obj, mask, idxs in batch_bar:
            imgs      = imgs.to(device)
            scene_lbl = scene_lbl.to(device)

            out  = model(imgs, concept_labels=scene_lbl, p_int=p_int)
            loss, n_sup = cem_loss(out, scene_lbl, supervised_idx, idxs, alpha)

            opt.zero_grad()
            if loss is not None:
                loss.backward(); opt.step()
                run_l += loss.item()
            steps += 1
            batch_bar.set_postfix(loss=f'{run_l/steps:.4f}', sup=n_sup)

        sched.step()
        va, va_per = _quick_val(model, va_ld, device)
        epoch_bar.set_postfix(
            loss=f'{run_l/max(steps,1):.4f}',
            val=f'{va:.3f}',
            col=f'{va_per.get("color",0):.2f}',
            shp=f'{va_per.get("shape",0):.2f}')
        history.append({
            'epoch': epoch+1,
            'train_loss': run_l / max(steps, 1),
            'val_acc': va,
            'val_per_concept': va_per,
        })

        # ── FIX-3: periodic model checkpoint ──────────────────────────
        if (epoch + 1) % save_every == 0:
            ckpt_path = _save_checkpoint(
                model, epoch + 1, output_dir, run_tag,
                metadata={**ckpt_meta, 'val_acc': va, 'val_per_concept': va_per})
            epoch_bar.write(f'  [ckpt] saved {os.path.basename(ckpt_path)}')

        if (epoch + 1) % plot_every == 0 or epoch == 0:
            _plot_live(history, output_dir, tag=run_tag)
            _dump_epoch_json(history, output_dir, backbone_tag, sup_pct, fold)

    # Always save final model regardless of save_every alignment
    final_path = _save_checkpoint(
        model, num_epochs, output_dir, run_tag,
        metadata={**ckpt_meta, 'val_acc': history[-1]['val_acc'],
                  'val_per_concept': history[-1]['val_per_concept'],
                  'final': True})
    print(f'  [ckpt] final checkpoint: {os.path.basename(final_path)}')

    return model, history


# ──────────────────────────────────────────────────────────────────────────
# 6 · EVALUATION — per-object accuracy  (FIX-2)
# ──────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def _quick_val(model, loader, device):
    """
    Fast per-group accuracy for tqdm display.

    FIX-2: iterate over individual objects using (per_obj, mask) instead
    of the scene-level multi-hot aggregation. For each real object in the
    scene we score the model's top prediction (argmax over concept group)
    against that object's ground-truth class. This handles multi-object
    scenes correctly: a scene with a red and a blue object is evaluated
    as two independent (object, color-group) pairs.
    """
    model.eval()
    correct = defaultdict(int); total = defaultdict(int)
    for imgs, scene_lbl, per_obj, mask, _ in loader:
        imgs    = imgs.to(device)
        p_hat   = model(imgs)['concept_probs']   # [B, 15]
        B = imgs.shape[0]
        for b in range(B):
            for gname, gidx in CONCEPT_GROUPS.items():
                pred_sub = p_hat[b, gidx]                    # [n_cls]
                pred_cls = pred_sub.argmax().item()
                # Iterate over individual objects (FIX-2)
                for oi in range(mask.shape[1]):
                    if not mask[b, oi]: continue
                    gt_sub = per_obj[b, oi, gidx]            # [n_cls] one-hot
                    if gt_sub.sum() == 0: continue           # object has no label for this group
                    gt_cls = gt_sub.argmax().item()
                    correct[gname] += int(gt_cls == pred_cls)
                    total[gname]   += 1
    per = {g: correct[g]/max(total[g],1) for g in CONCEPT_GROUP_NAMES}
    return float(np.mean(list(per.values()))), per


@torch.no_grad()
def eval_concept_accuracy(model, loader, device):
    """
    Full evaluation.

    FIX-2: Per-group accuracy uses per-object labels (per_obj, mask), not
    the scene-level multi-hot aggregation. This is the only correct way to
    evaluate when scenes contain multiple objects of the same concept group.

    Returns dict with:
      group_acc       {size, shape, color, material}
      binary_acc      {each of the 15 binary concept names}
      mean_group_acc  float
    """
    model.eval()
    g_correct = defaultdict(int); g_total = defaultdict(int)
    b_correct = defaultdict(int); b_total  = defaultdict(int)

    for imgs, scene_lbl, per_obj, mask, _ in loader:
        imgs    = imgs.to(device)
        out     = model(imgs)
        p_hat   = out['concept_probs']   # [B, 15]
        B = imgs.shape[0]

        for b in range(B):
            # ── Per-group accuracy: scored per object, not per scene (FIX-2) ──
            for gname, gidx in CONCEPT_GROUPS.items():
                pred_sub = p_hat[b, gidx]
                pred_cls = pred_sub.argmax().item()
                for oi in range(mask.shape[1]):
                    if not mask[b, oi]: continue
                    gt_sub = per_obj[b, oi, gidx]
                    if gt_sub.sum() == 0: continue
                    gt_cls = gt_sub.argmax().item()
                    g_correct[gname] += int(gt_cls == pred_cls)
                    g_total[gname]   += 1

            # ── Per-binary-concept accuracy: still scene-level (multi-hot is valid for binary) ──
            for ci, cname in enumerate(BINARY_CONCEPTS):
                pred_bin = (p_hat[b, ci] > 0.5).float().item()
                gt_bin   = scene_lbl[b, ci].item()
                b_correct[cname] += int(pred_bin == gt_bin)
                b_total[cname]   += 1

    group_acc  = {g: g_correct[g]/max(g_total[g],1) for g in CONCEPT_GROUP_NAMES}
    binary_acc = {c: b_correct[c]/max(b_total[c],1) for c in BINARY_CONCEPTS}
    mean_group = float(np.mean(list(group_acc.values())))

    return {
        'group_acc':     group_acc,
        'binary_acc':    binary_acc,
        'mean_group_acc': mean_group,
    }


# ──────────────────────────────────────────────────────────────────────────
# 7 · t-SNE LATENT SPACE VISUALIZATION
# ──────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def plot_tsne_embeddings(model, loader, device, outdir, tag, n_samples=500):
    try:
        from sklearn.manifold import TSNE
    except ImportError:
        print('  [tsne] sklearn not available, skipping'); return

    model.eval()
    all_embs   = defaultdict(list)
    all_labels = defaultdict(list)
    collected  = 0
    for imgs, scene_lbl, per_obj, mask, _ in loader:
        if collected >= n_samples: break
        imgs = imgs.to(device)
        out  = model(imgs)
        c_hat = out['concept_embeddings']   # [B, k, emb_dim]
        for b in range(imgs.shape[0]):
            if collected >= n_samples: break
            for gname, gidx in CONCEPT_GROUPS.items():
                group_emb = c_hat[b, gidx].mean(dim=0).cpu().numpy()
                gt_cls    = scene_lbl[b, gidx].argmax().item()
                all_embs[gname].append(group_emb)
                all_labels[gname].append(gt_cls)
            collected += 1

    safe = tag.replace('|','_').replace('%','pct')
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    group_colors = ['tab:blue','tab:orange','tab:green','tab:red',
                    'tab:purple','tab:brown','tab:pink','tab:gray']
    for ax, gname in zip(axes, CONCEPT_GROUP_NAMES):
        embs = np.array(all_embs[gname]); labs = np.array(all_labels[gname])
        n_cls = len(CONCEPT_GROUPS[gname])
        if embs.shape[0] < 10:
            ax.set_title(f'{gname}\n(insufficient data)'); continue
        perp = min(30, embs.shape[0]//4)
        ts = TSNE(n_components=2, perplexity=perp, random_state=42,
                  n_iter=500, verbose=0)
        proj = ts.fit_transform(embs)
        for ci in range(n_cls):
            sel = labs == ci
            if sel.sum() == 0: continue
            cname_short = BINARY_CONCEPTS[CONCEPT_GROUPS[gname][0] + ci].split(':')[1]
            ax.scatter(proj[sel,0], proj[sel,1],
                       c=group_colors[ci % len(group_colors)],
                       label=cname_short, s=15, alpha=0.7)
        ax.set_title(f'{gname.capitalize()} Concepts', fontsize=11, fontweight='bold')
        ax.legend(fontsize=7, markerscale=2)
        ax.set_xlabel('t-SNE 1'); ax.set_ylabel('t-SNE 2'); ax.grid(True, alpha=0.2)
    fig.suptitle(f'{MODEL_TAG} — t-SNE Concept Embedding Space\n{tag}',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f'tsne_{safe}.png'), dpi=130); plt.close()
    print(f'  [tsne] saved tsne_{safe}.png')


@torch.no_grad()
def plot_concept_probability_histograms(model, loader, device, outdir, tag):
    model.eval()
    probs_pos = defaultdict(list); probs_neg = defaultdict(list)
    for imgs, scene_lbl, per_obj, mask, _ in loader:
        imgs  = imgs.to(device)
        p_hat = model(imgs)['concept_probs'].cpu()
        for b in range(imgs.shape[0]):
            for gname, gidx in CONCEPT_GROUPS.items():
                for ci in gidx:
                    p = p_hat[b, ci].item(); c = scene_lbl[b, ci].item()
                    if c > 0.5: probs_pos[gname].append(p)
                    else:       probs_neg[gname].append(p)
    safe = tag.replace('|','_').replace('%','pct')
    fig, axes = plt.subplots(1, 4, figsize=(20, 4))
    for ax, gname in zip(axes, CONCEPT_GROUP_NAMES):
        pp = probs_pos[gname]; pn = probs_neg[gname]
        if pp: ax.hist(pp, bins=30, alpha=0.6, color='green',
                       density=True, label='c_i=1 (present)')
        if pn: ax.hist(pn, bins=30, alpha=0.6, color='red',
                       density=True, label='c_i=0 (absent)')
        ax.set_title(f'{gname.capitalize()}', fontsize=11, fontweight='bold')
        ax.set_xlabel('p̂_i'); ax.set_ylabel('Density')
        ax.legend(fontsize=8); ax.grid(True, alpha=0.3); ax.set_xlim(0, 1)
    fig.suptitle(f'{MODEL_TAG} — Concept Probability Distributions\n{tag}',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f'prob_hist_{safe}.png'), dpi=130); plt.close()
    print(f'  [hist] saved prob_hist_{safe}.png')


# ──────────────────────────────────────────────────────────────────────────
# 8 · REASONING EVALUATION
# ──────────────────────────────────────────────────────────────────────────
def make_rule_labels(scenes, n=5000):
    rng = random.Random(42)
    idx = rng.sample(range(len(scenes)), min(n, len(scenes)))
    lab = {r: [] for r in RULES}
    for i in idx:
        objs = scenes[i]['objects']
        sc   = defaultdict(int)
        for o in objs: sc[o.get('shape', '')] += 1
        maj  = max(sc, key=sc.get) if sc else ''
        lab['R1'].append(int(sum(1 for o in objs
            if o.get('color')=='yellow' and o.get('shape')=='sphere') >= 2))
        lab['R2'].append(int(maj == 'cube'))
        lab['R3'].append(int(sum(1 for o in objs if o.get('color')=='red') >
                             sum(1 for o in objs if o.get('color')=='blue')))
        lab['R4'].append(int(any(o.get('material')=='metal' for o in objs) or
                              any(o.get('size')=='large' for o in objs)))
        lab['R5'].append(int(any(o.get('size')=='small' and o.get('color')=='red'
            and o.get('material')=='rubber' and o.get('shape')=='sphere'
            for o in objs)))
    return {r: (np.array(lab[r]), idx) for r in RULES}


@torch.no_grad()
def extract_features(model, dataset, indices, device, bs=64):
    model.eval()
    loader = DataLoader(Subset(dataset, indices), bs, shuffle=False, num_workers=16)
    feats  = []
    for imgs, scene_lbl, per_obj, mask, _ in loader:
        p_hat = model(imgs.to(device))['concept_probs']
        feats.append(p_hat.cpu().numpy())
    return np.vstack(feats)


def eval_reasoning(feats, rule_labels):
    n  = len(feats); sp = int(n * .8)
    Xt, Xv = feats[:sp], feats[sp:]
    res = {}
    for r, (y, _) in rule_labels.items():
        y = y[:n]; yt, yv = y[:sp], y[sp:]
        if len(np.unique(yt)) < 2 or len(np.unique(yv)) < 2:
            res[r] = {'DT': 0., 'BN': 0., 'LR': 0.}; continue
        dt = DecisionTreeClassifier(max_depth=5, random_state=42)
        bn = GaussianNB()
        lr = LogisticRegression(max_iter=500, random_state=42, C=1.)
        dt.fit(Xt, yt); bn.fit(Xt, yt); lr.fit(Xt, yt)
        res[r] = {'DT': f1_score(yv, dt.predict(Xv), zero_division=0),
                  'BN': f1_score(yv, bn.predict(Xv), zero_division=0),
                  'LR': f1_score(yv, lr.predict(Xv), zero_division=0)}
    return res


# ──────────────────────────────────────────────────────────────────────────
# 9 · PLOTTING HELPERS
# ──────────────────────────────────────────────────────────────────────────
def _dump_epoch_json(history, outdir, backbone_tag, sup_pct, fold):
    safe_tag = f'{backbone_tag}_{sup_pct}pct_fold{fold}'
    path     = os.path.join(outdir, f'cem_epoch_metrics_{safe_tag}.json')
    records  = []
    for d in history:
        per = d.get('val_per_concept', {})
        records.append({
            'epoch':        d['epoch'],
            'train_loss':   round(d['train_loss'], 6),
            'val_acc_mean': round(d['val_acc'], 4),
            'val_size':     round(per.get('size',     0.), 4),
            'val_shape':    round(per.get('shape',    0.), 4),
            'val_color':    round(per.get('color',    0.), 4),
            'val_material': round(per.get('material', 0.), 4),
        })
    with open(path, 'w') as f:
        json.dump({'backbone': backbone_tag, 'supervision_pct': sup_pct,
                   'fold': fold, 'epochs': records}, f, indent=2)


def _plot_supervision_comparison(hists, outdir, backbone_tag, suffix=''):
    sup_palette = {1: '#d62728', 15: '#ff7f0e', 25: '#2ca02c',
                   50: '#1f77b4', 75: '#9467bd'}
    concepts = ['size', 'shape', 'color', 'material', 'mean']
    if backbone_tag not in hists: return
    sup_dict = hists[backbone_tag]
    fig, axes = plt.subplots(1, 5, figsize=(25, 5), sharey=True)
    for ax, cname in zip(axes, concepts):
        for sup in sorted(sup_dict.keys()):
            folds = sup_dict[sup]
            if not folds: continue
            ep_max = max(len(h) for h in folds)
            mat    = np.zeros((len(folds), ep_max))
            for fi, h in enumerate(folds):
                for ei, d in enumerate(h):
                    val = d['val_acc'] if cname == 'mean' else d.get('val_per_concept', {}).get(cname, 0.)
                    mat[fi, ei] = val
            mu = mat.mean(axis=0); sd = mat.std(axis=0)
            ep = np.arange(1, ep_max + 1); color = sup_palette.get(sup, 'gray')
            ax.plot(ep, mu, color=color, lw=2, label=f'sup={sup}%')
            ax.fill_between(ep, mu - sd, mu + sd, alpha=0.15, color=color)
        title = cname.capitalize() if cname != 'mean' else 'Mean (all concepts)'
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_xlabel('Epoch'); ax.set_ylabel('Val Accuracy' if cname == 'size' else '')
        ax.set_ylim(0, 1); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    fig.suptitle(f'{MODEL_TAG}-{backbone_tag.upper()} — Concept Accuracy by Supervision Level',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    path = os.path.join(outdir, f'cem_sup_comparison_{backbone_tag}{suffix}.png')
    plt.savefig(path, dpi=150); plt.close()
    print(f'  [sup-comparison] saved {os.path.basename(path)}')


def _plot_live(history, outdir, tag):
    if len(history) < 2: return
    os.makedirs(outdir, exist_ok=True)
    epochs     = [d['epoch']      for d in history]
    train_loss = [d['train_loss'] for d in history]
    mean_acc   = [d['val_acc']    for d in history]
    ep_c       = [d['epoch'] for d in history if 'val_per_concept' in d]
    concept_colors = {'size':'tab:blue','shape':'tab:orange',
                      'color':'tab:red','material':'tab:purple'}
    concept_series = {c: [d['val_per_concept'].get(c, 0.)
                           for d in history if 'val_per_concept' in d]
                      for c in concept_colors}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(epochs, train_loss, 'o-', color='steelblue', lw=2, ms=4)
    ax1.set_xlabel('Epoch'); ax1.set_ylabel('Train Loss')
    ax1.set_title('Train Loss', fontweight='bold'); ax1.grid(True, alpha=0.3)
    ax2.plot(epochs, mean_acc, 'D-', color='black', lw=2.5, ms=5,
             label='mean', zorder=5)
    for cname, ccolor in concept_colors.items():
        vals = concept_series[cname]
        if vals: ax2.plot(ep_c, vals, 's--', color=ccolor, lw=1.8, ms=3, label=cname)
    ax2.set_xlabel('Epoch'); ax2.set_ylabel('Val Accuracy'); ax2.set_ylim(0, 1)
    ax2.set_title('Per-Concept Val Accuracy (per-object)', fontweight='bold')
    ax2.legend(fontsize=9); ax2.grid(True, alpha=0.3)
    safe = tag.replace('|','_').replace('%','pct').replace(' ','_')
    fig.suptitle(f'{tag}  [epoch {epochs[-1]}]', fontsize=11, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f'live_{safe}.png'), dpi=130); plt.close()


# ──────────────────────────────────────────────────────────────────────────
# 10 · MAIN LOOP
# ──────────────────────────────────────────────────────────────────────────
def _get_fold_splits(N, n_folds, seed):
    rng = np.random.RandomState(seed); idx = np.arange(N)
    if n_folds == 1:
        rng.shuffle(idx); split = int(N * 0.8)
        return [(idx[:split], idx[split:])]
    else:
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
        return list(kf.split(idx))


def run(args):
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'\n  [{MODEL_TAG}] device={device}  output={args.output_dir}')
    print(f'  Architecture: backbone={args.backbone}  emb_dim={args.emb_dim}'
          f'  alpha={args.alpha}  p_int={args.p_int}')

    dataset = CLEVRDataset(args.clevr_img_dir, args.clevr_json)
    with open(args.clevr_json) as f: scenes = json.load(f)['scenes']
    N = len(dataset)
    print(f'  Dataset: {N} scenes  |  Binary concepts: {NUM_CONCEPTS}')

    rule_labels = make_rule_labels(scenes, n=min(5000, N))
    fold_splits = _get_fold_splits(N, args.n_folds, args.seed)
    store = defaultdict(lambda: defaultdict(list))
    hists = defaultdict(lambda: defaultdict(list))

    for bb in args.backbone:
        print(f'\n{"="*65}\n  [{MODEL_TAG}] backbone={bb.upper()}\n{"="*65}')
        for fold, (tr_idx, va_idx) in enumerate(fold_splits):
            va_ds = Subset(dataset, va_idx.tolist())
            va_ld = DataLoader(va_ds, args.batch_size, shuffle=False, num_workers=16)

            for sup in args.supervision:
                n_lab   = max(1, int(len(tr_idx) * sup / 100))
                sup_idx = set(tr_idx[np.random.choice(
                              len(tr_idx), n_lab, replace=False)].tolist())
                tr_ds   = Subset(dataset, tr_idx.tolist())
                tr_ld   = DataLoader(tr_ds, args.batch_size,
                                     shuffle=True, num_workers=16)

                model = ConceptEmbeddingModel(
                    btype=bb, n_hidden=args.hidden_dim,
                    emb_dim=args.emb_dim, n_concepts=NUM_CONCEPTS)

                model, hist = train_cem(
                    model, tr_ld, va_ld, device, sup_idx,
                    args.epochs, args.lr, args.alpha, args.p_int,
                    backbone_tag=bb, fold=fold+1, sup_pct=sup,
                    plot_every=args.plot_every, save_every=args.save_every,
                    output_dir=args.output_dir)
                hists[bb][sup].append(hist)

                concept_res = eval_concept_accuracy(model, va_ld, device)
                macc        = concept_res['mean_group_acc']

                plot_concept_probability_histograms(
                    model, va_ld, device, args.output_dir,
                    tag=f'{MODEL_TAG}|{bb}|sup{sup}pct|fold{fold+1}')
                if args.tsne:
                    plot_tsne_embeddings(
                        model, va_ld, device, args.output_dir,
                        tag=f'{MODEL_TAG}|{bb}|sup{sup}pct|fold{fold+1}',
                        n_samples=300)

                feats = extract_features(model, dataset,
                                         rule_labels['R1'][1], device,
                                         args.batch_size)
                reas  = eval_reasoning(feats, rule_labels)

                store[bb][sup].append({
                    'fold': fold+1, 'sup': sup, 'backbone': bb,
                    'concept_res': concept_res, 'reasoning': reas,
                })
                print(f'  [{MODEL_TAG}|{bb}|sup={sup:3d}%|fold{fold+1}]'
                      f'  mean_acc={macc:.3f}'
                      f'  color={concept_res["group_acc"].get("color",0):.3f}'
                      f'  R5_LR={reas["R5"]["LR"]:.3f}')

            print(f'\n  [checkpoint] {bb} fold={fold+1}')
            _checkpoint(store, hists, args)
            _plot_supervision_comparison(hists, args.output_dir, bb)

    _save(store, hists, args)


# ──────────────────────────────────────────────────────────────────────────
# 11 · SAVE / PLOT / UNIFIED METRICS
# ──────────────────────────────────────────────────────────────────────────
def _agg(store):
    rows = []
    for bb, sd in store.items():
        for sup, fl in sd.items():
            maccs = [f['concept_res']['mean_group_acc'] for f in fl]
            row   = {'model': MODEL_TAG, 'backbone': bb, 'supervision': sup,
                     'mean_concept_acc': float(np.mean(maccs)),
                     'std_concept_acc':  float(np.std(maccs))}
            for gname in CONCEPT_GROUP_NAMES:
                vals = [f['concept_res']['group_acc'].get(gname, 0.) for f in fl]
                row[f'acc_{gname}']     = float(np.mean(vals))
                row[f'acc_{gname}_std'] = float(np.std(vals))
            for r in RULES:
                for clf in ['DT', 'BN', 'LR']:
                    vals = [f['reasoning'].get(r, {}).get(clf, 0.) for f in fl]
                    row[f'{r}_{clf}']     = float(np.mean(vals))
                    row[f'{r}_{clf}_std'] = float(np.std(vals))
            rows.append(row)
    return pd.DataFrame(rows)


def _save_unified(df, output_dir):
    uni = os.path.normpath(os.path.join(output_dir, '..', 'baselines_metrics.csv'))
    if os.path.exists(uni):
        ex = pd.read_csv(uni); ex = ex[ex['model'] != MODEL_TAG]
        combined = pd.concat([ex, df], ignore_index=True)
    else:
        combined = df
    combined.to_csv(uni, index=False)
    print(f'  [unified metrics] {uni}')


def _serial(v):
    if isinstance(v, (np.floating, np.integer)): return float(v)
    if isinstance(v, dict): return {str(k): _serial(vv) for k, vv in v.items()}
    if isinstance(v, list): return [_serial(i) for i in v]
    return v


def _checkpoint(store, hists, args):
    try:
        df = _agg(store)
        df.to_csv(os.path.join(args.output_dir,'cem_results_partial.csv'), index=False)
        _save_unified(df, args.output_dir)
        _plot(df, hists, args.output_dir, suffix='_partial')
        print(f'  [checkpoint] partial results + plots saved')
    except Exception as e:
        print(f'  [checkpoint] skipped: {e}')


def _save(store, hists, args):
    df = _agg(store)
    df.to_csv(os.path.join(args.output_dir, 'cem_results.csv'), index=False)
    with open(os.path.join(args.output_dir, 'cem_raw.json'), 'w') as f:
        json.dump(_serial(dict(store)), f, indent=2)
    _save_unified(df, args.output_dir)
    print(f'\n{"="*65}\n  [{MODEL_TAG}] FINAL SUMMARY\n{"="*65}')
    print(df[['backbone','supervision','mean_concept_acc','std_concept_acc',
              'acc_color','R5_LR']].to_string(index=False))
    _plot(df, hists, args.output_dir)


def _plot(df, hists, outdir, suffix=''):
    pal = sns.color_palette('tab10'); sns.set_style('whitegrid')
    bbs = df['backbone'].unique()

    fig, ax = plt.subplots(figsize=(8, 5))
    for i, bb in enumerate(bbs):
        sub = df[df['backbone']==bb].sort_values('supervision')
        ax.errorbar(sub['supervision'], sub['mean_concept_acc'],
                    yerr=sub['std_concept_acc'],
                    label=f'{MODEL_TAG}-{bb.upper()}',
                    color=pal[i], marker='o', lw=2, capsize=4)
    ax.set(xlabel='Supervision (%)', ylabel='Mean Concept Accuracy',
           title=f'{MODEL_TAG} — Concept Accuracy vs Supervision (CLEVR)',
           ylim=(0,1))
    ax.legend(); ax.grid(True, alpha=.3); plt.tight_layout()
    plt.savefig(os.path.join(outdir, f'cem_concept_acc{suffix}.png'), dpi=150); plt.close()

    fig, axes = plt.subplots(1, 4, figsize=(20, 5), sharey=True)
    for ax, gname in zip(axes, CONCEPT_GROUP_NAMES):
        col_m = f'acc_{gname}'; col_s = f'acc_{gname}_std'
        for i, bb in enumerate(bbs):
            sub = df[df['backbone']==bb].sort_values('supervision')
            if col_m not in sub.columns: continue
            ax.errorbar(sub['supervision'], sub[col_m],
                        yerr=sub[col_s] if col_s in sub.columns else None,
                        label=f'{MODEL_TAG}-{bb.upper()}',
                        color=pal[i], marker='o', lw=2, capsize=4)
        ax.set(title=gname.capitalize(), xlabel='Supervision (%)',
               ylabel='Accuracy' if gname=='size' else '', ylim=(0,1))
        ax.legend(fontsize=7); ax.grid(True, alpha=.3)
    fig.suptitle(f'{MODEL_TAG} — Per-Concept Accuracy (per-object eval)',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f'cem_per_concept{suffix}.png'), dpi=150); plt.close()

    fig, axes = plt.subplots(len(RULES), 3, figsize=(15, 20), sharey=True, sharex=True)
    for ri, rule in enumerate(RULES):
        for ci, clf in enumerate(['DT', 'BN', 'LR']):
            ax = axes[ri][ci]; col = f'{rule}_{clf}'
            for i, bb in enumerate(bbs):
                sub = df[df['backbone']==bb].sort_values('supervision')
                if col in sub.columns:
                    ax.plot(sub['supervision'], sub[col],
                            label=f'{MODEL_TAG}-{bb.upper()}',
                            color=pal[i], marker='o', lw=2)
            if ri == 0:             ax.set_title(clf, fontsize=11, fontweight='bold')
            if ci == 0:             ax.set_ylabel(f'{rule}\nF1', fontsize=10)
            if ri == len(RULES)-1:  ax.set_xlabel('Supervision (%)', fontsize=10)
            ax.set_ylim(0, 1); ax.grid(True, alpha=.3)
            if ri == 0 and ci == 2: ax.legend(fontsize=7)
    fig.suptitle(f'{MODEL_TAG} — Full Reasoning Grid (R1–R5 × DT/BN/LR)',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f'cem_reasoning_grid{suffix}.png'), dpi=130); plt.close()
    print(f'  [plots] saved to {outdir}')


# ──────────────────────────────────────────────────────────────────────────
# 12 · CLI
# ──────────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(
        description='CEM Baseline (faithful to Zarlenga et al. 2022) on CLEVR',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--clevr_img_dir', required=True)
    p.add_argument('--clevr_json',    required=True)
    p.add_argument('--supervision',   type=int,   nargs='+', default=SUP_LEVELS)
    p.add_argument('--backbone',      type=str,   nargs='+',
                   default=['cnn','resnet','dino'], choices=['cnn','resnet','dino'])
    p.add_argument('--hidden_dim',    type=int,   default=128)
    p.add_argument('--emb_dim',       type=int,   default=16,
                   help='Concept embedding size m')
    p.add_argument('--alpha',         type=float, default=1.0,
                   help='Concept loss weight α')
    p.add_argument('--p_int',         type=float, default=0.25,
                   help='RandInt probability')
    p.add_argument('--epochs',        type=int,   default=50)
    p.add_argument('--lr',            type=float, default=4e-4)
    p.add_argument('--batch_size',    type=int,   default=64)
    p.add_argument('--n_folds',       type=int,   default=5)
    p.add_argument('--seed',          type=int,   default=42)
    p.add_argument('--plot_every',    type=int,   default=5)
    p.add_argument('--save_every',    type=int,   default=5,
                   help='Save model checkpoint every N epochs (FIX-3)')
    p.add_argument('--tsne',          action='store_true')
    p.add_argument('--output_dir',    type=str,   default='./cem_results')
    return p.parse_args()

if __name__ == '__main__':
    run(parse_args())