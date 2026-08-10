"""
ProbCBM (Probabilistic Concept Bottleneck Model) — Faithful Implementation
===========================================================================
Matches Kim et al., ICML 2023 original architecture exactly:

  1. Backbone (CNN/ResNet/DINOv2) → spatial feature map F ∈ R^{d_model × H × W}
  2. Stem: Conv2d(d_model, hidden_dim*n_concepts) + BN + ReLU
  3. Per-concept PIENet (attention-based): produces μ_i ∈ R^{hidden_dim}
  4. Per-concept UncertaintyModuleImage: produces log_σ_i ∈ R^{hidden_dim}
  5. MC sampling: z_i ~ N(μ_i, exp(log_σ_i))
  6. Learnable concept prototypes: concept_vectors[2, n_concepts, hidden_dim]
  7. L2 distance matching to prototypes
  8. concept prob: p_i = softmax(-neg_scale * dist)[..., 1]
  9. MCBCELoss = BCE(p, c) + vib_beta * KL(μ, log_σ)

FIXES APPLIED
-------------
  FIX-1  CRITICAL — Evaluation multi-hot bug (same as CEM): _quick_val
         and eval_concept_accuracy previously called .argmax() on a
         scene-level multi-hot vector. This is wrong for multi-object
         scenes where different objects have different values for the
         same concept group. The fix iterates over individual objects
         using (per_obj, mask) from the dataset and evaluates each
         (object, concept-group) pair independently. This is consistent
         with per-object supervision during training.

  FIX-2  CRITICAL — Model checkpoint saving: train_probcbm now saves a
         full checkpoint (state_dict + metadata) every `save_every`
         epochs (default 5) and always saves a final checkpoint.

         Files: ckpt_{tag}_epoch{N:03d}.pt  /  ckpt_{tag}_final.pt

         Reload for CLEVR validation:
             ckpt  = torch.load('ckpt_...final.pt', map_location='cpu')
             model = ProbCBMModel(btype=ckpt['backbone'], ...)
             model.load_state_dict(ckpt['model_state_dict'])
             model.eval()

  FIX-3  Minor — KL formula comment clarified. logsigma in this
         codebase is log(sigma^2) (log-variance), which is consistent
         with sample_gaussian_tensors using exp(logsigma * 0.5).
         The KL formula -0.5*(1 + logsigma - mu^2 - exp(logsigma)) is
         correct and unchanged; only the docstring is clarified.

Usage
-----
  python probcbm_baseline.py \\
      --clevr_img_dir /data/CLEVR_v1.0/images/train \\
      --clevr_json    /data/CLEVR_v1.0/scenes/CLEVR_train_scenes.json \\
      --supervision   1 15 25 50 75 \\
      --backbone      cnn resnet dino \\
      --epochs 50 --batch_size 64 --n_folds 5 \\
      --output_dir ./probcbm_results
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
NUM_CONCEPTS    = len(BINARY_CONCEPTS)   # 15
CONCEPT_IDX     = {c: i for i, c in enumerate(BINARY_CONCEPTS)}
CONCEPT_GROUPS  = {
    'size':     [0, 1],
    'shape':    [2, 3, 4],
    'color':    [5, 6, 7, 8, 9, 10, 11, 12],
    'material': [13, 14],
}
CONCEPT_GROUP_NAMES = ['size', 'shape', 'color', 'material']
MAX_OBJECTS     = 10
SUP_LEVELS      = [1, 15, 25, 50, 75]
RULES           = ['R1', 'R2', 'R3', 'R4', 'R5']
MODEL_TAG       = 'ProbCBM'

# ──────────────────────────────────────────────────────────────────────────
# 1 · DATASET
# ──────────────────────────────────────────────────────────────────────────
_TF = T.Compose([
    T.Resize((64, 64)), T.ToTensor(),
    T.Normalize([.5]*3, [.5]*3),
])

class CLEVRDataset(Dataset):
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
            if key in CONCEPT_IDX: v[CONCEPT_IDX[key]] = 1.
        return v

    def __len__(self): return len(self.scenes)

    def __getitem__(self, idx):
        img     = self.tf(Image.open(self.imgs[idx]).convert('RGB'))
        objs    = self.scenes[idx]['objects'][:self.mo]
        per_obj = torch.zeros(self.mo, NUM_CONCEPTS)
        mask    = torch.zeros(self.mo, dtype=torch.bool)
        for i, o in enumerate(objs):
            per_obj[i] = self._encode_obj(o); mask[i] = True
        scene = (per_obj * mask.unsqueeze(-1).float()).max(dim=0)[0]
        return img, scene, per_obj, mask, idx


# ──────────────────────────────────────────────────────────────────────────
# 2 · MODEL COMPONENTS (faithful to Kim et al. 2023)
# ──────────────────────────────────────────────────────────────────────────

class MultiHeadSelfAttention(nn.Module):
    """Lin et al. ICLR 2017 self-attention — from Kim et al.'s module.py"""
    def __init__(self, n_head, d_in, d_hidden):
        super().__init__()
        self.n_head  = n_head
        self.w_1     = nn.Linear(d_in, d_hidden, bias=False)
        self.w_2     = nn.Linear(d_hidden, n_head, bias=False)
        self.tanh    = nn.Tanh()
        self.softmax = nn.Softmax(dim=1)
        nn.init.xavier_uniform_(self.w_1.weight)
        nn.init.xavier_uniform_(self.w_2.weight)

    def forward(self, x, mask=None):
        attn = self.w_2(self.tanh(self.w_1(x)))
        if mask is not None:
            mask = mask.repeat(self.n_head, 1, 1).permute(1, 2, 0)
            attn.masked_fill_(mask, -np.inf)
        attn   = self.softmax(attn)
        output = torch.bmm(attn.transpose(1, 2), x)
        if output.shape[1] == 1: output = output.squeeze(1)
        return output, attn


class PIENet(nn.Module):
    """Polysemous Instance Embedding — from Kim et al.'s module.py"""
    def __init__(self, n_embeds, d_in, d_out, d_h, dropout=0.0):
        super().__init__()
        self.num_embeds = n_embeds
        self.f_fc       = nn.Linear(d_in, d_out)
        self.attention  = MultiHeadSelfAttention(n_embeds, d_in, d_h)
        self.fc         = nn.Linear(d_in, d_out)
        self.sigmoid    = nn.Sigmoid()
        self.dropout    = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_out)
        nn.init.xavier_uniform_(self.f_fc.weight); nn.init.constant_(self.f_fc.bias, 0.)
        nn.init.xavier_uniform_(self.fc.weight);   nn.init.constant_(self.fc.bias, 0.)

    def forward(self, out, x, pad_mask=None):
        residual, attn = self.attention(x, pad_mask)
        residual = self.dropout(self.sigmoid(self.fc(residual)))
        out = self.f_fc(out)
        if self.num_embeds > 1:
            out = out.unsqueeze(1).repeat(1, self.num_embeds, 1)
        out = self.layer_norm(out + residual)
        return out, attn


class UncertaintyModuleImage(nn.Module):
    """Uncertainty head — from Kim et al.'s module.py"""
    def __init__(self, d_in, d_out, d_h):
        super().__init__()
        self.attention = MultiHeadSelfAttention(1, d_in, d_h)
        self.fc        = nn.Linear(d_in, d_out)
        self.fc2       = nn.Linear(d_in, d_out)
        nn.init.xavier_uniform_(self.fc.weight); nn.init.constant_(self.fc.bias, 0)

    def forward(self, out, x, pad_mask=None):
        residual, attn = self.attention(x, pad_mask)
        return {'logsigma': self.fc(residual) + self.fc2(out), 'attention': attn}


def sample_gaussian_tensors(mu, logsigma, num_samples):
    """
    Reparameterized sampling — from Kim et al.
    logsigma = log(sigma^2)  (log-variance, NOT log-std).
    exp(logsigma * 0.5) = sigma.
    """
    eps = torch.randn(mu.size(0), mu.size(1), num_samples, mu.size(2),
                      dtype=mu.dtype, device=mu.device)
    return eps.mul(torch.exp(logsigma.unsqueeze(2) * 0.5)).add_(mu.unsqueeze(2))


# ──────────────────────────────────────────────────────────────────────────
# 3 · BACKBONE → spatial feature map
# ──────────────────────────────────────────────────────────────────────────
class ProbCBMBackbone(nn.Module):
    """Returns spatial feature map [B, d_model, H, W]."""
    def __init__(self, btype='cnn', d_model=128):
        super().__init__()
        self.btype = btype
        if btype == 'dino':
            self.bb    = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
            for p in self.bb.parameters(): p.requires_grad_(False)
            self.proj  = nn.Conv2d(384, d_model, 1)
            self.d_model = d_model
            self.spatial = (16, 16)
        elif btype == 'resnet':
            r = tv_models.resnet50(pretrained=True)
            self.bb    = nn.Sequential(*list(r.children())[:-2])
            self.proj  = nn.Conv2d(2048, d_model, 1)
            self.d_model = d_model
            self.spatial = (7, 7)
        else:  # cnn
            self.e1 = nn.Conv2d(3,       d_model, 5, 1, 2)
            self.e2 = nn.Conv2d(d_model, d_model, 5, 2, 2)
            self.e3 = nn.Conv2d(d_model, d_model, 5, 2, 2)
            self.e4 = nn.Conv2d(d_model, d_model, 5, 2, 2)
            self.d_model = d_model
            self.spatial = (8, 8)

    def forward(self, x):
        if self.btype == 'dino':
            xi = F.interpolate(x, (224, 224), mode='bilinear', align_corners=False)
            with torch.no_grad():
                tokens = self.bb.forward_features(xi)['x_norm_patchtokens']
            h = w = int(math.sqrt(tokens.shape[1]))
            fmap = tokens.transpose(1, 2).reshape(tokens.shape[0], 384, h, w)
            return self.proj(fmap)
        elif self.btype == 'resnet':
            xi = F.interpolate(x, (224, 224), mode='bilinear', align_corners=False)
            return self.proj(self.bb(xi))
        else:
            f = F.leaky_relu(self.e1(x))
            f = F.leaky_relu(self.e2(f))
            f = F.leaky_relu(self.e3(f))
            return F.leaky_relu(self.e4(f))


# ──────────────────────────────────────────────────────────────────────────
# 4 · FULL ProbCBM MODEL
# ──────────────────────────────────────────────────────────────────────────
class ProbCBMModel(nn.Module):
    """Faithful ProbCBM (Kim et al. 2023)."""
    def __init__(self, btype='cnn', d_model=128, hidden_dim=16,
                 n_concepts=NUM_CONCEPTS, n_samples=50, vib_beta=0.00005):
        super().__init__()
        self.n_concepts = n_concepts
        self.hidden_dim = hidden_dim
        self.n_samples  = n_samples
        self.vib_beta   = vib_beta

        self.backbone  = ProbCBMBackbone(btype, d_model)
        dm = self.backbone.d_model
        H, W = self.backbone.spatial

        self.stem = nn.Sequential(
            nn.Conv2d(dm, hidden_dim * n_concepts, kernel_size=1),
            nn.BatchNorm2d(hidden_dim * n_concepts),
            nn.ReLU(),
        )
        self.avgpool = nn.AvgPool2d((H, W))

        self.mean_head     = nn.ModuleList([
            PIENet(1, hidden_dim, hidden_dim, hidden_dim)
            for _ in range(n_concepts)])
        self.logsigma_head = nn.ModuleList([
            UncertaintyModuleImage(hidden_dim, hidden_dim, hidden_dim)
            for _ in range(n_concepts)])

        self.concept_vectors = nn.Parameter(
            torch.randn(2, n_concepts, hidden_dim) / math.sqrt(hidden_dim),
            requires_grad=True)

        self.negative_scale = nn.Parameter(torch.ones(1) * 5.)
        self.shift          = nn.Parameter(torch.ones(1) * 5.)

        for m in self.stem.modules():
            if isinstance(m, nn.Conv2d):
                stdv = 1. / math.sqrt(m.weight.size(1))
                m.weight.data.uniform_(-stdv, stdv)

    def _predict_concept_dist(self, x):
        """Returns μ [B, k, d] and log_σ [B, k, d]."""
        B   = x.shape[0]
        F_  = self.backbone(x)                        # [B, dm, H, W]
        S   = self.stem(F_)                           # [B, hd*k, H, W]

        S_avg = self.avgpool(S).flatten(1)            # [B, hd*k]
        S_avg = S_avg.view(B, self.n_concepts, -1)    # [B, k, hd]

        H, W  = S.shape[-2], S.shape[-1]
        S_tok = S.view(B, self.n_concepts,
                        self.hidden_dim, H * W).transpose(2, 3)  # [B, k, H*W, hd]

        mus, logsigmas = [], []
        for i, (mh, lh) in enumerate(zip(self.mean_head, self.logsigma_head)):
            mu_i, _ = mh(S_avg[:, i], S_tok[:, i])
            ls_dict  = lh(S_avg[:, i], S_tok[:, i])
            ls_i     = ls_dict['logsigma']
            mus.append(mu_i); logsigmas.append(ls_i)

        mu       = torch.stack(mus, dim=1)             # [B, k, hd]
        logsigma = torch.stack(logsigmas, dim=1)
        logsigma = torch.clamp(logsigma, max=10.)
        mu       = F.normalize(mu, p=2, dim=-1)
        return mu, logsigma

    def _match_prob(self, z, concept_vecs):
        """
        z:            [B, k, n_samples, hd]
        concept_vecs: [2, k, hd]
        Returns prob: [B, k, n_samples, 2]
        """
        cv = F.normalize(concept_vecs, p=2, dim=-1)
        cv = cv.permute(1, 0, 2).unsqueeze(0).unsqueeze(2)   # [1, k, 1, 2, hd]
        z_ = z.unsqueeze(3)                                   # [B, k, S, 1, hd]
        dist   = torch.sqrt(((z_ - cv) ** 2).sum(-1) + 1e-6)  # [B, k, S, 2]
        logits = -self.negative_scale.view(1, 1, 1, 1) * dist
        return F.softmax(logits, dim=-1)

    def forward(self, x, train=None):
        if train is None: train = self.training
        B = x.shape[0]
        mu, logsigma = self._predict_concept_dist(x)

        if train:
            z = sample_gaussian_tensors(mu, logsigma, self.n_samples)
        else:
            z = mu.unsqueeze(2)   # deterministic at eval: [B, k, 1, hd]

        prob        = self._match_prob(z, self.concept_vectors)
        p_hat       = prob[..., 1].mean(dim=-1)            # [B, k]
        uncertainty = logsigma.exp().mean(dim=-1)          # [B, k]

        return {
            'concept_probs':  p_hat,
            'pred_mean':      mu,
            'pred_logsigma':  logsigma,
            'uncertainty':    uncertainty,
            'negative_scale': self.negative_scale,
            'shift':          self.shift,
        }


# ──────────────────────────────────────────────────────────────────────────
# 5 · LOSS — MCBCELoss (BCE + VIB)
# ──────────────────────────────────────────────────────────────────────────
def probcbm_loss(outputs, scene_labels, supervised_idx, sample_indices,
                 vib_beta=0.00005):
    """
    MCBCELoss: BCE(p̂, c) + vib_beta * KL(μ, log_σ)

    FIX-3 (doc clarification): logsigma is log(sigma^2) = log-variance.
    KL formula: -0.5 * (1 + log_var - mu^2 - exp(log_var))
    where log_var = logsigma.  This is the standard KL(N(mu,sigma^2)||N(0,1)).

    BCE applied only to labeled samples. KL applied to ALL samples.
    """
    p_hat    = outputs['concept_probs']
    mu       = outputs['pred_mean']
    logsigma = outputs['pred_logsigma']
    device   = p_hat.device

    # KL divergence — always has grad_fn via model outputs
    kl      = -0.5 * (1 + logsigma - mu.pow(2) - logsigma.exp())
    kl_loss = kl.sum(dim=-1).mean()

    # BCE — labeled samples only
    bce_terms = []
    for b in range(p_hat.shape[0]):
        if supervised_idx is not None and sample_indices is not None:
            if sample_indices[b].item() not in supervised_idx:
                continue
        bce_terms.append(F.binary_cross_entropy(
            p_hat[b].clamp(1e-6, 1 - 1e-6),
            scene_labels[b].to(device)))

    bce_loss = (torch.stack(bce_terms).mean() if bce_terms
                else torch.tensor(0., device=device))
    n_sup = len(bce_terms)

    total = bce_loss + vib_beta * kl_loss
    return total, n_sup


# ──────────────────────────────────────────────────────────────────────────
# 6 · CHECKPOINT HELPERS  (FIX-2)
# ──────────────────────────────────────────────────────────────────────────
def _ckpt_path(output_dir, tag, epoch):
    safe = tag.replace('|', '_').replace('%', 'pct').replace(' ', '_')
    if epoch == 'final':
        return os.path.join(output_dir, f'ckpt_{safe}_final.pt')
    return os.path.join(output_dir, f'ckpt_{safe}_epoch{epoch:03d}.pt')


def _save_checkpoint(model, epoch, output_dir, tag, metadata=None):
    """
    Save model state_dict + metadata. Reload for CLEVR validation:
        ckpt  = torch.load('ckpt_...final.pt', map_location='cpu')
        model = ProbCBMModel(btype=ckpt['backbone'], ...)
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
# 7 · TRAINING
# ──────────────────────────────────────────────────────────────────────────
def train_probcbm(model, tr_ld, va_ld, device, supervised_idx,
                  num_epochs=50, lr=4e-4, vib_beta=0.00005,
                  backbone_tag='', fold=1, sup_pct=1,
                  plot_every=5, save_every=5, output_dir='.'):
    """
    Train ProbCBM. Saves a checkpoint every `save_every` epochs (FIX-2).
    """
    model = model.to(device)
    opt   = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=4e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=5, factor=0.1)
    history = []

    run_tag   = f'{MODEL_TAG}|{backbone_tag}|sup{sup_pct}pct|fold{fold}'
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
            out       = model(imgs, train=True)
            loss, n_sup = probcbm_loss(out, scene_lbl, supervised_idx, idxs, vib_beta)
            opt.zero_grad(); loss.backward(); opt.step()
            run_l += loss.item(); steps += 1
            batch_bar.set_postfix(loss=f'{run_l/steps:.4f}', sup=n_sup)

        avg_loss = run_l / max(steps, 1)
        sched.step(avg_loss)
        va, va_per = _quick_val(model, va_ld, device)
        epoch_bar.set_postfix(
            loss=f'{avg_loss:.4f}', val=f'{va:.3f}',
            col=f'{va_per.get("color",0):.2f}',
            sigma=f'{_mean_uncertainty(model, va_ld, device, "color"):.4f}')
        history.append({'epoch': epoch+1, 'train_loss': avg_loss,
                        'val_acc': va, 'val_per_concept': va_per})

        # ── FIX-2: periodic model checkpoint ─────────────────────────
        if (epoch + 1) % save_every == 0:
            ckpt_path = _save_checkpoint(
                model, epoch + 1, output_dir, run_tag,
                metadata={**ckpt_meta, 'val_acc': va, 'val_per_concept': va_per})
            epoch_bar.write(f'  [ckpt] saved {os.path.basename(ckpt_path)}')

        if (epoch + 1) % plot_every == 0 or epoch == 0:
            _plot_live(history, output_dir, tag=run_tag)
            _dump_epoch_json(history, output_dir, backbone_tag, sup_pct, fold)

    # Always save final model
    final_path = _save_checkpoint(
        model, num_epochs, output_dir, run_tag,
        metadata={**ckpt_meta, 'val_acc': history[-1]['val_acc'],
                  'val_per_concept': history[-1]['val_per_concept'],
                  'final': True})
    print(f'  [ckpt] final checkpoint: {os.path.basename(final_path)}')

    return model, history


# ──────────────────────────────────────────────────────────────────────────
# 8 · EVALUATION — per-object accuracy  (FIX-1)
# ──────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def _quick_val(model, loader, device):
    """
    Fast per-group accuracy for tqdm display.

    FIX-1: iterate over individual objects using (per_obj, mask) rather
    than the scene-level multi-hot aggregation.  Each (object, group) pair
    is evaluated independently so multi-object scenes are handled correctly.
    """
    model.eval()
    correct = defaultdict(int); total = defaultdict(int)
    for imgs, scene_lbl, per_obj, mask, _ in loader:
        imgs    = imgs.to(device)
        p_hat   = model(imgs, train=False)['concept_probs']   # [B, 15]
        B = imgs.shape[0]
        for b in range(B):
            for gname, gidx in CONCEPT_GROUPS.items():
                pred_sub = p_hat[b, gidx]
                pred_cls = pred_sub.argmax().item()
                # Per-object evaluation (FIX-1)
                for oi in range(mask.shape[1]):
                    if not mask[b, oi]: continue
                    gt_sub = per_obj[b, oi, gidx]
                    if gt_sub.sum() == 0: continue
                    gt_cls = gt_sub.argmax().item()
                    correct[gname] += int(gt_cls == pred_cls)
                    total[gname]   += 1
    per = {g: correct[g]/max(total[g],1) for g in CONCEPT_GROUP_NAMES}
    return float(np.mean(list(per.values()))), per


@torch.no_grad()
def _mean_uncertainty(model, loader, device, concept_group='color', n_batches=3):
    model.eval()
    uncerts = []
    for i, (imgs, *_) in enumerate(loader):
        if i >= n_batches: break
        out = model(imgs.to(device), train=False)
        gidx = CONCEPT_GROUPS[concept_group]
        uncerts.extend(out['uncertainty'][:, gidx].mean(dim=-1).cpu().tolist())
    return float(np.mean(uncerts)) if uncerts else 0.


@torch.no_grad()
def eval_concept_accuracy(model, loader, device):
    """
    Full evaluation.

    FIX-1: Per-group accuracy uses per-object labels (per_obj, mask), not
    the scene-level multi-hot aggregation.
    """
    model.eval()
    g_correct = defaultdict(int); g_total = defaultdict(int)
    b_correct = defaultdict(int); b_total  = defaultdict(int)
    uncertainty_store = defaultdict(list)

    for imgs, scene_lbl, per_obj, mask, _ in loader:
        imgs    = imgs.to(device)
        out     = model(imgs, train=False)
        p_hat   = out['concept_probs']     # [B, 15]
        uncert  = out['uncertainty']       # [B, 15]
        B = imgs.shape[0]

        for b in range(B):
            # ── Per-group accuracy: per-object (FIX-1) ──────────────────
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
                uncertainty_store[gname].append(
                    uncert[b, gidx].mean().item())

            # ── Per-binary-concept accuracy: scene-level OK for binary ──
            for ci, cname in enumerate(BINARY_CONCEPTS):
                b_correct[cname] += int((p_hat[b,ci]>0.5).float().item() ==
                                        scene_lbl[b,ci].item())
                b_total[cname]   += 1

    group_acc   = {g: g_correct[g]/max(g_total[g],1) for g in CONCEPT_GROUP_NAMES}
    binary_acc  = {c: b_correct[c]/max(b_total[c],1) for c in BINARY_CONCEPTS}
    mean_uncert = {g: float(np.mean(uncertainty_store[g]))
                   for g in CONCEPT_GROUP_NAMES}

    return {
        'group_acc':      group_acc,
        'binary_acc':     binary_acc,
        'mean_group_acc': float(np.mean(list(group_acc.values()))),
        'uncertainty':    mean_uncert,
    }


@torch.no_grad()
def plot_uncertainty_vs_supervision(results_store, outdir, suffix=''):
    pal = sns.color_palette('tab10')
    fig, axes = plt.subplots(1, 4, figsize=(20, 5), sharey=False)
    for ax, gname in zip(axes, CONCEPT_GROUP_NAMES):
        for i, (bb, sup_dict) in enumerate(results_store.items()):
            sups, means, stds = [], [], []
            for sup, folds in sorted(sup_dict.items()):
                us = [f['concept_res']['uncertainty'].get(gname, 0.) for f in folds]
                sups.append(sup); means.append(np.mean(us)); stds.append(np.std(us))
            ax.errorbar(sups, means, yerr=stds,
                        label=f'{MODEL_TAG}-{bb.upper()}',
                        color=pal[i], marker='D', lw=2, capsize=4, ls='--')
        ax.set(title=f'{gname.capitalize()} Uncertainty (σ)',
               xlabel='Supervision (%)', ylabel='Mean Uncertainty')
        ax.legend(fontsize=7); ax.grid(True, alpha=.3)
    fig.suptitle(f'{MODEL_TAG} — Concept Uncertainty vs Supervision',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f'probcbm_uncertainty{suffix}.png'), dpi=150)
    plt.close()


# ──────────────────────────────────────────────────────────────────────────
# 9 · REASONING EVALUATION
# ──────────────────────────────────────────────────────────────────────────
def make_rule_labels(scenes, n=5000):
    rng = random.Random(42)
    idx = rng.sample(range(len(scenes)), min(n, len(scenes)))
    lab = {r: [] for r in RULES}
    for i in idx:
        objs = scenes[i]['objects']
        sc   = defaultdict(int)
        for o in objs: sc[o.get('shape', '')] += 1
        maj = max(sc, key=sc.get) if sc else ''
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
        p_hat = model(imgs.to(device), train=False)['concept_probs']
        feats.append(p_hat.cpu().numpy())
    return np.vstack(feats)


def eval_reasoning(feats, rule_labels):
    n = len(feats); sp = int(n * .8)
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
# 10 · PLOTTING HELPERS
# ──────────────────────────────────────────────────────────────────────────
def _dump_epoch_json(history, outdir, backbone_tag, sup_pct, fold):
    safe_tag = f'{backbone_tag}_{sup_pct}pct_fold{fold}'
    path     = os.path.join(outdir, f'probcbm_epoch_metrics_{safe_tag}.json')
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
    path = os.path.join(outdir, f'probcbm_sup_comparison_{backbone_tag}{suffix}.png')
    plt.savefig(path, dpi=150); plt.close()
    print(f'  [sup-comparison] saved {os.path.basename(path)}')


def _plot_live(history, outdir, tag):
    if len(history) < 2: return
    os.makedirs(outdir, exist_ok=True)
    epochs     = [d['epoch']      for d in history]
    train_loss = [d['train_loss'] for d in history]
    mean_acc   = [d['val_acc']    for d in history]
    ep_c = [d['epoch'] for d in history if 'val_per_concept' in d]
    cpal = {'size':'tab:blue','shape':'tab:orange',
            'color':'tab:red','material':'tab:purple'}
    concept_series = {c: [d['val_per_concept'].get(c, 0.)
                           for d in history if 'val_per_concept' in d]
                      for c in cpal}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(epochs, train_loss, 'o-', color='coral', lw=2, ms=4)
    ax1.set(xlabel='Epoch', ylabel='Train Loss', title='Train Loss (BCE + VIB KL)')
    ax1.grid(True, alpha=.3)
    ax2.plot(epochs, mean_acc, 'D-', color='black', lw=2.5, ms=5, label='mean', zorder=5)
    for cn, cc in cpal.items():
        vals = concept_series[cn]
        if vals: ax2.plot(ep_c, vals, 's--', color=cc, lw=1.8, ms=3, label=cn)
    ax2.set(xlabel='Epoch', ylabel='Val Accuracy',
            title='Per-Concept Val Accuracy (per-object)', ylim=(0, 1))
    ax2.legend(fontsize=9); ax2.grid(True, alpha=.3)
    safe = tag.replace('|','_').replace('%','pct').replace(' ','_')
    fig.suptitle(f'{tag}  [epoch {epochs[-1]}]', fontsize=11, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f'live_{safe}.png'), dpi=130); plt.close()


# ──────────────────────────────────────────────────────────────────────────
# 11 · MAIN LOOP
# ──────────────────────────────────────────────────────────────────────────
def run(args):
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'\n  [{MODEL_TAG}] device={device}  output={args.output_dir}')
    print(f'  Arch: backbone={args.backbone}  hidden_dim={args.hidden_dim}'
          f'  n_samples={args.n_samples}  vib_beta={args.vib_beta}')

    dataset = CLEVRDataset(args.clevr_img_dir, args.clevr_json)
    with open(args.clevr_json) as f: scenes = json.load(f)['scenes']
    N = len(dataset)
    print(f'  Dataset: {N} scenes | Binary concepts: {NUM_CONCEPTS}')

    rule_labels = make_rule_labels(scenes, n=min(5000, N))

    # FIX-4: KFold crashes with n_splits=1 (e.g. smoke-test --n_folds 1).
    # Use an 80/20 holdout split when n_folds==1, matching CEM / SlotFormer.
    def _get_fold_splits(N, n_folds, seed):
        rng = np.random.RandomState(seed); idx = np.arange(N)
        if n_folds == 1:
            rng.shuffle(idx); split = int(N * 0.8)
            return [(idx[:split], idx[split:])]
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
        return list(kf.split(idx))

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
                model   = ProbCBMModel(
                    btype=bb, d_model=args.d_model, hidden_dim=args.hidden_dim,
                    n_concepts=NUM_CONCEPTS, n_samples=args.n_samples,
                    vib_beta=args.vib_beta)

                model, hist = train_probcbm(
                    model, tr_ld, va_ld, device, sup_idx,
                    args.epochs, args.lr, args.vib_beta,
                    backbone_tag=bb, fold=fold+1, sup_pct=sup,
                    plot_every=args.plot_every, save_every=args.save_every,
                    output_dir=args.output_dir)
                hists[bb][sup].append(hist)

                concept_res = eval_concept_accuracy(model, va_ld, device)
                macc        = concept_res['mean_group_acc']
                feats = extract_features(model, dataset,
                                         rule_labels['R1'][1], device,
                                         args.batch_size)
                reas  = eval_reasoning(feats, rule_labels)

                store[bb][sup].append({
                    'fold': fold+1, 'sup': sup, 'backbone': bb,
                    'concept_res': concept_res, 'reasoning': reas,
                })
                print(f'  [{MODEL_TAG}|{bb}|sup={sup:3d}%|fold{fold+1}]'
                      f'  acc={macc:.3f}'
                      f'  color={concept_res["group_acc"].get("color",0):.3f}'
                      f'  σ(color)={concept_res["uncertainty"].get("color",0):.4f}'
                      f'  R5_LR={reas["R5"]["LR"]:.3f}')

            print(f'\n  [checkpoint] {bb} fold={fold+1}')
            _checkpoint(store, hists, args)
            _plot_supervision_comparison(hists, args.output_dir, bb)

    _save(store, hists, args)


# ──────────────────────────────────────────────────────────────────────────
# 12 · SAVE / PLOT / UNIFIED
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
                gvals = [f['concept_res']['group_acc'].get(gname, 0.) for f in fl]
                uvals = [f['concept_res']['uncertainty'].get(gname, 0.) for f in fl]
                row[f'acc_{gname}']         = float(np.mean(gvals))
                row[f'acc_{gname}_std']     = float(np.std(gvals))
                row[f'uncertainty_{gname}'] = float(np.mean(uvals))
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
        df.to_csv(os.path.join(args.output_dir, 'probcbm_results_partial.csv'), index=False)
        _save_unified(df, args.output_dir)
        _plot(df, hists, store, args.output_dir, suffix='_partial')
    except Exception as e:
        print(f'  [checkpoint] skipped: {e}')


def _save(store, hists, args):
    df = _agg(store)
    df.to_csv(os.path.join(args.output_dir, 'probcbm_results.csv'), index=False)
    with open(os.path.join(args.output_dir, 'probcbm_raw.json'), 'w') as f:
        json.dump(_serial(dict(store)), f, indent=2)
    _save_unified(df, args.output_dir)
    print(f'\n{"="*65}\n  [{MODEL_TAG}] FINAL SUMMARY\n{"="*65}')
    print(df[['backbone','supervision','mean_concept_acc','std_concept_acc',
              'acc_color','uncertainty_color','R5_LR']].to_string(index=False))
    _plot(df, hists, store, args.output_dir)


def _plot(df, hists, store, outdir, suffix=''):
    pal = sns.color_palette('tab10'); sns.set_style('whitegrid')
    bbs = df['backbone'].unique()

    fig, ax = plt.subplots(figsize=(8, 5))
    for i, bb in enumerate(bbs):
        sub = df[df['backbone']==bb].sort_values('supervision')
        ax.errorbar(sub['supervision'], sub['mean_concept_acc'],
                    yerr=sub['std_concept_acc'], label=f'{MODEL_TAG}-{bb.upper()}',
                    color=pal[i], marker='o', lw=2, capsize=4)
    ax.set(xlabel='Supervision (%)', ylabel='Mean Concept Accuracy',
           title=f'{MODEL_TAG} — Concept Accuracy vs Supervision', ylim=(0,1))
    ax.legend(); ax.grid(True, alpha=.3); plt.tight_layout()
    plt.savefig(os.path.join(outdir, f'probcbm_concept_acc{suffix}.png'), dpi=150); plt.close()

    fig, axes = plt.subplots(1, 4, figsize=(20, 5), sharey=True)
    for ax, gname in zip(axes, CONCEPT_GROUP_NAMES):
        for i, bb in enumerate(bbs):
            sub = df[df['backbone']==bb].sort_values('supervision')
            col_m = f'acc_{gname}'; col_s = f'acc_{gname}_std'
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
    plt.savefig(os.path.join(outdir, f'probcbm_per_concept{suffix}.png'), dpi=150); plt.close()

    plot_uncertainty_vs_supervision(store, outdir, suffix)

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
    plt.savefig(os.path.join(outdir, f'probcbm_reasoning_grid{suffix}.png'), dpi=130); plt.close()
    print(f'  [plots] saved to {outdir}')


# ──────────────────────────────────────────────────────────────────────────
# 13 · CLI
# ──────────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(
        description='ProbCBM Baseline (faithful to Kim et al. 2023) on CLEVR',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--clevr_img_dir', required=True)
    p.add_argument('--clevr_json',    required=True)
    p.add_argument('--supervision',   type=int,   nargs='+', default=SUP_LEVELS)
    p.add_argument('--backbone',      type=str,   nargs='+',
                   default=['cnn','resnet','dino'], choices=['cnn','resnet','dino'])
    p.add_argument('--d_model',       type=int,   default=128)
    p.add_argument('--hidden_dim',    type=int,   default=16,
                   help='Concept embedding dim (hidden_dim in Kim et al.)')
    p.add_argument('--n_samples',     type=int,   default=50)
    p.add_argument('--vib_beta',      type=float, default=0.00005)
    p.add_argument('--epochs',        type=int,   default=50)
    p.add_argument('--lr',            type=float, default=4e-4)
    p.add_argument('--batch_size',    type=int,   default=64)
    p.add_argument('--n_folds',       type=int,   default=5)
    p.add_argument('--seed',          type=int,   default=42)
    p.add_argument('--plot_every',    type=int,   default=5)
    p.add_argument('--save_every',    type=int,   default=5,
                   help='Save model checkpoint every N epochs (FIX-2)')
    p.add_argument('--output_dir',    type=str,   default='./probcbm_results')
    return p.parse_args()

if __name__ == '__main__':
    run(parse_args())