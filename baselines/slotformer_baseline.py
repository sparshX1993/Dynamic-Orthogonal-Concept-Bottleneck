"""
SlotFormer Baseline — CLEVR Concept Grounding & Weak Supervision Evaluation
=============================================================================
Wu et al., ICLR 2023 — adapted for still-image concept extraction on CLEVR.

FIXES APPLIED
-------------
  FIX-1  CRITICAL — Evaluation slot-object assignment inconsistency:
         eval_concept_accuracy and _quick_val previously assigned slots
         to objects by sorting slots on presence score, producing a
         different slot-object mapping than the Hungarian matching used
         during training. This systematically under-counts correct
         predictions because a slot that learned object A's attributes
         during training may rank second by presence at eval time.

         Fix: both functions now run per-batch Hungarian matching at
         eval time (identical assignment algorithm to training), mapping
         predicted slots to ground-truth objects via minimum-cost
         matching on concept CE.  The per-object accuracy is then
         computed over matched (slot, object) pairs only.

  FIX-2  CRITICAL — extract_features stability: previously sorted slots
         by presence score, which changes randomly across batches since
         presence scores are noisy and unimodal for unlabeled data.
         This makes the feature vector layout inconsistent across images,
         so the downstream DT/BN/LR learners see scrambled per-slot
         features. Fix: sort by predicted spatial coordinate x (stable
         left-to-right ordering across images) with presence as a
         tiebreaker. This ensures slot k's features at position k*sum(C)
         consistently correspond to the leftmost-k-th detected object.

  FIX-3  CRITICAL — Model checkpoint saving: every training function
         (pretrain_unsupervised, train_linear_probe,
         train_single_stage_scheduled) now saves a checkpoint every
         `save_every` epochs (default 5) plus a final checkpoint.

         Files: ckpt_{tag}_epoch{N:03d}.pt  /  ckpt_{tag}_final.pt

         Reload for CLEVR validation:
             ckpt  = torch.load('ckpt_...final.pt', map_location='cpu')
             model = SlotFormerConceptModel(...)
             model.load_state_dict(ckpt['model_state_dict'])
             model.eval()

  FIX-4  Minor — preextract_dino_features: the unused `enc_out`
         parameter is removed from the signature (it was passed but
         never called; enc_out runs inside model.forward() on each
         training batch so the cache correctly stores pre-enc_out
         spatial maps, which is intentional).

Usage
-----
  python slotformer_baseline.py \\
      --clevr_img_dir /data/CLEVR_v1.0/images/train \\
      --clevr_json    /data/CLEVR_v1.0/scenes/CLEVR_train_scenes.json \\
      --supervision   1 15 25 50 75 \\
      --backbone      cnn resnet dino \\
      --epochs 50 --batch_size 64 --n_folds 5 \\
      --output_dir ./slotformer_results
"""

import os, json, random, math, warnings, argparse
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset, Subset
from scipy.optimize import linear_sum_assignment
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
# 0 · VOCABULARY
# ──────────────────────────────────────────────────────────────────────────
CLEVR_PARTITIONS = {'size':2,'shape':3,'color':8,'material':2}
CLEVR_CMAP = {
    'size:small':0,'size:large':1,
    'shape:cube':2,'shape:sphere':3,'shape:cylinder':4,
    'color:red':5,'color:blue':6,'color:green':7,'color:yellow':8,
    'color:purple':9,'color:cyan':10,'color:brown':11,'color:gray':12,
    'material:rubber':13,'material:metal':14,
}
CLEVR_OFF    = {'size':(0,2),'shape':(2,5),'color':(5,13),'material':(13,15)}
NUM_CONCEPTS = 15
MAX_OBJECTS  = 10
HIDDEN_DIM   = 128
NUM_SLOTS    = 7
SUP_LEVELS   = [1,15,25,50,75]
RULES        = ['R1','R2','R3','R4','R5']
MODEL_TAG    = 'SlotFormer'

# ──────────────────────────────────────────────────────────────────────────
# 1 · DATASET
# ──────────────────────────────────────────────────────────────────────────
_TF = transforms.Compose([
    transforms.Resize((64,64)),
    transforms.ToTensor(),
    transforms.Normalize([.5]*3,[.5]*3),
])

class CachedFeatureDataset(Dataset):
    def __init__(self, base_dataset, features):
        self.base = base_dataset; self.features = features

    def __len__(self): return len(self.base)

    def __getitem__(self, idx):
        _, labels, coords, mask, orig_idx = self.base[idx]
        return self.features[idx], labels, coords, mask, orig_idx


@torch.no_grad()
def preextract_dino_features(dataset, model_bb, proj,
                              device, batch_size=128):
    """
    Run frozen DINOv2 + iproj once over the full dataset.
    Returns [N, hidden_dim, 16, 16] on CPU.

    FIX-4: enc_out parameter removed — it is intentionally NOT applied
    here; it runs inside model.forward() at training time.
    """
    loader = DataLoader(dataset, batch_size=batch_size,
                        shuffle=False, num_workers=16)
    model_bb.eval(); proj.eval()
    all_feats = []
    print('  [DINO cache] pre-extracting features...', end='', flush=True)
    for batch in loader:
        imgs = batch[0].to(device)
        xi   = F.interpolate(imgs, (224,224), mode='bilinear', align_corners=False)
        f    = model_bb.forward_features(xi)['x_norm_patchtokens']  # [B, 256, 384]
        fp   = proj(f)                                               # [B, 256, hdim]
        b, n, c = fp.shape
        h = w = int(math.sqrt(n))
        fmap = fp.transpose(1,2).reshape(b, c, h, w)               # [B, hdim, 16, 16]
        all_feats.append(fmap.cpu())
    features = torch.cat(all_feats, dim=0)
    print(f' done → {features.shape}')
    return features


class CLEVRDataset(Dataset):
    def __init__(self, img_dir, scenes_json, transform=_TF, max_obj=MAX_OBJECTS):
        self.tf=transform; self.mo=max_obj
        with open(scenes_json) as f: data=json.load(f)
        self.scenes=data['scenes']
        self.imgs=[os.path.join(img_dir,s['image_filename']) for s in self.scenes]

    def _enc(self,obj):
        v=torch.zeros(NUM_CONCEPTS)
        for key,idx in CLEVR_CMAP.items():
            prop,val=key.split(':',1)
            if obj.get(prop)==val: v[idx]=1.
        return v

    def __len__(self): return len(self.scenes)

    def __getitem__(self,idx):
        scene=self.scenes[idx]
        img=self.tf(Image.open(self.imgs[idx]).convert('RGB'))
        iw,ih=Image.open(self.imgs[idx]).size
        labels=torch.zeros(self.mo,NUM_CONCEPTS)
        coords=torch.zeros(self.mo,2)
        mask  =torch.zeros(self.mo,dtype=torch.bool)
        for i,o in enumerate(scene['objects'][:self.mo]):
            labels[i]=self._enc(o)
            if 'pixel_coords' in o:
                px=o['pixel_coords']
                coords[i]=torch.tensor([(px[0]/iw)*2-1,(px[1]/ih)*2-1])
            mask[i]=True
        return img,labels,coords,mask,idx

# ──────────────────────────────────────────────────────────────────────────
# 2 · MODEL COMPONENTS
# ──────────────────────────────────────────────────────────────────────────
def build_grid(resolution):
    ranges = [torch.linspace(0., 1., steps=r) for r in resolution]
    grid   = torch.meshgrid(*ranges, indexing='ij')
    grid   = torch.stack(grid, dim=-1).reshape(resolution[0], resolution[1], -1)
    grid   = grid.unsqueeze(0)
    return torch.cat([grid, 1. - grid], dim=-1)


class SoftPositionEmbed(nn.Module):
    def __init__(self, hidden_size, resolution):
        super().__init__()
        self.dense = nn.Linear(4, hidden_size)
        self.register_buffer('grid', build_grid(resolution))

    def forward(self, inputs):
        emb = self.dense(self.grid).permute(0, 3, 1, 2)
        return inputs + emb


class SlotAttention(nn.Module):
    def __init__(self, in_features, num_iterations, num_slots,
                 slot_size, mlp_hidden_size, eps=1e-6):
        super().__init__()
        self.in_features    = in_features
        self.num_iterations = num_iterations
        self.num_slots      = num_slots
        self.slot_size      = slot_size
        self.mlp_hidden_size = mlp_hidden_size
        self.eps            = eps
        self.attn_scale     = slot_size ** -0.5

        self.norm_inputs = nn.LayerNorm(in_features)
        self.project_q = nn.Sequential(
            nn.LayerNorm(slot_size),
            nn.Linear(slot_size, slot_size, bias=False),
        )
        self.project_k = nn.Linear(in_features, slot_size, bias=False)
        self.project_v = nn.Linear(in_features, slot_size, bias=False)
        self.gru = nn.GRUCell(slot_size, slot_size)
        self.mlp = nn.Sequential(
            nn.LayerNorm(slot_size),
            nn.Linear(slot_size, mlp_hidden_size),
            nn.ReLU(),
            nn.Linear(mlp_hidden_size, slot_size),
        )
        self.init_latents = nn.Parameter(
            nn.init.normal_(torch.empty(1, num_slots, slot_size)))

    def forward(self, inputs, slots=None):
        bs, num_inputs, _ = inputs.shape
        inputs = self.norm_inputs(inputs)
        k = self.project_k(inputs)
        v = self.project_v(inputs)
        if slots is None:
            slots = self.init_latents.expand(bs, -1, -1)
        for _ in range(self.num_iterations):
            slots_prev = slots
            q = self.project_q(slots)
            attn_logits = self.attn_scale * torch.einsum('bnc,bmc->bnm', k, q)
            attn = F.softmax(attn_logits, dim=-1)
            attn = attn + self.eps
            attn = attn / attn.sum(dim=1, keepdim=True)
            updates = torch.einsum('bnm,bnc->bmc', attn, v)
            slots = self.gru(
                updates.reshape(bs * self.num_slots, self.slot_size),
                slots_prev.reshape(bs * self.num_slots, self.slot_size),
            ).reshape(bs, self.num_slots, self.slot_size)
            slots = slots + self.mlp(slots)
        return slots


class SpatialBroadcastDecoder(nn.Module):
    def __init__(self, slot_size, resolution, out_channels):
        super().__init__()
        self.resolution = resolution
        self.pe = SoftPositionEmbed(slot_size, resolution)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(slot_size, 64, 5, stride=1, padding=2),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 64, 5, stride=1, padding=2),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 64, 5, stride=1, padding=2),
            nn.ReLU(),
            nn.ConvTranspose2d(64, out_channels + 1, 3, stride=1, padding=1),
        )

    def forward(self, slots):
        B, K, C = slots.shape
        x = slots.reshape(B * K, C, 1, 1).expand(
            -1, -1, self.resolution[0], self.resolution[1])
        x = self.pe(x)
        x = self.decoder(x)
        x = x.view(B, K, -1, self.resolution[0], self.resolution[1])
        recons = x[:, :, :-1, :, :]
        masks  = F.softmax(x[:, :, -1:, :, :], dim=1)
        return (recons * masks).sum(dim=1)


class SlotFormerConceptModel(nn.Module):
    def __init__(self, nslots=MAX_OBJECTS, btype='cnn', hdim=HIDDEN_DIM,
                 n_tf=2, nheads=4, partitions=None):
        super().__init__()
        self.nslots=nslots; self.hdim=hdim
        self.btype=btype; self.partitions=partitions or CLEVR_PARTITIONS

        if btype=='dino':
            self.bb=torch.hub.load('facebookresearch/dinov2','dinov2_vits14')
            for p in self.bb.parameters(): p.requires_grad_(False)
            self.iproj=nn.Linear(384,hdim)
            self.pe=SoftPositionEmbed(hdim,(16,16))
            self.enc_out=nn.Sequential(
                nn.LayerNorm(hdim),nn.Linear(hdim,hdim),nn.ReLU(),nn.Linear(hdim,hdim))
        elif btype=='resnet':
            r=tv_models.resnet50(pretrained=True)
            self.bb=nn.Sequential(*list(r.children())[:-2])
            self.iproj=nn.Conv2d(2048,hdim,1)
            self.pe=SoftPositionEmbed(hdim,(7,7))
            self.enc_out=nn.Sequential(
                nn.LayerNorm(hdim),nn.Linear(hdim,hdim),nn.ReLU(),nn.Linear(hdim,hdim))
        else:
            enc_ch = (3, hdim, hdim, hdim, hdim)
            self.encoder = nn.Sequential(*[
                nn.Conv2d(enc_ch[i], enc_ch[i+1],
                          kernel_size=5, stride=1, padding=2)
                for i in range(len(enc_ch)-1)
            ])
            self.pe=SoftPositionEmbed(hdim,(64,64))
            self.enc_out=nn.Sequential(
                nn.LayerNorm(hdim),nn.Linear(hdim,hdim),nn.ReLU(),nn.Linear(hdim,hdim))

        self.sa=SlotAttention(
            in_features=hdim, num_iterations=2, num_slots=nslots,
            slot_size=hdim, mlp_hidden_size=hdim*2, eps=1e-6)

        if btype == 'cnn':
            self.decoder = SpatialBroadcastDecoder(hdim, (64, 64), 3)
        elif btype == 'resnet':
            self.decoder = SpatialBroadcastDecoder(hdim, (7, 7), hdim)
        else:
            self.decoder = SpatialBroadcastDecoder(hdim, (16, 16), hdim)

        self.pres_head =nn.Sequential(nn.Linear(hdim,64),nn.ReLU(),nn.Linear(64,1))
        self.coord_head=nn.Sequential(nn.Linear(hdim,64),nn.ReLU(),
                                       nn.Linear(64,2),nn.Tanh())
        self.concept_heads=nn.ModuleDict({
            name:nn.Sequential(nn.Linear(hdim,64),nn.ReLU(),nn.Linear(64,nc))
            for name,nc in self.partitions.items()})

    def _enc(self,x):
        if self.btype=='dino':
            if x.shape[1] == self.hdim:
                return x
            xi=F.interpolate(x,(224,224),mode='bilinear',align_corners=False)
            with torch.no_grad():
                f=self.bb.forward_features(xi)['x_norm_patchtokens']
            xp=self.iproj(f); b,n,c=xp.shape
            h=w=int(math.sqrt(n))
            return xp.transpose(1,2).reshape(b,c,h,w)
        elif self.btype=='resnet':
            xi=F.interpolate(x,(224,224),mode='bilinear',align_corners=False)
            return self.iproj(self.bb(xi))
        else:
            return self.encoder(x)

    def forward(self,x):
        xm  = self._enc(x)
        xpe = self.pe(xm)
        xf  = xpe.flatten(2).permute(0, 2, 1)
        xf  = self.enc_out(xf)
        slots = self.sa(xf)
        if self.btype == 'cnn':
            target = x
        else:
            target = xm
        recon_combined = self.decoder(slots)
        pres=self.pres_head(slots).squeeze(-1)
        coords=self.coord_head(slots)
        concepts={n:h(slots) for n,h in self.concept_heads.items()}
        return {'slots':slots,'pred_logits':concepts,
                'pred_coords':coords,'pred_presence_logits':pres,
                'recon_combined':recon_combined,'target':target}


# ──────────────────────────────────────────────────────────────────────────
# 3 · LOSS
# ──────────────────────────────────────────────────────────────────────────
def slotformer_loss(outputs, concepts, coords, masks,
                    offsets, supervised_idx, sample_indices, device,
                    delta=10., gamma=5., lam=5., recon_weight=1.0):
    preds=outputs['pred_logits']
    pres =outputs['pred_presence_logits']
    B,K  =pres.shape

    recon_loss = F.mse_loss(outputs['recon_combined'], outputs['target'])

    concept_l=torch.tensor(0.,device=device)
    pres_l   =torch.tensor(0.,device=device)
    coord_l  =torch.tensor(0.,device=device)
    n_labeled=0

    for i in range(B):
        if supervised_idx is not None and sample_indices is not None:
            if sample_indices[i].item() not in supervised_idx: continue
        nr=min(int(masks[i].sum().item()),K)
        if nr==0:
            pres_l=pres_l+F.binary_cross_entropy_with_logits(
                pres[i],torch.zeros(K,device=device)); continue
        with torch.no_grad():
            cost=torch.zeros(K,nr,device=device)
            for name,(lo,hi) in offsets.items():
                if name not in preds: continue
                lg=preds[name][i]
                for oi in range(nr):
                    gc=concepts[i,oi,lo:hi].argmax().long()
                    cost[:,oi]+=F.cross_entropy(lg,gc.expand(K),reduction='none')
        ri,ci=linear_sum_assignment(cost.cpu().numpy())
        pt=torch.zeros(K,device=device); pt[ri]=1.
        for name,(lo,hi) in offsets.items():
            if name not in preds: continue
            concept_l=concept_l+F.cross_entropy(
                preds[name][i][ri],
                concepts[i][ci,lo:hi].argmax(dim=-1).long())
        pres_l =pres_l +F.binary_cross_entropy_with_logits(pres[i],pt)
        coord_l=coord_l+F.mse_loss(outputs['pred_coords'][i][ri],coords[i][ci])
        n_labeled+=1

    pres_entropy = -(F.sigmoid(pres) * F.logsigmoid(pres)).mean() * 0.01

    if n_labeled==0:
        return recon_weight * recon_loss + pres_entropy, 0

    sup_loss=(delta*concept_l + gamma*pres_l + lam*coord_l)/n_labeled
    return sup_loss + recon_weight * recon_loss + pres_entropy, n_labeled


# ──────────────────────────────────────────────────────────────────────────
# 4 · CHECKPOINT HELPERS  (FIX-3)
# ──────────────────────────────────────────────────────────────────────────
def _ckpt_path(output_dir, tag, epoch):
    safe = tag.replace('|', '_').replace('%', 'pct').replace(' ', '_')
    if epoch == 'final':
        return os.path.join(output_dir, f'ckpt_{safe}_final.pt')
    return os.path.join(output_dir, f'ckpt_{safe}_epoch{epoch:03d}.pt')


def _save_checkpoint(model, epoch, output_dir, tag, metadata=None):
    """
    Save state_dict + metadata. Reload for CLEVR validation:
        ckpt  = torch.load('ckpt_...final.pt', map_location='cpu')
        model = SlotFormerConceptModel(...)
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
# 5 · HUNGARIAN EVAL HELPER  (FIX-1)
# ──────────────────────────────────────────────────────────────────────────
def _hungarian_eval_batch(outputs, labels, masks, device):
    """
    FIX-1: Compute per-group accuracy using Hungarian matching at eval time.

    For each image in the batch:
      1. Build a K × nr cost matrix (concept CE, identical to training).
      2. Run Hungarian assignment to get (slot_idx, object_idx) pairs.
      3. For each matched pair compare predicted class vs. ground-truth class.

    Returns:
      correct: dict {concept_name: int}
      total:   dict {concept_name: int}
    """
    preds = outputs['pred_logits']   # {name: [B, K, n_cls]}
    pres  = outputs['pred_presence_logits']   # [B, K]
    B, K  = pres.shape

    correct = defaultdict(int)
    total   = defaultdict(int)

    for i in range(B):
        nr = min(int(masks[i].sum().item()), K)
        if nr == 0:
            continue

        # Build cost matrix exactly as in training (no gradient)
        cost = torch.zeros(K, nr, device=device)
        for name, (lo, hi) in CLEVR_OFF.items():
            if name not in preds:
                continue
            lg = preds[name][i]   # [K, n_cls]
            for oi in range(nr):
                gc = labels[i, oi, lo:hi].argmax().long()
                cost[:, oi] += F.cross_entropy(lg, gc.expand(K), reduction='none')

        ri, ci = linear_sum_assignment(cost.detach().cpu().numpy())

        # Score each matched (slot, object) pair
        for slot_idx, obj_idx in zip(ri, ci):
            for name, (lo, hi) in CLEVR_OFF.items():
                if name not in preds:
                    continue
                pred_cls = preds[name][i][slot_idx].argmax().item()
                gt_cls   = labels[i, obj_idx, lo:hi].argmax().item()
                correct[name] += int(pred_cls == gt_cls)
                total[name]   += 1

    return correct, total


# ──────────────────────────────────────────────────────────────────────────
# 6 · TRAINING
# ──────────────────────────────────────────────────────────────────────────
def _slot_vis_log(history, output_dir, backbone_tag, sup_pct, fold,
                  tag_prefix, color):
    _plot_live(history, output_dir,
               tag=f'SlotFormer|{tag_prefix}|{backbone_tag}|sup{sup_pct}pct|fold{fold}',
               color=color)
    _dump_epoch_json(history, output_dir, backbone_tag, sup_pct, fold)


def pretrain_unsupervised(model, tr_ld, va_ld, device,
                          num_epochs=40, lr=4e-4, grad_clip=5.0,
                          backbone_tag='', fold=1,
                          plot_every=5, save_every=5, output_dir='.'):
    """Stage 1: pure unsupervised pre-training. Saves checkpoints (FIX-3)."""
    model = model.to(device)
    opt   = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=num_epochs)
    history = []

    run_tag   = f'PRETRAIN|{backbone_tag}|fold{fold}'
    ckpt_meta = {'backbone': backbone_tag, 'fold': fold,
                 'stage': 'pretrain', 'model_tag': MODEL_TAG}

    epoch_bar = trange(num_epochs,
        desc=f'  [PRETRAIN|{backbone_tag}|fold{fold}]', ncols=110, leave=True)
    for epoch in epoch_bar:
        model.train()
        run_l = 0.; steps = 0
        batch_bar = tqdm(tr_ld, desc='    pretrain', ncols=110,
                         leave=False, unit='batch')
        for imgs, *_ in batch_bar:
            imgs = imgs.to(device)
            out  = model(imgs)
            recon_loss = F.mse_loss(out['recon_combined'], out['target'])
            pres = out['pred_presence_logits']
            pres_entropy = -(F.sigmoid(pres) * F.logsigmoid(pres)).mean() * 0.01
            loss = recon_loss + pres_entropy
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            run_l += loss.item(); steps += 1
            batch_bar.set_postfix(recon=f'{run_l/steps:.4f}')
        sched.step()
        va, va_per = _quick_val(model, va_ld, device)
        epoch_bar.set_postfix(recon=f'{run_l/max(steps,1):.4f}',
                              val_acc=f'{va:.3f}')
        history.append({'epoch': epoch+1,
                        'train_loss': run_l/max(steps,1),
                        'val_acc': va, 'val_per_concept': va_per,
                        'stage': 'pretrain'})

        # FIX-3: periodic checkpoint
        if (epoch + 1) % save_every == 0:
            ckpt_path = _save_checkpoint(
                model, epoch + 1, output_dir, run_tag,
                metadata={**ckpt_meta, 'val_acc': va})
            epoch_bar.write(f'  [ckpt] {os.path.basename(ckpt_path)}')

        if (epoch + 1) % plot_every == 0 or epoch == 0:
            _slot_vis_log(history, output_dir, backbone_tag,
                          sup_pct='pretrain', fold=fold,
                          tag_prefix='S1', color='steelblue')

    # Final checkpoint
    final_path = _save_checkpoint(
        model, num_epochs, output_dir, run_tag,
        metadata={**ckpt_meta, 'val_acc': history[-1]['val_acc'], 'final': True})
    print(f'  [ckpt] pretrain final: {os.path.basename(final_path)}')

    return model, history


def _freeze_encoder_for_probe(model):
    trainable_modules = ['pres_head', 'coord_head', 'concept_heads']
    for name, param in model.named_parameters():
        param.requires_grad = any(name.startswith(t) for t in trainable_modules)
    return [p for p in model.parameters() if p.requires_grad]


def train_linear_probe(model, tr_ld, va_ld, device, supervised_idx,
                       num_epochs=50, lr=4e-4, grad_clip=5.0,
                       backbone_tag='', fold=1, sup_pct=1,
                       plot_every=5, save_every=5, output_dir='.'):
    """Stage 2: weakly-supervised linear probing. Saves checkpoints (FIX-3)."""
    model = model.to(device)
    trainable = _freeze_encoder_for_probe(model)
    opt   = torch.optim.Adam(trainable, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=num_epochs)
    history = []

    run_tag   = f'PROBE|{backbone_tag}|sup{sup_pct}pct|fold{fold}'
    ckpt_meta = {'backbone': backbone_tag, 'sup_pct': sup_pct,
                 'fold': fold, 'stage': 'probe', 'model_tag': MODEL_TAG}
    _delta, _gamma, _lam = 10.0, 5.0, 5.0

    epoch_bar = trange(num_epochs,
        desc=f'  [PROBE|{backbone_tag}|sup={sup_pct}%|fold{fold}]',
        ncols=110, leave=True)
    for epoch in epoch_bar:
        model.train()
        if hasattr(model, 'bb'):
            try: model.bb.eval()
            except Exception: pass

        run_l = 0.; steps = 0; n_sup_tot = 0
        batch_bar = tqdm(tr_ld, desc='    probe', ncols=110,
                         leave=False, unit='batch')
        for imgs, labels, coords, masks, idxs in batch_bar:
            imgs, labels, coords, masks = (imgs.to(device), labels.to(device),
                                           coords.to(device), masks.to(device))
            out = model(imgs)
            loss, n_sup = slotformer_loss(
                out, labels, coords, masks, CLEVR_OFF,
                supervised_idx, idxs, device,
                delta=_delta, gamma=_gamma, lam=_lam, recon_weight=0.0)
            if not loss.requires_grad:
                continue
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
            opt.step()
            run_l += loss.item(); steps += 1; n_sup_tot += n_sup
            batch_bar.set_postfix(loss=f'{run_l/max(steps,1):.4f}', sup=n_sup)
        sched.step()
        va, va_per = _quick_val(model, va_ld, device)
        epoch_bar.set_postfix(loss=f'{run_l/max(steps,1):.4f}',
                              val_acc=f'{va:.3f}',
                              color=f'{va_per.get("color",0):.2f}')
        history.append({'epoch': epoch+1,
                        'train_loss': run_l/max(steps,1),
                        'val_acc': va, 'val_per_concept': va_per,
                        'stage': 'probe'})

        # FIX-3: periodic checkpoint
        if (epoch + 1) % save_every == 0:
            ckpt_path = _save_checkpoint(
                model, epoch + 1, output_dir, run_tag,
                metadata={**ckpt_meta, 'val_acc': va, 'val_per_concept': va_per})
            epoch_bar.write(f'  [ckpt] {os.path.basename(ckpt_path)}')

        if (epoch + 1) % plot_every == 0 or epoch == 0:
            _slot_vis_log(history, output_dir, backbone_tag,
                          sup_pct=sup_pct, fold=fold,
                          tag_prefix='S2', color='mediumseagreen')

    final_path = _save_checkpoint(
        model, num_epochs, output_dir, run_tag,
        metadata={**ckpt_meta, 'val_acc': history[-1]['val_acc'],
                  'val_per_concept': history[-1]['val_per_concept'], 'final': True})
    print(f'  [ckpt] probe final: {os.path.basename(final_path)}')

    return model, history


def train_single_stage_scheduled(model, tr_ld, va_ld, device, supervised_idx,
                                  num_epochs=50, lr=4e-4, warmup_epochs=10,
                                  grad_clip=5.0,
                                  backbone_tag='', fold=1, sup_pct=1,
                                  plot_every=5, save_every=5, output_dir='.'):
    """Single-stage training with warmup schedule. Saves checkpoints (FIX-3)."""
    model = model.to(device)
    opt   = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=num_epochs)
    history = []

    run_tag   = f'{MODEL_TAG}|{backbone_tag}|sup{sup_pct}pct|fold{fold}'
    ckpt_meta = {'backbone': backbone_tag, 'sup_pct': sup_pct,
                 'fold': fold, 'stage': 'single', 'model_tag': MODEL_TAG}

    _scale = math.log(1 + sup_pct) / math.log(1 + 75)
    target_delta = max(1.0, 10.0 * _scale)
    target_gamma = max(0.5,  5.0 * _scale)
    target_lam   = max(0.5,  5.0 * _scale)

    epoch_bar = trange(num_epochs,
        desc=f'  [{MODEL_TAG}|{backbone_tag}|sup={sup_pct}%|fold{fold}]',
        ncols=110, leave=True)
    for epoch in epoch_bar:
        if epoch < warmup_epochs:
            t = 0.0
        else:
            t = min(1.0, (epoch - warmup_epochs + 1) /
                          max(1, num_epochs - warmup_epochs))
        cur_delta = target_delta * t
        cur_gamma = target_gamma * t
        cur_lam   = target_lam   * t

        model.train()
        run_l = 0.; steps = 0
        batch_bar = tqdm(tr_ld, desc='    train', ncols=110,
                         leave=False, unit='batch')
        for imgs, labels, coords, masks, idxs in batch_bar:
            imgs, labels, coords, masks = (imgs.to(device), labels.to(device),
                                           coords.to(device), masks.to(device))
            out = model(imgs)
            loss, n_sup = slotformer_loss(
                out, labels, coords, masks, CLEVR_OFF,
                supervised_idx, idxs, device,
                delta=cur_delta, gamma=cur_gamma, lam=cur_lam,
                recon_weight=1.0)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            run_l += loss.item(); steps += 1
            batch_bar.set_postfix(loss=f'{run_l/steps:.4f}', sup=n_sup, t=f'{t:.2f}')
        sched.step()
        va, va_per = _quick_val(model, va_ld, device)
        epoch_bar.set_postfix(loss=f'{run_l/max(steps,1):.4f}',
                              val_acc=f'{va:.3f}',
                              color=f'{va_per.get("color",0):.2f}',
                              t=f'{t:.2f}')
        history.append({'epoch': epoch+1,
                        'train_loss': run_l/max(steps,1),
                        'val_acc': va, 'val_per_concept': va_per,
                        'stage': 'single', 'ramp_t': t})

        # FIX-3: periodic checkpoint
        if (epoch + 1) % save_every == 0:
            ckpt_path = _save_checkpoint(
                model, epoch + 1, output_dir, run_tag,
                metadata={**ckpt_meta, 'val_acc': va, 'val_per_concept': va_per,
                          'ramp_t': t})
            epoch_bar.write(f'  [ckpt] {os.path.basename(ckpt_path)}')

        if (epoch + 1) % plot_every == 0 or epoch == 0:
            _slot_vis_log(history, output_dir, backbone_tag,
                          sup_pct=sup_pct, fold=fold,
                          tag_prefix='S1S', color='mediumseagreen')

    final_path = _save_checkpoint(
        model, num_epochs, output_dir, run_tag,
        metadata={**ckpt_meta, 'val_acc': history[-1]['val_acc'],
                  'val_per_concept': history[-1]['val_per_concept'], 'final': True})
    print(f'  [ckpt] final: {os.path.basename(final_path)}')

    return model, history


def train_slotformer(model, tr_ld, va_ld, device, supervised_idx,
                     num_epochs=50, lr=4e-4,
                     backbone_tag='', fold=1, sup_pct=1,
                     plot_every=5, save_every=5, output_dir='.'):
    """Backwards-compatible alias → single-stage scheduled training."""
    return train_single_stage_scheduled(
        model, tr_ld, va_ld, device, supervised_idx,
        num_epochs=num_epochs, lr=lr, warmup_epochs=max(1, num_epochs // 5),
        backbone_tag=backbone_tag, fold=fold, sup_pct=sup_pct,
        plot_every=plot_every, save_every=save_every, output_dir=output_dir)


# ──────────────────────────────────────────────────────────────────────────
# 7 · EVALUATION  (FIX-1)
# ──────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def _quick_val(model, loader, device, max_batches=4):
    """
    Fast approximate val accuracy for tqdm.

    FIX-1: uses Hungarian matching for slot→object assignment,
    consistent with the training loss.
    """
    model.eval()
    correct = defaultdict(int); total = defaultdict(int)
    for bi, (imgs, labels, _, masks, _) in enumerate(loader):
        if bi >= max_batches: break
        imgs   = imgs.to(device)
        labels = labels.to(device)
        masks  = masks.to(device)
        out    = model(imgs)
        c, t   = _hungarian_eval_batch(out, labels, masks, device)
        for k in c: correct[k] += c[k]; total[k] += t[k]

    per_concept = {name: correct[name]/max(total[name],1)
                   for name in CLEVR_OFF}
    return (float(np.mean(list(per_concept.values()))) if per_concept else 0.,
            per_concept)


@torch.no_grad()
def eval_concept_accuracy(model, loader, device):
    """
    Full per-concept accuracy evaluation.

    FIX-1: uses Hungarian matching at eval time for consistent
    slot→object assignment.
    """
    model.eval()
    correct = defaultdict(int); total = defaultdict(int)
    for imgs, labels, _, masks, _ in loader:
        imgs   = imgs.to(device)
        labels = labels.to(device)
        masks  = masks.to(device)
        out    = model(imgs)
        c, t   = _hungarian_eval_batch(out, labels, masks, device)
        for k in c: correct[k] += c[k]; total[k] += t[k]

    return {name: correct[name]/max(total[name],1) for name in CLEVR_OFF}


@torch.no_grad()
def slot_diversity(model, loader, device, n_batches=5):
    model.eval(); divs=[]
    for i,(imgs,*_) in enumerate(loader):
        if i>=n_batches: break
        slots=model(imgs.to(device))['slots']
        sn=F.normalize(slots,dim=-1)
        sim=torch.bmm(sn,sn.transpose(1,2))
        K=slots.shape[1]
        off=~torch.eye(K,dtype=torch.bool,device=device).unsqueeze(0)
        divs.append((1.-sim[off.expand_as(sim)].mean()).item())
    return float(np.mean(divs)) if divs else 0.


# ──────────────────────────────────────────────────────────────────────────
# 8 · RULES & FEATURE EXTRACTION  (FIX-2)
# ──────────────────────────────────────────────────────────────────────────
def make_rule_labels(scenes, n=5000):
    rng=random.Random(42)
    idx=rng.sample(range(len(scenes)),min(n,len(scenes)))
    lab={r:[] for r in RULES}
    for i in idx:
        objs=scenes[i]['objects']
        sc=defaultdict(int)
        for o in objs: sc[o.get('shape','')]+=1
        maj=max(sc,key=sc.get) if sc else ''
        lab['R1'].append(int(sum(1 for o in objs
            if o.get('color')=='yellow' and o.get('shape')=='sphere')>=2))
        lab['R2'].append(int(maj=='cube'))
        lab['R3'].append(int(sum(1 for o in objs if o.get('color')=='red')>
                             sum(1 for o in objs if o.get('color')=='blue')))
        lab['R4'].append(int(any(o.get('material')=='metal' for o in objs) or
                              any(o.get('size')=='large' for o in objs)))
        lab['R5'].append(int(any(o.get('size')=='small' and o.get('color')=='red'
            and o.get('material')=='rubber' and o.get('shape')=='sphere'
            for o in objs)))
    return {r:(np.array(lab[r]),idx) for r in RULES}


@torch.no_grad()
def extract_features(model, dataset, indices, device, bs=64):
    """
    Flatten per-slot concept probabilities → [B, K*sum(C)].

    FIX-2: slots are sorted by predicted x-coordinate (left-to-right)
    rather than presence score alone. Spatial ordering is more stable
    across images because leftmost objects in a scene consistently map
    to the same feature-vector position, making the flattened feature
    interpretable to DT/BN/LR classifiers. Presence score is used as
    a secondary sort key (descending) to break ties for spatially
    overlapping slots.
    """
    model.eval()
    loader=DataLoader(Subset(dataset,indices),bs,shuffle=False,num_workers=16)
    feats=[]
    for imgs,*_ in loader:
        imgs=imgs.to(device)
        out=model(imgs)
        pres   = torch.sigmoid(out['pred_presence_logits'])  # [B, K]
        coords = out['pred_coords']                          # [B, K, 2]

        # FIX-2: sort by x-coordinate (dim 0 of coords), pres as tiebreaker
        # Combine: primary = x_coord (ascending), secondary = -pres (ascending → descending pres)
        sort_key = coords[:, :, 0] - pres * 1e-3            # [B, K]
        sord = sort_key.argsort(dim=-1)                      # [B, K]

        parts=[]
        for name in CLEVR_PARTITIONS:
            probs=F.softmax(out['pred_logits'][name],dim=-1)  # [B,K,C]
            probs=torch.gather(probs,1,
                  sord.unsqueeze(-1).expand_as(probs))
            parts.append(probs)
        sf=torch.cat(parts,dim=-1)                           # [B,K,sum(C)]
        sp=torch.gather(pres,1,sord).unsqueeze(-1)           # [B,K,1]
        sf=sf*sp                                              # weight empty slots
        B=sf.shape[0]
        feats.append(sf.view(B,-1).cpu().numpy())
    return np.vstack(feats)


def eval_reasoning(feats, rule_labels):
    n=len(feats); sp=int(n*.8)
    Xt,Xv=feats[:sp],feats[sp:]
    res={}
    for r,(y,_) in rule_labels.items():
        y=y[:n]; yt,yv=y[:sp],y[sp:]
        if len(np.unique(yt))<2 or len(np.unique(yv))<2:
            res[r]={'DT':0.,'BN':0.,'LR':0.}; continue
        dt=DecisionTreeClassifier(max_depth=5,random_state=42)
        bn=GaussianNB()
        lr=LogisticRegression(max_iter=500,random_state=42,C=1.)
        dt.fit(Xt,yt); bn.fit(Xt,yt); lr.fit(Xt,yt)
        res[r]={'DT':f1_score(yv,dt.predict(Xv),zero_division=0),
                'BN':f1_score(yv,bn.predict(Xv),zero_division=0),
                'LR':f1_score(yv,lr.predict(Xv),zero_division=0)}
    return res


# ──────────────────────────────────────────────────────────────────────────
# 9 · MAIN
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
    os.makedirs(args.output_dir,exist_ok=True)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'\n  [{MODEL_TAG}] device={device}  output={args.output_dir}')

    dataset=CLEVRDataset(args.clevr_img_dir,args.clevr_json)
    with open(args.clevr_json) as f: scenes=json.load(f)['scenes']
    N=len(dataset); print(f'  Dataset: {N} scenes')

    rule_labels=make_rule_labels(scenes,n=min(5000,N))
    fold_splits=_get_fold_splits(N,args.n_folds,args.seed)
    store=defaultdict(lambda:defaultdict(list))
    hists=defaultdict(lambda:defaultdict(list))

    for bb in args.backbone:
        print(f'\n{"="*65}\n  [{MODEL_TAG}] backbone={bb.upper()}'
              f'  protocol={args.protocol}\n{"="*65}')
        for fold,(tr_idx,va_idx) in enumerate(fold_splits):
            if bb == 'dino':
                _tmp = SlotFormerConceptModel(
                    MAX_OBJECTS, bb, args.hidden_dim,
                    args.n_tf, args.n_heads, CLEVR_PARTITIONS).to(device)
                # FIX-4: enc_out no longer passed to preextract_dino_features
                _dino_feats = preextract_dino_features(
                    dataset, _tmp.bb, _tmp.iproj,
                    device, batch_size=args.batch_size * 2)
                _cached = CachedFeatureDataset(dataset, _dino_feats)
                del _tmp
            else:
                _cached = dataset

            va_ds = Subset(_cached, va_idx.tolist())
            va_ld = DataLoader(va_ds, args.batch_size, shuffle=False, num_workers=16)
            tr_ds = Subset(_cached, tr_idx.tolist())
            tr_ld = DataLoader(tr_ds, args.batch_size, shuffle=True, num_workers=16)

            vis_ld = None
            if args.slot_vis:
                vis_va_ds = Subset(dataset, va_idx.tolist())
                vis_ld = DataLoader(vis_va_ds, batch_size=8,
                                    shuffle=False, num_workers=16)

            pretrained_state = None
            if args.protocol == 'two_stage':
                print(f'\n  ── STAGE 1: unsupervised pretrain '
                      f'[{bb}|fold{fold+1}] ({args.pretrain_epochs} epochs)')
                pre_model = SlotFormerConceptModel(
                    NUM_SLOTS, bb, args.hidden_dim,
                    args.n_tf, args.n_heads, CLEVR_PARTITIONS)
                pre_model, pre_hist = pretrain_unsupervised(
                    pre_model, tr_ld, va_ld, device,
                    num_epochs=args.pretrain_epochs, lr=args.lr,
                    grad_clip=args.grad_clip,
                    backbone_tag=bb, fold=fold+1,
                    plot_every=args.plot_every, save_every=args.save_every,
                    output_dir=args.output_dir)
                pretrained_state = {k: v.detach().cpu().clone()
                                    for k, v in pre_model.state_dict().items()}
                if args.slot_vis:
                    plot_slot_attention_maps(
                        pre_model, vis_ld, device, args.output_dir,
                        tag=f'STAGE1_{bb}|fold{fold+1}', n_images=4)
                del pre_model
                if torch.cuda.is_available(): torch.cuda.empty_cache()

            for sup in args.supervision:
                n_lab=max(1,int(len(tr_idx)*sup/100))
                sup_idx=set(tr_idx[np.random.choice(
                            len(tr_idx),n_lab,replace=False)].tolist())
                model=SlotFormerConceptModel(
                    NUM_SLOTS,bb,args.hidden_dim,
                    args.n_tf,args.n_heads,CLEVR_PARTITIONS)

                if args.protocol == 'two_stage':
                    model.load_state_dict(pretrained_state, strict=True)
                    model, hist = train_linear_probe(
                        model, tr_ld, va_ld, device, sup_idx,
                        num_epochs=args.epochs, lr=args.lr,
                        grad_clip=args.grad_clip,
                        backbone_tag=bb, fold=fold+1, sup_pct=sup,
                        plot_every=args.plot_every, save_every=args.save_every,
                        output_dir=args.output_dir)
                else:
                    model, hist = train_single_stage_scheduled(
                        model, tr_ld, va_ld, device, sup_idx,
                        num_epochs=args.epochs, lr=args.lr,
                        warmup_epochs=args.warmup_epochs,
                        grad_clip=args.grad_clip,
                        backbone_tag=bb, fold=fold+1, sup_pct=sup,
                        plot_every=args.plot_every, save_every=args.save_every,
                        output_dir=args.output_dir)

                hists[bb][sup].append(hist)
                cacc=eval_concept_accuracy(model,va_ld,device)
                macc=float(np.mean(list(cacc.values())))
                div =slot_diversity(model,va_ld,device)
                if args.slot_vis:
                    plot_slot_attention_maps(
                        model, vis_ld, device, args.output_dir,
                        tag=f'{bb}|sup{sup}pct|fold{fold+1}', n_images=4)
                feats=extract_features(model,dataset,
                                       rule_labels['R1'][1],device,args.batch_size)
                reas=eval_reasoning(feats,rule_labels)
                store[bb][sup].append({
                    'fold':fold+1,'sup':sup,'backbone':bb,
                    'concept_acc':cacc,'mean_concept_acc':macc,
                    'slot_diversity':div,'reasoning':reas})
                print(f'  [{MODEL_TAG}|{bb}|sup={sup:3d}%|fold{fold+1}]'
                      f'  acc={macc:.3f}'
                      f'  div={div:.3f}'
                      f'  R5_LR={reas["R5"]["LR"]:.3f}')

            pretrained_state = None
            print(f'\n  [checkpoint] {bb} fold={fold+1}')
            _checkpoint(store, hists, args)
            _plot_supervision_comparison(hists, args.output_dir, bb)

    _save(store,hists,args)


# ──────────────────────────────────────────────────────────────────────────
# 10 · SAVE / PLOT / UNIFIED
# ──────────────────────────────────────────────────────────────────────────
def _agg(store):
    rows=[]
    for bb,sd in store.items():
        for sup,fl in sd.items():
            accs=[f['mean_concept_acc'] for f in fl]
            divs=[f['slot_diversity'] for f in fl]
            row={'model':MODEL_TAG,'backbone':bb,'supervision':sup,
                 'mean_concept_acc':float(np.mean(accs)),
                 'std_concept_acc':float(np.std(accs)),
                 'slot_diversity':float(np.mean(divs))}
            for concept in ['size','shape','color','material']:
                vals = [f['concept_acc'].get(concept, 0.) for f in fl]
                row[f'acc_{concept}']     = float(np.mean(vals))
                row[f'acc_{concept}_std'] = float(np.std(vals))
            for r in RULES:
                for clf in ['DT','BN','LR']:
                    v=[f['reasoning'].get(r,{}).get(clf,0.) for f in fl]
                    row[f'{r}_{clf}']=float(np.mean(v))
                    row[f'{r}_{clf}_std']=float(np.std(v))
            rows.append(row)
    return pd.DataFrame(rows)


def _save_unified(df,output_dir):
    uni=os.path.normpath(os.path.join(output_dir,'..','baselines_metrics.csv'))
    if os.path.exists(uni):
        ex=pd.read_csv(uni); ex=ex[ex['model']!=MODEL_TAG]
        combined=pd.concat([ex,df],ignore_index=True)
    else:
        combined=df
    combined.to_csv(uni,index=False)
    print(f'  [unified metrics] {uni}')


def _serial(v):
    if isinstance(v,(np.floating,np.integer)): return float(v)
    if isinstance(v,dict): return {str(k):_serial(vv) for k,vv in v.items()}
    if isinstance(v,list): return [_serial(i) for i in v]
    return v


def _plot_live(history, outdir, tag, color='mediumseagreen'):
    if len(history) < 2: return
    os.makedirs(outdir, exist_ok=True)
    epochs     = [d['epoch']      for d in history]
    train_loss = [d['train_loss'] for d in history]
    mean_acc   = [d['val_acc']    for d in history]
    cpal = {'size':'tab:blue','shape':'tab:orange',
            'color':'tab:red','material':'tab:purple'}
    concept_series = {c: [d['val_per_concept'].get(c, 0.)
                           for d in history if 'val_per_concept' in d]
                      for c in cpal}
    ep_c = [d['epoch'] for d in history if 'val_per_concept' in d]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(epochs, train_loss, 'o-', color=color, lw=2, ms=4)
    ax1.set_xlabel('Epoch'); ax1.set_ylabel('Train Loss')
    ax1.set_title('Train Loss', fontweight='bold'); ax1.grid(True, alpha=0.3)
    ax2.plot(epochs, mean_acc, 'D-', color='black', lw=2.5, ms=5,
             label='mean', zorder=5)
    for cname, cc in cpal.items():
        vals = concept_series[cname]
        if vals: ax2.plot(ep_c, vals, 's--', color=cc, lw=1.8, ms=3, label=cname)
    ax2.set_xlabel('Epoch'); ax2.set_ylabel('Val Accuracy')
    ax2.set_title('Per-Concept Val Accuracy (Hungarian)', fontweight='bold')
    ax2.set_ylim(0, 1); ax2.legend(fontsize=9); ax2.grid(True, alpha=0.3)
    safe = tag.replace('|','_').replace('%','pct').replace(' ','_')
    fig.suptitle(f'{tag}  [epoch {epochs[-1]}]', fontsize=11, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f'live_{safe}.png'), dpi=130); plt.close()


def _dump_epoch_json(history, outdir, backbone_tag, sup_pct, fold):
    safe = f'{backbone_tag}_{sup_pct}pct_fold{fold}'
    path = os.path.join(outdir, f'slotformer_epoch_metrics_{safe}.json')
    records = []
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
    sns.set_style('whitegrid')
    for ax, cname in zip(axes, concepts):
        for sup in sorted(sup_dict.keys()):
            folds = sup_dict[sup]
            if not folds: continue
            ep_max = max(len(h) for h in folds)
            mat    = np.zeros((len(folds), ep_max))
            for fi, h in enumerate(folds):
                for ei, d in enumerate(h):
                    val = (d['val_acc'] if cname == 'mean'
                           else d.get('val_per_concept', {}).get(cname, 0.))
                    mat[fi, ei] = val
            mu = mat.mean(axis=0); sd = mat.std(axis=0)
            ep = np.arange(1, ep_max + 1); c = sup_palette.get(sup, 'gray')
            ax.plot(ep, mu, color=c, lw=2, label=f'sup={sup}%')
            ax.fill_between(ep, mu - sd, mu + sd, alpha=0.15, color=c)
        title = cname.capitalize() if cname != 'mean' else 'Mean (all)'
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_xlabel('Epoch'); ax.set_ylabel('Val Accuracy' if cname == 'size' else '')
        ax.set_ylim(0, 1); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    fig.suptitle(f'{MODEL_TAG}-{backbone_tag.upper()} — Concept Accuracy by Supervision Level',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    path = os.path.join(outdir,
                        f'slotformer_sup_comparison_{backbone_tag}{suffix}.png')
    plt.savefig(path, dpi=150); plt.close()
    print(f'  [sup-comparison] {os.path.basename(path)}')


@torch.no_grad()
def plot_slot_attention_maps(model, loader, device, outdir, tag, n_images=4):
    model.eval()
    imgs_batch, labels, coords, masks, _ = next(iter(loader))
    imgs_batch = imgs_batch[:n_images].to(device)
    out  = model(imgs_batch)
    pres = torch.sigmoid(out['pred_presence_logits'])
    K    = pres.shape[1]; B = imgs_batch.shape[0]
    is_rgb = (imgs_batch.dim() == 4 and imgs_batch.shape[1] == 3)
    if is_rgb:
        mean = torch.tensor([.5,.5,.5], device=device).view(1,3,1,1)
        std  = torch.tensor([.5,.5,.5], device=device).view(1,3,1,1)
        imgs_display = (imgs_batch * std + mean).clamp(0,1).cpu().permute(0,2,3,1).numpy()
    else:
        imgs_display = None
    top_k = min(5, K)
    top_slots = pres.argsort(dim=-1, descending=True)[:, :top_k]
    pred_logits = out['pred_logits']
    fig, axes = plt.subplots(B, top_k + 1, figsize=(3*(top_k+1), 3*B))
    if B == 1: axes = axes.reshape(1, -1)
    for bi in range(B):
        if imgs_display is not None: axes[bi,0].imshow(imgs_display[bi])
        else: axes[bi,0].text(0.5,0.5,'cached\nDINO\nfeatures',ha='center',va='center',
                               transform=axes[bi,0].transAxes,fontsize=9,color='gray')
        axes[bi,0].set_title('Input',fontsize=9); axes[bi,0].axis('off')
        for ki in range(top_k):
            si = top_slots[bi,ki].item(); p_s = pres[bi,si].item()
            concept_strs=[]
            for concept,(lo,hi) in CLEVR_OFF.items():
                if concept in pred_logits:
                    pred_cls=pred_logits[concept][bi,si].argmax().item()
                    cls_name=[k.split(':')[1] for k,v in CLEVR_CMAP.items() if v==lo+pred_cls]
                    if cls_name: concept_strs.append(f'{concept[0]}:{cls_name[0][:4]}')
            if imgs_display is not None: axes[bi,ki+1].imshow(imgs_display[bi])
            else: axes[bi,ki+1].text(0.5,0.5,'(no image)',ha='center',va='center',
                                      transform=axes[bi,ki+1].transAxes,fontsize=8,color='lightgray')
            axes[bi,ki+1].set_title(f'Slot {si}\np={p_s:.2f}\n'+' '.join(concept_strs[:2]),fontsize=7)
            axes[bi,ki+1].axis('off')
            color = 'green' if p_s > 0.5 else 'red'
            for spine in axes[bi,ki+1].spines.values():
                spine.set_edgecolor(color); spine.set_linewidth(2)
    safe=tag.replace('|','_').replace('%','pct').replace(' ','_')
    fig.suptitle(f'SlotFormer Slot Predictions — {tag}',fontsize=10,fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(outdir,f'slotformer_slots_{safe}.png'),dpi=130); plt.close()
    print(f'  [slot-vis] slotformer_slots_{safe}.png')


def _checkpoint(store, hists, args):
    try:
        df = _agg(store)
        df.to_csv(os.path.join(args.output_dir,'slotformer_results_partial.csv'),index=False)
        with open(os.path.join(args.output_dir,'slotformer_raw_partial.json'),'w') as f:
            json.dump(_serial(dict(store)),f,indent=2)
        _save_unified(df, args.output_dir)
        _plot(df, hists, args.output_dir, suffix='_partial')
        print(f'  [checkpoint] saved partial results to {args.output_dir}')
    except Exception as e:
        print(f'  [checkpoint] skipped: {e}')


def _save(store,hists,args):
    df=_agg(store)
    df.to_csv(os.path.join(args.output_dir,'slotformer_results.csv'),index=False)
    with open(os.path.join(args.output_dir,'slotformer_raw.json'),'w') as f:
        json.dump(_serial(dict(store)),f,indent=2)
    _save_unified(df,args.output_dir)
    print(f'\n{"="*65}\n  [{MODEL_TAG}] SUMMARY\n{"="*65}')
    print(df[['backbone','supervision','mean_concept_acc',
              'std_concept_acc','slot_diversity','R5_LR']].to_string(index=False))
    _plot(df,hists,args.output_dir)


def _plot_per_concept(df, outdir, model_tag, suffix=''):
    pal = sns.color_palette('tab10')
    fig, axes = plt.subplots(1, 4, figsize=(20, 5), sharey=True)
    for ax, concept in zip(axes, ['size','shape','color','material']):
        col_m = f'acc_{concept}'; col_s = f'acc_{concept}_std'
        for i, bb in enumerate(df['backbone'].unique()):
            sub = df[df['backbone']==bb].sort_values('supervision')
            if col_m not in sub.columns: continue
            ax.errorbar(sub['supervision'], sub[col_m],
                        yerr=sub[col_s] if col_s in sub.columns else None,
                        label=f'{model_tag}-{bb.upper()}',
                        color=pal[i], marker='o', lw=2, capsize=4)
        ax.set(title=concept.capitalize(), xlabel='Supervision (%)',
               ylabel='Accuracy' if concept=='size' else '', ylim=(0,1))
        ax.legend(fontsize=7); ax.grid(True, alpha=.3)
    fig.suptitle(f'{model_tag} — Per-Concept Accuracy (Hungarian eval)',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(outdir,
        f'{model_tag.lower()}_per_concept_acc{suffix}.png'), dpi=150); plt.close()


def _plot_all_reasoners(df, outdir, model_tag, suffix=''):
    pal = sns.color_palette('tab10')
    fig, axes = plt.subplots(len(RULES), 3, figsize=(15, 20), sharey=True, sharex=True)
    for ri, rule in enumerate(RULES):
        for ci, clf in enumerate(['DT','BN','LR']):
            ax = axes[ri][ci]; col = f'{rule}_{clf}'
            for i, bb in enumerate(df['backbone'].unique()):
                sub = df[df['backbone']==bb].sort_values('supervision')
                if col in sub.columns:
                    ax.plot(sub['supervision'], sub[col],
                            label=f'{model_tag}-{bb.upper()}',
                            color=pal[i], marker='o', lw=2)
            if ri == 0:             ax.set_title(clf, fontsize=11, fontweight='bold')
            if ci == 0:             ax.set_ylabel(f'{rule}\nF1', fontsize=10)
            if ri == len(RULES)-1:  ax.set_xlabel('Supervision (%)', fontsize=10)
            ax.set_ylim(0,1); ax.grid(True, alpha=.3)
            if ri==0 and ci==2: ax.legend(fontsize=7)
    fig.suptitle(f'{model_tag} — Full Reasoning Grid', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(outdir,
        f'{model_tag.lower()}_full_reasoning_grid{suffix}.png'), dpi=140); plt.close()


def _plot(df,hists,outdir,suffix=''):
    pal=sns.color_palette('tab10'); sns.set_style('whitegrid')
    bbs=df['backbone'].unique()
    fig,ax=plt.subplots(figsize=(8,5))
    for i,bb in enumerate(bbs):
        s=df[df['backbone']==bb].sort_values('supervision')
        ax.errorbar(s['supervision'],s['mean_concept_acc'],
                    yerr=s['std_concept_acc'],
                    label=f'{MODEL_TAG}-{bb.upper()}',
                    color=pal[i],marker='o',lw=2,capsize=4)
    ax.set(xlabel='Supervision (%)',ylabel='Mean Concept Accuracy',
           title=f'{MODEL_TAG} — Concept Accuracy vs Supervision',ylim=(0,1))
    ax.legend(); ax.grid(True,alpha=.3); plt.tight_layout()
    plt.savefig(os.path.join(outdir,f'slotformer_concept_acc{suffix}.png'),dpi=150); plt.close()

    for bb in hists:
        sups = sorted(hists[bb].keys())
        fig, axes = plt.subplots(2, len(sups), figsize=(5*len(sups), 8))
        if len(sups) == 1: axes = axes.reshape(2, 1)
        cpal = {'size':'tab:blue','shape':'tab:orange',
                'color':'tab:red','material':'tab:purple'}
        for si, sup in enumerate(sups):
            folds = hists[bb][sup]; ep = max(len(h) for h in folds)
            lmat = np.zeros((len(folds), ep))
            for fi, h in enumerate(folds): lmat[fi,:len(h)]=[d['train_loss'] for d in h]
            lmu=lmat.mean(0); lsd=lmat.std(0)
            axes[0][si].plot(np.arange(1,ep+1),lmu,color='mediumseagreen',lw=2)
            axes[0][si].fill_between(np.arange(1,ep+1),lmu-lsd,lmu+lsd,alpha=.2,color='mediumseagreen')
            axes[0][si].set(title=f'sup={sup}%',xlabel='Epoch',ylabel='Train Loss' if si==0 else '')
            axes[0][si].grid(True,alpha=.3)
            for cname,cc in cpal.items():
                vmat=np.zeros((len(folds),ep))
                for fi,h in enumerate(folds):
                    ev=[d['val_per_concept'].get(cname,0.) for d in h if 'val_per_concept' in d]
                    vmat[fi,:len(ev)]=ev
                axes[1][si].plot(np.arange(1,ep+1),vmat.mean(0),color=cc,lw=1.8,label=cname)
            axes[1][si].set(xlabel='Epoch',ylabel='Val Acc' if si==0 else '',ylim=(0,1))
            axes[1][si].legend(fontsize=7); axes[1][si].grid(True,alpha=.3)
        fig.suptitle(f'{MODEL_TAG}-{bb.upper()} — Training Curves',fontsize=12,fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(outdir,f'slotformer_{bb}_train_curves{suffix}.png'),dpi=130); plt.close()

    _plot_per_concept(df, outdir, MODEL_TAG, suffix)
    _plot_all_reasoners(df, outdir, MODEL_TAG, suffix)
    print(f'  [plots] saved to {outdir}')


# ──────────────────────────────────────────────────────────────────────────
# 11 · CLI
# ──────────────────────────────────────────────────────────────────────────
def parse_args():
    p=argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--clevr_img_dir',required=True)
    p.add_argument('--clevr_json',   required=True)
    p.add_argument('--supervision',  type=int,  nargs='+',default=SUP_LEVELS)
    p.add_argument('--backbone',     type=str,  nargs='+',default=['cnn','resnet','dino'],
                   choices=['cnn','resnet','dino'])
    p.add_argument('--hidden_dim',   type=int,  default=HIDDEN_DIM)
    p.add_argument('--n_tf',         type=int,  default=2)
    p.add_argument('--n_heads',      type=int,  default=4)
    p.add_argument('--epochs',       type=int,  default=50)
    p.add_argument('--lr',           type=float,default=4e-4)
    p.add_argument('--batch_size',   type=int,  default=64)
    p.add_argument('--n_folds',      type=int,  default=5)
    p.add_argument('--seed',         type=int,  default=42)
    p.add_argument('--protocol',     type=str,  default='two_stage',
                   choices=['two_stage','single_stage'])
    p.add_argument('--pretrain_epochs', type=int, default=40)
    p.add_argument('--warmup_epochs',   type=int, default=10)
    p.add_argument('--grad_clip',       type=float, default=5.0)
    p.add_argument('--plot_every',  type=int,  default=5)
    p.add_argument('--save_every',  type=int,  default=5,
                   help='Save model checkpoint every N epochs (FIX-3)')
    p.add_argument('--output_dir',   type=str,  default='./slotformer_results')
    p.add_argument('--slot_vis',      action='store_true')
    return p.parse_args()

if __name__=='__main__':
    run(parse_args())