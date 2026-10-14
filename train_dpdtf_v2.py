#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ICVDD-5 DP-DTF  —  v2, revised for the IJIES reviews (Paper ID 20266609)
=========================================================================

What changed from train_dpdtf.py (v1) and which review comment it answers
--------------------------------------------------------------------------
R1-2  Checkpoint selection no longer uses the scored folds. Every outer fold is
      split again (inner, group-aware) and early stopping / checkpoint choice
      uses ONLY the inner validation part. Outer folds are used once, for
      scoring. All hyper-parameters are pre-specified in CFG (copied unchanged
      from v1) and are never tuned on outer folds.
R1-3  Template-disjoint grouped CV (StratifiedGroupKFold). Identical or
      near-identical descriptions (TF-IDF cosine >= 0.90 within a class) form
      one group and can never be on both sides of a split. An optional
      `group` column in metadata.csv (plant / plot / session / site) is merged
      into the same groups. Masking v2 also hides "healthy"/"disease-free".
R2-1  ALL component ablations (cross-only, no-gate, no-router, single paths,
      full) are trained on the SAME outer folds as the main baselines, with
      R repeats, so paired differences and uncertainty can be reported.
R1-5  Statistics: corrected resampled t-test (Nadeau & Bengio 2003) on the
      R x K paired fold differences, paired bootstrap 95% CI of the pooled
      difference, exact two-sided McNemar, two-sided Wilcoxon with the method
      written to the table, Holm correction. Nothing is one-sided.
R2-5  Modality-dropout variants (*_md): during training the description of
      30% of samples is replaced by an empty description, so the model learns
      to fall back on the image. A pre-specified fallback rule and an
      abstention rule are evaluated. Perturbations are defined exactly (see
      PERTURBATIONS) and applied AFTER resizing to 224 px (in v1 a 2-px blur
      on a full-resolution phone photo had no visible effect).
      End-to-end timing includes image decoding, resizing, tokenisation,
      warm-up and CUDA synchronisation; batch 1 and 16; GPU and CPU.
R2-2  CLIP ViT-B/32 baselines on the SAME outer folds: zero-shot and linear
      probes (image, image+text) with C chosen by inner grouped CV.
R2-3  Per-class table for all 21 classes with Wilson 95% CI on recall.
R1-1  Severity from softmax confidence is removed. Confidence is reported as
      calibration only (ECE, Brier, reliability diagram).
R1-7  Everything needed for reproduction is written to OUT_DIR: masked
      metadata, groups, fold indices, config, per-sample predictions for every
      model and condition, histories, checkpoints of repeat 0.

Engineering note: the EfficientNet-B0 and DistilBERT backbones are frozen (as in
v1), so their token outputs are computed once and cached. Training-time image
augmentation is preserved by caching AUG_VIEWS randomly augmented views per
image and sampling one view per epoch. This makes the 12-variant x 3-repeat x
5-fold protocol run in roughly an hour instead of days. The fusion head is
architecturally identical to v1 (same projections, cross-attention, gates,
routers, modality gate and classifier).

Stages (run in this order; each stage reuses the previous stage's outputs)
---------------------------------------------------------------------------
    python train_dpdtf_v2.py --stage features   # cache backbone tokens (~10-20 min)
    python train_dpdtf_v2.py --stage cv         # nested grouped CV, all variants
    python train_dpdtf_v2.py --stage clip       # CLIP baselines (optional)
    python train_dpdtf_v2.py --stage stats      # all tables + figures
    python train_dpdtf_v2.py --stage timing     # end-to-end latency
    python train_dpdtf_v2.py --stage explain    # Grad-CAM + gate figures
    python train_dpdtf_v2.py --stage all        # everything above

Paperspace:  nohup python -u train_dpdtf_v2.py --stage all > train_v2.log 2>&1 &
Original protocol, for the transparency table only:
             python train_dpdtf_v2.py --stage all --grouping none --out <other dir>
"""

import os
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('MPLBACKEND', 'Agg')

import argparse, copy, gc, json, math, random, re, sys, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter

import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import label_binarize
from scipy import stats as sps

warnings.filterwarnings('ignore')

# =============================================================================
# 0. Configuration — PRE-SPECIFIED. Values for the model and optimiser are the
#    same as in the submitted manuscript; they were not tuned on outer folds.
# =============================================================================
CFG = {
    'seed': 42,
    'img_size': 224,
    'batch_size': 16,
    'epochs': 40,
    'patience': 8,
    'lr': 5e-5,
    'weight_decay': 1e-4,
    'embed_dim': 128,
    'heads': 4,
    'dropout': 0.20,
    'max_text_len': 64,
    'route_keep_ratio': 0.60,
    'label_smoothing': 0.05,
    # ---- evaluation protocol (new) ----
    'outer_folds': 5,
    'inner_val_folds': 5,         # inner split = 1/5 of the outer-training part
    'repeats': 3,                 # outer CV repeated with seeds 42, 43, 44
    'grouping': 'template',       # 'template' (main) | 'none' (original protocol)
    'near_dup_cosine': 0.90,
    'text_column': 'text_masked_v2',
    'aug_views': 8,               # cached augmented views per image
    # ---- modality-reliability (new) ----
    'text_dropout_p': 0.30,       # *_md variants only
    'fallback_tau': 0.50,         # pre-specified, not tuned
    'bootstrap': 5000,
    'image_encoder': 'efficientnet_b0 (torchvision, ImageNet-1k DEFAULT weights)',
    'text_encoder': 'distilbert-base-uncased',
    'clip_model': 'openai/clip-vit-base-patch32',
}

VARIANTS = {
    # name                 (mode,           modality-dropout)
    'A1_Image_Only':       ('image_only',    False),
    'A2_Text_Only':        ('text_only',     False),
    'A3_Concat':           ('concat',        False),
    'A4_CrossAttn_Only':   ('cross_only',    False),
    'A5_No_Gate':          ('no_gate',       False),
    'A6_No_Router':        ('no_router',     False),
    'A7_Single_ImagePath': ('single_v_path', False),
    'A8_Single_TextPath':  ('single_t_path', False),
    'A9_Full_DPDTF':       ('full',          False),
    'B3_Concat_MD':        ('concat',        True),
    'B4_CrossAttn_MD':     ('cross_only',    True),
    'B9_Full_DPDTF_MD':    ('full',          True),
}
REFERENCES = ['A9_Full_DPDTF', 'B9_Full_DPDTF_MD']   # paired tests are run against these

PERTURBATIONS = {
    # applied to the 224x224 image
    'blur':        'Gaussian blur, radius 2 px',
    'motion_blur': 'horizontal box motion blur, 9 px',
    'dark':        'brightness x 0.55',
    'bright':      'brightness x 1.55',
    'occlusion':   'black square over the central 30% x 30% (9% of area)',
    # applied to the masked description
    'missing_text':   'empty description',
    'partial_text':   'first 50% of words kept',
    'token_drop':     'each word dropped independently with p = 0.30 (seed = 42 + sample_id)',
    'incorrect_text': 'description of a random sample of a DIFFERENT class from the same held-out fold',
}
IMAGE_CONDS = ['clean', 'blur', 'motion_blur', 'dark', 'bright', 'occlusion']
TEXT_CONDS = ['missing_text', 'partial_text', 'token_drop', 'incorrect_text']

SMOKE = os.environ.get('DPDTF_SMOKE') == '1'   # offline CPU test with random weights
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def log(*a):
    print(time.strftime('[%H:%M:%S]'), *a, flush=True)


# =============================================================================
# 1. Paths
# =============================================================================
def resolve_paths(args):
    cands = [Path(p) for p in ['/notebooks/storage/icvdd5_mm_rag', '/storage/icvdd5_mm_rag',
                               '/notebooks/storage/brinjal_mm_rag', '/storage/brinjal_mm_rag']]
    proj = Path(args.project_dir) if args.project_dir else next(
        (p for p in cands if (p / 'data' / 'metadata.csv').exists()), cands[2])
    csv = Path(args.csv) if args.csv else proj / 'data' / 'metadata.csv'
    out = Path(args.out) if args.out else proj / ('outputs_v2_' + CFG['grouping'])
    for d in [out, out / 'cache', out / 'oof', out / 'heads', out / 'figures', out / 'tables']:
        d.mkdir(parents=True, exist_ok=True)
    return proj, csv, out


# =============================================================================
# 2. Metadata, masking and groups   (R1-3)
# =============================================================================
GENERIC_V1 = {'brinjal', 'eggplant', 'cabbage', 'chilli', 'chili', 'okra', 'tomato',
              'leaf', 'plant', 'disease', 'healthy'}
EXTRA_V2 = ['disease-free', 'disease free', 'healthy', 'caterpillar', 'caterpillars',
            'deficiency', 'potassium', 'virus', 'viral', 'fungal infection']


def norm(s):
    return re.sub(r'[^a-z0-9]+', ' ', str(s).lower()).strip()


def _masker(terms):
    pats = [re.compile(rf'\b{re.escape(t)}\b', re.I) for t in sorted(terms, key=len, reverse=True)]

    def f(t):
        t = str(t)
        for p in pats:
            t = p.sub('[MASK]', t)
        return t
    return f


def template_groups(texts, y, thr):
    parent = list(range(len(texts)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a

    def union(a, b):
        a, b = find(a), find(b)
        if a != b: parent[b] = a
    keys = [norm(t.replace('[MASK]', ' ')) for t in texts]
    first = {}
    for i, k in enumerate(keys):
        if k in first: union(first[k], i)
        else: first[k] = i
    X = TfidfVectorizer(ngram_range=(1, 2)).fit_transform(keys)
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        S = np.triu(cosine_similarity(X[idx]), 1)
        for a, b in zip(*np.where(S >= thr)):
            union(idx[a], idx[b])
    return np.array([find(i) for i in range(len(texts))])


def load_metadata(csv_path, out_dir, proj):
    raw = pd.read_csv(csv_path)
    raw = raw.rename(columns={'image_name': 'image_path', 'text_description': 'text', 'disease_label': 'label'})
    df = raw.dropna(subset=['image_path', 'text', 'label']).reset_index(drop=True)
    df['sample_id'] = np.arange(len(df))

    roots = [proj / 'data' / 'images', Path('/notebooks/storage/icvdd5_mm_rag/data/images'),
             Path('/storage/icvdd5_mm_rag/data/images'), Path('/notebooks/storage/brinjal_mm_rag/data/images'),
             Path('/storage/brinjal_mm_rag/data/images'), Path(csv_path).parent / 'images']
    files = {}
    for r in roots:
        if r.exists():
            for p in r.rglob('*'):
                if p.suffix.lower() in {'.jpg', '.jpeg', '.png'}:
                    files.setdefault(p.name.lower(), str(p))

    def res(x):
        p = Path(str(x).replace('\\', '/'))
        if p.exists(): return str(p)
        s = str(p)
        for q in ([Path('/notebooks') / s.lstrip('/')] if s.startswith('/storage/') else []) + \
                 ([Path('/' + s[len('/notebooks/'):])] if s.startswith('/notebooks/storage/') else []):
            if q.exists(): return str(q)
        return files.get(p.name.lower())
    df['resolved_path'] = df.image_path.map(res)
    miss = df.resolved_path.isna().sum()
    if miss:
        print(df[df.resolved_path.isna()][['image_path', 'label']].head(20))
        raise FileNotFoundError(f'{miss} images could not be resolved.')

    labels = sorted(df.label.unique())
    if 'label_id' in df.columns and df[['label', 'label_id']].drop_duplicates().shape[0] == len(labels):
        lab2id = {r.label: int(r.label_id) for r in df[['label', 'label_id']].drop_duplicates().itertuples()}
        if sorted(lab2id.values()) != list(range(len(labels))):
            lab2id = {l: i for i, l in enumerate(labels)}
    else:
        lab2id = {l: i for i, l in enumerate(labels)}
    df['y'] = df.label.map(lab2id).astype(int)
    class_names = [l for l, _ in sorted(lab2id.items(), key=lambda kv: kv[1])]

    t1 = {w for l in labels for w in norm(l).split() if len(w) >= 4 and w not in GENERIC_V1}
    df['text_masked_v1'] = df.text.map(_masker(t1))
    df['text_masked_v2'] = df.text.map(_masker(t1 | set(EXTRA_V2)))

    g = template_groups(df[CFG['text_column']].tolist(), df.y.values, CFG['near_dup_cosine'])
    if 'group' in df.columns:            # optional plant / plot / session / site id from the authors
        g2 = pd.factorize(df['group'].astype(str))[0]
        # merge: two samples share a group if they share a template OR a plant/session id
        parent = {}

        def find(a):
            parent.setdefault(a, a)
            while parent[a] != a:
                parent[a] = parent[parent[a]]; a = parent[a]
            return a
        for i in range(len(df)):
            a, b = find(('t', g[i])), find(('g', g2[i]))
            if a != b: parent[b] = a
        g = pd.factorize([find(('t', x)) for x in g])[0]
    df['group'] = pd.factorize(g)[0]
    df[['sample_id', 'resolved_path', 'label', 'y', 'group', 'text', 'text_masked_v1', 'text_masked_v2']].to_csv(
        out_dir / 'metadata_v2_masked_grouped.csv', index=False)
    return df, class_names


def make_outer_splits(df, repeat_seed):
    y, g = df.y.values, df.group.values
    if CFG['grouping'] == 'none':
        return list(StratifiedKFold(CFG['outer_folds'], shuffle=True, random_state=repeat_seed).split(df, y))
    return list(StratifiedGroupKFold(CFG['outer_folds'], shuffle=True, random_state=repeat_seed).split(df, y, g))


def make_inner_split(df, tr_idx, repeat_seed):
    """Group-aware inner split of the OUTER-TRAINING part only (R1-2)."""
    y, g = df.y.values[tr_idx], df.group.values[tr_idx]
    if CFG['grouping'] == 'none':
        sp = StratifiedKFold(CFG['inner_val_folds'], shuffle=True, random_state=repeat_seed + 1000)
        a, b = next(sp.split(tr_idx, y))
    else:
        sp = StratifiedGroupKFold(CFG['inner_val_folds'], shuffle=True, random_state=repeat_seed + 1000)
        a, b = next(sp.split(tr_idx, y, g))
    return tr_idx[a], tr_idx[b]


# =============================================================================
# 3. Perturbations (exact definitions in PERTURBATIONS)
# =============================================================================
def corrupt_image(img, mode):
    if mode == 'clean': return img
    if mode == 'blur': return img.filter(ImageFilter.GaussianBlur(2.0))
    if mode == 'dark': return ImageEnhance.Brightness(img).enhance(.55)
    if mode == 'bright': return ImageEnhance.Brightness(img).enhance(1.55)
    if mode == 'occlusion':
        a = np.array(img).copy(); h, w, _ = a.shape
        a[int(.35 * h):int(.65 * h), int(.35 * w):int(.65 * w)] = 0
        return Image.fromarray(a)
    if mode == 'motion_blur':
        a = np.asarray(img, dtype=np.float32)
        a = np.pad(a, ((0, 0), (4, 4), (0, 0)), mode='edge')
        out = sum(a[:, k:k + img.size[0]] for k in range(9)) / 9
        return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
    raise ValueError(mode)


def corrupt_text(text, mode, sid):
    toks = str(text).split()
    if mode == 'missing_text': return ''
    if mode == 'partial_text': return ' '.join(toks[:max(1, len(toks) // 2)])
    if mode == 'token_drop':
        rng = random.Random(CFG['seed'] + int(sid))
        return ' '.join(t for t in toks if rng.random() > .30)
    raise ValueError(mode)


# =============================================================================
# 4. Backbones and feature cache
# =============================================================================
def build_backbones():
    import torchvision
    from transformers import AutoModel, AutoTokenizer
    if SMOKE:
        from transformers import DistilBertConfig, DistilBertModel, BertTokenizerFast
        # random-init EfficientNet outputs ~1e-13 (vanishing); a 32x32-stride conv keeps the
        # same [B,1280,7,7] interface so the offline smoke test can check that learning happens.
        effnet = nn.Sequential(nn.Conv2d(3, 1280, 32, stride=32), nn.SiLU())
        bert = DistilBertModel(DistilBertConfig(n_layers=1, dim=768, hidden_dim=256, n_heads=4))
        tok = BertTokenizerFast(vocab_file=os.environ['DPDTF_SMOKE_VOCAB'], do_lower_case=True)
    else:
        effnet = torchvision.models.efficientnet_b0(weights='DEFAULT').features
        bert = AutoModel.from_pretrained('distilbert-base-uncased')
        tok = AutoTokenizer.from_pretrained('distilbert-base-uncased')
    for p in list(effnet.parameters()) + list(bert.parameters()):
        p.requires_grad = False
    return effnet.eval().to(DEVICE), bert.eval().to(DEVICE), tok


def image_tf(train):
    from torchvision import transforms as T
    norm_ = [T.ToTensor(), T.Normalize([.485, .456, .406], [.229, .224, .225])]
    if train:   # identical to v1 train_tfms (images are already 224x224)
        return T.Compose([T.RandomHorizontalFlip(), T.RandomRotation(15),
                          T.ColorJitter(brightness=.2, contrast=.2, saturation=.2)] + norm_)
    return T.Compose(norm_)


def load_resized(paths, size):
    out = []
    for i, p in enumerate(paths):
        out.append(Image.open(p).convert('RGB').resize((size, size), Image.BILINEAR))
        if (i + 1) % 200 == 0: log(f'  decoded {i + 1}/{len(paths)} images')
    return out


@torch.no_grad()
def encode_images(effnet, pil_list, tf, bs=32):
    feats = []
    for i in range(0, len(pil_list), bs):
        x = torch.stack([tf(im) for im in pil_list[i:i + bs]]).to(DEVICE)
        with torch.autocast(device_type=DEVICE.type, enabled=DEVICE.type == 'cuda'):
            z = effnet(x)
        feats.append(z.flatten(2).transpose(1, 2).half().cpu())
    return torch.cat(feats)                    # [N, 49, 1280]


@torch.no_grad()
def encode_texts(bert, tok, texts, bs=64):
    H, M = [], []
    for i in range(0, len(texts), bs):
        enc = tok(list(texts[i:i + bs]), padding='max_length', truncation=True,
                  max_length=CFG['max_text_len'], return_tensors='pt')
        with torch.autocast(device_type=DEVICE.type, enabled=DEVICE.type == 'cuda'):
            h = bert(input_ids=enc['input_ids'].to(DEVICE),
                     attention_mask=enc['attention_mask'].to(DEVICE)).last_hidden_state
        H.append(h.half().cpu()); M.append(enc['attention_mask'].bool())
    return torch.cat(H), torch.cat(M)          # [N, L, 768], [N, L]


def stage_features(df, out):
    cache = out / 'cache' / 'features.pt'
    if cache.exists():
        log('Feature cache exists:', cache); return
    t0 = time.time()
    effnet, bert, tok = build_backbones()
    log('Decoding and resizing', len(df), 'images to', CFG['img_size'])
    imgs = load_resized(df.resolved_path.tolist(), CFG['img_size'])
    C = {'img': {}, 'txt': {}}
    tf_val = image_tf(False)
    for cond in IMAGE_CONDS:
        log('image tokens:', cond)
        C['img'][cond] = encode_images(effnet, [corrupt_image(im, cond) for im in imgs], tf_val)
    tf_tr = image_tf(True)
    views = []
    for v in range(CFG['aug_views']):
        seed_everything(CFG['seed'] * 100 + v)
        log(f'augmented view {v + 1}/{CFG["aug_views"]}')
        views.append(encode_images(effnet, imgs, tf_tr))
    C['img']['train_views'] = torch.stack(views)          # [V, N, 49, 1280]
    texts = df[CFG['text_column']].tolist()
    log('text tokens: clean')
    C['txt']['clean'] = encode_texts(bert, tok, texts)
    for cond in ['partial_text', 'token_drop']:
        log('text tokens:', cond)
        C['txt'][cond] = encode_texts(bert, tok, [corrupt_text(t, cond, s) for t, s in zip(texts, df.sample_id)])
    C['txt']['missing_text'] = encode_texts(bert, tok, [''])            # one row, broadcast
    torch.save(C, cache)
    log(f'Saved feature cache ({time.time() - t0:.0f}s):', cache)


# =============================================================================
# 5. DP-DTF fusion head (architecture identical to v1 ReviewerDPDTF, with the
#    frozen encoders factored out; proj/norm layers are the v1 projections)
# =============================================================================
class BidirectionalCrossAttention(nn.Module):
    def __init__(self, d, h, p):
        super().__init__()
        self.v_from_t = nn.MultiheadAttention(d, h, dropout=p, batch_first=True)
        self.t_from_v = nn.MultiheadAttention(d, h, dropout=p, batch_first=True)
        self.nv, self.nt = nn.LayerNorm(d), nn.LayerNorm(d)

    def forward(self, V, T, tmask):
        Cv, A_vt = self.v_from_t(V, T, T, key_padding_mask=~tmask, need_weights=True,
                                 average_attn_weights=True)
        Ct, A_tv = self.t_from_v(T, V, V, need_weights=True, average_attn_weights=True)
        return self.nv(Cv), self.nt(Ct), A_vt, A_tv


class DynamicResidualGate(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.g, self.norm = nn.Linear(2 * d, d), nn.LayerNorm(d)

    def forward(self, own, cross):
        gate = torch.sigmoid(self.g(torch.cat([own, cross], -1)))
        return self.norm(own + gate * cross), gate


def masked_mean(T, m):
    w = m.float().unsqueeze(-1)
    return (T * w).sum(1) / w.sum(1).clamp_min(1.)


class CrossConditionedRouter(nn.Module):
    def __init__(self, d, keep):
        super().__init__()
        self.keep = keep
        self.score = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, tokens, ctx, valid=None):
        B, N, D = tokens.shape
        s = self.score(torch.cat([tokens, ctx.unsqueeze(1).expand(-1, N, -1)], -1)).squeeze(-1)
        if valid is not None:
            s = s.masked_fill(~valid, torch.finfo(s.dtype).min)
        k = max(1, min(N, int(math.ceil(N * self.keep))))
        val, idx = s.topk(k, dim=1)
        sel = tokens.gather(1, idx.unsqueeze(-1).expand(-1, -1, D))
        return (sel * torch.softmax(val, 1).unsqueeze(-1)).sum(1), s, idx


class DPDTFHead(nn.Module):
    def __init__(self, num_classes, mode='full'):
        super().__init__()
        d, p = CFG['embed_dim'], CFG['dropout']
        self.mode = mode
        self.v_proj, self.v_norm = nn.Linear(1280, d), nn.LayerNorm(d)
        self.t_proj, self.t_norm = nn.Linear(768, d), nn.LayerNorm(d)
        self.cross = BidirectionalCrossAttention(d, CFG['heads'], p)
        self.gv, self.gt = DynamicResidualGate(d), DynamicResidualGate(d)
        self.rv = CrossConditionedRouter(d, CFG['route_keep_ratio'])
        self.rt = CrossConditionedRouter(d, CFG['route_keep_ratio'])
        self.single = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(p), nn.Linear(d, num_classes))
        self.concat = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(p), nn.Linear(d, num_classes))
        self.modality_gate = nn.Sequential(nn.Linear(2 * d, 2), nn.Softmax(-1))
        self.full_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(p), nn.Linear(d, num_classes))

    def forward(self, Vraw, Traw, tmask, return_aux=False):
        V = self.v_norm(self.v_proj(Vraw))
        T = self.t_norm(self.t_proj(Traw))
        vp, tp = V.mean(1), masked_mean(T, tmask)
        aux, m = {}, self.mode
        if m == 'image_only': logits = self.single(vp)
        elif m == 'text_only': logits = self.single(tp)
        elif m == 'concat': logits = self.concat(torch.cat([vp, tp], -1))
        else:
            Cv, Ct, A_vt, A_tv = self.cross(V, T, tmask)
            aux.update(A_vt=A_vt, A_tv=A_tv)
            if m == 'cross_only':
                logits = self.concat(torch.cat([Cv.mean(1), masked_mean(Ct, tmask)], -1))
            else:
                if m == 'no_gate':
                    Vf, Tf = V + Cv, T + Ct
                else:
                    Vf, Gv = self.gv(V, Cv); Tf, Gt = self.gt(T, Ct)
                    aux.update(Gv=Gv, Gt=Gt)
                if m == 'no_router':
                    vr, tr = Vf.mean(1), masked_mean(Tf, tmask)
                else:
                    vr, _, _ = self.rv(Vf, masked_mean(Tf, tmask))
                    tr, _, _ = self.rt(Tf, Vf.mean(1), tmask)
                if m == 'single_v_path': logits = self.single(vr)
                elif m == 'single_t_path': logits = self.single(tr)
                else:
                    a = self.modality_gate(torch.cat([vr, tr], -1))
                    aux['modality_gate'] = a
                    logits = self.full_head(a[:, :1] * vr + a[:, 1:] * tr)
        return (logits, aux) if return_aux else logits


# =============================================================================
# 6. Batching from the cache
# =============================================================================
class Bank:
    """Holds cached tokens on the training device and assembles batches."""

    def __init__(self, C):
        dev = DEVICE
        self.img = {k: v.to(dev) for k, v in C['img'].items()}
        self.txt = {k: (h.to(dev), m.to(dev)) for k, (h, m) in C['txt'].items()}

    def text(self, cond, idx):
        h, m = self.txt['missing_text' if cond == 'missing_text' else cond]
        if cond == 'missing_text':
            h, m = h.expand(len(idx), -1, -1), m.expand(len(idx), -1)
        else:
            h, m = h[idx], m[idx]
        L = int(m.sum(1).max().clamp_min(1))     # dynamic padding exactly as in v1
        return h[:, :L].float(), m[:, :L]

    def batch(self, idx, img_cond='clean', txt_cond='clean', train=False, text_drop_p=0.0, swap=None):
        idx_t = torch.as_tensor(idx, device=DEVICE)
        if train:
            view = torch.randint(0, self.img['train_views'].shape[0], (len(idx),), device=DEVICE)
            V = self.img['train_views'][view, idx_t].float()
        else:
            V = self.img[img_cond][idx_t].float()
        if txt_cond == 'incorrect_text':
            T, M = self.text('clean', torch.as_tensor(swap, device=DEVICE))
        else:
            T, M = self.text(txt_cond, idx_t)
        if text_drop_p > 0:
            drop = torch.rand(len(idx), device=DEVICE) < text_drop_p
            if drop.any():
                Te, Me = self.text('missing_text', idx_t)
                L = max(T.shape[1], Te.shape[1])
                T = F.pad(T, (0, 0, 0, L - T.shape[1])); M = F.pad(M.long(), (0, L - M.shape[1])).bool()
                Te = F.pad(Te, (0, 0, 0, L - Te.shape[1])); Me = F.pad(Me.long(), (0, L - Me.shape[1])).bool()
                T = torch.where(drop[:, None, None], Te, T); M = torch.where(drop[:, None], Me, M)
        return V, T, M


def metrics(y, p, prob=None, C=None):
    out = {'accuracy': accuracy_score(y, p),
           'macro_f1': f1_score(y, p, average='macro', zero_division=0),
           'weighted_f1': f1_score(y, p, average='weighted', zero_division=0)}
    mp, mr, _, _ = precision_recall_fscore_support(y, p, average='macro', zero_division=0)
    out.update(macro_precision=mp, macro_recall=mr)
    if prob is not None:
        try:
            present = np.unique(y)
            out['macro_auc_ovr'] = roc_auc_score(label_binarize(y, classes=np.arange(C))[:, present],
                                                 prob[:, present], average='macro')
        except Exception:
            out['macro_auc_ovr'] = np.nan
    return out


@torch.no_grad()
def predict(model, bank, idx, img_cond='clean', txt_cond='clean', swap=None, bs=128):
    model.eval()
    P, A = [], []
    for i in range(0, len(idx), bs):
        sw = None if swap is None else swap[i:i + bs]
        V, T, M = bank.batch(idx[i:i + bs], img_cond, txt_cond, swap=sw)
        logits, aux = model(V, T, M, return_aux=True)
        P.append(logits.softmax(1).cpu())
        A.append(aux['modality_gate'].cpu() if 'modality_gate' in aux else torch.full((len(V), 2), np.nan))
    return torch.cat(P).numpy(), torch.cat(A).numpy()


def fit(variant, bank, y_all, tr_idx, iv_idx, C, seed):
    mode, md = VARIANTS[variant]
    seed_everything(seed)
    model = DPDTFHead(C, mode).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG['lr'], weight_decay=CFG['weight_decay'])
    crit = nn.CrossEntropyLoss(label_smoothing=CFG['label_smoothing'])
    y_t = torch.as_tensor(y_all, device=DEVICE)
    best, best_state, bad, hist = -1, None, 0, []
    rng = np.random.default_rng(seed)
    for ep in range(1, CFG['epochs'] + 1):
        model.train()
        order = rng.permutation(tr_idx)
        losses = []
        for i in range(0, len(order), CFG['batch_size']):
            b = order[i:i + CFG['batch_size']]
            V, T, M = bank.batch(b, train=True, text_drop_p=CFG['text_dropout_p'] if md else 0.0)
            loss = crit(model(V, T, M), y_t[torch.as_tensor(b, device=DEVICE)])
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            losses.append(loss.item())
        prob, _ = predict(model, bank, iv_idx)                       # INNER validation only
        f1 = f1_score(y_all[iv_idx], prob.argmax(1), average='macro', zero_division=0)
        hist.append({'epoch': ep, 'train_loss': float(np.mean(losses)), 'inner_val_macro_f1': f1,
                     'inner_val_accuracy': accuracy_score(y_all[iv_idx], prob.argmax(1))})
        if f1 > best + 1e-6:
            best, bad, best_state = f1, 0, copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= CFG['patience']: break
    model.load_state_dict(best_state)
    return model, pd.DataFrame(hist)


def incorrect_text_swap(y, te_idx, seed):
    """For every held-out sample pick a description of a different class from the same fold."""
    rng = np.random.default_rng(seed)
    yt = y[te_idx]
    sw = np.empty(len(te_idx), dtype=int)
    for j, c in enumerate(yt):
        pool = te_idx[yt != c]
        sw[j] = rng.choice(pool) if len(pool) else te_idx[j]
    return sw


# =============================================================================
# 7. Stage: nested grouped CV for every variant
# =============================================================================
def stage_cv(df, out, class_names, only=None):
    C_ = len(class_names)
    bank = Bank(torch.load(out / 'cache' / 'features.pt', map_location='cpu'))
    y = df.y.values
    conds = [('clean', 'clean')] + [(c, 'clean') for c in IMAGE_CONDS[1:]] + [('clean', t) for t in TEXT_CONDS]
    variants = only or list(VARIANTS)
    fold_rows, split_rows = [], []
    for r in range(CFG['repeats']):
        rseed = CFG['seed'] + r
        outer = make_outer_splits(df, rseed)
        for k, (tr, te) in enumerate(outer, 1):
            itr, iv = make_inner_split(df, tr, rseed)
            for i in te: split_rows.append({'repeat': r, 'fold': k, 'sample_id': int(df.sample_id[i]), 'role': 'outer_test'})
            for i in iv: split_rows.append({'repeat': r, 'fold': k, 'sample_id': int(df.sample_id[i]), 'role': 'inner_val'})
            # group-disjointness check (R1-3): fails loudly if a template crosses the split
            if CFG['grouping'] != 'none':
                assert not set(df.group.values[tr]) & set(df.group.values[te]), 'group leakage outer'
                assert not set(df.group.values[itr]) & set(df.group.values[iv]), 'group leakage inner'
    pd.DataFrame(split_rows).to_csv(out / 'cv_splits_outer_test_and_inner_val.csv', index=False)

    for variant in variants:
        for r in range(CFG['repeats']):
            f_npz = out / 'oof' / f'{variant}_rep{r}.npz'
            if f_npz.exists():
                log('done, skipping', f_npz.name); continue
            rseed = CFG['seed'] + r
            outer = make_outer_splits(df, rseed)
            P = {f'{a}|{b}': np.full((len(df), C_), np.nan, np.float32) for a, b in conds}
            G = {f'{a}|{b}': np.full((len(df), 2), np.nan, np.float32) for a, b in conds}
            fold_of = np.zeros(len(df), int)
            hists, frow = [], []
            for k, (tr, te) in enumerate(outer, 1):
                t0 = time.time()
                itr, iv = make_inner_split(df, tr, rseed)
                model, h = fit(variant, bank, y, itr, iv, C_, seed=rseed * 100 + k)
                h['fold'] = k; hists.append(h)
                swap = incorrect_text_swap(y, te, rseed * 100 + k)
                for a, b in conds:
                    pr, al = predict(model, bank, te, a, b, swap=swap if b == 'incorrect_text' else None)
                    P[f'{a}|{b}'][te], G[f'{a}|{b}'][te] = pr, al
                fold_of[te] = k
                m = metrics(y[te], P['clean|clean'][te].argmax(1), P['clean|clean'][te], C_)
                frow.append({'variant': variant, 'repeat': r, 'fold': k, 'n_train': len(itr),
                             'n_inner_val': len(iv), 'n_test': len(te), 'best_epoch':
                             int(h.loc[h.inner_val_macro_f1.idxmax(), 'epoch']), 'epochs_run': len(h), **m})
                if r == 0:
                    torch.save(model.state_dict(), out / 'heads' / f'{variant}_rep0_fold{k}.pt')
                log(f'{variant} rep{r} fold{k}: acc={m["accuracy"]:.4f} macroF1={m["macro_f1"]:.4f} '
                    f'best_ep={frow[-1]["best_epoch"]} ({time.time() - t0:.0f}s)')
                del model; gc.collect()
            np.savez_compressed(f_npz, y=y, fold=fold_of, sample_id=df.sample_id.values,
                                **{'P__' + k: v for k, v in P.items()}, **{'G__' + k: v for k, v in G.items()})
            pd.concat(hists).to_csv(out / 'oof' / f'{variant}_rep{r}_history.csv', index=False)
            pd.DataFrame(frow).to_csv(out / 'oof' / f'{variant}_rep{r}_folds.csv', index=False)
    log('CV stage finished.')


# =============================================================================
# 8. Stage: CLIP baselines on the same outer folds (R2-2)
# =============================================================================
def stage_clip(df, out, class_names):
    from transformers import CLIPModel, CLIPProcessor
    C_ = len(class_names)
    f = out / 'cache' / 'clip_features.npz'
    if not f.exists():
        model = CLIPModel.from_pretrained(CFG['clip_model']).to(DEVICE).eval()
        proc = CLIPProcessor.from_pretrained(CFG['clip_model'])
        imgs = load_resized(df.resolved_path.tolist(), CFG['img_size'])   # same 224 px input as DP-DTF
        IE, TE = [], []
        with torch.no_grad():
            for i in range(0, len(df), 32):
                x = proc(images=imgs[i:i + 32], return_tensors='pt').to(DEVICE)
                IE.append(F.normalize(model.get_image_features(**x), dim=-1).cpu())
                t = proc(text=df[CFG['text_column']].iloc[i:i + 32].str.replace('[MASK]', '', regex=False).tolist(),
                         return_tensors='pt', padding=True, truncation=True, max_length=77).to(DEVICE)
                TE.append(F.normalize(model.get_text_features(**t), dim=-1).cpu())
            prompts = [f'a field photo of a {c.replace("_", " ").lower()} leaf' for c in class_names]
            t = proc(text=prompts, return_tensors='pt', padding=True).to(DEVICE)
            PE = F.normalize(model.get_text_features(**t), dim=-1).cpu()
        np.savez(f, img=torch.cat(IE).numpy(), txt=torch.cat(TE).numpy(), prompts=PE.numpy())
    Z = np.load(f)
    y = df.y.values
    zs = (100 * Z['img'] @ Z['prompts'].T)
    zs = np.exp(zs - zs.max(1, keepdims=True)); zs /= zs.sum(1, keepdims=True)
    feats = {'C1_CLIP_ZeroShot': None, 'C2_CLIP_LinearProbe_Image': Z['img'],
             'C3_CLIP_LinearProbe_ImageText': np.hstack([Z['img'], Z['txt']])}
    for name, X in feats.items():
        for r in range(CFG['repeats']):
            rseed = CFG['seed'] + r
            P = np.full((len(df), C_), np.nan, np.float32); fold_of = np.zeros(len(df), int); frow = []
            for k, (tr, te) in enumerate(make_outer_splits(df, rseed), 1):
                if X is None:
                    P[te] = zs[te]
                else:
                    itr, iv = make_inner_split(df, tr, rseed)
                    best = max([0.1, 1, 10, 100], key=lambda c: f1_score(
                        y[iv], LogisticRegression(C=c, max_iter=5000, class_weight='balanced')
                        .fit(X[itr], y[itr]).predict(X[iv]), average='macro', zero_division=0))
                    clf = LogisticRegression(C=best, max_iter=5000, class_weight='balanced').fit(X[tr], y[tr])
                    P[te] = 0
                    P[np.ix_(te, clf.classes_)] = clf.predict_proba(X[te])
                fold_of[te] = k
                frow.append({'variant': name, 'repeat': r, 'fold': k, 'n_test': len(te),
                             **metrics(y[te], P[te].argmax(1), P[te], C_)})
            np.savez_compressed(out / 'oof' / f'{name}_rep{r}.npz', y=y, fold=fold_of,
                                sample_id=df.sample_id.values, **{'P__clean|clean': P})
            pd.DataFrame(frow).to_csv(out / 'oof' / f'{name}_rep{r}_folds.csv', index=False)
        log(name, 'done')


# =============================================================================
# 9. Stage: statistics, tables, figures
# =============================================================================
def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def ece_score(prob, y, bins=15):
    conf, pred = prob.max(1), prob.argmax(1)
    e = 0.0
    edges = np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return e


def corrected_ttest(d, n_train, n_test):
    """Nadeau & Bengio (2003) corrected resampled t-test for R x K CV differences."""
    d = np.asarray(d, float); J = len(d)
    v = d.var(ddof=1)
    if v == 0: return (0.0, 1.0) if d.mean() == 0 else (np.inf, 0.0)
    t = d.mean() / math.sqrt((1 / J + n_test / n_train) * v)
    return t, 2 * sps.t.sf(abs(t), J - 1)


def mcnemar_exact(a_correct, b_correct):
    n10 = int((a_correct & ~b_correct).sum()); n01 = int((~a_correct & b_correct).sum())
    if n10 + n01 == 0: return n10, n01, 1.0
    try: p = sps.binomtest(min(n10, n01), n10 + n01, 0.5).pvalue
    except AttributeError: p = sps.binom_test(min(n10, n01), n10 + n01, 0.5)
    return n10, n01, float(p)


def wilcoxon_two_sided(d):
    d = np.asarray(d, float)
    nz = d[d != 0]
    if len(nz) == 0: return np.nan, 'all differences zero'
    ties = len(np.unique(np.abs(nz))) < len(nz)
    method = 'approx' if ties else 'exact'
    try:
        res = sps.wilcoxon(d, alternative='two-sided', zero_method='wilcox', method=method)
    except TypeError:
        res = sps.wilcoxon(d, alternative='two-sided', zero_method='wilcox')
        method = 'scipy-default'
    return float(res.pvalue), f'{method}, zero_method=wilcox, n_nonzero={len(nz)}, ties={ties}'


def fast_macro_f1(y, p, C):
    """Same value as sklearn f1_score(average='macro', zero_division=0) (labels = union of y and p), much faster."""
    tp = np.bincount(y[y == p], minlength=C).astype(float)
    denom = np.bincount(y, minlength=C) + np.bincount(p, minlength=C)
    f1 = np.divide(2 * tp, denom, out=np.zeros(C), where=denom > 0)
    return f1[denom > 0].mean()


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1, run)
    return adj


def load_oof(out):
    R = {}
    for f in sorted((out / 'oof').glob('*_rep*.npz')):
        name, rep = f.stem.rsplit('_rep', 1)
        R.setdefault(name, {})[int(rep)] = dict(np.load(f))
    return R


def stage_stats(df, out, class_names):
    import matplotlib.pyplot as plt
    C_ = len(class_names); T = out / 'tables'; FG = out / 'figures'
    R = load_oof(out)
    folds = pd.concat([pd.read_csv(f) for f in (out / 'oof').glob('*_folds.csv')], ignore_index=True)
    folds.to_csv(T / 'all_fold_metrics.csv', index=False)
    order = [v for v in list(VARIANTS) + ['C1_CLIP_ZeroShot', 'C2_CLIP_LinearProbe_Image',
                                          'C3_CLIP_LinearProbe_ImageText'] if v in R]

    # ---- T1: main summary ---------------------------------------------------
    rows = []
    for v in order:
        fv = folds[folds.variant == v]
        pooled = []
        for r, d in R[v].items():
            P = d['P__clean|clean']; y = d['y']
            pooled.append({**metrics(y, P.argmax(1), P, C_), 'ece': ece_score(P, y),
                           'brier': float(((P - np.eye(C_)[y]) ** 2).sum(1).mean())})
        pdf = pd.DataFrame(pooled)
        row = {'variant': v, 'n_fold_estimates': len(fv)}
        for m in ['accuracy', 'macro_f1', 'weighted_f1', 'macro_auc_ovr']:
            row[f'{m}_mean'] = fv[m].mean() * 100; row[f'{m}_sd'] = fv[m].std(ddof=1) * 100
            row[f'{m}_pooled'] = pdf[m].mean() * 100
        row['ece_pooled'] = pdf.ece.mean(); row['brier_pooled'] = pdf.brier.mean()
        if 'best_epoch' in fv: row['median_best_epoch'] = fv.best_epoch.median()
        rows.append(row)
    summ = pd.DataFrame(rows); summ.to_csv(T / 'T1_main_results_mean_sd.csv', index=False)
    log('\n' + summ[['variant', 'accuracy_mean', 'accuracy_sd', 'macro_f1_mean', 'macro_f1_sd',
                     'macro_auc_ovr_mean', 'ece_pooled']].round(2).to_string(index=False))

    # ---- T2: paired comparisons (R1-5, R2-1) ---------------------------------
    n_test = folds.n_test.mean(); n_train = len(df) - n_test
    comp = []
    for ref in [x for x in REFERENCES if x in R]:
        rows_ref = []
        for v in order:
            if v == ref: continue
            fa = folds[folds.variant == ref].set_index(['repeat', 'fold'])
            fb = folds[folds.variant == v].set_index(['repeat', 'fold'])
            j = fa.index.intersection(fb.index)
            if len(j) < 2: continue
            row = {'reference': ref, 'compared_with': v, 'n_pairs': len(j)}
            for m in ['accuracy', 'macro_f1']:
                d = (fa.loc[j, m] - fb.loc[j, m]).values
                t, p = corrected_ttest(d, n_train, n_test)
                wp, wmeth = wilcoxon_two_sided(d)
                row.update({f'{m}_diff_mean_pp': d.mean() * 100, f'{m}_corrected_t': t,
                            f'{m}_corrected_t_p': p, f'{m}_wilcoxon_p': wp, 'wilcoxon_method': wmeth})
            a, b = R[ref][0], R[v][0]
            ya = a['y']; pa = a['P__clean|clean'].argmax(1); pb = b['P__clean|clean'].argmax(1)
            n10, n01, pm = mcnemar_exact(pa == ya, pb == ya)
            rng = np.random.default_rng(CFG['seed']); da, df1 = [], []
            for _ in range(CFG['bootstrap']):
                i = rng.integers(0, len(ya), len(ya))
                da.append(((pa[i] == ya[i]).mean() - (pb[i] == ya[i]).mean()) * 100)
                df1.append((fast_macro_f1(ya[i], pa[i], C_) - fast_macro_f1(ya[i], pb[i], C_)) * 100)
            row.update({'rep0_ref_only_correct': n10, 'rep0_other_only_correct': n01, 'rep0_mcnemar_exact_p': pm,
                        'rep0_boot_acc_diff_ci95': f'[{np.percentile(da, 2.5):.2f}, {np.percentile(da, 97.5):.2f}]',
                        'rep0_boot_macroF1_diff_ci95': f'[{np.percentile(df1, 2.5):.2f}, {np.percentile(df1, 97.5):.2f}]'})
            rows_ref.append(row)
        if rows_ref:
            rr = pd.DataFrame(rows_ref)
            rr['macro_f1_corrected_t_p_holm'] = holm(rr.macro_f1_corrected_t_p.values)
            rr['accuracy_corrected_t_p_holm'] = holm(rr.accuracy_corrected_t_p.values)
            comp.append(rr)
    if comp:
        comp = pd.concat(comp); comp.to_csv(T / 'T2_paired_comparisons.csv', index=False)

    # ---- T3: all 21 classes with Wilson CI (R2-3) -----------------------------
    for v in [x for x in ['A9_Full_DPDTF', 'B9_Full_DPDTF_MD', 'A3_Concat', 'A1_Image_Only'] if x in R]:
        d = R[v][0]; y = d['y']; p = d['P__clean|clean'].argmax(1)
        pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=np.arange(C_), zero_division=0)
        rec_reps = np.array([[((R[v][r]['P__clean|clean'].argmax(1) == c) & (R[v][r]['y'] == c)).sum() /
                              max(1, (R[v][r]['y'] == c).sum()) for c in range(C_)] for r in R[v]])
        rows = []
        for c in range(C_):
            lo, hi = wilson(int(((p == c) & (y == c)).sum()), int(sup[c]))
            rows.append({'class': class_names[c], 'support': int(sup[c]), 'precision': pr[c] * 100,
                         'recall': rc[c] * 100, 'recall_wilson95_low': lo * 100, 'recall_wilson95_high': hi * 100,
                         'f1': f1[c] * 100, 'recall_mean_over_repeats': rec_reps[:, c].mean() * 100})
        pd.DataFrame(rows).to_csv(T / f'T3_per_class_{v}.csv', index=False)
        cm = confusion_matrix(y, p, labels=np.arange(C_))
        pairs = [(class_names[i], class_names[j], int(cm[i, j])) for i in range(C_) for j in range(C_) if i != j and cm[i, j]]
        pd.DataFrame(sorted(pairs, key=lambda x: -x[2]), columns=['true', 'predicted', 'count']).to_csv(
            T / f'T3b_confused_pairs_{v}.csv', index=False)
        fig, ax = plt.subplots(figsize=(10, 9))
        cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
        ax.imshow(cmn, cmap='Blues', vmin=0, vmax=1)
        for i in range(C_):
            for j in range(C_):
                if cm[i, j]: ax.text(j, i, cm[i, j], ha='center', va='center', fontsize=6,
                                     color='white' if cmn[i, j] > .5 else 'black')
        ax.set_xticks(range(C_)); ax.set_yticks(range(C_))
        ax.set_xticklabels(class_names, rotation=90, fontsize=6); ax.set_yticklabels(class_names, fontsize=6)
        ax.set_xlabel('Predicted'); ax.set_ylabel('True'); ax.set_title(f'{v} (repeat 0, pooled outer folds)')
        fig.tight_layout(); fig.savefig(FG / f'confusion_{v}.png', dpi=600); plt.close(fig)

    # ---- T4: robustness (R2-5) -------------------------------------------------
    rows = []
    for v in order:
        for r, d in R[v].items():
            y = d['y']
            for key in [k for k in d if k.startswith('P__')]:
                cond = key[3:]
                P = d[key]; ok = ~np.isnan(P).any(1)
                rows.append({'variant': v, 'repeat': r, 'condition': cond,
                             **metrics(y[ok], P[ok].argmax(1), None)})
    rob = pd.DataFrame(rows)
    rob_s = rob.groupby(['variant', 'condition'])[['accuracy', 'macro_f1']].agg(['mean', 'std']) * 100
    rob_s.to_csv(T / 'T4_robustness_by_condition.csv')
    pivot = rob.groupby(['condition', 'variant']).macro_f1.mean().unstack() * 100
    pivot.to_csv(T / 'T4b_robustness_macroF1_condition_x_variant.csv')

    # ---- T5: fallback / abstention rule (R2-5) --------------------------------
    rows = []
    for v in [x for x in order if x.startswith(('A9', 'B9', 'A3', 'B3', 'A4', 'B4'))]:
        for r, d in R[v].items():
            y = d['y']; Pimg = d['P__clean|missing_text']
            for cond in ['clean|clean', 'clean|incorrect_text']:
                P = d['P__' + cond]
                pm, pi = P.argmax(1), Pimg.argmax(1)
                disagree = pm != pi
                fb = np.where(disagree & (P.max(1) < CFG['fallback_tau']), pi, pm)
                cov = ~disagree
                rows.append({'variant': v, 'repeat': r, 'condition': cond,
                             'standard_acc': (pm == y).mean() * 100,
                             'standard_macroF1': f1_score(y, pm, average='macro', zero_division=0) * 100,
                             'fallback_acc': (fb == y).mean() * 100,
                             'fallback_macroF1': f1_score(y, fb, average='macro', zero_division=0) * 100,
                             'image_only_path_acc': (pi == y).mean() * 100,
                             'abstain_coverage': cov.mean() * 100,
                             'abstain_selective_acc': (pm[cov] == y[cov]).mean() * 100 if cov.any() else np.nan})
    if rows:
        fb = pd.DataFrame(rows).groupby(['variant', 'condition']).mean(numeric_only=True).drop(columns='repeat')
        fb.to_csv(T / 'T5_fallback_and_abstention.csv')

    # ---- T6: modality-gate behaviour (explains when text is down-weighted) ----
    rows = []
    for v in [x for x in ['A9_Full_DPDTF', 'B9_Full_DPDTF_MD'] if x in R]:
        d = R[v][0]
        for key in [k for k in d if k.startswith('G__')]:
            g = d[key]
            rows.append({'variant': v, 'condition': key[3:], 'mean_image_weight': np.nanmean(g[:, 0]),
                         'sd_image_weight': np.nanstd(g[:, 0]), 'mean_text_weight': np.nanmean(g[:, 1])})
    if rows: pd.DataFrame(rows).to_csv(T / 'T6_modality_gate_by_condition.csv', index=False)

    # ---- failure cases (R2 / earlier comment 21) -------------------------------
    meta = df.set_index('sample_id')
    for v in [x for x in ['A9_Full_DPDTF', 'B9_Full_DPDTF_MD'] if x in R]:
        d = R[v][0]; P = d['P__clean|clean']; y = d['y']; p = P.argmax(1)
        wrong = np.where(p != y)[0]
        fc = pd.DataFrame({'sample_id': d['sample_id'][wrong], 'true': [class_names[i] for i in y[wrong]],
                           'predicted': [class_names[i] for i in p[wrong]], 'confidence': P[wrong].max(1),
                           'fold': d['fold'][wrong]})
        fc['image'] = meta.loc[fc.sample_id, 'resolved_path'].values
        fc['text_used'] = meta.loc[fc.sample_id, CFG['text_column']].values
        fc.sort_values('confidence', ascending=False).to_csv(T / f'T7_failure_cases_{v}.csv', index=False)

    # ---- figures -----------------------------------------------------------------
    s = summ.set_index('variant')
    fig, ax = plt.subplots(figsize=(12, 5)); x = np.arange(len(s)); w = .38
    ax.bar(x - w / 2, s.accuracy_mean, w, yerr=s.accuracy_sd, capsize=3, label='Accuracy')
    ax.bar(x + w / 2, s.macro_f1_mean, w, yerr=s.macro_f1_sd, capsize=3, label='Macro-F1')
    ax.set_xticks(x); ax.set_xticklabels(s.index, rotation=40, ha='right', fontsize=8)
    ax.set_ylabel('% (mean ± SD over repeats × outer folds)'); ax.legend(); ax.grid(axis='y', alpha=.3)
    fig.tight_layout(); fig.savefig(FG / 'main_results.png', dpi=600); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 5)); ax.plot([0, 1], [0, 1], 'k--', lw=1)
    for v in [x for x in ['A9_Full_DPDTF', 'B9_Full_DPDTF_MD', 'A3_Concat'] if x in R]:
        P = R[v][0]['P__clean|clean']; y = R[v][0]['y']; conf = P.max(1); hit = P.argmax(1) == y
        e = np.linspace(0, 1, 11); b = np.digitize(conf, e[1:-1])
        xs = [conf[b == i].mean() for i in range(10) if (b == i).any()]
        ys = [hit[b == i].mean() for i in range(10) if (b == i).any()]
        ax.plot(xs, ys, 'o-', label=f'{v} (ECE {ece_score(P, y):.3f})')
    ax.set_xlabel('Confidence'); ax.set_ylabel('Accuracy'); ax.legend(fontsize=7); ax.set_title('Reliability (repeat 0)')
    fig.tight_layout(); fig.savefig(FG / 'reliability_diagram.png', dpi=600); plt.close(fig)

    json.dump({'config': CFG, 'variants': VARIANTS, 'perturbations': PERTURBATIONS,
               'class_names': class_names, 'n_samples': len(df), 'n_groups': int(df.group.nunique()),
               'python': sys.version, 'torch': torch.__version__},
              open(out / 'reproducibility_config.json', 'w'), indent=2, default=str)
    log('Tables in', T, '| figures in', FG)


# =============================================================================
# 10. Stage: end-to-end timing (R2-5)
# =============================================================================
class EndToEnd(nn.Module):
    def __init__(self, effnet, bert, head):
        super().__init__()
        self.effnet, self.bert, self.head = effnet, bert, head

    def forward(self, x, ids, mask, return_aux=False):
        V = self.effnet(x).flatten(2).transpose(1, 2)
        T = self.bert(input_ids=ids, attention_mask=mask).last_hidden_state
        return self.head(V, T, mask.bool(), return_aux=return_aux)


def stage_timing(df, out, class_names, variant='B9_Full_DPDTF_MD'):
    if not (out / 'heads' / f'{variant}_rep0_fold1.pt').exists(): variant = 'A9_Full_DPDTF'
    effnet, bert, tok = build_backbones()
    head = DPDTFHead(len(class_names), VARIANTS[variant][0])
    head.load_state_dict(torch.load(out / 'heads' / f'{variant}_rep0_fold1.pt', map_location='cpu'))
    tf = image_tf(False)
    paths = df.resolved_path.tolist(); texts = df[CFG['text_column']].tolist()
    rows = []
    devices = [torch.device('cuda')] if torch.cuda.is_available() else []
    devices.append(torch.device('cpu'))
    for dev in devices:
        torch.set_num_threads(os.cpu_count() or 4)
        m = EndToEnd(effnet, bert, head).to(dev).eval()
        sync = (lambda: torch.cuda.synchronize()) if dev.type == 'cuda' else (lambda: None)
        for bs in [1, 16]:
            warm, runs = (50, 200) if dev.type == 'cuda' else (5, 30)
            if SMOKE: warm, runs = 1, 2
            tl, tp, tt, tm = [], [], [], []
            for it in range(warm + runs):
                sel = [(it * bs + j) % len(df) for j in range(bs)]
                sync(); t0 = time.perf_counter()
                x = torch.stack([tf(Image.open(paths[i]).convert('RGB').resize((224, 224), Image.BILINEAR))
                                 for i in sel]).to(dev)
                t1 = time.perf_counter()
                enc = tok([texts[i] for i in sel], padding=True, truncation=True,
                          max_length=CFG['max_text_len'], return_tensors='pt')
                ids, msk = enc['input_ids'].to(dev), enc['attention_mask'].to(dev)
                sync(); t2 = time.perf_counter()
                with torch.no_grad():
                    m(x, ids, msk)
                sync(); t3 = time.perf_counter()
                if it >= warm:
                    tp.append(t1 - t0); tt.append(t2 - t1); tm.append(t3 - t2); tl.append(t3 - t0)
            ms = lambda a: 1000 * float(np.median(a))
            rows.append({'device': torch.cuda.get_device_name(0) if dev.type == 'cuda' else f'CPU ({os.cpu_count()} threads)',
                         'batch': bs, 'warmup': warm, 'timed_runs': runs, 'precision': 'fp32',
                         'decode+resize+normalise_ms': ms(tp), 'tokenise+transfer_ms': ms(tt),
                         'model_forward_ms': ms(tm), 'end_to_end_ms_median': ms(tl),
                         'end_to_end_ms_p95': 1000 * float(np.percentile(tl, 95)),
                         'images_per_s_end_to_end': bs / float(np.median(tl))})
            log(rows[-1])
    m = EndToEnd(effnet, bert, head)
    rows.append({'device': 'parameters', 'total': sum(p.numel() for p in m.parameters()),
                 'trainable_head': sum(p.numel() for p in head.parameters())})
    pd.DataFrame(rows).to_csv(out / 'tables' / 'T8_end_to_end_timing.csv', index=False)


# =============================================================================
# 11. Stage: explainability — Grad-CAM + attended words + modality gate
# =============================================================================
def stage_explain(df, out, class_names, variant='B9_Full_DPDTF_MD', n_each=6):
    import matplotlib.pyplot as plt
    if not (out / 'oof' / f'{variant}_rep0.npz').exists(): variant = 'A9_Full_DPDTF'
    d = dict(np.load(out / 'oof' / f'{variant}_rep0.npz'))
    P = d['P__clean|clean']; y = d['y']; p = P.argmax(1); fold = d['fold']
    rng = np.random.default_rng(0)
    wrong = np.where(p != y)[0]; right = np.where(p == y)[0]
    pick = list(rng.choice(wrong, min(n_each, len(wrong)), replace=False)) + \
           list(rng.choice(right, min(n_each, len(right)), replace=False))
    effnet, bert, tok = build_backbones()
    tf = image_tf(False)
    fig, axes = plt.subplots(2, len(pick), figsize=(2.2 * len(pick), 5.2))
    axes = np.atleast_2d(axes)
    for j, i in enumerate(pick):
        head = DPDTFHead(len(class_names), VARIANTS[variant][0])
        head.load_state_dict(torch.load(out / 'heads' / f'{variant}_rep0_fold{fold[i]}.pt', map_location='cpu'))
        m = EndToEnd(effnet, bert, head).to(DEVICE).eval()
        acts = {}
        h1 = m.effnet[-1].register_forward_hook(lambda mod, a, o: acts.__setitem__('a', o))
        im = Image.open(df.resolved_path[i]).convert('RGB').resize((224, 224), Image.BILINEAR)
        x = tf(im).unsqueeze(0).to(DEVICE).requires_grad_(True)
        enc = tok([df[CFG['text_column']][i]], truncation=True, max_length=CFG['max_text_len'], return_tensors='pt')
        logits, aux = m(x, enc['input_ids'].to(DEVICE), enc['attention_mask'].to(DEVICE), return_aux=True)
        a = acts['a']; g = torch.autograd.grad(logits[0, p[i]], a)[0]
        cam = F.relu((g.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=(224, 224), mode='bilinear')[0, 0].detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        h1.remove()
        words = tok.convert_ids_to_tokens(enc['input_ids'][0])
        top = ''
        if 'A_vt' in aux:
            att = aux['A_vt'][0].mean(0).detach().cpu().numpy()
            top = ', '.join(w for w in [words[k] for k in np.argsort(-att)] if w not in
                            ('[CLS]', '[SEP]', '[PAD]', '[MASK]', '.', ','))[:40]
        gate = aux.get('modality_gate')
        gtxt = f'img {gate[0, 0]:.2f} / txt {gate[0, 1]:.2f}' if gate is not None else ''
        axes[0, j].imshow(im); axes[0, j].axis('off')
        axes[0, j].set_title(('WRONG' if p[i] != y[i] else 'correct') + f'\nT: {class_names[y[i]][:22]}\n'
                             f'P: {class_names[p[i]][:22]}', fontsize=6)
        axes[1, j].imshow(im); axes[1, j].imshow(cam, cmap='jet', alpha=.45); axes[1, j].axis('off')
        axes[1, j].set_title(f'{gtxt}\n{top}', fontsize=5)
    fig.suptitle(f'Grad-CAM (EfficientNet last block), top attended words and modality gate — {variant}', fontsize=8)
    fig.tight_layout(); fig.savefig(out / 'figures' / f'explain_{variant}.png', dpi=600); plt.close(fig)
    log('Saved explanation figure.')


# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='all', choices=['features', 'cv', 'clip', 'stats', 'timing', 'explain', 'all'])
    ap.add_argument('--project_dir'); ap.add_argument('--csv'); ap.add_argument('--out')
    ap.add_argument('--grouping', choices=['template', 'none'])
    ap.add_argument('--repeats', type=int); ap.add_argument('--epochs', type=int)
    ap.add_argument('--variants', nargs='*', help='subset of VARIANTS to train')
    ap.add_argument('--skip_clip', action='store_true')
    a = ap.parse_args()
    if a.grouping: CFG['grouping'] = a.grouping
    if a.repeats: CFG['repeats'] = a.repeats
    if a.epochs: CFG['epochs'] = a.epochs
    proj, csv, out = resolve_paths(a)
    log('Device:', DEVICE, torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')
    log('CSV:', csv, '| OUT:', out); log(json.dumps(CFG))
    df, class_names = load_metadata(csv, out, proj)
    log(f'{len(df)} samples, {len(class_names)} classes, {df.group.nunique()} groups (grouping={CFG["grouping"]})')
    st = a.stage
    if st in ('features', 'all'): stage_features(df, out)
    if st in ('cv', 'all'): stage_cv(df, out, class_names, a.variants)
    if st in ('clip', 'all') and not a.skip_clip:
        try: stage_clip(df, out, class_names)
        except Exception as e: log('CLIP stage skipped:', repr(e))
    if st in ('stats', 'all'): stage_stats(df, out, class_names)
    if st in ('timing', 'all'): stage_timing(df, out, class_names)
    if st in ('explain', 'all'): stage_explain(df, out, class_names)
    log('Finished stage', st)


if __name__ == '__main__':
    main()
