#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Text-provenance / template-leakage audit for ICVDD-5 (reviewer R1-3)
=====================================================================
CPU only, runs in < 1 minute, needs only metadata.csv (no images, no GPU).

What it measures
----------------
1. Template reuse: how many unique descriptions exist per class, and how often
   an identical (masked) description appears in both the training and the
   held-out part of a random stratified fold.
2. Masking gaps: class-name words that the original masking did not remove
   (e.g. "healthy" for the four Healthy classes).
3. A transparent text-only shortcut probe: TF-IDF + logistic regression,
   evaluated with (a) the ORIGINAL random stratified 5-fold split and
   (b) a TEMPLATE-DISJOINT stratified group 5-fold split, in which identical or
   near-identical descriptions never occur on both sides of a split.
   A large drop from (a) to (b) means the text branch can score well by
   memorising class templates rather than reading symptoms.
4. Writes `text_groups.csv` (sample_id -> template group) which
   train_dpdtf_v2.py uses for grouped cross-validation.

Usage
-----
    python text_leakage_audit.py --csv /path/to/metadata.csv --out ./audit
"""
import argparse, json, re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold

SEED = 42

# ----------------------------------------------------------------------------
# Masking. v1 = exactly the rule used in the submitted experiments.
#          v2 = v1 + class-name words that v1 deliberately left visible.
# ----------------------------------------------------------------------------
GENERIC_V1 = {'brinjal', 'eggplant', 'cabbage', 'chilli', 'chili', 'okra', 'tomato',
              'leaf', 'plant', 'disease', 'healthy'}
# Words that directly name a class but were exempt from v1 masking.
EXTRA_V2 = ['disease-free', 'disease free', 'healthy', 'caterpillar', 'caterpillars',
            'deficiency', 'potassium', 'virus', 'viral', 'fungal infection']


def norm(s):
    return re.sub(r'[^a-z0-9]+', ' ', str(s).lower()).strip()


def label_terms(labels, generic):
    terms = {w for lab in labels for w in norm(lab).split() if len(w) >= 4 and w not in generic}
    return sorted(terms, key=len, reverse=True)


def make_masker(terms):
    pats = [re.compile(rf'\b{re.escape(t)}\b', re.I) for t in terms]

    def mask(text):
        out = str(text)
        for p in pats:
            out = p.sub('[MASK]', out)
        return out
    return mask


def build_masks(df):
    labels = sorted(df.label.unique())
    t1 = label_terms(labels, GENERIC_V1)
    t2 = sorted(set(t1) | set(EXTRA_V2), key=len, reverse=True)
    return make_masker(t1), make_masker(t2), t1, t2


# ----------------------------------------------------------------------------
# Template groups: union-find over identical normalised text and TF-IDF
# near-duplicates (cosine >= threshold) WITHIN the same class.
# ----------------------------------------------------------------------------
class UF:
    def __init__(self, n):
        self.p = list(range(n))

    def f(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def u(self, a, b):
        a, b = self.f(a), self.f(b)
        if a != b:
            self.p[b] = a


def template_groups(texts, labels, near_dup=0.90):
    n = len(texts)
    uf = UF(n)
    key = [norm(t.replace('[MASK]', ' ')) for t in texts]
    first = {}
    for i, k in enumerate(key):
        if k in first:
            uf.u(first[k], i)
        else:
            first[k] = i
    if near_dup and near_dup < 1:
        X = TfidfVectorizer(ngram_range=(1, 2), min_df=1).fit_transform(key)
        labels = np.asarray(labels)
        for lab in np.unique(labels):
            idx = np.where(labels == lab)[0]
            S = cosine_similarity(X[idx])
            ii, jj = np.where(np.triu(S, 1) >= near_dup)
            for a, b in zip(ii, jj):
                uf.u(idx[a], idx[b])
    roots = [uf.f(i) for i in range(n)]
    remap = {r: g for g, r in enumerate(dict.fromkeys(roots))}
    return np.array([remap[r] for r in roots])


# ----------------------------------------------------------------------------
def tfidf_probe(texts, y, splits):
    yt, yp = np.empty(len(y), int), np.empty(len(y), int)
    fold_rows = []
    for k, (tr, te) in enumerate(splits, 1):
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
        Xtr = vec.fit_transform([texts[i] for i in tr])
        Xte = vec.transform([texts[i] for i in te])
        clf = LogisticRegression(max_iter=3000, C=10, class_weight='balanced')
        clf.fit(Xtr, y[tr])
        p = clf.predict(Xte)
        yt[te], yp[te] = y[te], p
        fold_rows.append(dict(fold=k, accuracy=accuracy_score(y[te], p),
                              macro_f1=f1_score(y[te], p, average='macro', zero_division=0)))
    pooled = dict(accuracy=accuracy_score(yt, yp), macro_f1=f1_score(yt, yp, average='macro', zero_division=0))
    return pooled, pd.DataFrame(fold_rows)


def exact_overlap_rate(texts, y, splits):
    """Fraction of held-out samples whose exact text (and label) also occurs in training."""
    hit = 0
    for tr, te in splits:
        seen = {(norm(texts[i]), y[i]) for i in tr}
        hit += sum((norm(texts[i]), y[i]) in seen for i in te)
    return hit / len(y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', required=True)
    ap.add_argument('--out', default='audit')
    ap.add_argument('--near_dup', type=float, default=0.90)
    ap.add_argument('--folds', type=int, default=5)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(a.csv).dropna(subset=['text', 'label']).reset_index(drop=True)
    df['sample_id'] = np.arange(len(df))
    labels = sorted(df.label.unique())
    lab2id = {l: i for i, l in enumerate(labels)}
    y = df.label.map(lab2id).values
    m1, m2, t1, t2 = build_masks(df)
    df['text_masked_v1'] = df.text.map(m1)
    df['text_masked_v2'] = df.text.map(m2)
    df['template_group'] = template_groups(df.text_masked_v2.tolist(), y, a.near_dup)

    # ---- descriptive statistics -------------------------------------------
    per_class = df.groupby('label').agg(
        n=('text', 'size'),
        unique_texts=('text', 'nunique'),
        template_groups=('template_group', 'nunique')).reset_index()
    per_class['max_reuse_of_one_text'] = df.groupby('label').text.apply(lambda s: s.value_counts().max()).values
    is_h = df.label.str.contains('ealthy')
    has_h = df.text.str.lower().str.contains(r'\bhealthy\b|disease[- ]free')
    crop_words = df.text.str.lower().str.contains(r'\b(?:brinjal|eggplant|cabbage|chilli|chili|okra|tomato)\b')

    # ---- probes --------------------------------------------------------------
    rand = list(StratifiedKFold(a.folds, shuffle=True, random_state=SEED).split(df, y))
    grp = list(StratifiedGroupKFold(a.folds, shuffle=True, random_state=SEED).split(df, y, df.template_group))
    res = {}
    for split_name, splits in [('random_stratified (original protocol)', rand),
                               ('template_disjoint_grouped', grp)]:
        for col in ['text_masked_v1', 'text_masked_v2']:
            pooled, folds = tfidf_probe(df[col].tolist(), y, splits)
            res[(split_name, col)] = dict(**pooled,
                                          exact_text_seen_in_train=exact_overlap_rate(df[col].tolist(), y, splits))
    res_df = pd.DataFrame([dict(split=k[0], text=k[1], **v) for k, v in res.items()])

    # ---- write outputs ---------------------------------------------------------
    df[['sample_id', 'label', 'template_group', 'text', 'text_masked_v1', 'text_masked_v2']].to_csv(
        out / 'text_groups.csv', index=False)
    per_class.to_csv(out / 'per_class_template_stats.csv', index=False)
    res_df.to_csv(out / 'tfidf_probe_results.csv', index=False)

    lines = []
    lines.append('# Text-leakage audit\n')
    lines.append(f'- Samples: {len(df)}; unique raw descriptions: {df.text.nunique()} '
                 f'({df.text.nunique()/len(df):.0%}); template groups (exact + cosine>={a.near_dup}): '
                 f'{df.template_group.nunique()}')
    lines.append(f'- Samples whose exact description is shared with at least one other sample: '
                 f'{int(df.text.duplicated(keep=False).sum())}')
    lines.append(f'- "healthy"/"disease-free" present: {has_h[is_h].mean():.1%} of Healthy-class texts vs '
                 f'{has_h[~is_h].mean():.1%} of other texts (v1 masking left this word visible)')
    lines.append(f'- Crop name present in text: {crop_words.mean():.1%} of samples (reveals the crop, 5-way)')
    lines.append(f'- v1 masked terms: {t1}')
    lines.append(f'- v2 masked terms: {t2}\n')
    lines.append('## Per-class template statistics\n')
    lines.append(per_class.to_markdown(index=False))
    lines.append('\n## Text-only shortcut probe (TF-IDF + logistic regression, pooled 5-fold)\n')
    lines.append(res_df.to_markdown(index=False, floatfmt='.3f'))
    lines.append('\nInterpretation: `exact_text_seen_in_train` is the share of held-out samples whose identical '
                 'description (with the same label) was already in the training fold. Under the original random '
                 'split the text branch can classify these by lookup. The grouped split removes this shortcut; the '
                 'remaining accuracy is a fairer estimate of what symptom wording alone carries.')
    (out / 'text_leakage_audit.md').write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
