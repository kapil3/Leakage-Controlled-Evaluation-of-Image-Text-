#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Editor point 2: paired bootstrap intervals for Table 3 that resample
DESCRIPTION GROUPS (clusters) instead of single images.

Images that share a description group are not independent, so the unit of
resampling is the group. In each of B draws, G groups are drawn with
replacement from the G groups in the dataset; every image of a drawn group
enters the resample once per time its group was drawn (implemented as integer
weights, which gives exactly the same result as copying the rows).

The SAME group draw is applied to all three repeats, and the statistic is the
mean over repeats of the pooled difference (reference - compared), so the
interval refers to the same quantity as the pooled predictions of all 15 outer
folds. A repeat-1-only interval (the quantity used in the submitted Table 3)
is reported as well, for continuity.

Inputs (written by train_dpdtf_v2.py):
    <out>/metadata_v2_masked_grouped.csv     sample_id, group, ...
    <out>/oof/<variant>_rep<r>.npz           y, sample_id, P__clean|clean

Usage:
    python group_bootstrap_table3.py --out outputs_v2_template
    # optional: compare variants from two output directories, e.g. the
    # VLM-description arm against the original descriptions
    python group_bootstrap_table3.py --out outputs_v2_template \
        --pairs "outputs_v2_vlm:A9_Full_DPDTF=outputs_v2_template:A9_Full_DPDTF" \
        --tag vlm_vs_gemini

Writes <out>/tables/T2b_paired_group_bootstrap<_tag>.csv and prints a table.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TABLE3_PAIRS = [
    ('A9_Full_DPDTF', 'A3_Concat'),
    ('A9_Full_DPDTF', 'A4_CrossAttn_Only'),
    ('A9_Full_DPDTF', 'A5_No_Gate'),
    ('A9_Full_DPDTF', 'A6_No_Router'),
    ('A9_Full_DPDTF', 'A2_Text_Only'),
    ('A9_Full_DPDTF', 'A1_Image_Only'),
    ('B9_Full_DPDTF_MD', 'B3_Concat_MD'),
    ('B9_Full_DPDTF_MD', 'A9_Full_DPDTF'),
    ('B9_Full_DPDTF_MD', 'C3_CLIP_LinearProbe_ImageText'),
]


def weighted_macro_f1(y, p, w, C):
    """Macro-F1 with integer sample weights; identical to sklearn f1_score(average='macro',
    zero_division=0) on the expanded sample (labels = union of classes present in y and p)."""
    hit = y == p
    tp = np.bincount(y[hit], weights=w[hit], minlength=C)
    denom = np.bincount(y, weights=w, minlength=C) + np.bincount(p, weights=w, minlength=C)
    present = denom > 0
    f1 = np.zeros(C)
    f1[present] = 2 * tp[present] / denom[present]
    return f1[present].mean()


def weighted_acc(y, p, w):
    return (w * (y == p)).sum() / w.sum()


def load_pred(out_dir, variant, n_rep):
    """Return list over repeats of (sample_id, y, pred) sorted by sample_id."""
    reps = []
    for r in range(n_rep):
        f = Path(out_dir) / 'oof' / f'{variant}_rep{r}.npz'
        if not f.exists():
            raise FileNotFoundError(f)
        d = np.load(f)
        P = d['P__clean|clean']
        if np.isnan(P).any():
            raise ValueError(f'{f}: missing predictions for some samples')
        o = np.argsort(d['sample_id'])
        reps.append((d['sample_id'][o], d['y'][o].astype(int), P[o].argmax(1)))
    return reps


def group_index(meta_csv, sample_ids):
    meta = pd.read_csv(meta_csv).set_index('sample_id')
    g = meta.loc[sample_ids, 'group'].values
    codes, uniq = pd.factorize(g)
    return codes, len(uniq)


def bootstrap_pair(ref, cmp_, gcode, G, C, B, seed):
    """ref/cmp_: lists over repeats of (sid, y, pred). Returns dict of results."""
    n_rep = len(ref)
    for (sa, ya, _), (sb, yb, _) in zip(ref, cmp_):
        assert np.array_equal(sa, sb) and np.array_equal(ya, yb), 'sample order / labels differ'
    ones = np.ones(len(gcode))
    obs_f1 = [weighted_macro_f1(a[1], a[2], ones, C) - weighted_macro_f1(b[1], b[2], ones, C)
              for a, b in zip(ref, cmp_)]
    obs_acc = [weighted_acc(a[1], a[2], ones) - weighted_acc(b[1], b[2], ones) for a, b in zip(ref, cmp_)]
    rng = np.random.default_rng(seed)
    all_f1, all_acc, r0_f1, r0_acc = (np.empty(B) for _ in range(4))
    for i in range(B):
        cnt = np.bincount(rng.integers(0, G, G), minlength=G)   # times each group was drawn
        w = cnt[gcode].astype(float)                            # weight of each image
        df1 = [weighted_macro_f1(a[1], a[2], w, C) - weighted_macro_f1(b[1], b[2], w, C)
               for a, b in zip(ref, cmp_)]
        dac = [weighted_acc(a[1], a[2], w) - weighted_acc(b[1], b[2], w) for a, b in zip(ref, cmp_)]
        all_f1[i], all_acc[i] = np.mean(df1), np.mean(dac)
        r0_f1[i], r0_acc[i] = df1[0], dac[0]
    q = lambda x: (np.percentile(x, 2.5) * 100, np.percentile(x, 97.5) * 100)
    res = {
        'n_repeats': n_rep, 'n_groups': G, 'B': B,
        'pooled_dF1_allrep_pp': np.mean(obs_f1) * 100, 'pooled_dAcc_allrep_pp': np.mean(obs_acc) * 100,
        'pooled_dF1_rep1_pp': obs_f1[0] * 100, 'pooled_dAcc_rep1_pp': obs_acc[0] * 100,
    }
    for name, arr in [('F1_allrep', all_f1), ('Acc_allrep', all_acc), ('F1_rep1', r0_f1), ('Acc_rep1', r0_acc)]:
        lo, hi = q(arr)
        res[f'ci95_lo_{name}'], res[f'ci95_hi_{name}'] = lo, hi
        res[f'excludes_zero_{name}'] = bool(lo > 0 or hi < 0)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True, help='output dir of the main template-disjoint run')
    ap.add_argument('--meta', help='metadata_v2_masked_grouped.csv (default: <out>/...)')
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--classes', type=int, default=21)
    ap.add_argument('--B', type=int, default=5000)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--pairs', nargs='*',
                    help='custom pairs "dirA:variantA=dirB:variantB" (reference = left side)')
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    out = Path(a.out)
    meta = Path(a.meta) if a.meta else out / 'metadata_v2_masked_grouped.csv'

    if a.pairs:
        pairs = []
        for s in a.pairs:
            l, r = s.split('=')
            (dl, vl), (dr, vr) = l.split(':', 1), r.split(':', 1)
            pairs.append(((dl, vl), (dr, vr)))
    else:
        pairs = [((str(out), r), (str(out), c)) for r, c in TABLE3_PAIRS]

    rows, gcode, G = [], None, None
    for (dl, vl), (dr, vr) in pairs:
        try:
            ref, cmp_ = load_pred(dl, vl, a.repeats), load_pred(dr, vr, a.repeats)
        except FileNotFoundError as e:
            print('skipped (file missing):', e); continue
        if gcode is None:
            gcode, G = group_index(meta, ref[0][0])
        res = bootstrap_pair(ref, cmp_, gcode, G, a.classes, a.B, a.seed)
        rows.append({'reference': f'{Path(dl).name}:{vl}', 'compared_with': f'{Path(dr).name}:{vr}', **res})
        print(f'{vl:>18} vs {vr:<30} dF1={res["pooled_dF1_allrep_pp"]:+6.2f} '
              f'[{res["ci95_lo_F1_allrep"]:+6.2f}, {res["ci95_hi_F1_allrep"]:+6.2f}]  '
              f'dAcc={res["pooled_dAcc_allrep_pp"]:+6.2f} '
              f'[{res["ci95_lo_Acc_allrep"]:+6.2f}, {res["ci95_hi_Acc_allrep"]:+6.2f}]')
    T = out / 'tables'; T.mkdir(parents=True, exist_ok=True)
    f = T / f'T2b_paired_group_bootstrap{"_" + a.tag if a.tag else ""}.csv'
    pd.DataFrame(rows).to_csv(f, index=False)
    print('written', f)


if __name__ == '__main__':
    main()
