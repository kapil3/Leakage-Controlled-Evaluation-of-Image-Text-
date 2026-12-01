#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Editor point 3, step 2: train and score text-only (A2) and DP-DTF (A9), and
optionally DP-DTF + MD (B9), with the VLM descriptions, ON THE SAME FOLDS as
the main run.

How the folds are kept identical: load_metadata() computes the description
groups from the ORIGINAL (Gemini) descriptions exactly as in the main run, so
StratifiedGroupKFold with seeds 42-44 returns the same outer folds and inner
validation splits. Only afterwards is the text column replaced by the masked
VLM description. The script then checks the written split file against the
main run's file and stops if a single sample differs.

The same masking rule (v2) is applied to the VLM text, and the share of VLM
descriptions in which a class-name term was masked is reported, since the
prompt forbids naming a disease but the model may still do so.

Usage:
    python run_vlm_text_arm.py --csv data/metadata.csv --vlm vlm_descriptions.csv \
        --main_out outputs_v2_template --out outputs_v2_vlm
then
    python group_bootstrap_table3.py --out outputs_v2_template --tag vlm \
        --pairs "outputs_v2_template:A9_Full_DPDTF=outputs_v2_vlm:A9_Full_DPDTF" \
                "outputs_v2_template:A2_Text_Only=outputs_v2_vlm:A2_Text_Only" \
                "outputs_v2_vlm:A9_Full_DPDTF=outputs_v2_vlm:A2_Text_Only" \
                "outputs_v2_vlm:A9_Full_DPDTF=outputs_v2_template:A1_Image_Only"
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', required=True)
    ap.add_argument('--vlm', required=True, help='output of generate_vlm_descriptions.py')
    ap.add_argument('--main_out', default='outputs_v2_template')
    ap.add_argument('--out', default='outputs_v2_vlm')
    ap.add_argument('--variants', nargs='*', default=['A2_Text_Only', 'A9_Full_DPDTF', 'B9_Full_DPDTF_MD'])
    a = ap.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import train_dpdtf_v2 as T
    out = Path(a.out)
    for sub in ['cache', 'oof', 'heads', 'tables', 'figures']:
        (out / sub).mkdir(parents=True, exist_ok=True)
    T.CFG['grouping'] = 'template'

    df, class_names = T.load_metadata(a.csv, out, Path(a.csv).resolve().parent.parent)  # groups from ORIGINAL text
    vlm = pd.read_csv(a.vlm).drop_duplicates('sample_id').set_index('sample_id')
    missing = set(df.sample_id) - set(vlm.index)
    if missing:
        raise SystemExit(f'{len(missing)} samples have no VLM description')

    labels = sorted(df.label.unique())
    terms = {w for l in labels for w in T.norm(l).split() if len(w) >= 4 and w not in T.GENERIC_V1}
    mask = T._masker(terms | set(T.EXTRA_V2))
    raw = df.sample_id.map(vlm.text_vlm).fillna('').astype(str)
    masked = raw.map(mask)
    df['text_original_masked'] = df[T.CFG['text_column']]
    df[T.CFG['text_column']] = masked.values          # the only change: the description fed to the model
    df[['sample_id', 'label', 'group', 'text_original_masked']].assign(text_vlm_raw=raw.values,
                                                                       text_vlm_masked=masked.values) \
        .to_csv(out / 'metadata_vlm_masked.csv', index=False)
    stats = {
        'share_with_masked_class_term': float(masked.str.contains(r'\[MASK\]', regex=True).mean()),
        'unique_vlm_descriptions': int(raw.nunique()),
        'mean_words': float(raw.str.split().str.len().mean()),
        'share_naming_crop': float(raw.str.lower().str.contains(
            r'\b(?:brinjal|eggplant|aubergine|cabbage|chilli|chili|pepper|okra|tomato)\b').mean()),
    }
    (out / 'vlm_text_stats.json').write_text(json.dumps(stats, indent=2)); print(stats)

    # check BEFORE any training that the folds are exactly those of the main run
    rows = []
    for r in range(T.CFG['repeats']):
        rseed = T.CFG['seed'] + r
        for k, (tr, te) in enumerate(T.make_outer_splits(df, rseed), 1):
            _, iv = T.make_inner_split(df, tr, rseed)
            rows += [{'repeat': r, 'fold': k, 'sample_id': int(df.sample_id[i]), 'role': 'outer_test'} for i in te]
            rows += [{'repeat': r, 'fold': k, 'sample_id': int(df.sample_id[i]), 'role': 'inner_val'} for i in iv]
    key = ['repeat', 'fold', 'sample_id', 'role']
    mine = pd.DataFrame(rows).sort_values(key).reset_index(drop=True)
    ref = pd.read_csv(Path(a.main_out) / 'cv_splits_outer_test_and_inner_val.csv')[key] \
        .sort_values(key).reset_index(drop=True)
    same = mine.equals(ref)
    print('Folds identical to the main run:', same)
    if not same:
        raise SystemExit('Fold assignment differs from the main run - stop and check the metadata file.')

    T.stage_features(df, out)
    T.stage_cv(df, out, class_names, a.variants)

    # fold-level table in the format of Table 2
    folds = pd.concat([pd.read_csv(f) for f in (out / 'oof').glob('*_folds.csv')])
    tab = folds.groupby('variant')[['accuracy', 'macro_f1', 'macro_auc_ovr']].agg(['mean', 'std']) * 100
    tab.round(2).to_csv(out / 'tables' / 'T1_vlm_arm_mean_sd.csv'); print(tab.round(2))

    # corrected resampled t-tests against the same model with the original descriptions
    main_folds = pd.concat([pd.read_csv(f) for f in (Path(a.main_out) / 'oof').glob('*_folds.csv')])
    rows = []
    n_test = folds.n_test.mean(); n_train = len(df) - n_test
    for v in a.variants:
        fa = main_folds[main_folds.variant == v].set_index(['repeat', 'fold'])
        fb = folds[folds.variant == v].set_index(['repeat', 'fold'])
        j = fa.index.intersection(fb.index)
        for m in ['accuracy', 'macro_f1']:
            d = (fa.loc[j, m] - fb.loc[j, m]).values
            t, p = T.corrected_ttest(d, n_train, n_test)
            rows.append({'variant': v, 'metric': m, 'original_minus_vlm_pp': d.mean() * 100, 't': t, 'p': p})
    pd.DataFrame(rows).to_csv(out / 'tables' / 'T2_vlm_vs_original_ttest.csv', index=False)
    print(pd.DataFrame(rows).round(4))


if __name__ == '__main__':
    main()
