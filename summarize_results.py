#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Reads the tables written by train_dpdtf_v2.py and prints a plain-language report
that answers each reviewer question with the numbers and a verdict.

Usage (on Paperspace, after --stage stats has run):
    python summarize_results.py
    python summarize_results.py --main outputs_v2_template --random outputs_v2_none
The report is also saved as <main>/RESULTS_SUMMARY.md
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

NAMES = {
    'A1_Image_Only': 'Image only', 'A2_Text_Only': 'Text only', 'A3_Concat': 'Concatenation',
    'A4_CrossAttn_Only': 'Cross-attention only', 'A5_No_Gate': 'DP-DTF without gate',
    'A6_No_Router': 'DP-DTF without router', 'A7_Single_ImagePath': 'DP-DTF image path only',
    'A8_Single_TextPath': 'DP-DTF text path only', 'A9_Full_DPDTF': 'Full DP-DTF',
    'B3_Concat_MD': 'Concatenation + modality dropout', 'B4_CrossAttn_MD': 'Cross-attention + modality dropout',
    'B9_Full_DPDTF_MD': 'Full DP-DTF + modality dropout', 'C1_CLIP_ZeroShot': 'CLIP zero-shot',
    'C2_CLIP_LinearProbe_Image': 'CLIP linear probe (image)',
    'C3_CLIP_LinearProbe_ImageText': 'CLIP linear probe (image+text)',
}
L = []


def say(s=''):
    print(s); L.append(s)


def nm(v): return NAMES.get(v, v)


def read(p):
    return pd.read_csv(p) if Path(p).exists() else None


def verdict(row, metric='macro_f1'):
    """Significant only if Holm-corrected corrected-t p < 0.05 AND bootstrap CI excludes 0."""
    d = row[f'{metric}_diff_mean_pp']; p = row[f'{metric}_corrected_t_p_holm']
    ci = row['rep0_boot_macroF1_diff_ci95' if metric == 'macro_f1' else 'rep0_boot_acc_diff_ci95']
    lo, hi = [float(x) for x in ci.strip('[]').split(',')]
    sig = p < 0.05 and (lo > 0 or hi < 0)
    word = ('SIGNIFICANTLY BETTER' if d > 0 else 'SIGNIFICANTLY WORSE') if sig else 'NO SIGNIFICANT DIFFERENCE'
    return f'{d:+.2f} pp (Holm p = {p:.3g}, 95% CI {ci}) -> {word}', sig, d


def compare(T2, ref, other, metric='macro_f1'):
    if T2 is None: return None
    r = T2[(T2.reference == ref) & (T2.compared_with == other)]
    return None if r.empty else verdict(r.iloc[0], metric)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--main', default='outputs_v2_template')
    ap.add_argument('--random', default='outputs_v2_none')
    a = ap.parse_args()
    M = Path(a.main) / 'tables'; Rn = Path(a.random) / 'tables'
    T1, T2 = read(M / 'T1_main_results_mean_sd.csv'), read(M / 'T2_paired_comparisons.csv')
    if T1 is None:
        raise SystemExit(f'{M}/T1_main_results_mean_sd.csv not found - run: python train_dpdtf_v2.py --stage stats')
    T1 = T1.set_index('variant')

    say('# DP-DTF v2 - results summary (template-disjoint nested CV)\n')
    say('## 1. Main results  (mean ± SD over repeats x outer folds)\n')
    show = T1[['accuracy_mean', 'accuracy_sd', 'macro_f1_mean', 'macro_f1_sd', 'macro_auc_ovr_mean', 'ece_pooled']].copy()
    show.index = [nm(i) for i in show.index]
    say(show.sort_values('macro_f1_mean', ascending=False).round(2).to_markdown())
    best = T1.macro_f1_mean.idxmax()
    say(f'\nHighest macro-F1: **{nm(best)}** ({T1.loc[best, "macro_f1_mean"]:.2f}%).')

    R1 = read(Rn / 'T1_main_results_mean_sd.csv')
    if R1 is not None:
        R1 = R1.set_index('variant')
        say('\n## 2. How much did the original random split overstate results?\n')
        rows = []
        for v in [x for x in T1.index if x in R1.index and not x.startswith('C')]:
            rows.append({'model': nm(v), 'random split macro-F1': R1.loc[v, 'macro_f1_mean'],
                         'template-disjoint macro-F1': T1.loc[v, 'macro_f1_mean'],
                         'drop (pp)': R1.loc[v, 'macro_f1_mean'] - T1.loc[v, 'macro_f1_mean']})
        say(pd.DataFrame(rows).round(2).to_markdown(index=False))
        say('\nA large drop for text-based models and a small drop for image-only means the old '
            'numbers partly came from repeated LLM descriptions. Report this table in the paper.')

    say('\n## 3. Answers to the reviewer questions\n')
    qs = [
        ('Q1 (R2-1) Does full DP-DTF beat simple concatenation?', 'A9_Full_DPDTF', 'A3_Concat'),
        ('Q2 (R2-1) Does full DP-DTF beat cross-attention only?', 'A9_Full_DPDTF', 'A4_CrossAttn_Only'),
        ('Q3 (R2-1) Does the gate help? (full vs no-gate)', 'A9_Full_DPDTF', 'A5_No_Gate'),
        ('Q4 (R2-1) Does the router help? (full vs no-router)', 'A9_Full_DPDTF', 'A6_No_Router'),
        ('Q5 (comment 5) Does adding the image help over text only?', 'A9_Full_DPDTF', 'A2_Text_Only'),
        ('Q6 Does adding text help over image only?', 'A9_Full_DPDTF', 'A1_Image_Only'),
        ('Q7 (R2-5) Modality-dropout DP-DTF vs modality-dropout concatenation', 'B9_Full_DPDTF_MD', 'B3_Concat_MD'),
        ('Q8 (R2-5) Does modality dropout cost accuracy on clean input?', 'B9_Full_DPDTF_MD', 'A9_Full_DPDTF'),
        ('Q9 (R2-2) DP-DTF-MD vs CLIP linear probe (image+text)', 'B9_Full_DPDTF_MD', 'C3_CLIP_LinearProbe_ImageText'),
    ]
    for q, ref, other in qs:
        res = compare(T2, ref, other)
        if res is None: continue
        say(f'**{q}**  \n{nm(ref)} vs {nm(other)}, macro-F1: {res[0]}  ')
        acc = compare(T2, ref, other, 'accuracy')
        say(f'accuracy: {acc[0]}\n')

    T4 = read(M / 'T4b_robustness_macroF1_condition_x_variant.csv')
    if T4 is not None:
        T4 = T4.set_index('condition')
        cols = [c for c in ['A1_Image_Only', 'A3_Concat', 'A9_Full_DPDTF', 'B3_Concat_MD', 'B9_Full_DPDTF_MD'] if c in T4]
        say('## 4. Robustness: macro-F1 (%) under each perturbation (R2-5)\n')
        t = T4[cols].copy(); t.columns = [nm(c) for c in cols]
        say(t.round(2).to_markdown())
        if 'A9_Full_DPDTF' in T4 and 'B9_Full_DPDTF_MD' in T4:
            for c in ['clean|missing_text', 'clean|incorrect_text']:
                if c in T4.index:
                    say(f'\n- {c.split("|")[1]}: DP-DTF {T4.loc[c, "A9_Full_DPDTF"]:.1f}% -> '
                        f'with modality dropout {T4.loc[c, "B9_Full_DPDTF_MD"]:.1f}% '
                        f'(image only: {T4.loc["clean|clean", "A1_Image_Only"]:.1f}% on clean input)')
            say('\nIf the modality-dropout model under missing text is close to image-only, the '
                'missing-text failure (old 26%) is solved. Incorrect text is harder: compare with the fallback table.')

    T5 = read(M / 'T5_fallback_and_abstention.csv')
    if T5 is not None:
        say('\n## 5. Fallback and abstention rules (R2-5)\n')
        say(T5.round(2).to_markdown(index=False))
        say('\nRead it as: under incorrect text, does `fallback_acc` beat `standard_acc`? With abstention, '
            '`abstain_selective_acc` is the accuracy on the cases the system answers; `abstain_coverage` is how often it answers.')

    T6 = read(M / 'T6_modality_gate_by_condition.csv')
    if T6 is not None:
        say('\n## 6. Does the modality gate down-weight bad text? (explainability)\n')
        t = T6[T6.condition.str.contains('clean\\|')][['variant', 'condition', 'mean_image_weight', 'mean_text_weight']]
        say(t.round(3).to_markdown(index=False))
        say('\nIf the image weight rises under missing or incorrect text, the gate is doing what the paper '
            'claims. If it stays the same, do not claim "adaptive" weighting.')

    main_v = 'B9_Full_DPDTF_MD' if (M / 'T3_per_class_B9_Full_DPDTF_MD.csv').exists() else 'A9_Full_DPDTF'
    T3 = read(M / f'T3_per_class_{main_v}.csv')
    if T3 is not None:
        say(f'\n## 7. Weakest classes, {nm(main_v)} (R2-3)\n')
        say(T3.sort_values('recall')[['class', 'support', 'recall', 'recall_wilson95_low',
                                      'recall_wilson95_high', 'f1']].head(6).round(1).to_markdown(index=False))
        cp = read(M / f'T3b_confused_pairs_{main_v}.csv')
        if cp is not None:
            say('\nMost frequent confusions:\n'); say(cp.head(6).to_markdown(index=False))

    T8 = read(M / 'T8_end_to_end_timing.csv')
    if T8 is not None:
        say('\n## 8. End-to-end inference time (R2-5)\n')
        c = [x for x in ['device', 'batch', 'decode+resize+normalise_ms', 'tokenise+transfer_ms',
                         'model_forward_ms', 'end_to_end_ms_median', 'images_per_s_end_to_end'] if x in T8]
        say(T8[T8.device != 'parameters'][c].round(2).to_markdown(index=False))

    say('\n## 9. What to claim in the paper\n')
    q1 = compare(T2, 'A9_Full_DPDTF', 'A3_Concat'); q2 = compare(T2, 'A9_Full_DPDTF', 'A4_CrossAttn_Only')
    if q1 and q2:
        if q1[1] and q1[2] > 0 and q2[1] and q2[2] > 0:
            say('- DP-DTF is significantly better than BOTH concatenation and cross-attention: you may claim a methodological improvement.')
        elif q1[1] and q1[2] > 0:
            say('- DP-DTF beats concatenation but not cross-attention-only: claim that cross-modal attention helps; '
                'present gates/router as analysed design choices, not as the source of the gain.')
        else:
            say('- DP-DTF is NOT significantly better than concatenation: do not claim a novel, superior fusion. '
                'Reframe the contribution around the benchmark, leakage analysis and modality-reliability results.')
    q8 = compare(T2, 'B9_Full_DPDTF_MD', 'A9_Full_DPDTF')
    if q8:
        say(f'- Modality dropout vs no dropout on clean input: {q8[0]}. If it is not worse on clean input '
            'and much better under missing text, make it the main model.')
    say('- Always report the template-disjoint numbers as the main results, and say the text was LLM-generated.')

    out = Path(a.main) / 'RESULTS_SUMMARY.md'
    out.write_text('\n'.join(L), encoding='utf-8')
    print(f'\nSaved: {out}')


if __name__ == '__main__':
    main()
