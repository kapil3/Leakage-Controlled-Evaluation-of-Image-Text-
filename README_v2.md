# DP-DTF v2: running the revised experiments on Paperspace

## Files
| File | What it does |
|---|---|
| `text_leakage_audit.py` | CPU only, under 1 minute. Measures how often descriptions repeat and runs a text-only TF-IDF probe on a random split vs a template-disjoint split. Writes `text_groups.csv`. |
| `train_dpdtf_v2.py` | Full revised protocol, run in stages: `features → cv → clip → stats → timing → explain`. |
| `audit/` | Audit results already computed on your `metadata.csv`. |

## 1. Install (once, in the Paperspace terminal)
```bash
pip install "scikit-learn>=1.1"   # everything else is already installed from your v1 run
```
(torch / torchvision are already in the Paperspace PyTorch image; v2 does not need statsmodels.)

## 2. Run
Copy both scripts to `/notebooks/storage/brinjal_mm_rag/`, then:
```bash
cd /notebooks/storage/brinjal_mm_rag
python text_leakage_audit.py --csv data/metadata.csv --out audit

# main protocol: template-disjoint nested CV (outputs_v2_template/)
nohup python -u train_dpdtf_v2.py --stage all > train_v2.log 2>&1 &
tail -f train_v2.log

# original random-split protocol, only for the "protocol comparison" table
nohup python -u train_dpdtf_v2.py --stage all --grouping none \
      --out outputs_v2_none > train_v2_none.log 2>&1 &
```
Expected time on an RTX A4000: about 15 min for feature caching, then roughly 30–60 min for 12 variants × 3 repeats × 5 outer folds, plus a few minutes for stats and timing. Each stage can be re-run on its own with `--stage cv`, `--stage stats`, etc. Finished (variant, repeat) results are skipped automatically.

If the CLIP model can't be downloaded, the CLIP stage is skipped with a message; everything else still runs.

## 3. Output tables and the reviewer comments they answer
| Output (`outputs_v2_template/tables/`) | Reviewer |
|---|---|
| `T1_main_results_mean_sd.csv`: accuracy / macro-F1 / weighted-F1 / macro-AUC, mean ± SD over 15 outer folds, pooled values, ECE, Brier | R1-2, R2-1 |
| `T2_paired_comparisons.csv`: every variant vs Full DP-DTF and vs Full DP-DTF-MD. Corrected resampled t-test (+Holm), two-sided Wilcoxon (method written), exact McNemar, paired bootstrap 95% CI of the difference | R1-5, R2-1 |
| `T3_per_class_*.csv`: all 21 classes, recall with Wilson 95% CI; `T3b_confused_pairs_*.csv` | R2-3 |
| `T4_robustness_by_condition.csv`, `T4b_...`: every variant under 5 image and 4 text perturbations | R2-5 |
| `T5_fallback_and_abstention.csv`: pre-specified fallback (τ = 0.5) and abstention rule | R2-5 |
| `T6_modality_gate_by_condition.csv`: does the gate down-weight bad text? | R2-5, explainability |
| `T7_failure_cases_*.csv`: every misclassified sample with image path and text | failure analysis |
| `T8_end_to_end_timing.csv`: decode + tokenise + model, batch 1 / 16, GPU and CPU, warm-up, synchronised | R2-5 |
| `figures/`: confusion matrices, reliability diagram, main results, Grad-CAM + attended words + gate | — |
| `metadata_v2_masked_grouped.csv`, `cv_splits_outer_test_and_inner_val.csv`, `oof/*.npz` (per-sample probabilities for every model and condition), `heads/`, `reproducibility_config.json` | R1-7 |

## 4. Things only you can fill in
1. **Text provenance (R1-3).** Who wrote each description, and did they see the label? Put this in the paper's Dataset section.
2. **Plant / plot / session id.** If you know which images come from the same plant or plot, add a `group` column to `metadata.csv`. v2 merges it with the template groups automatically.
3. **Severity.** v2 does not estimate severity. Either annotate it properly (see the earlier advice) or remove it from the paper.
