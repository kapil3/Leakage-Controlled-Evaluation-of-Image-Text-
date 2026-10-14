# DP-DTF v2 - results summary (template-disjoint nested CV)

## 1. Main results  (mean ± SD over repeats x outer folds)

|                                    |   accuracy_mean |   accuracy_sd |   macro_f1_mean |   macro_f1_sd |   macro_auc_ovr_mean |   ece_pooled |
|:-----------------------------------|----------------:|--------------:|----------------:|--------------:|---------------------:|-------------:|
| Cross-attention only               |           81.14 |          4.62 |           68.22 |          5.33 |                98.54 |         0.16 |
| DP-DTF image path only             |           81.24 |          6.65 |           67.54 |          7.03 |                98.63 |         0.18 |
| Cross-attention + modality dropout |           80.35 |          5.07 |           65.63 |          6.71 |                98.57 |         0.19 |
| DP-DTF without gate                |           79.63 |          5.22 |           65.35 |          6.91 |                98.19 |         0.12 |
| DP-DTF text path only              |           77.63 |          5.35 |           63.83 |          6.96 |                98.09 |         0.14 |
| Full DP-DTF + modality dropout     |           79.5  |          5.07 |           63.68 |          5.85 |                98.43 |         0.18 |
| Concatenation                      |           78.95 |          7.48 |           63.45 |          8.87 |                98.5  |         0.18 |
| Full DP-DTF                        |           77.8  |          4.33 |           63.22 |          5.06 |                98.1  |         0.11 |
| DP-DTF without router              |           78.1  |          3.8  |           63.21 |          5.07 |                98.16 |         0.13 |
| CLIP linear probe (image+text)     |           72.98 |          6.47 |           61.71 |          7.56 |                97.82 |         0.08 |
| Concatenation + modality dropout   |           78.4  |          5.48 |           60.79 |          6.33 |                98.53 |         0.2  |
| Text only                          |           70.7  |          5.2  |           52.38 |          7.15 |                97.38 |         0.19 |
| CLIP linear probe (image)          |           58.5  |          2.49 |           45.99 |          3.69 |                95.26 |         0.05 |
| Image only                         |           51.04 |          7.25 |           28.42 |          6.91 |                94.73 |         0.11 |
| CLIP zero-shot                     |           10.42 |          2.3  |            7.33 |          2.09 |                63.42 |         0.16 |

Highest macro-F1: **Cross-attention only** (68.22%).

## 3. Answers to the reviewer questions

**Q1 (R2-1) Does full DP-DTF beat simple concatenation?**  
Full DP-DTF vs Concatenation, macro-F1: -0.22 pp (Holm p = 1, 95% CI [-3.03, 4.32]) -> NO SIGNIFICANT DIFFERENCE  
accuracy: -1.15 pp (Holm p = 1, 95% CI [-2.18, 2.18]) -> NO SIGNIFICANT DIFFERENCE

**Q2 (R2-1) Does full DP-DTF beat cross-attention only?**  
Full DP-DTF vs Cross-attention only, macro-F1: -5.00 pp (Holm p = 1, 95% CI [-6.77, 0.85]) -> NO SIGNIFICANT DIFFERENCE  
accuracy: -3.33 pp (Holm p = 1, 95% CI [-3.79, 0.34]) -> NO SIGNIFICANT DIFFERENCE

**Q3 (R2-1) Does the gate help? (full vs no-gate)**  
Full DP-DTF vs DP-DTF without gate, macro-F1: -2.13 pp (Holm p = 1, 95% CI [-6.47, 0.59]) -> NO SIGNIFICANT DIFFERENCE  
accuracy: -1.83 pp (Holm p = 1, 95% CI [-3.79, -0.34]) -> NO SIGNIFICANT DIFFERENCE

**Q4 (R2-1) Does the router help? (full vs no-router)**  
Full DP-DTF vs DP-DTF without router, macro-F1: +0.01 pp (Holm p = 1, 95% CI [-3.31, 3.66]) -> NO SIGNIFICANT DIFFERENCE  
accuracy: -0.30 pp (Holm p = 1, 95% CI [-1.95, 1.49]) -> NO SIGNIFICANT DIFFERENCE

**Q5 (comment 5) Does adding the image help over text only?**  
Full DP-DTF vs Text only, macro-F1: +10.85 pp (Holm p = 0.315, 95% CI [9.27, 16.81]) -> NO SIGNIFICANT DIFFERENCE  
accuracy: +7.10 pp (Holm p = 0.371, 95% CI [5.86, 10.92]) -> NO SIGNIFICANT DIFFERENCE

**Q6 Does adding text help over image only?**  
Full DP-DTF vs Image only, macro-F1: +34.80 pp (Holm p = 8.62e-05, 95% CI [32.65, 41.59]) -> SIGNIFICANTLY BETTER  
accuracy: +26.76 pp (Holm p = 0.000227, 95% CI [25.52, 32.87]) -> SIGNIFICANTLY BETTER

**Q7 (R2-5) Modality-dropout DP-DTF vs modality-dropout concatenation**  
Full DP-DTF + modality dropout vs Concatenation + modality dropout, macro-F1: +2.88 pp (Holm p = 1, 95% CI [-2.01, 4.04]) -> NO SIGNIFICANT DIFFERENCE  
accuracy: +1.11 pp (Holm p = 1, 95% CI [-1.38, 3.45]) -> NO SIGNIFICANT DIFFERENCE

**Q8 (R2-5) Does modality dropout cost accuracy on clean input?**  
Full DP-DTF + modality dropout vs Full DP-DTF, macro-F1: +0.45 pp (Holm p = 1, 95% CI [-5.49, 1.69]) -> NO SIGNIFICANT DIFFERENCE  
accuracy: +1.70 pp (Holm p = 1, 95% CI [-1.84, 2.53]) -> NO SIGNIFICANT DIFFERENCE

**Q9 (R2-2) DP-DTF-MD vs CLIP linear probe (image+text)**  
Full DP-DTF + modality dropout vs CLIP linear probe (image+text), macro-F1: +1.96 pp (Holm p = 1, 95% CI [-4.03, 3.75]) -> NO SIGNIFICANT DIFFERENCE  
accuracy: +6.53 pp (Holm p = 0.677, 95% CI [2.87, 9.08]) -> NO SIGNIFICANT DIFFERENCE

## 4. Robustness: macro-F1 (%) under each perturbation (R2-5)

| condition            |   Image only |   Concatenation |   Full DP-DTF |   Concatenation + modality dropout |   Full DP-DTF + modality dropout |
|:---------------------|-------------:|----------------:|--------------:|-----------------------------------:|---------------------------------:|
| blur|clean           |        19.24 |           61.21 |         60.02 |                              54.91 |                            51.47 |
| bright|clean         |        28.98 |           64.87 |         65.05 |                              62.24 |                            64.85 |
| clean|clean          |        29.73 |           65.13 |         65.43 |                              62.14 |                            65.1  |
| clean|incorrect_text |        29.73 |           11.76 |          9.32 |                              21.94 |                            23    |
| clean|missing_text   |        29.73 |           21.72 |         16.65 |                              30.3  |                            36.33 |
| clean|partial_text   |        29.73 |           52.38 |         52.26 |                              52.21 |                            54.42 |
| clean|token_drop     |        29.73 |           59.36 |         56.82 |                              57.71 |                            58.68 |
| dark|clean           |        28.86 |           65.19 |         65.17 |                              62.43 |                            63.71 |
| motion_blur|clean    |        19.36 |           61.35 |         60.37 |                              53.84 |                            53.2  |
| occlusion|clean      |        26.06 |           65.1  |         64.74 |                              62.55 |                            61.86 |

- missing_text: DP-DTF 16.6% -> with modality dropout 36.3% (image only: 29.7% on clean input)

- incorrect_text: DP-DTF 9.3% -> with modality dropout 23.0% (image only: 29.7% on clean input)

If the modality-dropout model under missing text is close to image-only, the missing-text failure (old 26%) is solved. Incorrect text is harder: compare with the fallback table.

## 5. Fallback and abstention rules (R2-5)

| variant           | condition            |   standard_acc |   standard_macroF1 |   fallback_acc |   fallback_macroF1 |   image_only_path_acc |   abstain_coverage |   abstain_selective_acc |
|:------------------|:---------------------|---------------:|-------------------:|---------------:|-------------------:|----------------------:|-------------------:|------------------------:|
| A3_Concat         | clean|clean          |          79.2  |              65.13 |          65.21 |              47.75 |                 39.2  |              40.77 |                   87.8  |
| A3_Concat         | clean|incorrect_text |          19.31 |              11.76 |          33.95 |              18.54 |                 39.2  |              27.01 |                   48.38 |
| A4_CrossAttn_Only | clean|clean          |          81.23 |              69.35 |          68.51 |              54.67 |                 37.74 |              39.85 |                   87.79 |
| A4_CrossAttn_Only | clean|incorrect_text |          18.85 |              12.82 |          33.18 |              19.41 |                 37.74 |              25.33 |                   48.52 |
| A9_Full_DPDTF     | clean|clean          |          77.74 |              65.43 |          67.66 |              53.05 |                 27.05 |              27.16 |                   87.22 |
| A9_Full_DPDTF     | clean|incorrect_text |          15.29 |               9.32 |          22.57 |              13.35 |                 27.05 |              17.32 |                   42.3  |
| B3_Concat_MD      | clean|clean          |          78.62 |              62.14 |          63.22 |              42.19 |                 50.04 |              57.09 |                   83.56 |
| B3_Concat_MD      | clean|incorrect_text |          34.02 |              21.94 |          47.36 |              28.34 |                 50.04 |              45.13 |                   57.01 |
| B4_CrossAttn_MD   | clean|clean          |          80.46 |              66.58 |          67.16 |              50.21 |                 53.18 |              59.96 |                   84.76 |
| B4_CrossAttn_MD   | clean|incorrect_text |          35.71 |              24.16 |          50.11 |              33.2  |                 53.18 |              48.12 |                   59.77 |
| B9_Full_DPDTF_MD  | clean|clean          |          79.66 |              65.1  |          68.16 |              50.01 |                 53.87 |              61.53 |                   83.15 |
| B9_Full_DPDTF_MD  | clean|incorrect_text |          34.18 |              23    |          49.77 |              33.36 |                 53.87 |              47.01 |                   59.93 |

Read it as: under incorrect text, does `fallback_acc` beat `standard_acc`? With abstention, `abstain_selective_acc` is the accuracy on the cases the system answers; `abstain_coverage` is how often it answers.

## 6. Does the modality gate down-weight bad text? (explainability)

| variant          | condition            |   mean_image_weight |   mean_text_weight |
|:-----------------|:---------------------|--------------------:|-------------------:|
| A9_Full_DPDTF    | clean|clean          |               0.649 |              0.351 |
| A9_Full_DPDTF    | clean|missing_text   |               0.63  |              0.37  |
| A9_Full_DPDTF    | clean|partial_text   |               0.645 |              0.355 |
| A9_Full_DPDTF    | clean|token_drop     |               0.648 |              0.352 |
| A9_Full_DPDTF    | clean|incorrect_text |               0.646 |              0.354 |
| B9_Full_DPDTF_MD | clean|clean          |               0.553 |              0.447 |
| B9_Full_DPDTF_MD | clean|missing_text   |               0.547 |              0.453 |
| B9_Full_DPDTF_MD | clean|partial_text   |               0.552 |              0.448 |
| B9_Full_DPDTF_MD | clean|token_drop     |               0.553 |              0.447 |
| B9_Full_DPDTF_MD | clean|incorrect_text |               0.551 |              0.449 |

If the image weight rises under missing or incorrect text, the gate is doing what the paper claims. If it stays the same, do not claim "adaptive" weighting.

## 7. Weakest classes, Full DP-DTF + modality dropout (R2-3)

| class                        |   support |   recall |   recall_wilson95_low |   recall_wilson95_high |   f1 |
|:-----------------------------|----------:|---------:|----------------------:|-----------------------:|-----:|
| Brinjal_Cercospora_leaf_spot |         5 |      0   |                  -0   |                   43.4 |  0   |
| Brinjal_Fusarium_oxysporium  |        17 |      0   |                   0   |                   18.4 |  0   |
| Cabbage_Alternaria_leaf_spot |        11 |      0   |                   0   |                   25.9 |  0   |
| Tomato_Septoria_leaf_spot    |        27 |     22.2 |                  10.6 |                   40.8 | 30.8 |
| Tomato_Early_blight          |        19 |     31.6 |                  15.4 |                   54   | 38.7 |
| Tomato_Potassium_deficiency  |        26 |     42.3 |                  25.5 |                   61.1 | 45.8 |

Most frequent confusions:

| true                            | predicted                       |   count |
|:--------------------------------|:--------------------------------|--------:|
| Brinjal_Fusarium_oxysporium     | Brinjal_Verticilium_wilt        |      11 |
| Brinjal_healthy                 | Brinjal_Phytophthora_blight     |      11 |
| Chilli_Leaf_curl_virus          | Chilli_Yellow_vein_mosaic_virus |      10 |
| Brinjal_Verticilium_wilt        | Brinjal_Fusarium_oxysporium     |       9 |
| Chilli_Yellow_vein_mosaic_virus | Chilli_Leaf_curl_virus          |       9 |
| Cabbage_Alternaria_leaf_spot    | Cabbage_Verona                  |       8 |

## 8. End-to-end inference time (R2-5)

| device           |   batch |   decode+resize+normalise_ms |   tokenise+transfer_ms |   model_forward_ms |   end_to_end_ms_median |   images_per_s_end_to_end |
|:-----------------|--------:|-----------------------------:|-----------------------:|-------------------:|-----------------------:|--------------------------:|
| NVIDIA RTX A4000 |       1 |                        72.5  |                   0.42 |              12.12 |                  85.18 |                     11.74 |
| NVIDIA RTX A4000 |      16 |                      1219.34 |                   1.55 |              16.59 |                1237.82 |                     12.93 |
| CPU (8 threads)  |       1 |                        73.6  |                   0.32 |              33.57 |                 107.76 |                      9.28 |
| CPU (8 threads)  |      16 |                      1189.82 |                   1.52 |             323.42 |                1547.75 |                     10.34 |

## 9. What to claim in the paper

- DP-DTF is NOT significantly better than concatenation: do not claim a novel, superior fusion. Reframe the contribution around the benchmark, leakage analysis and modality-reliability results.
- Modality dropout vs no dropout on clean input: +0.45 pp (Holm p = 1, 95% CI [-5.49, 1.69]) -> NO SIGNIFICANT DIFFERENCE. If it is not worse on clean input and much better under missing text, make it the main model.
- Always report the template-disjoint numbers as the main results, and say the text was LLM-generated.