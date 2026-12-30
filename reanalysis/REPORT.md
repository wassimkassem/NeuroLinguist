# NeuroLinguist reanalysis for the CMPB Update revision (CMPBUP-D-26-00374)

Every value below is read from the result tables of this analysis; the manuscript and the response letter read the same tables.

## What was run

- Data: the cleaned feature table (1,107 recordings, 272 participants), the uncapped feature tables, the six disfluency count columns and the demographics. No transcript text and no audio were used.
- Models: logistic regression, RBF SVM, random forest (500 trees), XGBoost (300 trees, depth 5, learning rate 0.1), class-weighted, and their unweighted soft-vote ensemble. Threshold 0.5. No tuning.
- Protocol: stratified 5-fold cross-validation grouped by participant, 20 repeats (Cookie-Theft) or 10 repeats (pooled, ablation, sensitivity). Scaler and task z-scores fitted on training folds only. 95% intervals from a participant-cluster bootstrap. Paired comparisons on identical folds and resamples.
- Check: 204 stored means were recomputed with scikit-learn from the saved out-of-fold predictions, with no mismatch.

## 1. Task and diagnosis are confounded

| Task | Control | Dementia | Total |
|---|---|---|---|
| Cookie-Theft | 176 | 255 | 431 |
| Verbal fluency | 2 | 208 | 210 |
| Story recall | 1 | 234 | 235 |
| Sentence construction | 1 | 230 | 231 |
| All | 180 | 927 | 1107 |

Outside Cookie-Theft, 672 of 676 recordings (99.4%) are dementia; the 4 control recordings come from 2 participants. The TalkBank page for the corpus states that fluency, recall and sentence construction were given to the dementia group only. Information-unit coverage is zero on all 676 non-Cookie recordings and on 0 Cookie-Theft recordings, so it encodes the task.

![Recordings per task and group](figures/fig2_dataset_composition.png)

Recordings per cognitive task and group.

## 2. Pooled four-task evaluation (28 features, 10 x 5-fold)

| Pipeline | Accuracy | Balanced accuracy | Macro-F1 | ROC-AUC |
|---|---|---|---|---|
| Always Dementia | 0.837 [0.794, 0.877] | 0.500 [0.500, 0.500] | 0.456 [0.443, 0.467] | 0.500 [0.500, 0.500] |
| Task label only | 0.766 [0.748, 0.784] | 0.851 [0.830, 0.868] | 0.707 [0.667, 0.743] | 0.844 [0.805, 0.875] |
| Single model | 0.886 [0.863, 0.907] | 0.859 [0.818, 0.897] | 0.815 [0.770, 0.852] | 0.936 [0.914, 0.955] |
| Task-routed | 0.886 [0.861, 0.909] | 0.801 [0.755, 0.846] | 0.795 [0.748, 0.835] | 0.911 [0.874, 0.943] |

By task subset, accuracy of the single model is 0.716 on Cookie-Theft and 0.994 on the other three tasks, where always predicting dementia gives 0.994. No control recording outside Cookie-Theft was identified in any repeat.

![Pooled evaluation](figures/fig3_pooled_evaluation.png)

Pooled evaluation: all recordings (a), ROC-AUC over all pairs and over same-task pairs (b), and accuracy by task subset (c).

## 3. How much of the pooled performance is the task?

Matched pairs: ROC-AUC computed only over dementia-control pairs that come from the same task (45,760 of 166,860 pairs).

| Model | All pairs | Same-task pairs |
|---|---|---|
| Task label only | 0.844 [0.804, 0.876] | 0.478 [0.392, 0.565] |
| Single model | 0.936 [0.914, 0.955] | 0.804 [0.749, 0.854] |
| Task-routed | 0.911 [0.874, 0.942] | 0.792 [0.736, 0.845] |

The single model loses -0.132 [-0.173, -0.092] when the task is held constant. The task label alone reaches 98% [89%, 110%] of the model's above-chance balanced accuracy and 79% [71%, 86%] of its above-chance ROC-AUC.

## 4. Task pooling or participant overlap?

Three published transcript studies list 243 control and 1,017 to 1,049 dementia transcripts, the size of the four tasks pooled and not of Cookie-Theft (309 dementia). The same composition was rebuilt here (1,037 dementia, 243 control) with transcript features only, and crossed with the type of split.

| Data | Split | Accuracy | F1 (dementia) | ROC-AUC |
|---|---|---|---|---|
| Cookie-Theft only | participant-grouped | 0.698 [0.652, 0.745] | 0.723 | 0.775 [0.726, 0.823] |
| Cookie-Theft only | recording-level random | 0.712 [0.663, 0.761] | 0.733 | 0.789 [0.743, 0.835] |
| four tasks pooled | participant-grouped | 0.874 [0.855, 0.892] | 0.919 | 0.936 [0.922, 0.950] |
| four tasks pooled | recording-level random | 0.877 [0.858, 0.896] | 0.921 | 0.938 [0.923, 0.951] |

Pooling the tasks changes ROC-AUC by +0.161 [+0.126, +0.196]. Letting participants appear on both sides of the split changes it by +0.002 [-0.004, +0.007] on pooled data and +0.014 [-0.007, +0.035] on Cookie-Theft. Always predicting dementia gives accuracy 0.810 and F1 0.895 on the pooled data. This holds for interpretable transcript features; it was not tested on neural networks.

![Pooling and overlap](figures/fig4_pooling_vs_overlap.png)

Accuracy (a) and ROC-AUC (b) for one task or four, with grouped and random splits.

## 5. Routing ablation on identical training data

Repeated cross-validation, routed minus single: accuracy +0.000 [-0.016, +0.016], balanced accuracy -0.059 [-0.090, -0.029], macro-F1 -0.020 [-0.047, +0.006], ROC-AUC -0.025 [-0.047, -0.007]. Routing was ahead on accuracy in 5 of 10 repeats.

Original 80/10/10 split (116 test recordings), threshold 0.5:

| Setting | Accuracy | Correct | Macro-F1 | ROC-AUC | Cookie-Theft correct | Other tasks correct |
|---|---|---|---|---|---|---|
| single model, train only (881) | 0.888 | 103/116 | 0.821 | 0.926 | 33/43 | 70/73 |
| routed, train only (881) | 0.905 | 105/116 | 0.837 | 0.887 | 35/43 | 70/73 |
| single model, train+val (991) | 0.879 | 102/116 | 0.816 | 0.933 | 32/43 | 70/73 |
| routed, train+val (991) | 0.905 | 105/116 | 0.837 | 0.889 | 35/43 | 70/73 |

Re-implementation of the submitted protocol (all-row task z-scores, inverted positive-class weight, validation-tuned threshold, no hyperparameter search, current library versions) gives 0.836 to 0.897 on the same test split. The submitted 0.922 was not reproduced.

## 6. Cookie-Theft only (23 features, 20 x 5-fold)

n = 431 recordings (176 control, 255 dementia), 246 participants. Always predicting dementia: 0.592.

| Model | Accuracy | Balanced accuracy | ROC-AUC | Sensitivity | Specificity |
|---|---|---|---|---|---|
| Logistic regression | 0.706 [0.651, 0.761] | 0.711 [0.657, 0.765] | 0.782 [0.726, 0.839] | 0.681 | 0.741 |
| SVM (RBF) | 0.713 [0.660, 0.769] | 0.695 [0.641, 0.752] | 0.791 [0.738, 0.844] | 0.789 | 0.602 |
| Random forest | 0.719 [0.663, 0.775] | 0.717 [0.660, 0.774] | 0.801 [0.745, 0.854] | 0.727 | 0.706 |
| XGBoost | 0.702 [0.645, 0.759] | 0.693 [0.635, 0.753] | 0.773 [0.714, 0.833] | 0.741 | 0.646 |
| Soft-vote ensemble | 0.714 [0.656, 0.773] | 0.709 [0.649, 0.769] | 0.799 [0.744, 0.854] | 0.737 | 0.681 |
| Information-unit coverage alone | 0.689 [0.641, 0.740] | 0.687 [0.638, 0.738] | 0.745 [0.690, 0.801] | 0.698 | 0.676 |

- Control versus probable or possible AD (n = 386): ensemble accuracy 0.754 [0.698, 0.808], ROC-AUC 0.840 [0.789, 0.885].
- One decision per participant (mean probability over a participant's recordings): accuracy 0.770, ROC-AUC 0.844.
- Age check on the 352 recordings with age (controls 64.0 years, dementia 71.0): age alone ROC-AUC 0.717 [0.645, 0.786]; speech ensemble 0.810; speech plus age 0.842.

![Cookie-Theft models](figures/fig5_cookie_models.png)

Cookie-Theft-only ROC curves (a) and accuracy and ROC-AUC with 95% intervals (b).

## 7. Modality ablation and feature importance (Cookie-Theft)

| Feature set | Features | ROC-AUC | Change vs all |
|---|---|---|---|
| all 23 features | 23 | 0.801 [0.747, 0.850] | reference |
| without linguistic | 18 | 0.807 [0.752, 0.853] | +0.006 [-0.010, +0.022] |
| linguistic only | 5 | 0.680 [0.613, 0.743] | -0.121 [-0.180, -0.067] |
| without acoustic | 16 | 0.791 [0.734, 0.841] | -0.010 [-0.036, +0.015] |
| acoustic only | 7 | 0.662 [0.603, 0.722] | -0.139 [-0.204, -0.072] |
| without semantic | 20 | 0.774 [0.717, 0.827] | -0.027 [-0.052, -0.004] |
| semantic only | 3 | 0.737 [0.678, 0.794] | -0.064 [-0.113, -0.014] |
| without disfluency and length | 15 | 0.777 [0.722, 0.829] | -0.024 [-0.050, +0.005] |
| disfluency and length only | 8 | 0.726 [0.663, 0.782] | -0.075 [-0.124, -0.024] |
| without information-unit coverage | 22 | 0.781 [0.724, 0.833] | -0.020 [-0.041, +0.002] |

Largest permutation effects on the ensemble (drop in ROC-AUC): information_unit_coverage 0.083 (d = -1.13); revision_rate 0.031 (d = +0.66); fragment_rate 0.024 (d = +0.64); pitch_variability 0.016 (d = +0.43); semantic_coherence 0.011 (d = +0.35). All other features are below 0.006.

![Ablation and importance](figures/fig6_ablation_importance.png)

Modality ablation (a) and permutation importance (b).

## 8. Sensitivity and cohort checks (Cookie-Theft)

| Analysis (10 x 5-fold) | Recordings | Features | Accuracy | ROC-AUC |
|---|---|---|---|---|
| reference (23 features) | 431 | 23 | 0.718 [0.662, 0.771] | 0.798 [0.742, 0.851] |
| no pre-selection, fold-wise caps (28 features) | 431 | 28 | 0.708 [0.652, 0.764] | 0.792 [0.735, 0.846] |
| transcript only, no pre-selection (20 features) | 431 | 20 | 0.710 [0.654, 0.765] | 0.785 [0.724, 0.841] |
| transcript only, all 552 recordings (20 features) | 552 | 20 | 0.705 [0.657, 0.754] | 0.779 [0.730, 0.826] |
| reference without digital-silence recordings | 385 | 23 | 0.712 [0.655, 0.765] | 0.799 [0.740, 0.850] |

- Pre-selection. Five candidate features had been dropped and five others capped using the whole dataset. Removing both choices changes ROC-AUC by -0.006 [-0.016, +0.005] and accuracy by -0.010 [-0.038, +0.019].
- Audio. Transcript features alone change ROC-AUC by -0.013 [-0.036, +0.011] on the same recordings.
- Age. Between dementia and control recordings within three years of age, age alone gives 0.512 and the speech ensemble 0.797 [0.730, 0.865] (5,419 pairs). Within five years: 0.545 and 0.797.
- Age and sex together. Over pairs of the same sex and within three years of age (2,705 pairs) the speech ensemble has 0.795 [0.709, 0.872].
- First available visit only (76 control, 170 dementia recordings): accuracy 0.745 [0.687, 0.801], ROC-AUC 0.810 [0.748, 0.868].
- Operating point. At 90% sensitivity the ensemble has a specificity of 0.417 [0.231, 0.576].
- Exclusions. Of 1,290 parsed recordings (293 participants), 164 had no readable audio, 6 had fewer than 10 words and 13 failed acoustic extraction. On Cookie-Theft 176 of 243 control (72.4%) and 255 of 309 dementia recordings (82.5%) were kept.
- Digital silence (intensity range above 120 dB): 21 of 176 control and 25 of 255 dementia Cookie-Theft recordings; 83 of 234 dementia recordings of story recall.

## 9. What does not hold from the first version

- The 92.2% accuracy. It came from a single 116-recording split of the pooled data and is mostly task identity. A re-implementation of that protocol gives 0.836 to 0.897, so it was not reproduced.
- The claim that task routing improves performance.
- The comparison with BERT and fusion baselines, which were scored on the same confounded split and were not re-run.
- "Early detection". The dementia group is mainly established probable AD.

## 10. Known limits

- One corpus, no external validation.
- Information-unit coverage matches keywords as character strings, so "he" also matches inside "the". It is a coarse measure of content.
- Acoustic features were computed on whole recordings, including the examiner's speech.
- Manual transcripts and manual disfluency codes were used.
