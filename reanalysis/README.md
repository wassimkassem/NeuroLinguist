# Reanalysis for the revised manuscript

Code, recorded outputs and result tables behind the revised manuscript CMPBUP-D-26-00374.

## Contents

- `NeuroLinguist_revision_analysis.ipynb`: the code that was run, with its recorded output. Sections: feature table and helper module; Cookie-Theft cross-validation; pooled evaluation and routing ablation; modality ablation and feature importance; numbers quoted in the paper; sensitivity analyses; exclusions; independent recomputation; matched pairs; test of `confound_audit.py`; task pooling versus participant overlap; figures.
- `nl_helpers.py`: helper module written by the first notebook cell (feature lists, models, metrics, participant-cluster bootstrap).
- `confound_audit.py`: checks any binary classifier for a recorded confounder, from a table of predicted probabilities (see below).
- `make_figures.py`: draws Figures 1 to 6 at 600 dpi from the result tables.
- `tables/`: every result table (`r1_*` Cookie-Theft, `r3_*` pooled and routing, `r4_*` ablation, `r5_*` feature importance, `r6_*` sensitivity, exclusions and age matching, `r7_*` matched pairs, share of the task label, operating points and first visits, `r8_*` task pooling versus participant overlap, `e0_*` composition) and `manuscript_numbers.json`, the file from which the manuscript takes its numbers.
- `figures/`: Figures 1 to 6.
- `REPORT.md`: summary of the results.

## Check your own model

`confound_audit.py` needs one row per recording with the true label (0 or 1), the out-of-fold probability, the participant and the confounders. It reports ROC-AUC over all pairs and over confounder-matched pairs, a confounder-only baseline with its share of the model's above-chance performance, and accuracy per category.

```bash
python confound_audit.py predictions.csv --label y --prob p --participant id --categorical task sex --numeric age --tolerance 3
```

It needs numpy, pandas and scikit-learn.

## Inputs (not included)

The DementiaBank data-use agreement does not allow redistribution. To re-run, place in `data_in/`:

- `features_all_clean.csv`: the cleaned feature table (1,107 rows)
- `features_linguistic.csv`, `features_acoustic.csv`, `features_semantic.csv`: the uncapped feature tables written by `scripts/feature_extraction/`, for the sensitivity analyses
- `metadata.csv`
- `disfluency_counts.csv`: `participant_id`, `session`, `task_folder` and the six count columns of `transcripts_clean.csv` (`utterance_count`, `filler_count`, `unfilled_pause_count`, `repetition_count`, `revision_count`, `fragment_count`). No transcript text is needed.

## How to run

Create `results/` and `.cache/` beside `data_in/`, start Jupyter in `results/`, and run the notebook from top to bottom. Allow at least half an hour on two CPU cores. In sections 10 and 12, set the paths to `confound_audit.py` and `make_figures.py`.

Environment: Python 3.13.18, scikit-learn 1.9.1, XGBoost 3.5.0, NumPy 2.5.3, pandas 3.0.5, SciPy 1.18.1, matplotlib. Random seeds are fixed in the code.

The evaluation and plotting code was written with Claude (Anthropic); see the declaration in the paper.
