<div align="center">

# 🧠 NeuroLinguist

### AI-Based Alzheimer's Detection through Multi-Modal Speech Analysis

An interpretable speech pipeline for Alzheimer's dementia detection, evaluated on the DementiaBank Pitt Corpus. On the Cookie-Theft task it reaches a ROC-AUC of **0.80** and an accuracy of **0.71** under repeated participant-grouped cross-validation. An earlier headline figure of 92.2% has been withdrawn; see [Key Results](#key-results).

[Demo Video](https://youtu.be/Ef0dQhjh0Vk) · [Report](docs/NeuroLinguist_Final_Report.pdf) · [How to Run](#-running-the-web-app)

![Python](https://img.shields.io/badge/Python-3.11-blue) ![Flask](https://img.shields.io/badge/Flask-3.0-black) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8-orange) ![XGBoost](https://img.shields.io/badge/XGBoost-2.0-green) ![License](https://img.shields.io/badge/License-MIT-yellow)

</div>

---

## Overview

NeuroLinguist screens for cognitive decline from a single speech sample. It mirrors the way a clinician listens — *what* is said, *how* it's said, and whether it *makes sense* — by extracting features across four modalities from a transcript (and optional audio), then routing the sample to a task-specific ensemble of classifiers.

It was built as a final-year capstone (EECE 502) at the **American University of Beirut**.

**Team:** Wassim Kassem · Ali El Hajj · Tamer Lammam  
**Advisor:** Dr. Karim Kabalan

<div align="center">

| Healthy control | Dementia |
|:---:|:---:|
| ![Control result](assets/1_result_control.png) | ![Dementia result](assets/2_result_dementia.png) |

</div>

---

## Key Results

The first version of this project reported 92.2% accuracy for a task-routed ensemble on a single test split of all four tasks. A re-evaluation showed that this figure mostly reflects how the corpus was collected: 176 of 180 control recordings are Cookie-Theft descriptions, while 99.4% of the recordings from the other tasks come from the dementia group. A classifier that sees only the task label already reaches a balanced accuracy of 0.85, and task routing adds nothing when both models are trained on the same data. The 92.2% figure could not be reproduced and is withdrawn.

When only recordings of the same task are compared, the ROC-AUC of the pooled model falls from 0.936 to 0.804. The same sample composition appears in three published studies that report 88% to 92% on this corpus. Rebuilding it with interpretable transcript features shows that pooling the tasks raises ROC-AUC by 0.161, while letting participants appear in both training and test data adds 0.002.

Current results, all from participant-grouped five-fold cross-validation with 95% participant-cluster bootstrap intervals:

| Evaluation | Accuracy | Balanced accuracy | ROC-AUC |
|----------|:--------:|:----------:|:-------:|
| **Cookie-Theft only, 23 features** (431 recordings) | **0.714** [0.656, 0.773] | 0.709 | **0.799** [0.744, 0.854] |
| Cookie-Theft, control vs probable or possible AD (386) | 0.754 [0.698, 0.808] | 0.754 | 0.840 [0.789, 0.885] |
| All tasks pooled, single model (1,107) | 0.886 [0.863, 0.907] | 0.859 | 0.936 |
| All tasks pooled, task label only, no speech features | 0.766 [0.748, 0.784] | 0.851 | 0.844 |

The pooled rows are shown to document the confound, not as a performance claim. No external validation has been done. Code, tables and a full report are in [`reanalysis/`](reanalysis/REPORT.md). To check a classifier of your own for this kind of confounding, use [`confound_audit.py`](reanalysis/confound_audit.py).

The report, poster and slides in `docs/` and the files in `results/` are the original capstone versions and still show the earlier figures.

The BERT experiment in `scripts/modeling/04_bert_multimodal.py` was scored on the same pooled split and has not been re-evaluated, so no comparison with it is claimed here.

---

## How It Works

```
                         ┌─────────────────────────────┐
   Transcript (.cha /    │  Feature Extraction          │
   pasted text)  ─────▶  │  • Linguistic (spaCy)        │
                         │  • Semantic  (Sentence-BERT) │ ──┐
   Audio (.wav/.mp3,     │  • Acoustic  (Parselmouth)   │   │
   optional)     ─────▶  │  • Disfluency biomarkers     │   │
                         └─────────────────────────────┘   │
                                                            ▼
                                        ┌───────────────────────────────┐
                                        │  Task Router                   │
                                        │  cookie?  ──▶ cookie ensemble  │
                                        │  else     ──▶ non-cookie ens.  │
                                        └───────────────────────────────┘
                                                            │
                          ┌─────────────────────────────────┘
                          ▼
        ┌──────────────────────────────────────┐
        │  Specialist Ensemble (soft-vote)      │
        │  Logistic Reg · SVM · RF · XGBoost    │
        └──────────────────────────────────────┘
                          │
                          ▼
        Prediction + confidence + SHAP-style explanation
```

The web app's feature extraction is written to mirror the training scripts line-by-line, so inference is consistent with how the models were trained.

### The 32 features (4 modalities)

- **Linguistic (spaCy):** syntactic complexity, pronoun/noun ratio, repetition rate, word-frequency index, content/function ratio.
- **Acoustic (Praat / Parselmouth):** mean pause duration, speech-time ratio, pitch range, pitch variability, intensity range, jitter, shimmer.
- **Semantic (Sentence-BERT):** semantic coherence, information-unit coverage, story-recall similarity, global semantic drift — plus task-normalized (z-scored) variants.
- **Disfluency biomarkers:** filler rate, unfilled-pause rate, revision rate, fragment rate, utterance rate, words-per-utterance, word count.

The strongest feature on Cookie-Theft is **information-unit coverage** (Cohen's *d* = −1.13, dementia minus control): how much of the expected visual scene the speaker describes. It is zero by definition on the other tasks, so on pooled data it encodes the task.

---

## Interpretability

Healthcare screening is only useful if a clinician can see *why*. NeuroLinguist provides:

- **SHAP feature attributions** — global importance and per-prediction breakdowns.
- **A plain-English clinical interpretation** generated per sample.
- **Per-feature distribution comparisons** — each value plotted against the training-population Gaussian, with z-score and percentile.

<div align="center">

![SHAP beeswarm](results/shap/shap_beeswarm.png)

*SHAP beeswarm — feature impact across the test set.*

![Distribution comparison](assets/7_analysis_bellcurves.png)

*Per-feature distribution view from the web app.*

</div>

---

## Running the Web App

### Option A — Docker (recommended)

```bash
cd app
docker compose up --build
# open http://localhost:5000
```

### Option B — local Python

```bash
cd app
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python app.py
# open http://localhost:5000
```

Upload a CHAT (`.cha`) transcript or paste text, choose the cognitive task, optionally add audio, and click **Analyze**. The trained models ship in `app/models/` (~5 MB), so no training is required to run the demo.

---

## Reproducing the Pipeline

Requires DementiaBank Pitt Corpus access — see **[DATA.md](DATA.md)**.

```bash
# 1. Preprocess transcripts
python scripts/preprocess_transcripts/run_preprocessing.py

# 2. Extract features
python scripts/feature_extraction/extract_linguistic_features.py
python scripts/feature_extraction/extract_acoustic_features_fast.py   # ~30x faster than librosa
python scripts/feature_extraction/extract_semantic_features.py
python scripts/feature_extraction/clean_and_merge_features.py

# 3. Train & evaluate (numbered in order)
python scripts/modeling/01_prepare_data.py        # participant-level split (first version)
python scripts/modeling/02_train_baselines.py
python scripts/modeling/07_max_accuracy.py        # task-routed ensemble (first version, superseded by reanalysis/)
python scripts/modeling/09_shap_analysis.py
python scripts/modeling/10_export_models.py        # → app/models/
```

> The acoustic extractor uses **Parselmouth/Praat** instead of librosa, cutting extraction from ~8 hours to ~15 minutes.

---

## Repository Layout

```
NeuroLinguist/
├── app/            Flask web app (app.py, templates, Dockerfile, trained models)
├── scripts/        Full pipeline: setup → preprocessing → features → modeling (01–10)
├── notebooks/      Exploratory data analysis
├── results/        All EDA, modeling, and SHAP outputs + metrics
├── docs/           Final report (PDF), poster, presentation
├── assets/         Screenshots used in this README
├── DATA.md         How to obtain the (restricted) dataset
└── LICENSE         MIT (code only; dataset excluded)
```

---

## Tech Stack

**ML:** scikit-learn, XGBoost, SHAP · **NLP:** spaCy, Sentence-BERT (all-MiniLM-L6-v2) · **Audio:** Praat / Parselmouth · **App:** Flask, Docker · **Data:** pandas, NumPy

---

## References & Notes

- **DementiaBank Pitt Corpus** — https://dementia.talkbank.org/
- **ADReSS Challenge** — https://luzs.gitlab.io/adress/
- This is a research/educational screening tool, **not** a diagnostic device. It does not provide a clinical diagnosis.

<div align="center">

**Wassim Kassem** · Ali El Hajj · Tamer Lammam — American University of Beirut, 2026  
Advisor: Dr. Karim Kabalan

</div>
