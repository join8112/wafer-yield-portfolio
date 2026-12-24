# Wafer Defect Classification & Yield Prediction

![CI](https://github.com/join8112/wafer-yield-portfolio/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://wafer-yield-portfolio.streamlit.app/)

**▶ Live demo: [wafer-yield-portfolio.streamlit.app](https://wafer-yield-portfolio.streamlit.app/)**: classify a wafer map, see what its defect pattern costs in
yield, and explore the SECOM drift findings in the browser, with nothing to install.

> **中文摘要：** 以公開半導體資料建立兩個模型：(1) 晶圓圖缺陷型態分類（WM-811K，CNN），
> (2) 由製程感測參數預測良品/不良（SECOM，梯度提升 + SHAP），並分析不同缺陷型態造成的良率損失。
> 重點放在不平衡資料處理、可解釋性，以及對製程工程師有用的結論。
> 最後以 Streamlit 互動展示串起三部分：分類晶圓、估計各缺陷型態的良率損失、找出關鍵製程訊號。
> **線上展示：** [https://wafer-yield-portfolio.streamlit.app/](https://wafer-yield-portfolio.streamlit.app/)（免安裝，直接在瀏覽器操作）

## Why this project

In semiconductor manufacturing, every point of yield is money. Engineers need to know
**what kind of defect** is on a wafer (its spatial pattern points to the root-cause tool or
step) and **which process conditions** lead to failures. This project tackles both questions
with public fab data and asks how much yield each defect pattern costs.

## Datasets

| Dataset | What it contains | Task here |
|---|---|---|
| [WM-811K](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map) | 811,457 wafer maps (die pass/fail grid), ~172k labeled with 9 patterns | Classify defect pattern; compute per-wafer die yield |
| [SECOM](https://archive.ics.uci.edu/dataset/179/secom) | 1,567 production runs × 590 anonymised sensor readings, pass/fail label | Predict fail; find the process signals that drive it |

**Honest limitation:** the two datasets come from different fabs and share no wafer IDs, so
one wafer cannot be traced from its process readings to its defect pattern. The
"defect → yield" link is built *within* WM-811K, where each map records which dies failed.

## Pipeline

```mermaid
flowchart LR
    A[WM-811K wafer maps] --> B[EDA & cleaning]
    B --> C[Baseline: handcrafted features + LightGBM]
    B --> D[CNN + augmentation, Grad-CAM]
    C & D --> E[Defect pattern]
    B --> F[Die yield per wafer]
    E & F --> G[Yield loss by pattern]
    G & K --> L[Streamlit demo]

    H[SECOM sensors] --> I[EDA: missing data, redundancy, drift]
    I --> J[Feature reduction + gradient boosting]
    J --> K[SHAP: key process signals]
```

## Roadmap

- [x] **Step 1 — Data exploration & problem framing**: loaders, cleaning, EDA notebooks, tests, CI
- [x] **Step 2 — Defect pattern classification** (WM-811K): baseline → CNN, imbalance handling, Grad-CAM
- [x] **Step 3 — Process-based fail prediction** (SECOM): leakage-free pipeline, time split, LightGBM, SHAP, drift analysis
- [x] **Step 4 — Defect → yield analysis & demo**: yield loss per pattern, chained attribution, Streamlit app

## Key findings from data exploration

**Defect pattern drives yield loss, but unevenly.** Mean die yield by pattern on the 172,950
labeled WM-811K wafers:

| Pattern | Near-full | Random | Donut | Center | Edge-Loc | Edge-Ring | Loc | Scratch | none |
|---|---|---|---|---|---|---|---|---|---|
| Mean die yield | 12% | 52% | 72% | 77% | 82% | 85% | 85% | 90% | 89% |

`Near-full` and `Random` wafers are effectively scrap, while `Scratch` costs almost nothing in die
count. Catching high-impact patterns early matters more than treating all classes equally.

<img src="reports/figures/wm811k_examples.png" width="420" alt="Example wafer maps per defect pattern">
<img src="reports/figures/wm811k_yield_by_type.png" width="420" alt="Die yield by defect pattern">

**Both datasets are heavily imbalanced.** The rarest wafer class (`Near-full`, 149 wafers) is
~990x smaller than `none`; only 6.6% of SECOM runs fail. → Metrics are macro-F1 and PR-AUC.

**SECOM is noisy and redundant.** 116 of 590 sensors are constant, 28 are mostly empty, and 329
sensor pairs correlate above 0.95.

**SECOM's fail rate drifts over time**, from ~10–23% per week in July–August to mostly 1–6% from
September. A random split would overstate performance, so step 3 uses a time-ordered split.

<img src="reports/figures/secom_fail_rate_time.png" width="560" alt="SECOM weekly fail rate">

**WM-811K's original train/test split has very different class mixes** in each half, so step 2
re-splits labeled wafers by class, grouped by lot to avoid leakage.

Full write-ups: [WM-811K findings](reports/findings_01_wm811k.md) ·
[SECOM findings](reports/findings_02_secom.md)

## Results

**Why these metrics:** both datasets are heavily imbalanced (most wafers are `none`; ~7% of
SECOM runs fail), so accuracy would reward a model that always predicts the majority class.

### Defect pattern classification (WM-811K)

| Task | Model | Macro-F1 | Yield-loss capture* | Accuracy |
|---|---|---|---|---|
| Defect pattern (9 classes) | LightGBM, 15 handcrafted features | **0.861** | 0.921 | 0.967 |
| Defect pattern (9 classes) | CNN, 64x64 maps | **0.868** | 0.921 | 0.973 |

\* *Yield-loss capture*: share of failing dies on patterned wafers whose pattern was identified
correctly. Macro-F1 treats a missed `Scratch` (a few dies) like a missed `Near-full` (a scrapped
wafer); this metric weights mistakes by the dies they represent.

Test set: 34,585 wafers (20%), **split by lot** so no lot appears in both training and test.
Predicting `none` for every wafer would already score 0.852 accuracy, which is why accuracy is
not the headline.

The baseline's weak spots are `Scratch` (recall 0.70) and `Loc` (0.76): small, local patterns.
About half of the errors are *missed* patterns (called `none`); the rest are confused with another
pattern, mostly `Loc` or `Edge-Loc`.
[Full baseline write-up](reports/findings_03_baseline.md)

<img src="reports/figures/baseline_confusion.png" width="420" alt="Baseline confusion matrix">
<img src="reports/figures/baseline_importance.png" width="380" alt="Baseline feature importance">

**The CNN improves the baseline's weakest class but not all of them.** `Scratch` F1 rose from 0.69
to 0.73 (a thin line is easy for convolutions, hard for ring averages), and `Edge-Loc` (0.79 → 0.83)
and `Loc` (0.71 → 0.73) improved too, while the baseline stays about 0.02 ahead on `Center`, `Donut`
and `Near-full`. Classes are compared on F1, not recall, because the two models weight rare classes
differently. The overall gain (+0.007 macro-F1) comes from one training run, so the fair summary is
that the two models are on par overall and make different mistakes, which points to an ensemble next.
Grad-CAM confirms the CNN looks at the defect itself: the edge for `Edge-Ring`, the line for
`Scratch`, the blob for `Loc`. [Full CNN write-up](reports/findings_04_cnn.md)

<img src="reports/figures/cnn_gradcam.png" width="860" alt="Grad-CAM per defect class">

### Process fail prediction (SECOM)

Trained on the earliest 70% of runs, tested on the latest 30% (471 runs, 26 failures).
Brackets are bootstrap 95% intervals.

| Model | Random-CV PR-AUC | **Time-split PR-AUC** | Time-split ROC-AUC | Recall @ 5% false alarms |
|---|---|---|---|---|
| Logistic regression (L1) | 0.192 | 0.082 [0.044, 0.172] | 0.539 | 0.15 |
| LightGBM | 0.196 | 0.086 [0.054, 0.143] | 0.662 | 0.04 |
| *Random model (= fail rate)* | *0.066* | *0.055* | *0.500* | *0.05* |

**The headline is a negative result, and why.** Shuffled cross-validation, used in many SECOM
write-ups, suggests the model is ~3x better than chance. On a later time period it is barely
better than chance. Three checks explain the gap:

- **Shuffled CV rewards knowing the date:** failures cluster in the early weeks, so the same
  LightGBM given *only the timestamp* already scores 0.180, close to 0.196 with all sensors.
- **The sensors keep shifting:** a classifier separates training-period from test-period runs with
  **AUC 0.996** (adversarial validation), and just as well at any other cut point.
- **The sensor–failure link changes:** `f059`, the most important sensor in training (single-sensor
  AUC 0.76), has no signal afterwards (0.47). 7 of the top 10 sensors lose most of their signal,
  and `f000` reverses direction (0.38 → 0.60).

So a model trained once should not run as a fail alarm. It still gives engineers a shortlist to
start from: sensors that point the same way before and after the shift (`f033`, `f102`), and
sensors that drifted most (`f116`, `f542`, `f058`). These are leads, not conclusions: with 26 test
failures, no single sensor's 95% interval rules out "no signal". Deployment would need drift
monitoring and regular retraining. [Full SECOM write-up](reports/findings_05_secom_model.md)

<img src="reports/figures/secom_sensor_drift.png" width="560" alt="Single-sensor AUC of the top sensors before and after the split: most fall to 0.5 and f000 reverses">

### Defect pattern → yield: which problem to fix first?

A wafer map already shows its yield, so the useful question is *why* dies were lost. Each pattern
points to a different root cause, so the loss is attributed to patterns: frequency × the yield
lost per wafer beyond pattern-free wafers (89.4%).

| | Center | Edge-Ring | Edge-Loc | Random | Loc | Near-full | Donut | Scratch |
|---|---|---|---|---|---|---|---|---|
| Points lost per wafer | 13 | 5 | 8 | 37 | 4 | 77 | 17 | −1 |
| Share of pattern-caused loss | **26%** | **21%** | **19%** | 16% | 8% | 6% | 5% | 0% |

- **Severity is not priority.** `Near-full` wafers are nearly scrapped, yet the pattern ranks 6th
  because it is rare. Three frequent, mild patterns cause two thirds of pattern-caused loss, and
  `Center` is the first one to fix.
- **Patterns explain about 10% of all lost yield**; the rest is baseline loss on every wafer,
  which needs process data (as in the SECOM analysis) rather than map patterns.
- **Caveat:** every wafer is compared with one baseline. If a pattern is more common on products
  that yield less anyway, its cost is overstated; a baseline per lot or product would test this.
- **The chain works with predicted labels.** On the test split, loss attributed with the
  classifier's predictions is within 8% of the true attribution for every costly pattern
  except `Loc` (+16%), and the top-3 priority order is unchanged. So the same analysis can run
  on new, unlabeled wafers. [Full write-up](reports/findings_06_yield.md)

<img src="reports/figures/yield_severity_frequency.png" width="560" alt="Severity vs frequency of each defect pattern">

## Interactive demo

**Try it online: [wafer-yield-portfolio.streamlit.app](https://wafer-yield-portfolio.streamlit.app/)**

A Streamlit app ties the three parts together: classify a wafer map (test-set examples or your
own CSV), see what its pattern costs and its typical suspects, explore the yield-loss ranking,
and review the SECOM drift findings.

<img src="reports/figures/app_demo.png" width="860" alt="Streamlit demo: classify a wafer">

The live version is hosted on [Streamlit Community Cloud](https://streamlit.io/cloud), which puts
the app to sleep after a few days without visitors; if you see a "wake up" button, click it and
the app is back in about a minute. To run it locally instead:

```bash
streamlit run app/streamlit_app.py
```

It needs only the small files in `app/assets/` (a ~5 MB model and 225 test wafers), with
`app/streamlit_app.py` as the entry point. `python scripts/build_app_assets.py` rebuilds those files from the dataset.

## Repository structure

```
├── data/                 # raw/ and processed/ (git-ignored; see "Quick start")
├── notebooks/            # 01-02 EDA, 03 baseline, 04 CNN (Colab), 05 SECOM, 06 yield
├── reports/figures/      # charts used in this README
├── scripts/
│   ├── download_data.py  # fetches both datasets
│   ├── prepare_wm811k.py # 64x64 maps + lot-grouped split -> compact .npz
│   ├── build_app_assets.py # small model + sample wafers for the demo
│   ├── verify_dataset.py # checksums prove a rebuilt dataset is identical
│   └── make_notebooks.py # notebooks are generated from source for clean diffs
├── src/wafer/            # data, eda, preprocess, features, evaluate, cnn, secom, yield_analysis
├── tests/                # pytest on synthetic data, runs in CI without downloads
└── app/                  # Streamlit demo + its assets
```

## Quick start

```bash
git clone https://github.com/join8112/wafer-yield-portfolio.git
cd wafer-yield-portfolio
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .

# SECOM downloads directly. WM-811K needs a Kaggle token in ~/.kaggle/kaggle.json
python scripts/download_data.py

jupyter lab notebooks/          # 01, 02: exploratory analysis
python scripts/prepare_wm811k.py  # builds data/processed/wm811k_labeled_64.npz
python scripts/verify_dataset.py  # checks it is identical to the data behind the results
                                  # 03: feature baseline (CPU, a few minutes)
                                  # 05: SECOM model (CPU, under a minute)
                                  # 06: yield by pattern (CPU, ~2 minutes)
streamlit run app/streamlit_app.py  # interactive demo
pytest
```

**Verifying the data:** the processed dataset is not committed, because WM-811K is shared on
Kaggle without a clear licence for redistribution. Instead, `reports/data_checksums.json` holds a
SHA-256 checksum of every array in it (wafer maps, labels, lots, split, yields).
`verify_dataset.py` rebuilds those checksums from your own copy, so anyone can confirm they are
evaluating on exactly the same wafers and the same lot-grouped split.

**CNN (notebook 04) on Colab:** open
[`04_cnn_colab.ipynb` in Colab](https://colab.research.google.com/github/join8112/wafer-yield-portfolio/blob/main/notebooks/04_cnn_colab.ipynb),
switch the runtime to a T4 GPU and run all cells. Colab machines are wiped after each session,
so put `wm811k_labeled_64.npz` (~40 MB) in Google Drive at `MyDrive/wafer/` (or set
`USE_DRIVE = False` to upload it directly). Results are saved to Drive and downloaded as a zip.

> `pandas` is pinned to 2.2.x because `LSWMD.pkl` was saved with a very old pandas version
> that newer releases can no longer read.

CNN training (step 2) is designed to run on **Google Colab's free GPU**; everything else runs
on a laptop CPU.

## Skills demonstrated

- **Imbalanced classification**: metric choice, class weighting, augmentation
- **Computer vision**: CNN on wafer-map images, Grad-CAM interpretability
- **High-dimensional tabular ML**: leakage-free preprocessing pipeline, L1 selection, gradient boosting, SHAP
- **Honest evaluation**: time-ordered and lot-grouped splits, bootstrap intervals, adversarial validation for drift
- **Domain reasoning**: yield-loss attribution by defect pattern (frequency × severity), prioritising fixes, sensor shortlists for engineers
- **Engineering**: installable package, tests on synthetic data, CI, reproducible setup
- **Communication**: [live Streamlit demo](https://wafer-yield-portfolio.streamlit.app/), findings written for engineers and managers

## License

MIT
