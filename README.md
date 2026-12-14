# Phishing URL Detection — DLC Assignment 1 (leakage-free deep-learning benchmark)

**Course:** DLC — Deep Learning in Cybersecurity, Astana IT University (2026–2027) · **Group:** CS-2403
**Team:** Ismadillaev Yerasyl · Nurislam Kuramys

We apply the Assignment 1 protocol (Parts A–D) to **phishing URL detection** on the
[PhiUSIIL Phishing URL Dataset](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset)
(235,795 URLs, UCI #967, CC BY 4.0):

* **A:** EDA, leakage audit, group-aware 70/15/15 split, train-only preprocessing;
* **B:** tuned Logistic Regression and HistGradientBoosting;
* **C:** a residual PyTorch MLP with class-weighted / focal loss, early stopping and a validation-locked threshold;
* **D:** a 3-seed benchmark, regime-shift stress tests and error analysis.

📄 **Full report:** [`REPORT.md`](REPORT.md) · PDF for Moodle: [`report/DLC_Assignment1_Report_CS-2403.pdf`](report/DLC_Assignment1_Report_CS-2403.pdf)
🎤 **Defence notes:** [`DEFENCE_NOTES.md`](DEFENCE_NOTES.md)

## Key results

| Finding | Evidence |
|---|---|
| The dataset leaks the label: every legitimate URL is `https://www.<domain>` with no path, `URLSimilarityIndex` = 100 for every legitimate URL, HTML features and `FILENAME` ids separate the classes | naive pipeline → **PR-AUC 1.000000, 0 errors** (`notebooks/01`, A.2) |
| Leakage-free protocol: canonical host, 29 stateless features, split by registered domain | **0 shared domains / hosts** across train / val / test / shift set |
| Honest test PR-AUC (mean ± std, 3 seeds) | LogReg 0.7675 ± 0.0000 · HGB 0.7798 ± 0.0008 · **MLP 0.7809 ± 0.0001** |
| Recall at a validation-locked FPR ≤ 1 % | LogReg 0.39 · HGB 0.44 · MLP 0.43 |
| Regime shift: one realistic sub-domain on legitimate hosts | FPR 0.7 % → **43 % / 62 % / 65 %** (LR / HGB / MLP) |
| Mitigation: sub-domain augmentation of the training set (disjoint vocabulary) | HGB FPR on the shifted slice 62 % → **5 %** (−0.038 test PR-AUC) |
| Error analysis | 54 % of phishing hosts are missed by every model: compromised legitimate sites, lexically identical to legitimate hosts |

![Benchmark](figures/D1_multiseed_benchmark.png)

## Repository layout

```
notebooks/   01_data_audit_and_split.ipynb      Part A  (executed, with outputs)
             02_classical_baselines.ipynb       Part B
             03_pytorch_mlp.ipynb               Part C
             04_benchmark_shift_errors.ipynb    Part D
src/phish/   features.py   URL canonicalisation + 29 stateless host features
             data.py       loading, group split, train-only preprocessor, shift-scenario list
             mlp.py        PhishMLP (residual), focal loss, training loop w/ early stopping
             metrics.py    PR-AUC etc., validation threshold policy, latency timing
             slices.py     shared loading of splits / shift slices, score bookkeeping
results/     all tables as CSV / JSON (per-seed metrics, grids, shift, error cases)
figures/     all plots used in the report
screenshots/ screenshots of every key notebook cell + JupyterLab (captured on our machine)
models/      fitted preprocessor, LogReg / HGB (seed 42), MLP checkpoints (3 seeds)
tools/       make_screenshots.py, build_report_pdf.py
report/      PDF version of REPORT.md
```

## How to reproduce

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# download the dataset zip from UCI (link above) — it is not redistributed in this repo
mkdir -p data/raw/phiusiil && unzip phiusiil+phishing+url+dataset.zip -d data/raw/phiusiil
cd notebooks
for nb in 01 02 03 04; do jupyter nbconvert --to notebook --execute --inplace ${nb}_*.ipynb; done
```
Hardware used: Apple M1 (8 cores), 8 GB RAM, CPU only. Total runtime ≈ 17 min (01: 2 min, 02: 4.5 min,
03: 9 min, 04: 1.5 min). Seeds: split 42; models 42 / 1024 / 2026.

## Academic integrity

Dataset: Prasad & Chandra, *Computers & Security* 136 (2024) 103545, CC BY 4.0. Libraries: PyTorch,
scikit-learn, pandas, NumPy, matplotlib, seaborn, tldextract. **Generative AI disclosure:** this project was
developed with the help of Claude (Anthropic) for code, experiments and report drafting; see the disclosure
section of [`REPORT.md`](REPORT.md).
