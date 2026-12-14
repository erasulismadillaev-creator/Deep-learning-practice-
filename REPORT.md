# Phishing URL Detection under a Leakage-Free Protocol
### DLC — Deep Learning in Cybersecurity · Assignment 1 (25 pts) · Astana IT University 2026–2027

| Item | Details |
|---|---|
| **Group** | CS-2403 |
| **Team** | Ismadillaev Yerasyl · Nurislam Kuramys |
| **Topic** | Phishing URL detection (the assignment brief's protocol — Parts A–D — applied to phishing URLs) |
| **Dataset** | PhiUSIIL Phishing URL Dataset (UCI ML Repository #967, CC BY 4.0), 235,795 URLs |
| **Code** | `notebooks/01…04` (executed, with outputs) + `src/phish/` · repository: `erasulismadillaev-creator/Deep-learning-practice-` |
| **Hardware** | Apple M1 (8 cores), 8 GB RAM, macOS, CPU only · Python 3.15, PyTorch 2.15, scikit-learn 1.10 |

---

## Executive summary

**1. The dataset leaks the label in at least four ways.** Every legitimate URL was stored as `https://www.<domain>` with no path, while phishing URLs keep their real form. One pre-computed feature (`URLSimilarityIndex`) is exactly 100 for every legitimate URL. HTML-crawl features differ by collection pipeline, and the `FILENAME` id alone identifies 55 % of phishing. A naive pipeline (all 50 provided features, random row split) therefore reaches **PR-AUC = 1.000000 with 0 errors** on 70,739 test URLs. That score measures how the dataset was assembled, not phishing detection.

**2. Our leakage-free protocol** canonicalises every URL to its hostname, extracts 29 *stateless* lexical features, removes duplicate and label-conflicting hosts, holds out an unseen-infrastructure scenario (27,787 hosting-platform hosts), and splits **70/15/15 by registered domain** with **zero overlap of 122k+ domain keys**. All scaling, imputation and suffix vocabularies are fitted on train only.

**3. Honest test results** (mean ± std over seeds 42/1024/2026, threshold locked on validation at FPR ≤ 1 %):

| Model | PR-AUC | Recall | Precision | FPR | Macro F1 | Train (s) | Inference (ms / 1k) | Params |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.7675 ± 0.0000 | 0.392 | 0.960 | 0.0068 | 0.720 | 0.58 | 0.02 | 59 |
| HistGradientBoosting | 0.7798 ± 0.0008 | 0.436 | 0.962 | 0.0071 | 0.745 | 2.38 | 3.03 | trees |
| **Residual MLP (PyTorch)** | **0.7809 ± 0.0001** | 0.433 | 0.962 | 0.0072 | 0.744 | 26.2 | 0.80 | 79,297 |

The MLP and gradient boosting are tied; both beat the linear model.

**4. Regime-shift stress test.** All models learned *"sub-domain ⇒ phishing"*, because legitimate homepages in the dataset almost never have sub-domains (2.9 %). Giving legitimate test hosts one realistic sub-domain (`mail.`, `shop.`, `login.` …) raises the false-positive rate from 0.7 % to **43 % (LR) / 62 % (HGB) / 65 % (MLP)**. The more flexible the model, the harder it exploits the artefact. Augmenting the training set with sub-domains from a disjoint vocabulary brings this FPR back to **5 %**, at a cost of −0.038 test PR-AUC.

**5. Error analysis.** 54 % of test phishing hosts are missed by *all* models. These are mostly **compromised legitimate sites** whose phishing page lived in the URL path; in host-feature space they sit inside the legitimate cloud (only 29 % phishing nearest neighbours). False alarms cluster on legitimate hosts with sub-domains and digits (e.g. US military unit sites) and on abused suffixes (`.ga`).

---

## 0. Reproducibility

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
# data (not redistributed): https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset
mkdir -p data/raw/phiusiil && unzip phiusiil+phishing+url+dataset.zip -d data/raw/phiusiil
cd notebooks && for nb in 01 02 03 04; do jupyter nbconvert --to notebook --execute --inplace ${nb}_*.ipynb; done
python ../tools/make_screenshots.py --lab   # optional: regenerate screenshots/
```
Runtime on the M1 laptop: notebook 01 ≈ 2 min, 02 ≈ 4.5 min, 03 ≈ 9 min, 04 ≈ 1.5 min. The full dataset (57 MB CSV, 235,795 rows) fits easily into 8 GB RAM, so the **full dataset** is used and no subsampling was needed. Seeds: data split 42, models 42 / 1024 / 2026, perturbations 2026 / 7.

![JupyterLab with the executed MLP notebook](screenshots/LAB-03-mlp.png)

---

## Part A — Leakage-free data engineering & split audit (7 pts)

### A.1 EDA and data-quality audit

| Check (raw file) | Value |
|---|---|
| Shape | 235,795 rows × 56 columns (50 numeric, 5 text, label) |
| Classes | legitimate 134,850 (57.2 %) · phishing 100,945 (42.8 %) — note: original `label=1` means *legitimate*; we use **y = 1 for phishing** |
| NaN / +Inf / −Inf cells | 0 / 0 / 0 |
| Constant columns | 0 |
| Near-constant (> 99 % one value) | 5: `IsDomainIP` 99.73 %, `HasObfuscation` / `NoOfObfuscatedChar` / `ObfuscationRatio` 99.79 %, `NoOfAmpersandInURL` 99.62 % |
| Duplicate rows / duplicate URL strings / duplicate feature vectors | 0 / 425 / 808 (none with conflicting labels) |

The dataset is clean in the classical sense (no NaN/Inf), so the risk lies in *leakage*, not missing values. The pipeline nevertheless contains an ±Inf→NaN step and a median imputer fitted on train, so it stays safe on new data.

![Class balance and URL length](figures/A1_class_balance_url_length.png)

### A.2 Leakage audit

**Finding 1 — construction artefact (scheme, `www.`, path).**

| Stored prefix | legitimate | phishing |
|---|---|---|
| `https://www.` | **100.00 %** | 2.43 % |
| `https://` | 0 % | 46.31 % |
| `http://www.` | 0 % | 38.93 % |
| `http://` | 0 % | 12.34 % |
| URL has a path or query | **0 %** | 28.22 % |
| path is exactly `/` | **0 %** | 32.66 % |

The one-line rule *"starts with `https://www.` ⇒ legitimate"* reaches ROC-AUC 0.988 with **zero false positives**. The legitimate URLs were evidently generated from a domain list (`"https://www." + domain`), not observed in traffic. Any feature that sees the scheme, `www.` or the path learns the collection procedure.

![Prefix / path artefact](figures/A2_prefix_path_artefact.png)

**Finding 2 — label-derived and identifier columns.** `URLSimilarityIndex` equals **100.00 for every legitimate URL** (phishing mean 49.6). It measures similarity to the list the legitimate class was drawn from, so it encodes the label (univariate AUC 0.996, PR-AUC 0.994 alone). `TLDLegitimateProb` and `URLCharProb` are corpus statistics computed on the whole labelled dataset, including future test rows. `FILENAME` is a crawl id: every legitimate id is ≤ 904,971, so *"id > 904,971 ⇒ phishing"* is 100 % precise and covers 54.7 % of phishing.

**Finding 3 — page-content (HTML) features.** 29 columns (`LineOfCode`, `NoOfExternalRef`, `NoOfImage`, `NoOfJS`, `HasSocialNet`, `HasCopyrightInfo`, …) need the page to be fetched. They are therefore unavailable to a URL-only detector, and they mostly measure *homepages of popular sites vs. phishing kits* (univariate AUC up to 0.990).

![Univariate AUC of all provided features](figures/A3_univariate_auc_provided_features.png)

**Finding 4 — "too good to be true".** HistGradientBoosting on all 50 provided numeric features with a random row split: **PR-AUC 1.000000, ROC-AUC 1.000000, 0 errors / 70,739.**

**Decision.** All 53 provided feature/identifier columns are **dropped** and two are **replaced**: the URL becomes a canonical host, and the TLD becomes a public suffix recomputed from that host. The full table with a reason per column is in `results/A_feature_decisions_provided.csv`.

### A.3 Canonicalisation and leakage-free features

`URL → lower-cased hostname, without scheme, port, path, query and leading "www."`. Examples: `https://www.uni-mainz.de` → `uni-mainz.de`; `http://www.f0519141.xsph.ru` → `f0519141.xsph.ru`.

| Step | Count |
|---|---|
| Unique canonical hosts | 219,094 |
| Hosts with conflicting labels (dropped) — compromised legitimate sites | 58 (159 rows) |
| Duplicate-host rows removed (same label, first kept) | 16,600 |
| **Clean unique hosts** | **219,036** (134,792 legitimate, 84,244 phishing) |

From each host a **stateless** extractor (`src/phish/features.py`) computes 29 lexical features. Nothing is fitted on data, so the extractor cannot leak across splits. The feature groups are:
* **structure:** host / sub-domain / SLD / suffix lengths, label counts, longest and average label length;
* **composition:** hyphens, digits, digit ratios, longest digit run, alpha↔digit switches, vowel ratio, longest consonant run, Shannon entropy of host / SLD / sub-domain, non-ASCII, punycode, IP-literal;
* **static knowledge:** suspicious words, brand name in a sub-domain, brand compounded into the SLD (e.g. `metamask-usa-walet`), URL shortener.

The **public suffix** (e.g. `com`, `co.uk`, offline Public Suffix List snapshot) is one-hot encoded with a **train-only** vocabulary (top-29 + "infrequent"). `n_non_ascii` turned out constant on train and was dropped. That leaves **28 numeric + 30 one-hot = 58 model inputs**. Extraction costs **≈ 29 ms per 1,000 URLs**.

Leakage re-check on the retained features (train only): the best single feature reaches univariate AUC **0.655** (`subdomain_len`), far from the 0.95 alarm line.

![Univariate AUC of retained host features](figures/A5_univariate_auc_host_features.png)

### A.4 Group-aware 70/15/15 split with zero overlap

PhiUSIIL has no timestamps, so a chronological split is impossible. The URL analogue of a *session / capture key* is the **registered domain (eTLD+1)**. Many phishing URLs share one attacker domain (e.g. 393 URLs on `deliverylifesupport.com`), so a random row split would put siblings of one campaign into train and test.

**Held-out scenario S1 (removed before splitting):** hosts on free hosting / site builders / serverless / IPFS / cloud storage / dynamic DNS. That is 27,787 hosts (27,785 phishing) from 50 platforms (`web.app`, `firebaseapp.com`, `repl.co`, `weeblysite.com`, `ipfs.io`, `duckdns.org`, …). The list is defined by infrastructure type, not by labels.

**Split:** `StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)` over registered domains; folds 0–13 → train, 14–16 → validation, 17–19 → test. Rows are never shuffled individually.

| Split | Hosts | Registered domains | Phishing | Phishing share | Share of rows |
|---|---|---|---|---|---|
| train | 133,876 | 122,691 | 39,522 | 0.2952 | 70 % |
| val | 28,686 | 26,349 | 8,468 | 0.2952 | 15 % |
| test | 28,687 | 26,361 | 8,469 | 0.2952 | 15 % |

**Proof of zero overlap:** shared registered domains and shared hosts for every pair of train/val/test, and every split vs. S1, are all **0** (9 checks, enforced by an `assert`).

![Zero-overlap proof (notebook screenshot)](screenshots/A10-split.png)

**Distribution shift between splits.**
* Class balance is identical (29.52 %). The public-suffix mix is nearly identical: Jensen–Shannon divergence 0.0014 bits (val) and 0.0012 bits (test) over the top-30 suffixes + "other". The long tail differs, though: **113 test suffixes never occur in train** and fall into the "infrequent" bucket.
* The largest Kolmogorov–Smirnov drift of any feature is 0.012 (`sld_entropy`).
* Rare phishing sub-types (the analogue of rare attack classes) are spread across all splits but with small, uneven counts:

| Sub-type (phishing count) | train | val | test |
|---|---|---|---|
| IP-address host | 95 | 37 | 25 |
| punycode (IDN) host | 97 | 13 | 19 |
| URL shortener | 9 | 1 | 3 |
| brand in sub-domain | 411 | 70 | 69 |
| brand compounded in SLD | 525 | 121 | 212 |
| ≥ 2 sub-domain labels | 3,143 | 801 | 764 |

![Split shift](figures/A4_split_shift.png)

### A.5 Train-only preprocessing

`ColumnTransformer`: numeric → ±Inf→NaN → **median imputer** → signed `log1p` → **StandardScaler**; suffix → one-hot. It is **fitted on train only**. After transformation the train features have mean 0.000 / std 1.000, while validation (−0.003 / 0.990) and test (0.000 / 1.015) differ slightly — evidence that the scaler was not refit on them. The fitted object is saved as `models/preprocessor.joblib`.

### A.6 Perturbed slices for Part D

**S2a / S2b** are copies of the *test* split in which every legitimate host (20,218) gets one realistic sub-domain: neutral (`mail`, `shop`, `docs`, `news`, …) for S2a and account-style (`login`, `account`, `secure`, `my`, …) for S2b. Phishing hosts are unchanged and the generator is seeded.

---

## Part B — Classical baselines & tuning (5 pts)

Same 58 inputs and same splits; model selection uses **validation PR-AUC**. The operating threshold for *every* model follows one policy: **maximise recall subject to validation FPR ≤ 1 %**.

**Logistic Regression** (`class_weight='balanced'`, L-BFGS). The grid over C is shown below. scikit-learn 1.10 renamed C to `alpha = 1/C`; the model is the same.

| C | 0.001 | 0.01 | 0.1 | 1 | **10** | 100 |
|---|---|---|---|---|---|---|
| val PR-AUC | 0.7164 | 0.7489 | 0.7555 | 0.7575 | **0.7578** | 0.7578 |

**HistGradientBoosting** (`class_weight='balanced'`, early stopping on 10 % of *train*). Grid: learning_rate {0.05, 0.1, 0.2} × max_depth {4, 8, None} × min_samples_leaf {20, 100} × l2 {0, 1}, i.e. 36 fits in 214 s. Selected: **lr 0.2, max_depth 8, min_samples_leaf 20, l2 1.0** (val PR-AUC 0.7765, 134 trees). The top-10 configurations lie within 0.001.

![Baseline tuning](figures/B1_baseline_tuning.png)

| Test (3 seeds) | PR-AUC | Recall | FPR | Threshold | Train time | Inference |
|---|---|---|---|---|---|---|
| LogReg | 0.7675 ± 0.0000 | 0.392 | 0.0068 | 0.914 | 0.58 ± 0.01 s | 0.021 ms / 1k |
| HGB | 0.7798 ± 0.0008 | 0.436 | 0.0071 | 0.884–0.886 | 2.38 ± 0.21 s | 3.03 ± 0.39 ms / 1k |

L-BFGS logistic regression is deterministic, so its std is 0 by construction. HGB's seed changes the internal early-stopping subsample. Latency is the median of 5 batch predictions over the whole test split on the same laptop.

**What they rely on:** the number of sub-domain labels has by far the largest HGB permutation importance (Δ val PR-AUC 0.118). Next come suffix one-hots. In the LR coefficients, `.ga` +6.7, `.cf` +6.6, `.ml` +5.9, `.top` +4.4 and `.xyz` +3.6 point to phishing, while `.edu` −8.1, `.gov` −8.0, `.org.uk` −3.0 and `.org` −2.8 point to legitimate.

![Baseline importance](figures/B2_baseline_importance.png)

---

## Part C — PyTorch MLP: design, imbalance handling and calibration (7 pts)

### C.1 Architecture (`src/phish/mlp.py`, custom `nn.Module`)

```
Linear(58→128) → BatchNorm1d → GELU → Dropout(0.2)
→ 2 × ResidualBlock:  x + Dropout( Linear(GELU(LayerNorm( Linear(GELU(LayerNorm(x))) ))) )
→ LayerNorm → Linear(128→32) → GELU → Dropout → Linear(32→1)        # 79,297 trainable parameters
```
This gives 6 hidden linear layers with GELU, BatchNorm1d + LayerNorm, and Dropout.

**Justified architectural choices:**
1. **Pre-activation residual blocks.** The identity path keeps gradients well-conditioned through the deeper stack. The network starts as a near-shallow model and only adds depth where it helps, which matters on noisy tabular data with weak individual features.
2. **Cosine-annealing LR schedule.** Large steps early and fine steps late give smoother convergence and pair naturally with early stopping.

**Imbalance handling.** Class weight `pos_weight = n_neg / n_pos = 2.387` is computed on train only. It is used in `BCEWithLogitsLoss(pos_weight=…)` or in a **focal loss** (γ = 2) with the same α; the loss is a tuned option. **AdamW** with lr and weight_decay tuned on validation. **Early stopping** on validation PR-AUC (patience 6) with **best-checkpoint restoration** (`copy.deepcopy(state_dict)` → `load_state_dict`). Training runs on CPU, 4 threads, batch size 2,048.

### C.2 Tuning (validation PR-AUC, seed 42)

The grid is lr {3e-4, 1e-3, 3e-3, 1e-2} × weight_decay {1e-4, 1e-2} × loss {weighted BCE, focal}: 16 runs, 380 s. Selected: **lr = 1e-2, weight_decay = 1e-4, focal loss** (val PR-AUC 0.7751). All 16 runs lie within 0.006. The best four (lr 3e-3 and 1e-2) lie within 0.0005, so the optimum is a plateau rather than a grid-edge artefact. Weight decay changes PR-AUC by at most 0.0005.

![MLP tuning](figures/C1_mlp_tuning.png)

### C.3 Learning curves and multi-seed training

| Seed | Best epoch (of run) | Val PR-AUC | Locked threshold | Train time | Test PR-AUC |
|---|---|---|---|---|---|
| 42 | 24 (30) | 0.7749 | 0.716 | 24.7 s | 0.7811 |
| 1024 | 29 (35) | 0.7741 | 0.698 | 28.7 s | 0.7809 |
| 2026 | 25 (31) | 0.7753 | 0.692 | 25.1 s | 0.7808 |

![Learning curves](figures/C2_mlp_learning_curves.png)

Training loss keeps falling while validation PR-AUC plateaus. Early stopping restores the best epoch (dotted lines), so the late epochs, where the model starts to overfit, are discarded.

### C.4 Ablation (seed 42, validation)

| Variant | Val PR-AUC | Best epoch | Val recall @ FPR ≤ 1 % |
|---|---|---|---|
| **final** (residual + cosine + class weight) | **0.7749** | 24 | 0.447 |
| no residual connections | 0.7744 | 19 | 0.449 |
| constant LR (no cosine) | 0.7743 | 20 | 0.444 |
| no class weighting | 0.7731 | 21 | 0.436 |
| no dropout | 0.7758 | 12 | 0.445 |

Class weighting matters most (+0.0018 PR-AUC, +1.2 pp recall at the operating point). Residual connections and cosine annealing add +0.0005 / +0.0006 PR-AUC, which is within seed noise. Without dropout the model peaks at epoch 12 and then overfits. On 28 lexical host features the **architecture matters far less than the representation** (Part D).

### C.5 Operating threshold — swept on validation, then locked

| Operating point (val, seed 42) | Threshold | Precision | Recall | FPR | F1 |
|---|---|---|---|---|---|
| **Selected: max recall s.t. FPR ≤ 1 %** | **0.716** | 0.950 | 0.447 | **0.0098** | 0.608 |
| F1-optimal | 0.531 | 0.796 | 0.580 | 0.062 | 0.671 |
| naive 0.5 | 0.500 | 0.726 | 0.620 | 0.098 | 0.669 |

A 1 % false-alarm budget (1 alert per 100 legitimate hosts) is a realistic SOC constraint. The F1-optimal point would catch 13 pp more phishing but at **6× the false-alarm rate**, and the default 0.5 cut-off at 10×. Each model's threshold is locked from validation and never re-tuned on test or shift data.

![Threshold selection](figures/C3_threshold_selection.png)

---

## Part D — Multi-seed benchmark, regime shift and error analysis (6 pts)

### D.1 Multi-seed evaluation (held-out test, mean ± std, seeds 42 / 1024 / 2026)

| Model | PR-AUC | ROC-AUC | Precision | Recall | Macro F1 | Weighted F1 | FPR @ val-thr | Train time (s) | Inference (ms / 1k) | Params |
|---|---|---|---|---|---|---|---|---|---|---|
| LogReg | 0.7675 ± 0.0000 | 0.8286 ± 0.0000 | 0.9600 ± 0.0000 | 0.3915 ± 0.0000 | 0.7199 ± 0.0000 | 0.7869 ± 0.0000 | 0.0068 ± 0.0000 | 0.58 ± 0.01 | 0.021 ± 0.000 | 59 |
| HGB | 0.7798 ± 0.0008 | 0.8367 ± 0.0005 | 0.9624 ± 0.0012 | 0.4357 ± 0.0009 | 0.7453 ± 0.0007 | 0.8049 ± 0.0005 | 0.0071 ± 0.0002 | 2.38 ± 0.21 | 3.03 ± 0.39 | trees |
| **MLP** | **0.7809 ± 0.0001** | **0.8389 ± 0.0004** | 0.9620 ± 0.0020 | 0.4327 ± 0.0079 | 0.7436 ± 0.0042 | 0.8036 ± 0.0029 | 0.0072 ± 0.0005 | 26.16 ± 2.22 | 0.80 ± 0.00 | 79,297 |

Shared feature extraction (URL → host → 28 features) costs ≈ 29 ms per 1,000 URLs for every model.

![Multi-seed benchmark](figures/D1_multiseed_benchmark.png)
![Test PR curves](figures/D2_test_pr_curves.png)

**Reading.** The MLP and HGB are tied on PR-AUC (the gap is about one HGB std). Both beat LR by ≈ 0.013 PR-AUC and ≈ 4 pp recall at the same ≈ 0.7 % FPR. The MLP is the most stable across seeds, trains 10× slower than HGB but scores 4× faster.

**Base-rate check (Bayes' rule with test recall/FPR).** Alert precision falls from 0.96 at the dataset's 29.5 % prevalence to 0.87 at 10 %, **0.38 at 1 %** and **0.06 at 0.1 %**, almost equally for all three models. A host-lexical model is a *triage* signal, not a stand-alone blocker.

### D.2 Regime-shift stress test

| Model | PR-AUC test | PR-AUC S1 | Recall test | **Recall S1** | FPR test | **FPR S2a** | **FPR S2b** | PR-AUC S2b |
|---|---|---|---|---|---|---|---|---|
| LogReg | 0.768 | 0.999 | 0.392 | 0.976 | 0.007 | **0.431** | 0.651 | 0.389 |
| HGB | 0.780 | 0.999 | 0.436 | 0.979 | 0.007 | **0.624** | 0.726 | 0.436 |
| MLP | 0.781 | 0.999 | 0.433 | 0.982 | 0.007 | **0.645** | 0.767 | 0.414 |

S1 recall per infrastructure category:

| S1 category | n | LogReg | HGB | MLP |
|---|---|---|---|---|
| serverless / PaaS | 17,838 | 0.993 | 0.976 | 0.973 |
| site builders | 7,077 | 0.995 | 1.000 | 1.000 |
| IPFS gateways | 1,438 | 0.994 | 0.995 | 0.996 |
| cloud storage | 855 | 1.000 | 1.000 | 1.000 |
| **dynamic DNS** | 577 | **0.137** | 0.739 | **0.961** |

![Regime shift](figures/D3_regime_shift.png)

* **S1 (unseen infrastructure) looks *easier* than the test split.** This is not robustness. Every platform phishing host has a sub-domain (`xyz.web.app`), and the models learned *"sub-domain ⇒ phishing"*. The informative slice is **dynamic DNS** (`*.duckdns.org`). There the linear model collapses to 14 % recall: its additive score cannot overrule the strongly "legitimate" `.org` weight. HGB recovers 74 % and the MLP **96 %**, because both represent the *sub-domain × suffix* interaction.
* **S2 exposes the shortcut.** One realistic sub-domain on legitimate hosts multiplies FPR by **95–107×**. Degradation grows with model flexibility (LR 43 % < HGB 62 % < MLP 65 % for neutral sub-domains). The linear model degrades most gracefully and the MLP least.
**Mitigation probe (HGB).** 30 % of legitimate *training* hosts receive a sub-domain from a vocabulary *disjoint* from S2 (`www2`, `web`, `careers`, `wiki`, …):

| HGB | PR-AUC test | Recall test | FPR test | Recall S1 | FPR S2a | FPR S2b |
|---|---|---|---|---|---|---|
| original training data | 0.780 | 0.435 | 0.007 | 0.982 | 0.624 | 0.736 |
| + sub-domain augmentation | 0.741 | 0.396 | 0.009 | 0.965 | **0.053** | **0.195** |

The robust model scores *lower* on the biased in-distribution test split (−0.038 PR-AUC) but is far safer on realistic legitimate traffic. This is the central trade-off of the work.

### D.3 Error analysis

![Confusion matrices](figures/D4_confusion_matrices.png)

Per-sub-type behaviour on test (seed 42): phishing with **no sub-domain on `.com`** is almost never caught (recall 0.03–0.07, 2,821 hosts). IP-address, punycode and brand-in-sub-domain hosts are caught 100 %. Legitimate hosts *with* sub-domains have an FPR of 0.18–0.21, versus 0.002 for bare `.com` hosts.

**Feature geometry.** For each test host we inspect its 10 nearest *training* neighbours in the 58-d input space. TP hosts have on average 95 % phishing neighbours, FN only **29 %**, FP **88 %**, TN 17 %. Missed phishing sits inside the legitimate cloud, and false alarms sit inside the phishing cloud (PCA view below). These errors come from class overlap in the representation, not from a misplaced boundary. With 70 % legitimate training data the posterior in overlapping regions is legitimate-dominated, and class weighting only shifts the threshold, not the geometry.

![Error geometry](figures/D5_error_geometry_pca.png)

**Case 1 — rare/low-signal phishing missed as legitimate.** 4,590 of 8,469 test phishing hosts (54 %) are missed by *all three* models. 96 % of them have no sub-domain, 57 % are `.com`, and their median length / SLD length / entropy / vowel ratio are *identical* to legitimate hosts. Examples (defanged) include `ban[.]org[.]uk`, `daiichi-gakki[.]co[.]jp`, `salas[.]co[.]uk` and `ganeshfestivalusa[.]org`, with all scores ≤ 0.2. These are ordinary institutional names: **compromised legitimate websites** whose *path* hosted the phishing kit. After canonicalisation the label describes a path the host-only model cannot see. No boundary over host-lexical features can separate them, and the dataset's construction bias (legitimate class without paths) makes path features unusable. Detecting them requires other evidence: path tokens sampled from *both* classes, page content, domain age / WHOIS, or passive DNS.

**Case 2 — legitimate hosts raising false alarms.** 138 legitimate test hosts are flagged by ≥ 2 models. 78 % carry a sub-domain (vs 2.9 % of legitimate test hosts) and 23 % contain digits (vs 2.8 %); their mean phishing-neighbour fraction is 0.89. The largest cluster is **US military unit sites** (`26thmeu[.]marines[.]mil`, `c7f[.]navy[.]mil`: sub-domain + digit/letter mix + rare suffix). `gouvernement[.]ga` is flagged because `.ga` was a free, heavily abused suffix with a strongly "phishing" one-hot weight. The models learn **suffix reputation** and the **sub-domain artefact** from imbalanced, biased training data, and legitimate hosts sharing those surface traits are over-flagged.

**Case 3 — MLP and HGB disagree.** The two models disagree on 330 test hosts (1.2 %): 190 MLP-only alarms (81 % truly phishing) and 140 HGB-only alarms (76 %).
* *HGB-only:* digit-heavy names (`mps183752[.]com`, `9[.]nit[.]pw`; 1.3 digits vs 0.3 overall) and `.com.ua` / `.bz` / `.ru`. An axis-aligned split on `n_digits` or on a single suffix one-hot flips the decision once crossed.
* *MLP-only:* several weak cues combined (hyphens, suspicious words 0.16 vs 0.02, `.info` / `.biz`) and URL shorteners (`ow[.]ly`, `rebrand[.]ly`). The MLP's smooth boundary accumulates moderate evidence that no single tree split would act on.
* *Response probe* (median legitimate host, only the sub-domain count varied): HGB **jumps** from 0.36 to 0.98 at the first sub-domain, while the MLP rises **smoothly** 0.43 → 0.81 → 0.86 → 0.90 → 0.93 → 0.95. The shapes of the decision functions differ, but both encode the same artefact.

![Model response](figures/D6_model_response_subdomains.png)

---

## Discussion, limitations and future work

* **The leakage audit is the main contribution.** On PhiUSIIL a near-perfect score is trivially available and meaningless. After removing the artefacts, a URL-host-only detector reaches PR-AUC ≈ 0.78 and catches ≈ 43 % of phishing at a 1 % FPR budget. This number is honest but modest.
* **Remaining bias.** The legitimate class consists only of registered-domain homepages of popular sites. Even the canonical-host view inherits the sub-domain gap (Part D.2), and the in-distribution test split still rewards it.
* **Not done / limitations.** There is no temporal split because the data has no timestamps. A cross-dataset test on the *Web page phishing detection* set (Hannousse & Yahiouche, Mendeley Data 2021) was planned, but the download is protected by a bot check that we did not circumvent. Only HGB was retrained for the mitigation probe.
* **Future work:** character-level CNN/Transformer on host strings, training data with real legitimate deep links and sub-domains, combining URL with WHOIS / DNS / certificate features, and conformal or calibrated thresholds for drifting prevalence.

## Screenshots

All screenshots were captured from the executed notebooks on our machine (`tools/make_screenshots.py`, headless Chrome) and are stored in `screenshots/`. Each shows a cell with its code and output. Key ones:

| | |
|---|---|
| Environment / hardware | `screenshots/A1-env.png` |
| Prefix artefact, AUC audit, naive pipeline | `A3-artefact.png`, `A4-auc.png`, `A5-naive.png` |
| Canonicalisation, scenario, split + zero overlap | `A7-canon.png`, `A8-scenario.png`, `A10-split.png`, `A11-shift.png` |
| Train-only preprocessing | `A13-prep.png` |
| Baseline tuning / final runs | `B2-lr-grid.png`, `B3-hgb-grid.png`, `B4-final.png` |
| MLP grid / training logs / ablation / threshold | `C2-grid.png`, `C3-train.png`, `C5-ablation.png`, `C6-threshold.png` |
| Benchmark table / shift / mitigation / error cases | `D2-table.png`, `D4-shift.png`, `D4b-mitigation.png`, `D7-case1.png`, `D8-case2.png`, `D9-case3.png` |
| JupyterLab UI | `LAB-03-mlp.png`, `LAB-04-benchmark.png` |

![Benchmark table (notebook screenshot)](screenshots/D2-table.png)

## References

1. A. Prasad, S. Chandra. *PhiUSIIL: A diverse security profile empowered phishing URL detection framework based on similarity index and incremental learning.* Computers & Security 136 (2024) 103545. Dataset: UCI ML Repository #967, CC BY 4.0.
2. D. Arp et al. *Dos and Don'ts of Machine Learning in Computer Security.* USENIX Security 2022 (sampling bias, spurious correlations, data snooping).
3. S. Kaufman, S. Rosset, C. Perlich. *Leakage in Data Mining: Formulation, Detection, and Avoidance.* ACM TKDD 2012.
4. K. He et al. *Identity Mappings in Deep Residual Networks.* ECCV 2016.
5. I. Loshchilov, F. Hutter. *SGDR: Stochastic Gradient Descent with Warm Restarts.* ICLR 2017; *Decoupled Weight Decay Regularization (AdamW).* ICLR 2019.
6. T.-Y. Lin et al. *Focal Loss for Dense Object Detection.* ICCV 2017.
7. S. Ioffe, C. Szegedy. *Batch Normalization.* ICML 2015; J. L. Ba et al. *Layer Normalization.* 2016; N. Srivastava et al. *Dropout.* JMLR 2014.
8. F. Pedregosa et al. *Scikit-learn.* JMLR 2011; A. Paszke et al. *PyTorch.* NeurIPS 2019.
9. Mozilla Public Suffix List (via `tldextract`, offline snapshot).
10. A. Hannousse, S. Yahiouche. *Web page phishing detection* dataset, Mendeley Data 2021 (planned cross-dataset test, not used).

## Generative-AI disclosure

In line with the course policy we disclose that this project was developed with the help of **Claude (Anthropic)**, an AI coding assistant. It was used to write and run the code in `src/` and `notebooks/`, generate figures and screenshots, and draft this report. Every number in this report was produced by executing the notebooks in this repository on our own laptop (outputs are saved in the notebooks and in `results/`). The team is responsible for the experimental design choices and must be able to explain every step during the individual defence.

## Team

Group **CS-2403** — **Ismadillaev Yerasyl**, **Nurislam Kuramys**.
