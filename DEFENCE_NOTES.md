# Defence notes — likely questions and short answers (English)

Numbers refer to `REPORT.md`. Every member must be able to answer every question (individual defence).

## Data and leakage (Part A)

**Q: Why don't you trust the 100 % result?**
A naive HGB on the 50 provided features with a random split gets PR-AUC 1.000000 and 0 errors. The audit shows why:
* 100 % of legitimate URLs are stored as `https://www.<domain>` without a path (phishing: 2.4 % and 28 % with a path);
* `URLSimilarityIndex` is exactly 100 for every legitimate URL;
* HTML features (`LineOfCode`, `NoOfExternalRef`, …) need the page and reflect the crawl;
* `FILENAME` id > 904,971 ⇒ always phishing.

The model learns how the dataset was built, not what phishing looks like.

**Q: Why only the host? You throw information away.**
The legitimate class has *no* paths at all, so path features cannot be learned in a way that generalises: "has a path" is a perfect but fake signal. The host is the largest part of the URL that both classes share in realistic form. We remove scheme and `www.` for the same reason.

**Q: What exactly is your session / group key?**
The registered domain (eTLD+1) from the Public Suffix List, e.g. `login.paypal.co.uk → paypal.co.uk`. We use the ICANN section only, so `abc.web.app → web.app`, which keeps whole platforms in one split. All hosts of one domain go to one split. We check 9 intersections (train/val/test pairs and each split vs S1, for domains and hosts), and all are 0.

**Q: How do you avoid leakage in preprocessing?**
The feature extractor is stateless: it computes from one string only, with no fitting. The imputer, scaler and suffix vocabulary are fitted on train only. The scaler's train mean/std are exactly 0/1, while val/test are not (−0.003/0.990 and 0.000/1.015), which shows it was not refit on them. Thresholds and hyperparameters come from validation only.

**Q: Why 29.5 % phishing and not the original 42.8 %?**
De-duplication by host, plus removing 27,785 platform-hosted phishing hosts into the held-out scenario S1.

## Models (Parts B, C)

**Q: Why PR-AUC as the primary metric?**
It is threshold-free and focuses on the positive (rare) class. Unlike ROC-AUC, it is not inflated by the many easy negatives.

**Q: How is the threshold chosen?**
On validation: the threshold with maximum recall subject to FPR ≤ 1 % (a SOC alert budget). It is locked and reused unchanged on test and on all shift slices. The F1-optimal point would have 6× more false alarms and 0.5 would have 10×.

**Q: How do you handle imbalance?**
* LR and HGB use `class_weight='balanced'`.
* The MLP uses `pos_weight = n_neg/n_pos = 2.387` (train only) in weighted BCE or in focal loss (γ = 2); focal won the validation grid by 0.0003.
* The ablation shows class weighting is the most useful MLP component (+1.2 pp recall at the operating point).

**Q: Describe your MLP.**
Linear 58→128 + BatchNorm + GELU + Dropout, then 2 pre-activation residual blocks (LayerNorm, GELU, Linear, Dropout, skip connection), then a 128→32→1 head. It has 79,297 parameters and is trained with AdamW (lr 1e-2, wd 1e-4, chosen on validation), a cosine-annealing LR schedule, batch size 2,048, and early stopping on validation PR-AUC (patience 6) with best-checkpoint restoration.

**Q: Why residual connections and cosine annealing? Did they help?**
They help optimisation of deeper MLPs and give smooth convergence. In our ablation they add only +0.0005 / +0.0006 val PR-AUC, which is within noise. We report this honestly: the representation (28 lexical features) limits performance, not the architecture.

**Q: Isn't lr = 1e-2 at the edge of your grid?**
We extended the grid to include it. The top four configurations (lr 3e-3 and 1e-2) are within 0.0005, so the surface is flat: a plateau, not a better optimum outside the grid.

**Q: MLP vs HGB — which is better?**
They are tied on test PR-AUC (0.7809 ± 0.0001 vs 0.7798 ± 0.0008). The MLP is more stable across seeds and 4× faster at inference (0.8 vs 3.0 ms / 1k), but 10× slower to train (26 s vs 2.4 s). Both beat LR (0.7675).

## Shift and errors (Part D)

**Q: What is S1 and why does it look easier than test?**
S1 is phishing on unseen hosting infrastructure (web.app, firebase, IPFS, duckdns, …), never seen in train/val/test. Recall is about 0.98 because all those hosts have sub-domains, and the models learned "sub-domain ⇒ phishing". The informative part is dynamic DNS (`*.duckdns.org`): LR recall 0.14, HGB 0.74, MLP 0.96. Non-linear models capture the sub-domain × suffix interaction, while LR cannot overrule the strong `.org` = legitimate weight.

**Q: What is S2 and what did it show?**
S2 takes the test split and adds one realistic sub-domain (`mail.`, `login.`, …) to every legitimate host. FPR goes from 0.7 % to 43 % (LR), 62 % (HGB) and 65 % (MLP). This is shortcut learning caused by sampling bias: legitimate training hosts have sub-domains only 2.9 % of the time. More flexible models degrade more.

**Q: Can it be fixed?**
Partly. Augmenting 30 % of legitimate training hosts with sub-domains from a *different* word list cuts the S2a FPR from 62 % to 5 % (HGB) but lowers test PR-AUC by 0.038, because the test split itself is biased. We would deploy the augmented model.

**Q: Give three concrete error cases.**
1. *Missed phishing.* 54 % of phishing hosts are missed by all models, e.g. `ban.org.uk` and `daiichi-gakki.co.jp`. These are compromised legitimate sites, lexically identical to legitimate hosts; only 29 % of their nearest training neighbours are phishing.
2. *False alarms.* US military unit sites (`26thmeu.marines.mil`) have a sub-domain, digits and a rare suffix; `gouvernement.ga` has an abused suffix. 89 % of their neighbours are phishing.
3. *Disagreement.* HGB alone flags digit-heavy names (axis-aligned splits on digit counts). The MLP alone flags combinations of weak cues and URL shorteners. The response probe shows HGB as a step function (0.36 → 0.98 at one sub-domain) and the MLP as a smooth curve (0.43 → 0.81 → … 0.95).

**Q: Would you deploy this?**
Only as a triage signal. At a realistic 1 % phishing prevalence, alert precision would be about 38 %, and at 0.1 % about 6 %. It needs combining with page content, domain age (WHOIS), DNS and reputation.

**Q: Limitations?**
* No timestamps, so no chronological split.
* The legitimate class contains homepages only.
* The planned cross-dataset test (Mendeley 2021) was blocked by a bot check, which we did not bypass.
* The mitigation was tested only with HGB.
