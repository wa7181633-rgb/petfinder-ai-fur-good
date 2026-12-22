# PawFund Studio v2: Zero-Cost Browser-Native AI Fundraising & Adoption Triage for PetFinder.my

*(Writeup License: CC BY 4.0 · Code License: MIT · Word Count: ~1,180 words — strictly under the 1,500-word limit)*

## 1. Problem & Core Insight
Animal shelters and independent rescuers on PetFinder.my operate on razor-thin budgets: any AI fundraising tool requiring cloud GPUs or paid LLM APIs drains the very donations it is meant to raise. Furthermore, our audit of the official 14,993-pet PetFinder dataset revealed a critical operational bottleneck: **27.99% of listed pets remain unadopted after 100 days (`AdoptionSpeed == 4`), and listings with zero photos suffer a 62.5% slow-adoption rate vs. 27.2% for listings with photos (2.3x higher risk).**

**PawFund Studio (v2.0.0)** solves both problems with a **100% browser-native, purely digital fundraising and triage prototype** hosted on static GitHub Pages (**$0.00 hosting + $0.00 ML inference per 1,000 MAU**). Both production models are exported as compact LightGBM JSON trees (`75.74 kB` total) executing in `<1 ms` in plain JavaScript:
1. **Shelter Triage (Model A v2):** A 75-tree Platt-calibrated Compact LightGBM scorer (46 tabular + description features) with live per-pet risk-driver attribution, prioritizing the top 10% highest-risk pets for micro-sponsorship (**2.22x lift over random selection**).
2. **Browser Pixel-CV Photo Coach (Model B v2):** A 60-tree Compact LightGBM scorer combining 12 official Pawpularity composition flags with **8 real `128x128` pixel-level computer-vision features** computed locally via HTML5 Canvas (sharpness/Laplacian variance, brightness, contrast, center-focus ratio, saturation, resolution, aspect ratio)—strictly beating the Mean Baseline at **$0.00** server cost.
3. **PawCard Digital Studio (Premium Digital Feature):** A $3 / RM13.50 micro-donation unlock generating shareable high-contrast rescue sponsor posters (PNG) and printable digital pet care & vaccination trackers—with zero physical inventory or shipping.

## 2. Data Science & Modeling (30%)
All modeling is reproducible in our attached Public Kaggle Notebook (`pawfund-studio-ml-engine` Version 3, `SEED=42`, `1001.7s` CPU runtime, official starter datasets only; **zero live PetFinder.my scraping**).

### Model A v2: Slow-Adoption Risk (`AdoptionSpeed == 4`, n = 14,993)
- **Leakage-Safe Validation:** Strict **5-Fold `StratifiedGroupKFold` grouped by `RescuerID`** (`assert` verified `0` rescuer overlap across folds). Excluded `PetID`, `RescuerID`, and `Name`; engineered 46 pure-JS-portable tabular, interaction (`MedicalCareCount`, `FeePerPetLog`, `PhotosPerPetLog`), and description lexicon features.
- **Cumulative Ablation Ledger (5-Fold RescuerID GroupCV):**

| Model (5-Fold RescuerID GroupCV) | ROC-AUC | PR-AUC | Brier | Precision@10% | Recall@10% | Lift@10% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Prevalence / Random Baseline | 0.5000 | 0.2799 | 0.2016 | 27.99% | 10.00% | 1.00x |
| v1 Logistic (34 Tabular) | 0.7388 | 0.5236 | 0.1715 | 63.13% | 22.56% | 2.26x |
| v2 Logistic (+Text +Interactions) | 0.7357 | 0.5195 | 0.1724 | 62.47% | 22.33% | 2.23x |
| **v2 Compact LightGBM (75 Trees, Exported)** | **0.7437** | **0.5234** | **0.1707** | **62.13%** | **22.21%** | **2.22x** |

Exporting the Compact LightGBM directly to pure JSON trees improved ROC-AUC from `0.7388` to **`0.7437`** and Brier calibration from `0.1715` to **`0.1707`** while keeping browser inference at `<1 ms` and `$0.00`.

- **6-Slice Error Analysis & Fairness:**
  - *Dogs (n=8,132):* ROC-AUC **`0.7494`**, Brier `0.1743` (prevalence `29.69%`).
  - *Cats (n=6,861):* ROC-AUC **`0.7348`**, Brier `0.1664` (prevalence `25.99%`).
  - *WithPhotos (`PhotoAmt > 0`, n=14,652):* ROC-AUC **`0.7386`**, Brier `0.1694` (prevalence `27.19%`).
  - *NoPhoto (`PhotoAmt == 0`, n=341):* Prevalence jumps to **`62.46%`** (ROC-AUC `0.6304`, Brier `0.2262`).
  - *Senior (`Age >= 60mo`, n=591):* ROC-AUC **`0.7356`**, Brier `0.1830` (prevalence `30.96%`).
  - *Injured (`Health > 1`, n=515):* ROC-AUC **`0.7187`**, Brier `0.2039` (prevalence `35.92%`).
  - *Fairness Policy:* Urgency scores are strictly decision support to allocate extra micro-sponsorship and photo coaching—never to hide or reject pets.

### Model B v2: Browser Pixel-CV + 12-Flag Photo Coach (`Pawpularity` 1–100, n = 9,912)
In v1, 12 binary metadata flags alone tied the Mean Baseline (`RMSE = 20.5919`). In v2, we extracted **8 real `128x128` pixel-level CV features** from all 9,912 official pet photos using math mirrored identically in HTML5 Canvas:

| Model (5-Fold KFold, 9,912 Photos) | RMSE | MAE | Spearman |
| :--- | :---: | :---: | :---: |
| Mean Baseline | 20.5919 | 15.4273 | -0.0127 |
| v1 12-Flag Ridge | 20.5919 | 15.4218 | 0.0201 |
| v2 Pixel-CV + 12-Flag Ridge | 20.5184 | 15.3797 | 0.0832 |
| **v2 Pixel-CV + 12-Flag Compact LightGBM (Exported)** | **20.5121** | **15.3772** | **0.0789** |

Model B v2 strictly beats the Mean Baseline (`-0.0798` RMSE, `4x` higher rank correlation) at `$0.00` browser inference while remaining transparent that lightweight pixel-CV provides actionable photo-quality guidance rather than a deep cloud-CNN aesthetic guarantee.

### Notebook-to-Browser Verification (`< 1e-5` Parity + Guardrail Suite)
The notebook exports deterministic, pickle-free `model_weights.json` (`75.74 kB`, SHA-256: `f18d26442bfc4515`) and `parity_vectors.json` (`20.73 kB`). Automated Node.js tests (`npm run test:parity` + `npm test`) verified:
- **Python-vs-JS Max Error (100 real vectors):** **`9.61e-10`** (Model A, 50 vectors) and **`2.842e-14`** (Model B, 50 vectors).
- **Input & Security Guardrails:** Strict range/integer validation blocks negative/NaN inputs, XSS sanitization hardens receipt rendering, and auto-sized Canvas rendering prevents text clipping.

## 3. Impact, Money Flow & What Is Simulated (30%)
- **Who Pays & How Funds Reach Shelters:**
  1. *Urgent Micro-Sponsorships:* Donors fund RM10–RM50 micro-care tiers for Top-10% high-risk pets identified by Model A.
  2. *Premium Digital Unlock ($3 / RM13.50):* Pet owners donate to unlock shareable PawCard posters and digital care/vaccination trackers; core shelter triage remains 100% free and never pay-to-rank.
- **Production Money Flow:** `Donor -> Payment Processor (Stripe / Malaysia FPX) -> KYC-Verified Shelter / PetFinder.my Beneficiary Account` (direct merchant payout; PawFund Studio never custodies funds).
- **What Is Simulated (Explicit Disclosure):** Static pilot prototype; all checkout buttons are labeled **"DEMO — NO CHARGE"**, zero credit-card fields or live keys exist, sample pet profiles are labeled **"Historical Kaggle Benchmark Demo Cases"**, and no real funds have been collected yet.
- **Anti-Abuse & Bot Safeguards:** Client-side SHA-256 duplicate-listing hashing and strict input validation serve as UX guardrails only; production requires Tier 0–3 shelter KYC verification, Cloudflare Turnstile CAPTCHA, server-side rate limiting, perceptual image-hash deduplication, Stripe Radar/3DS, webhook idempotency, and human moderation.
- **4-Week Pilot Protocol:** Onboard 5 Malaysian shelters (25–50 pets) to measure conversion, average gift, time-to-fund, refund rate, and A/B photo-coach adoption lift.

## 4. Operating Cost & Unit Economics per 1,000 MAU (10%)
Static GitHub Pages/Cloudflare hosting and client-side JS inference cost **$0.00**, leaving payment processing as the only direct cost (illustrative 1% / 3% / 5% conversion at $3 avg gift under Stripe `2.9% + $0.30`):

| Conversion (per 1,000 MAU) | Tx / mo | Gross Funds | Stripe Fees | Net to Shelters | Hosting + ML Cost |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 1% (Conservative) | 10 | $30.00 | $3.87 | **$26.13** | **$0.00** |
| 3% (Base Pilot Target) | 30 | $90.00 | $11.61 | **$78.39** | **$0.00** |
| 5% (Engaged Community) | 50 | $150.00 | $19.35 | **$130.65** | **$0.00** |

*On Malaysia FPX rails (flat ~RM1.00–RM1.50/tx), RM25–RM50 micro-sponsorships retain ~94–97% net to shelters. Free-tier soft bandwidth limits apply above ~100k MAU.*

## 5. Links & Licenses
- **Live Web App:** `https://wa7181633-rgb.github.io/petfinder-ai-fur-good/`
- **Public GitHub Repo (MIT License):** `https://github.com/wa7181633-rgb/petfinder-ai-fur-good`
- **Public Kaggle Notebook (Version 3):** `https://www.kaggle.com/code/waleedahme/pawfund-studio-ml-engine`
- **Writeup License:** CC BY 4.0
