# PawFund Studio: Zero-Cost Browser-Native AI Fundraising & Adoption Triage for PetFinder.my

*(Writeup License: CC BY 4.0 · Code License: MIT · Word Count: ~1,150 words — strictly under the 1,500-word limit)*

## 1. Problem & Core Insight
Animal shelters and independent rescuers on PetFinder.my operate on razor-thin budgets: any AI fundraising tool that requires cloud GPUs or paid LLM APIs drains the very donations it is meant to raise. Furthermore, our audit of the official 14,993-pet PetFinder dataset revealed a critical operational bottleneck: **27.99% of listed pets remain unadopted after 100 days (`AdoptionSpeed == 4`), and listings with zero photos suffer a 62.5% slow-adoption rate vs. 27.2% for listings with photos (2.3x higher risk).**

**PawFund Studio** solves both problems with a **100% browser-native, purely digital fundraising and triage prototype** hosted on static GitHub Pages (**\$0.00 hosting + \$0.00 ML inference per 1,000 MAU**). It combines:
1. **Shelter Triage (Model A):** A calibrated slow-adoption risk scorer that prioritizes the top 10% highest-risk pets for micro-sponsorship campaigns (**2.26x lift over random selection**).
2. **Assisted 12-Point Photo Coach (Model B):** A transparent composition checklist helping rescuers upgrade weak listing photos.
3. **PawCard Digital Studio (Premium Digital Feature):** A \$3 / RM13.50 micro-donation unlock that generates shareable high-contrast rescue sponsor posters (PNG) and printable digital pet care & vaccination trackers—with zero physical inventory or shipping.

## 2. Data Science & Modeling (30%)
All modeling is reproducible in our attached Public Kaggle Notebook (`pawfund-studio-ml-engine`, `SEED=42`, official starter datasets only; **zero live PetFinder.my scraping**).

### Model A: Slow-Adoption Risk (`AdoptionSpeed == 4`, n = 14,993)
- **Leakage-Safe Validation:** We used **5-Fold `StratifiedGroupKFold` grouped strictly by `RescuerID`** (asserting `0` rescuer overlap across folds) and excluded `PetID`, `RescuerID`, `Name`, and raw `Description` text (retaining only safe length/presence indicators).
- **Baselines & Challenger:** We compared a prevalence baseline, a Platt-calibrated L2 Logistic Regression (production browser export), and a LightGBM challenger:

| Model (5-Fold RescuerID GroupCV) | ROC-AUC | PR-AUC | Brier | Precision@10% | Recall@10% | Lift@10% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Prevalence / Random Baseline | 0.5000 | 0.2799 | — | 27.99% | 10.00% | 1.00x |
| **Calibrated Logistic (Exported)** | **0.7374** | **0.5212** | **0.1719** | **63.31%** | **22.61%** | **2.26x** |
| LightGBM Challenger (Notebook) | 0.7452 | 0.5249 | — | — | — | — |

The browser-exported Logistic Regression retains **99.0% of LightGBM's ROC-AUC** and **99.3% of its PR-AUC** while executing in `<1 ms` in plain JavaScript at **\$0.00 inference cost**.

- **Honest Error Analysis & Fairness:**
  - *Dogs (n=8,132):* ROC-AUC `0.7381`, Brier `0.1761` (prevalence `29.7%`).
  - *Cats (n=6,861):* ROC-AUC `0.7335`, Brier `0.1670` (prevalence `26.0%`).
  - *NoPhoto (`PhotoAmt == 0`, n=341):* Prevalence jumps to **`62.5%`** (ROC-AUC `0.6466`, Brier `0.2222`), confirming missing photos are both a high-risk flag and a harder slice.
  - *Fairness Policy:* Urgency scores are used strictly as **decision support to allocate extra sponsorship and photo coaching**, never to hide or reject pets.

### Model B: Photo Pawpularity Coach (`Pawpularity` 1–100, n = 9,912)
Using 5-Fold CV on the 12 official binary composition flags, **Ridge Regression achieved `RMSE = 20.5941` (`MAE = 15.423`, `Spearman = 0.0207`) vs. `Mean Baseline RMSE = 20.5919`**. Rather than hiding this result, we report it transparently inside both the app and Model Card: binary metadata flags alone explain minimal Pawpularity variance, though directional associations (`Blur: -3.63`, `Face: +2.35`, `Group: +1.21`, `Accessory: +1.19`) still serve as a lightweight **assisted composition checklist** (paired with A/B photo updates, not claimed as automated computer vision or causal lift).

### Notebook-to-Browser Verification (`< 1e-6` Parity)
The notebook exports deterministic, pickle-free `model_weights.json` (SHA-256: `14051f2f9635f367`) and `parity_vectors.json`. Our automated Node.js test (`npm run test:parity`) verified maximum absolute Python-vs-JS error of **`4.757e-11`** (Model A) and **`7.105e-15`** (Model B).

## 3. Impact, Money Flow & What Is Simulated (30%)
- **Who Pays & How Funds Reach Shelters:**
  1. *Urgent Micro-Sponsorships:* Donors fund RM10–RM50 micro-care tiers for Top-10% high-risk pets identified by Model A.
  2. *Premium Digital Unlock (\$3 / RM13.50):* Pet owners donate to unlock shareable PawCard posters and digital care/vaccination trackers; core shelter triage remains 100% free and never pay-to-rank.
- **Production Money Flow:** `Donor -> Payment Processor (Stripe / Malaysia FPX) -> KYC-Verified Shelter / PetFinder.my Beneficiary Account` (direct merchant payout; PawFund Studio never custodies funds).
- **What Is Simulated (Explicit Disclosure):** This submission is a **pilot-ready static prototype**. All checkout buttons are labeled **"DEMO — NO CHARGE"**, no credit-card fields or live keys exist, sample pet profiles are labeled **"Historical Kaggle Benchmark Demo Cases"** (not live PetFinder inventory), and no real funds have been collected yet.
- **Anti-Abuse & Bot Safeguards:** Client-side SHA-256 duplicate-listing hashing is provided as a UX guardrail only. Production deployment requires Tier 0–3 shelter KYC verification, Cloudflare Turnstile CAPTCHA, server-side rate limiting, perceptual image-hash deduplication, Stripe Radar/3DS, webhook idempotency, and human moderation.
- **4-Week Pilot Protocol:** Onboard 5 Malaysian shelters (25–50 pets) to measure real donation conversion, average gift, time-to-fund, refund rate, and A/B photo-coach adoption lift.

## 4. Operating Cost & Unit Economics per 1,000 MAU (10%)
Because static GitHub Pages/Cloudflare hosting and browser JS inference cost **\$0.00**, variable payment processing is the only direct cost (assuming illustrative 1% / 3% / 5% conversion at \$3 avg gift under Stripe `2.9% + \$0.30`):

| Conversion (per 1,000 MAU) | Tx / mo | Gross Funds | Stripe Fees | Net to Shelters | Hosting + ML Cost |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 1% (Conservative) | 10 | \$30.00 | \$3.87 | **\$26.13** | **\$0.00** |
| 3% (Base Pilot Target) | 30 | \$90.00 | \$11.61 | **\$78.39** | **\$0.00** |
| 5% (Engaged Community) | 50 | \$150.00 | \$19.35 | **\$130.65** | **\$0.00** |

*On domestic Malaysia FPX rails (flat ~RM1.00–RM1.50/tx), RM25–RM50 micro-sponsorships retain ~94–97% net to shelters. Free-tier soft bandwidth limits apply above ~100k MAU.*

## 5. Links & Licenses
- **Live Web App:** `https://wa7181633-rgb.github.io/petfinder-ai-fur-good/`
- **Public GitHub Repo (MIT License):** `https://github.com/wa7181633-rgb/petfinder-ai-fur-good`
- **Public Kaggle Notebook:** `https://www.kaggle.com/code/waleedahme/pawfund-studio-ml-engine`
- **Writeup License:** CC BY 4.0
