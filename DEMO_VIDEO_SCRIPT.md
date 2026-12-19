# PawFund Studio — ≤3-Minute YouTube Demo Video Script (Target: 2:35)

*(Note: Judges shortlist the Top 100 by Demo Video first — show the LIVE app within the first 15 seconds!)*

- **0:00 – 0:20 | Hook & Live App First:**
  - *Screen:* Open `https://wa7181633-rgb.github.io/petfinder-ai-fur-good/` immediately.
  - *Voiceover:* "Most shelter AI tools fail because cloud GPUs and paid APIs burn through donations. This is PawFund Studio—a zero-cost, browser-native AI fundraising and adoption-triage prototype built for PetFinder.my that runs 100% in your browser at \$0.00 hosting and \$0.00 inference cost."
- **0:20 – 0:55 | Live Shelter Triage (Model A):**
  - *Screen:* Click **"Demo: Senior Dog (No Photo)"** → show High Urgency score, then click **"Demo: Vaccinated Kitten"** → show risk drop. Click **"Run Client-Side Listing Hash Check"** twice to show duplicate detection UX.
  - *Voiceover:* "Trained in our public Kaggle notebook on 14,993 official PetFinder profiles using 5-fold RescuerID StratifiedGroupKFold with zero rescuer leakage, Model A achieves 0.7374 ROC-AUC, 0.5212 PR-AUC, and 2.26x Lift at Top-10%—flagging high-risk pets for micro-sponsorship. Our error analysis also uncovered that listings with zero photos face a 62.5% slow-adoption rate versus 27.2% with photos."
- **0:55 – 1:25 | Assisted 12-Flag Photo Coach (Model B):**
  - *Screen:* Switch to **Tab 2 (Photo Coach)**, toggle `Blur` on/off and `Face` on/off, highlight the Scientific Honesty box.
  - *Voiceover:* "Tab 2 provides an assisted 12-point composition checklist. We report honestly that binary metadata flags alone give 20.59 RMSE vs 20.59 mean baseline, so we frame it transparently as a directional checklist—avoiding blur and keeping faces clear—rather than fake computer vision."
- **1:25 – 1:55 | Digital PawCard Studio & Demo Checkout:**
  - *Screen:* Switch to **Tab 3**, click **Download PawCard PNG**, then click **Simulate Demo Sponsorship (No Charge)** showing the **"DEMO RECEIPT (NO CHARGE PROCESSED)"** banner.
  - *Voiceover:* "Tab 3 turns micro-donations into a purely digital product—zero shipping—generating shareable rescue cards and digital care trackers. All demo payments are explicitly labeled DEMO with zero card fields; in production, Stripe or Malaysia FPX routes funds directly to KYC-verified shelters."
- **1:55 – 2:35 | Unit Economics, Parity Proof & Close:**
  - *Screen:* Switch to **Tab 4 (Cost Calculator)**, drag MAU slider to 10,000, then show **Tab 5 (Model Card)** highlighting SHA-256 `14051f2f9635f367` and Node parity error `4.757e-11`.
  - *Voiceover:* "With \$0.00 hosting and inference, 3% conversion at \$3 nets \$78.39 per 1,000 MAU after Stripe fees—and up to 97% net on Malaysia FPX. Automated Node.js tests prove Python-to-browser parity within 4.75e-11. Full MIT code and reproducible Kaggle notebook are linked below. Thank you!"
