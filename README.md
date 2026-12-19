# PawFund Studio — PetFinder.my AI Fur Good ($50K Hackathon)

Zero-cost, browser-native AI fundraising triage, assisted photo coaching, and digital sponsorship cards for PetFinder.my shelters and rescuers.

- **Live App (GitHub Pages):** https://wa7181633-rgb.github.io/petfinder-ai-fur-good/
- **Public Kaggle Notebook:** https://www.kaggle.com/code/waleedahme/pawfund-studio-ml-engine
- **Model Weights Checksum (SHA-256):** `14051f2f9635f367`
- **Licenses:** Code is [MIT](LICENSE); Writeup (`WRITEUP.md`) is CC BY 4.0.

## Verified Metrics (Kaggle Notebook Version 1)
- **Model A (Slow-Adoption Risk, 5-Fold RescuerID GroupCV, n=14,993):** ROC-AUC `0.7374`, PR-AUC `0.5212` (vs `0.2799` baseline), Brier `0.1719`, **Top-10% Lift `2.26x`** (LightGBM challenger ROC-AUC `0.7452`).
- **Model B (Pawpularity 12-Flag Assisted Checklist, 5-Fold CV, n=9,912):** Ridge RMSE `20.5941` vs Mean Baseline `20.5919` (transparently framed as directional composition checklist).
- **Notebook-to-Browser Parity (`npm run test:parity`):** Max abs error `4.757e-11` (Model A) and `7.105e-15` (Model B).
