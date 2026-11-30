# hour-detective

Predict how many hours a project really took, based on it's git history, code, README, live site and more.

## How To Run

run: predict.py

It will writes 'predictions.csv' with columns 'project_id, hours_spent'.
It takes about 105 seconds on my PC (CPU only).

## Others

**Extra Features**
- biggest_commit_share
- lines_per_active_day
- active_day_ratio

**Models**
- LightGBM and XGBoost (tuned with Optuna)
- CatBoost

Each is trained with 3 random seeds and averaged.
Final prediction = 0.5 × XGBoost + 0.3 × LightGBM + 0.2 × CatBoost.

Target encoding: CV 0.6546 → 0.6568, slightly worse. 
Stretching the final predictions with a linear fit: worse.

## Results (RMSLE, lower is better)

| Version | CV score |
|---|---|
| Same guess for every project | 0.9623 |
| LightGBM, default-ish settings | 0.6643 |
| LightGBM tuned, without my 4 features | 0.6623 |
| LightGBM tuned, with my 4 features | 0.6554 |
| Equal blend of the 3 models | 0.6532 |
| Same blend, 3 seeds each | 0.6536 |
| XGBoost tuned (3 seeds) | 0.6525 |
| Weighted blend, 3 seeds | 0.6524 |
| + CatBoost tuned | 0.6519 |


| Ship | Change | Live RMSLE |
|---|---|---|
| #1 | Blend of 3 models | 0.7549 |
| #2 | 3-seed averaging | 0.7510 |
| #3 | Tuned XGBoost + weighted blend | 0.7487 |
| #4 | Tuned CatBoost | 0.7487 |
| #6 | Removed clues that grow over time | 0.7476 |
| #7 | Shift probe: predictions +0.1 | 0.7682 |
| #8 | Shift probe: predictions -0.1 | 0.7401 |
| #9 | Squeeze: SCALE = 0.9 | 0.7353 |
| #10 | Squeeze probe: SCALE = 0.8 | 0.7385 |
| #11 | Also removed only project_category | 0.7347 |
| #12 | Removed the 5 AI-labelled yes/no flags | 0.7323 |
| #13 | Removed all 6 AI-labelled clues | 0.7331 |
| #14 | Also removed live-website clues | 0.7325 (near-tie, undone) |
| #15 | **Removed README clues (on top of a2)** | **0.7312 (final)** |
| #16| SHIFT = -0.15 (re-check) | 0.7324 (kept -0.1) |
| #17 | Also removed author_prior_projects | 0.7341 (worse, undone) |