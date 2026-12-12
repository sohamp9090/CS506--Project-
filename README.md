# Predicting NBA Player Minutes Played (CS 506 Final Project)

**Presentation Video (13 Minutes):** https://www.youtube.com/watch?v=AgqZrMVTDzA

**Team Members:** Soham Patel, Om Patel, Siddarth Praveen, Harsha Anand

---

## 1. How to Build, Run, and Test the Code

### Supported Environment
- **OS:** macOS, Linux, or Windows (tested on macOS Sonoma & Ubuntu Linux via GitHub Actions)
- **Python:** Python 3.10+ (tested on Python 3.12)
- **Key Libraries:** `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `nba_api`, `pytest`

### Quick Start (Makefile)
Clone the repository and run the following commands from the project root:

```bash
# 1. Create and activate a virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate

# 2. Install all dependencies
make install

# 3. Run the full reproducible pipeline (process data -> generate 11 EDA plots -> train models & generate 8 modeling plots)
make all

# 4. Run automated unit tests
make test
```

> **Note on Data Collection:** `data/raw/player_games.csv` is pulled via `make collect` (`python src/collect.py`), which queries the live NBA Stats API (`nba_api`) across three full seasons (2022–23, 2023–24, and 2024–25) with polite rate-limiting pauses. Once collected, `make all` reproduces all processed data, metrics, and all 19 visualizations in `figures/` in under a minute.

### Repository Structure
```text
CS506--Project-/
├── .github/workflows/test.yml   # GitHub Actions CI workflow (runs pytest on push/PR)
├── Makefile                     # One-command build, run, and test automation
├── requirements.txt             # Python dependencies
├── README.md                    # Final project report (this file)
├── docs/
│   ├── october_checkin.md       # Updated October check-in (code-aligned)
│   └── november_checkin.md      # Updated November check-in (code-aligned)
├── src/
│   ├── collect.py               # Pulls 2022–25 Regular Season & Playoff logs from nba_api
│   ├── process.py               # Cleans data and engineers 15 leakage-free pre-game features
│   ├── visualize.py             # Generates 11 reproducible EDA charts in figures/
│   └── train.py                 # Trains baselines + 5 ML models and generates 8 evaluation charts
├── tests/
│   └── test_pipeline.py         # Unit tests for leakage prevention, vacated minutes, and modeling
├── data/
│   ├── raw/player_games.csv     # Raw NBA API box scores
│   └── processed/model_data.csv # Cleaned, feature-engineered modeling dataset (80,296 rows)
└── figures/                     # All 19 programmatically generated PNG visualizations
```

### How to Contribute
1. Fork the repository and create a feature branch (`git checkout -b feature/your-feature`).
2. Add or update scripts in `src/` and include corresponding unit tests in `tests/`.
3. Verify everything passes locally with `make test` and `make all` before opening a Pull Request.

---

## 2. Project Overview, Motivation & Goals

### Motivation
NBA playing time is one of the most consequential—and often frustrating—variables in basketball analytics, fantasy sports, and player prop markets. A player's minutes depend on far more than their season average: coaching rotation habits, conditioning on back-to-backs, returning from injury absences, teammate availability, and the abrupt tightening of rotations during the NBA Playoffs all reshape who stays on the floor.

### Project Goals
- **Primary Goal:** Accurately predict the exact number of minutes an NBA player will play in a given game across both the **Regular Season** and the **Playoffs**, outperforming naive historical baselines.
- **Secondary Goal:** Identify and quantify the primary factors that drive a coach's rotation decisions (recent workload, roster hierarchy, teammate injuries/vacated minutes, rest, and postseason context).

### Addressing Our Proposal Plans & Pivots
- **Fallback Plan:** In our proposal, we noted that if continuous regression proved too noisy, we would fall back to binary classification (e.g., over/under 20 minutes). Because our regression models achieved a strong **4.51-minute MAE ($R^2 = 0.706$)** on an unseen future season, we fulfilled the primary continuous regression goal without needing the fallback.
- **Injury & Coaching Data Pivot:** Our initial proposal planned to web-scrape Basketball-Reference for historical injury designations and coaching timelines. During development, we found that scraping third-party sites introduced fragile rate limits and inconsistent historical injury tags. To keep the pipeline 100% reproducible, we pivoted to deriving objective, leakage-free proxies directly from official `nba_api` game logs: `GAMES_MISSED` (team games missed immediately prior to return) and `VACATED_MIN` (missing regular teammate minutes relative to a 240-minute game).
- **Train/Test Split Upgrade:** We upgraded from our proposal's random 80/20 split to a strict **chronological season split** (training on 2022–24, testing on 2024–25) to eliminate temporal data leakage.

---

## 3. Data Collection

- **Data Source:** Official NBA.com player box score logs accessed via the Python `nba_api` package (`leaguegamelog.LeagueGameLog`).
- **Justification:** `nba_api` provides authoritative, standardized game-by-game statistics across every player, team, and season without HTML scraping fragility.
- **Scope (`src/collect.py`):** Pulls **3 full NBA seasons** (`2022-23`, `2023-24`, `2024-25`) across both `Regular Season` and `Playoffs`, adding `SEASON` and `SEASON_TYPE` tags and pausing 2 seconds between API calls to respect rate limits.

---

## 4. Data Cleaning & Leakage Prevention

Implemented in `src/process.py`:
1. **Type Standardization:** Converted `GAME_DATE` to `datetime` and coerced `MIN` to numeric values.
2. **Handling Missing & Zero-Minute Rows:** Dropped rows with missing minutes or `MIN == 0` (DNPs / inactive appearances) so regression models focus on players who actually enter the game.
3. **Chronological Ordering:** Assigned each team a sequential `TEAM_GAME_NUM` per season and sorted all records strictly by `["PLAYER_ID", "GAME_DATE", "GAME_ID"]`.
4. **Strict Leakage Prevention (`.shift(1)`):** Every rolling, expanding, and lag feature is shifted back by 1 game so predictions for game $t$ only ever use information available *before* tip-off.
5. **History Filtering:** Dropped early-season appearances lacking sufficient rolling history (`min_periods=3`), yielding a clean dataset of **80,296 player-games** (`51` columns) saved to `data/processed/model_data.csv`.

---

## 5. Feature Extraction

We engineered **15 pre-game features** in `src/process.py` grouped into four basketball-justified categories:

| Category | Features | Basketball Justification |
| :--- | :--- | :--- |
| **Recent & Season Workload (5)** | `MIN_LAST1`, `MIN_LAST5`, `MIN_LAST10`, `MIN_STD5`, `SEASON_AVG_SO_FAR` | Recent form is the strongest indicator of current rotation role; 5-game standard deviation separates steady starters from volatile bench players. |
| **Recent On-Court Production (3)** | `PTS_LAST5`, `PF_LAST5`, `PM_LAST5` | Efficient scorers and positive plus-minus contributors earn coaching trust, while players in frequent foul trouble see capped minutes. |
| **Schedule & Game Context (4)** | `REST_DAYS` (capped at 7), `BACK_TO_BACK`, `IS_HOME`, `IS_PLAYOFF` | Captures player fatigue, home-court rotation tendencies, and tightened postseason rotations. |
| **Teammate & Roster Availability (3)** | `GAMES_MISSED`, `VACATED_MIN`, `TEAM_MIN_RANK` | Captures minute restrictions after absences, extra playing time created when teammates are out (`240 - active roster last-10 sum`), and a player's rank in the active rotation. |

---

## 6. Exploratory Data Analysis (11 Reproducible Visualizations)

All 11 EDA figures below are generated programmatically by `src/visualize.py`:

| Visualization | Key Insight |
| :--- | :--- |
| ![Minutes Distribution](figures/minutes_distribution.png) | **Bimodal Target Distribution:** NBA minutes are not normally distributed—appearances cluster in brief sub-5-minute stints (garbage time) and 20–35-minute rotation/starter roles. |
| ![Last-5 vs Actual](figures/last5_vs_actual.png) | **Strong Recent Form Signal ($r = 0.789$):** Log-scaled hexbin confirms a player's 5-game rolling average tightly tracks their minutes tonight. |
| ![Lag Correlation](figures/lag_correlation.png) | **Predictive Decay:** Correlation drops steadily as you look further back (lags 1–20), justifying heavy weighting on recent 5- and 10-game windows. |
| ![Regular vs Playoff](figures/regular_vs_playoff.png) | **Postseason Rotation Shift:** Across 213 players with 8+ games in both regular season and playoffs, average minutes shift by `-1.83 min` overall as bench players lose minutes while top starters push higher. |
| ![Absence Impact](figures/absence_impact.png) | **Minute Restriction Effect:** Returning starters lose up to ~7 minutes in their first game back after missing 10+ team games. |
| ![Vacated Minutes Impact](figures/vacated_minutes_impact.png) | **Zero-Sum Roster Opportunity:** When teammates vacate 70+ minutes, bench and rotation players see large, immediate spikes in playing time. |
| ![Rest Days Impact](figures/rest_days_impact.png) | **Rest & Conditioning:** Back-to-backs slightly reduce starter minutes while boosting bench minutes; 4+ days off reflects a mix of rest and injury returns. |
| ![Lopsided Matchups](figures/lopsided_matchups.png) | **Blowout Context:** Larger recent team margins correspond to fewer starter minutes and extra garbage-time minutes for bench players. |
| ![Workload Trends](figures/workload_trends.png) | **Multi-Season Load Management:** Tracks the share of extreme workloads (36+ minutes vs. under 10 minutes) across 2022–23 through 2024–25. |
| ![Home vs Away](figures/home_vs_away_role.png) | **Home-Court Consistency:** Average minutes remain stable across home and away games for all three roster tiers. |
| ![Scoring vs Minutes](figures/scoring_vs_minutes.png) | **Production & Trust:** Higher recent scoring averages strongly correlate with heavier playing time. |

---

## 7. Model Training, Evaluation & Results

### Evaluation Strategy
- **Chronological Split (`src/train.py`):**
  - **Training Set:** `2022-23` & `2023-24` seasons (**53,078 player-games**)
  - **Test Set:** `2024-25` season (**27,218 player-games**)
- **Metrics:** Primary metric is **Mean Absolute Error (MAE)** in literal minutes, alongside **RMSE** (penalizing large outlier misses) and **$R^2$**.

### Overall Test Results (2024–25 Held-Out Season)

| Model | Test MAE (min) | Test RMSE (min) | $R^2$ |
| :--- | :---: | :---: | :---: |
| **HistGradientBoosting (Default)** | **4.510** | **5.866** | **0.706** |
| HistGradientBoosting (Tuned) | 4.513 | 5.861 | 0.707 |
| Random Forest | 4.540 | 5.907 | 0.702 |
| Linear Regression (StandardScaler) | 4.620 | 6.000 | 0.693 |
| Ridge Regression (RidgeCV) | 4.620 | 6.000 | 0.693 |
| *Baseline: Last-5 Avg* | *5.110* | *6.778* | *0.608* |
| *Baseline: Season Avg* | *5.338* | *7.020* | *0.580* |
| *Baseline: Last Game* | *5.813* | *7.792* | *0.482* |

Every machine learning model beat all three historical baselines across every metric. **HistGradientBoosting** achieved the lowest error (**4.510 MAE**, **$R^2 = 0.706$**), beating the strongest baseline (Last-5 Avg at 5.110) by **0.60 minutes per player** and beating Last Game by **1.30 minutes**. Tree-based models outperformed Linear and Ridge Regression because NBA minutes are bounded (starters plateau near ~40 minutes) and interact non-linearly with roster rank, vacated minutes, and playoff context.

### Regular Season vs. Playoffs & Player Role Breakdowns
- **Regular Season ($n = 25,425$):** Baseline Last-5 MAE = `5.087` vs. Best Model MAE = **`4.503`** (**-0.584 min**)
- **Playoffs ($n = 1,793$):** Baseline Last-5 MAE = `5.444` vs. Best Model MAE = **`4.615`** (**-0.829 min**)
- **Starters (28+ min, $n = 8,470$):** Last-5 = `4.261` | LinReg = `4.069` | Best = **`3.916`**
- **Rotation (15–28 min, $n = 12,242$):** Last-5 = `5.260` | LinReg = `4.768` | Best = **`4.691`**
- **Bench (<15 min, $n = 6,506$):** Last-5 = `5.933` | LinReg = `5.057` | Best = **`4.943`**

### Model Performance Visualizations (8 Reproducible Plots from `src/train.py`)

| Visualization | Interpretation |
| :--- | :--- |
| ![Model Comparison](figures/model_comparison.png) | Ranks all 5 ML models (dark blue) ahead of all 3 historical baselines (light blue) by test MAE. |
| ![Predicted vs Actual](figures/predicted_vs_actual.png) | Tight calibration along $y = x$ from 15–35 minutes; upper-left outliers reflect unpredictable in-game injuries, ejections, or foul trouble. |
| ![Feature Importance](figures/feature_importance.png) | Permutation importance on the test set confirms `TEAM_MIN_RANK`, `MIN_LAST10`, `SEASON_AVG_SO_FAR`, and `VACATED_MIN` are the top drivers of playing time. |
| ![Playoff vs Regular MAE](figures/playoff_vs_regular_mae.png) | While the Last-5 baseline degrades in the playoffs (`5.087 -> 5.444`), our model adapts to tightened rotations (`4.615 MAE`), cutting error by over 0.8 minutes. |
| ![Role Error Heatmap](figures/role_error_heatmap.png) | Heatmap highlights that starters (`3.92 MAE`) are far more predictable than bench players (`4.94 MAE`) across every method. |
| ![Role Error Bar](figures/role_error_bar.png) | Grouped bar chart comparing Last-5 Baseline, Linear Regression, and HistGradientBoosting across all three player tiers. |
| ![Residual Distribution](figures/residual_distribution.png) | Residuals are centered symmetrically around 0, with symmetric tails driven by overtime games and sudden in-game exits. |
| ![Single Game Breakdown](figures/single_game_breakdown.png) | Local feature-impact breakdown for a returning starter after a multi-game absence, showing how `GAMES_MISSED`, `VACATED_MIN`, and recent workload combine for a single prediction. |

---

## 8. Limitations & Failure Cases
1. **Unpredictable In-Game Events:** No pre-game box score can anticipate a first-quarter injury, ejection, or rapid foul trouble (the upper-left cloud in Predicted vs. Actual).
2. **Bench Volatility & Garbage Time:** Bench players (`4.94 MAE`) fluctuate heavily based on real-time score margins and coach matchup tweaks.
3. **Regression to the Mean:** Tree ensembles conservatively avoid predicting extreme tails (<3 min or >40 min) when uncertain.
4. **Future Work:** Integrating pre-game Vegas point spreads (for blowout probability) and live official starting-lineup announcements could further reduce bench and rotation error.

---

## 9. Previous Project Check-Ins
- **October Check-In:** [Google Doc](https://docs.google.com/document/d/1s_vCJfFcIOPAsAH_dFO2ndsAnFkz3KMHSbSXBPvNcHE/edit?usp=sharing) | [Repo Version](docs/october_checkin.md)
- **November Check-In:** [Google Doc](https://docs.google.com/document/d/1GkPFaCLQD4YvPwHmnoIjnjwT5oPCgQZc64D9Mmmikco/edit?tab=t.0) | [Repo Version](docs/november_checkin.md)
