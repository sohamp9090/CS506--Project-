# CS 506 October Project Check-In: NBA Player Minutes Progress

**Team Members:** Soham Patel, Harsha, Om Patel, Siddarth Praveen

For our CS 506 project check-in, we are predicting NBA player minutes played per game. Our data collection is complete: we pulled three full seasons (2022–23, 2023–24, and 2024–25) of Regular Season and Playoff game logs directly from the official NBA Stats API (`nba_api`) using Python. Rather than relying on fragile web scraping of third-party injury sites, we engineered objective, leakage-free availability and roster proxies directly from official game logs (`GAMES_MISSED`, `VACATED_MIN`, and `TEAM_MIN_RANK`). We chose these specific features because a player's normal rotation role, recent workload, conditioning, and teammates' availability are the biggest real-world drivers of playing time.

---

## Data Processing

- **Sources & Collection (`src/collect.py`):** We used Python and `nba_api` (`LeagueGameLog`) to pull official game-by-game box scores across the 2022–23, 2023–24, and 2024–25 seasons (both Regular Season and Playoffs).
- **Data Cleaning (`src/process.py`):** We standardized game dates, converted minutes to numeric values, and dropped zero-minute rows (DNPs) so our regression models focus on players who actually see the floor. We sorted every player's games chronologically and strictly shifted every rolling and expanding feature by 1 game (`.shift(1)`) to prevent future data leakage. After dropping early-season rows without enough rolling history, we obtained **80,296 clean player-games**.
- **Data Preprocessing:** `StandardScaler` applied inside a scikit-learn `Pipeline` for linear/regularized models, and raw leakage-free features for tree-based ensembles.
- **Why We Chose These Features:** We focused on the real-world factors that dictate playing time: recent workload, on-court production, schedule/game context, and teammate availability. Because games from months ago are far less predictive than recent form, we weighted recent 1-, 5-, and 10-game windows heavily.

| Group | Count | Features |
| :--- | :---: | :--- |
| **Recent & Season Workload** | 5 | `MIN_LAST1`, `MIN_LAST5`, `MIN_LAST10`, `MIN_STD5`, `SEASON_AVG_SO_FAR` |
| **On-Court Production (Last 5)** | 3 | `PTS_LAST5`, `PF_LAST5`, `PM_LAST5` |
| **Schedule & Game Context** | 4 | `REST_DAYS` (capped at 7), `BACK_TO_BACK`, `IS_HOME`, `IS_PLAYOFF` |
| **Teammate & Roster Context** | 3 | `GAMES_MISSED`, `VACATED_MIN`, `TEAM_MIN_RANK` |
| **Total** | **15** | |

---

## Data Visualizations

### 1. Minutes per Appearance
![Minutes Distribution](../figures/minutes_distribution.png)

This histogram shows the distribution of minutes played per game across all 80,296 player-games (2022–25). It establishes our target variable and confirms that playing time is not normally distributed—it is bimodal, clustering in brief sub-5-minute stints (garbage time) and 20–35-minute rotation/starter roles. We chose a histogram over a box plot because a box plot would hide this bimodal split. *Limitation:* Aggregating the entire league blends injury-shortened games and garbage time into the left tail.

### 2. Today's Minutes vs. the Player's Last-5 Average
![Last-5 vs Actual](../figures/last5_vs_actual.png)

This log-scaled hexbin compares a player's minutes today against their 5-game rolling average, proving that recent role is a strong predictor of current playing time ($r = 0.789$). We chose a hexbin chart because plotting 80,000+ individual points on a scatter plot creates an unreadable blur. *Limitation:* Rare cases like sudden injury returns or mid-season trades are hidden inside the denser clusters.

### 3. How Far Back Do Minutes Stay Predictive?
![Lag Correlation](../figures/lag_correlation.png)

This line chart tracks the Pearson correlation between today's minutes and a player's minutes $k$ appearances earlier (lags 1–20). Correlation decays steadily as you look further back, justifying our focus on recent 5- and 10-game windows over full-season averages alone. *Limitation:* A 10-game lag counts appearances rather than calendar days, which can span weeks or months for injured players.

### 4. Minutes by Days Since the Player's Last Game
![Rest Days Impact](../figures/rest_days_impact.png)

This grouped bar chart displays the deviation from a player's own 10-game average by rest days and roster tier (Starter, Rotation, Bench). Back-to-backs (1 day rest) slightly reduce starter minutes while benefiting bench players, whereas 4+ days off reflects a mix of extended rest and injury returns. *Limitation:* The "4+ days" bucket conflates healthy rest with short-term injury returns.

### 5. First Game Back After Missing Games
![Absence Impact](../figures/absence_impact.png)

This grouped bar chart shows the minute penalty players face in their first game back from an absence. Returning starters lose up to ~7 minutes compared to their 10-game average after missing 10+ team games. *Limitation:* It averages all absences together (rest vs. injury).

### 6. More Minutes When Teammates Are Out
![Vacated Minutes Impact](../figures/vacated_minutes_impact.png)

This grouped bar chart shows the zero-sum opportunity created when teammates sit out. When teammates vacate 70+ minutes relative to a 240-minute game, bench and rotation players see immediate, substantial spikes in playing time. *Limitation:* It treats all vacated minutes equally regardless of position.

### 7. Lopsided Matchups and Minutes
![Lopsided Matchups](../figures/lopsided_matchups.png)

This grouped bar chart organizes recent 5-game team plus-minus margins into buckets (0–3, 3–6, 6–10, 10+ pts) by player role. Larger margins correspond to starters sitting earlier and bench players absorbing extra garbage-time minutes. *Limitation:* Uses trailing team plus-minus rather than live in-game score differential.

### 8. Extreme Workload Trends Across Seasons (2022–25)
![Workload Trends](../figures/workload_trends.png)

This line chart tracks the share of player-games with 36+ minutes versus under 10 minutes across the 2022–23, 2023–24, and 2024–25 seasons, illustrating modern load management trends. Using percentages keeps comparisons fair across seasons.

### 9. Home vs. Away Average Minutes by Player Role
![Home vs Away](../figures/home_vs_away_role.png)

This grouped bar chart compares average playing time at home versus on the road across Starters, Rotation, and Bench players, confirming that coaching rotations remain highly consistent regardless of venue.

### 10. Recent Scoring vs. Minutes Played
![Scoring vs Minutes](../figures/scoring_vs_minutes.png)

This log-scaled hexbin plots a player's 5-game scoring average (`PTS_LAST5`) against actual minutes played, confirming a strong positive relationship between offensive production and coaching trust.

---

## Preliminary Modeling Results (2024–25 Held-Out Season)

### 11. Test Error by Model (Lower is Better)
![Model Comparison](../figures/model_comparison.png)

This horizontal bar chart ranks our five machine learning models against three simple historical baselines on the held-out 2024–25 season. **HistGradientBoosting (Default)** achieves the lowest error at **4.510 minutes MAE** ($R^2 = 0.706$), beating the strongest baseline (Last-5 Avg at 5.110 MAE) by 0.60 minutes per player. *Limitation:* Overall MAE averages across all 27,218 test games and hides extreme single-game outliers like first-quarter injuries.

### 12. Single-Game Returning Starter Breakdown
![Single Game Breakdown](../figures/single_game_breakdown.png)

This horizontal bar chart breaks down the local feature impacts for a returning starter coming back from a multi-game absence, illustrating how `GAMES_MISSED`, `VACATED_MIN`, and recent workload combine to shift a single-game prediction. *Limitation:* Local feature impacts are specific to that individual game and vary dynamically across players.

### 13. Error by Player Role
![Role Error Bar](../figures/role_error_bar.png)

This grouped bar chart compares test MAE across Starters (28+ min), Rotation (15–28 min), and Bench (<15 min) players. Our best model improves accuracy across every tier, reducing Starter error to **3.92 minutes**, Rotation error to **4.69 minutes**, and Bench error to **4.94 minutes**. *Limitation:* Raw minute error understates percentage error for low-minute bench players.

### 14. Feature Importance (Permutation Importance)
![Feature Importance](../figures/feature_importance.png)

This bar chart measures how much test MAE increases when each feature is randomly shuffled on the 2024–25 test set. It directly answers our secondary goal: `TEAM_MIN_RANK`, `MIN_LAST10`, `SEASON_AVG_SO_FAR`, and `VACATED_MIN` are the strongest drivers of playing time. *Limitation:* Correlated workload features split credit when shuffled individually.