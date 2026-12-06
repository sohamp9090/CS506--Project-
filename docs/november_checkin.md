# CS 506 November Project Check-In: NBA Player Minutes Modeling & Results

**Team Members:** Soham Patel, Harsha, Om Patel, Siddarth Praveen

---

## Introduction & Recap Since October

For our CS 506 project, our primary goal is to predict the exact number of minutes an NBA player will play in a given game, while also looking at how playing time shifts between the regular season and the playoffs and figuring out which factors drive rotation decisions the most.

In our October check-in, we focused on locking down our data pipeline, cleaning game logs, and running exploratory data analysis (EDA) to verify that recent playing time, rest, and game context actually correlate with minutes played. Since then, we built out a full, reproducible Python pipeline (`collect.py`, `process.py`, `visualize.py`, and `train.py`) covering three full NBA seasons (2022–23, 2023–24, and 2024–25) across both regular season and playoff games. For this November check-in, we moved into full model experimentation, testing multiple regression algorithms against simple historical baselines and breaking down where our models succeed and where they still struggle.

---

## Modeling Methods

### Data Preparation & Leakage Prevention
Using the `nba_api` (`LeagueGameLog`), we pulled player-game appearances across the 2022–23, 2023–24, and 2024–25 seasons covering both regular season and playoff games. During cleaning, we converted game dates to timestamps, dropped zero-minute rows (DNPs) so the regression models focus on players who actually see the floor, assigned each team a sequential game number per season to track absences, and sorted every player's games chronologically.

To make sure our models never "cheat" by seeing future information, every rolling and expanding feature was strictly shifted by one game (`.shift(1)`) so that a prediction for today's game only uses stats available before tip-off. After dropping early-season rows without enough rolling history, we ended up with **80,296 clean player-games**.

### Feature Selection & Justification
We engineered **15 pre-game features** grouped around the real-world factors that coaches use when setting rotations:
- **Recent & Season Workload (5 features):** `MIN_LAST1`, `MIN_LAST5`, `MIN_LAST10`, `MIN_STD5` (volatility over the last 5 games), and `SEASON_AVG_SO_FAR`. Our October EDA showed that recent form is the single strongest signal of a player's current role, while `MIN_STD5` helps flag inconsistent bench players versus steady starters.
- **Recent On-Court Production (3 features):** `PTS_LAST5`, `PF_LAST5` (recent personal fouls), and `PM_LAST5` (recent plus-minus). Players who are scoring well and impacting the score positively earn more trust, while players who frequently get into foul trouble tend to have their minutes capped.
- **Schedule & Game Context (4 features):** `REST_DAYS` (capped at 7), `BACK_TO_BACK`, `IS_HOME`, and `IS_PLAYOFF`. These capture fatigue, home-court rotation habits, and the well-known shortening of team rotations during the postseason.
- **Teammate & Roster Availability (3 features):** `GAMES_MISSED`, `VACATED_MIN` (`240` minus the active roster's last-10-game minute sum), and `TEAM_MIN_RANK` (the player's rank in recent minutes among active teammates). These capture minute restrictions when returning from an absence, extra opportunity created when teammates sit out, and a player's standing in the active rotation.

### Evaluation Strategy (Chronological Split)
In our original proposal, we considered a standard random 80/20 split, but we switched to a strict chronological split for modeling:
- **Training Set:** 2022–23 and 2023–24 seasons (**53,078 player-games**)
- **Test Set:** 2024–25 season (**27,218 player-games**)

A random split would mix games from the same season into both training and testing, creating subtle time leakage. Training on two past seasons and testing on a completely unseen future season mirrors how this model would actually be used in real life. We evaluated every model using Mean Absolute Error (MAE) as our primary metric because it is directly interpretable in literal minutes of error, alongside RMSE (to penalize large outlier misses) and $R^2$.

### Models Attempted & Justification
To verify that machine learning actually adds value over simple rules of thumb, we benchmarked 3 naive baselines against 5 machine learning models:
1. **Simple Baselines (Last Game, Season Avg, Last-5 Avg):** Establish the minimum bar any ML model needs to beat.
2. **Linear Regression & Ridge Regression (with `StandardScaler`):** Our interpretable linear baselines. We added Ridge Regression (`RidgeCV`) specifically to handle multicollinearity, since `MIN_LAST1`, `MIN_LAST5`, `MIN_LAST10`, and `SEASON_AVG_SO_FAR` are strongly correlated. Scaling was applied inside a scikit-learn `Pipeline` so features with larger ranges don't skew regularization.
3. **Random Forest Regressor:** A non-linear ensemble (`n_estimators=100`, `max_depth=12`, `min_samples_leaf=10`) chosen to capture interactions that linear models miss—for example, a back-to-back or playoff game affects a 35-minute starter very differently than an 8-minute bench player.
4. **HistGradientBoostingRegressor (Default & Tuned):** Scikit-learn's fast histogram-based gradient boosting implementation (similar to LightGBM/XGBoost). Unlike Random Forest, which averages independent trees, gradient boosting builds trees sequentially to correct prior errors. We tested both the default setup and a tuned version (`max_iter=300`, `learning_rate=0.05`, `max_depth=6`, `min_samples_leaf=30`, `l2_regularization=1.0`) to slow down learning, prevent overfitting to noisy games, and generalize better to the 2024–25 test season.

---

## Results & Interpretation

### Overall Model Performance (2024–25 Test Set)

| Model | Test MAE (min) | Test RMSE (min) | $R^2$ |
| :--- | :---: | :---: | :---: |
| **HistGradientBoosting (Default)** | **4.510** | **5.866** | **0.706** |
| HistGradientBoosting (Tuned) | 4.513 | 5.861 | 0.707 |
| Random Forest | 4.540 | 5.907 | 0.702 |
| Linear Regression | 4.620 | 6.000 | 0.693 |
| Ridge Regression | 4.620 | 6.000 | 0.693 |
| *Baseline: Last-5 Avg* | *5.110* | *6.778* | *0.608* |
| *Baseline: Season Avg* | *5.338* | *7.020* | *0.580* |
| *Baseline: Last Game* | *5.813* | *7.792* | *0.482* |

Every machine learning model beat all three historical baselines across every metric. Our **HistGradientBoosting (Default)** model performed best overall by MAE, bringing average error down to **4.51 minutes ($R^2 = 0.706$)**—virtually tied with our Tuned HistGradientBoosting model (`4.513` MAE, `$R^2 = 0.707$`). This is a **0.60-minute improvement** over the strongest baseline (Last-5 Avg at 5.11 min) and a **1.30-minute improvement** over using the player's last game (5.81 min).

The tree-based models (HistGradientBoosting and Random Forest) consistently outperformed Linear and Ridge Regression because minutes played are bounded and non-linear—a starter can't realistically scale past ~40–42 minutes even with extra rest or playoff intensity, whereas bench players fluctuate much more sharply depending on vacated teammate minutes and roster rank.

### Visualization 1: Model Comparison
![Model Comparison](../figures/model_comparison.png)

- **What it shows:** This horizontal bar chart ranks all five ML models (dark blue) against our three simple baselines (light blue) by test MAE on the 2024–25 season. It confirms that combining multiple rolling windows with game and roster context beats relying on any single historical average, and that both HistGradientBoosting models outperform Random Forest and linear models.
- **Why we chose this chart:** A horizontal bar chart makes it easy to read long model names and immediately compare their exact errors side-by-side in sorted order. We plotted MAE instead of RMSE or $R^2$ because "minutes off" is intuitive to interpret.
- **How it could be misleading:** Because MAE averages errors across all 27,218 test games, this chart hides where the model makes mistakes—it doesn't show whether the 4.51-minute error comes from small misses on every player or huge 20-minute misses during blowouts and in-game injuries.

### Visualization 2: Predicted vs. Actual Minutes
![Predicted vs Actual](../figures/predicted_vs_actual.png)

- **What it shows:** This hexbin density plot compares our HistGradientBoosting (Default) predictions against actual minutes played across the 2024–25 test set, with the red dashed line representing a perfect prediction ($y = x$). The densest cluster follows the diagonal closely from roughly 15 to 35 minutes, showing the model is well-calibrated for normal rotation players and starters.
- **Why we chose this chart:** Plotting ~27,000 individual points on a standard scatter plot turns into an unreadable solid blob. A log-scaled hexbin plot preserves the overall trend while clearly highlighting where the bulk of the data sits.
- **How it could be misleading:** Two subtle failure modes show up in the lighter edges of the plot: first, the model rarely predicts above ~38 minutes or below ~3 minutes because it regresses toward the mean when uncertain; second, there is a visible cloud of points in the upper-left where the model predicted 20–35 minutes but the player actually played under 10 (usually due to an unexpected in-game injury, ejection, or early foul trouble that no pre-game stats can foresee).

### Visualization 3: Feature Importance
![Feature Importance](../figures/feature_importance.png)

- **What it shows:** This permutation importance chart measures how much test MAE increases (in minutes) when each feature is randomly shuffled. It directly addresses our secondary project goal: `TEAM_MIN_RANK` and `MIN_LAST10` are the most influential predictors, followed closely by `SEASON_AVG_SO_FAR`, `VACATED_MIN`, and `MIN_LAST1`. Contextual features like `PTS_LAST5`, `GAMES_MISSED`, and `IS_PLAYOFF` provide smaller but real refinements, while `IS_HOME` and `BACK_TO_BACK` have minimal standalone impact once recent minutes and rest days are already known.
- **Why we chose this chart:** Permutation importance on the held-out test set is more reliable than default tree split counts because it directly measures real-world predictive impact in minutes of MAE.
- **How it could be misleading:** Because our minute-history and roster features (`MIN_LAST1`, `MIN_LAST5`, `MIN_LAST10`, `SEASON_AVG_SO_FAR`, `TEAM_MIN_RANK`) are heavily correlated, permutation importance splits credit among them—shuffling one still leaves the others intact, which slightly understates how dominant recent workload really is. Similarly, `BACK_TO_BACK` looks near zero mostly because `REST_DAYS == 1` already encodes the exact same information.

---

## Deeper Breakdown: Regular Season vs. Playoffs & Player Roles

To tie back to our proposal goals, we also split our best model's test errors by season type and player role:

### Regular Season vs. Playoffs (2024–25)
- **Regular Season ($n = 25,425$):** Baseline Last-5 MAE = `5.087` min → HistGradientBoosting (Default) MAE = **`4.503` min** (improvement of `0.584` min)
- **Playoffs ($n = 1,793$):** Baseline Last-5 MAE = `5.444` min → HistGradientBoosting (Default) MAE = **`4.615` min** (improvement of `0.829` min)

This is one of our most interesting findings: the simple Last-5 baseline gets noticeably worse in the playoffs (jumping from 5.09 to 5.44 MAE) because coaches abruptly tighten rotations once the postseason starts, making regular-season trailing averages stale. By contrast, our model uses the `IS_PLAYOFF` indicator and interactions with player role and roster rank to keep error low in the playoffs (`4.62` MAE), cutting error by over **0.8 minutes per player** compared to the baseline.

### Error by Player Role (2024–25)
- **Starter (28+ min avg, $n = 8,470$):** Last-5 MAE = `4.261` | LinReg = `4.069` | HistGradientBoosting (Default) = **`3.916`**
- **Rotation (15–28 min avg, $n = 12,242$):** Last-5 MAE = `5.260` | LinReg = `4.768` | HistGradientBoosting (Default) = **`4.691`**
- **Bench (<15 min avg, $n = 6,506$):** Last-5 MAE = `5.933` | LinReg = `5.057` | HistGradientBoosting (Default) = **`4.943`**

Our model beats both the baseline and Linear Regression across every tier, and it clearly shows that starters are much easier to predict (`3.92` MAE) than bench players (`4.94` MAE). Bench minutes are heavily driven by unpredictable in-game factors—garbage time in blowouts, matchup adjustments, or whether a teammate gets hurt mid-game—which naturally creates a higher error floor.

### Visualization 4: Regular Season vs. Playoff Model Performance
![Playoff vs Regular MAE](../figures/playoff_vs_regular_mae.png)

- **What it shows:** This grouped bar chart compares the Mean Absolute Error (MAE) of our HistGradientBoosting (Default) model against the last-five-game average baseline during the regular season and playoffs. Our model outperforms the baseline in both categories, with a particularly noticeable improvement during the playoffs. While the baseline's error increases from 5.09 to 5.44 minutes in playoff games, our model maintains an error of approximately 4.62 minutes. This suggests that incorporating additional features beyond recent playing time helps our model adapt to changes in player rotations during the postseason.
- **Why we chose this chart:** We chose a grouped bar chart because it allows us to directly compare two prediction methods across two different game categories. By placing the bars side by side, we can easily identify which model performs better and how much its accuracy changes between the regular season and playoffs.
- **How it could be misleading:** Our dataset contains significantly more regular-season games than playoff games, so the playoff results are based on a smaller sample. Additionally, MAE only measures average prediction error and does not reveal individual games where the model makes unusually large mistakes.

### Visualization 5: Model Performance by Player Role
![Role Error Heatmap](../figures/role_error_heatmap.png)

We chose a heatmap because it clearly answers "Which types of NBA players are the hardest to predict, regardless of the model used?"

- **What the visualization shows:** The heatmap compares three prediction methods across starters, rotation players, and bench players. The results show that: Starters are easiest to predict, with the HistGradientBoosting model achieving **3.92 minutes MAE**. Rotation players are somewhat difficult, with **4.69 minutes MAE**. Bench players are the hardest to predict, with **4.94 minutes MAE**. The HistGradientBoosting model performs best across all three groups, but bench players remain the most challenging.
- **Why we chose a heatmap:** Unlike a bar chart, a heatmap uses color intensity to show differences in prediction errors across multiple categories simultaneously. This makes it easier to recognize patterns. For example, the entire bench-player row has higher errors, regardless of which prediction method is used. It also allows us to compare both player roles and prediction methods in one visualization without overcrowding the chart.