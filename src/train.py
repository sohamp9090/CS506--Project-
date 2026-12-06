import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

os.makedirs("figures", exist_ok=True)

# 1. Load processed data (all features already engineered leakage-free in process.py)
df = pd.read_csv("data/processed/model_data.csv")

FEATURES = [
    "MIN_LAST1",
    "MIN_LAST5",
    "MIN_LAST10",
    "MIN_STD5",
    "SEASON_AVG_SO_FAR",
    "PTS_LAST5",
    "PF_LAST5",
    "PM_LAST5",
    "REST_DAYS",
    "BACK_TO_BACK",
    "IS_HOME",
    "IS_PLAYOFF",
    "GAMES_MISSED",
    "VACATED_MIN",
    "TEAM_MIN_RANK",
]
TARGET = "MIN"

# 2. Chronological Train / Test Split (no future leakage)
train_df = df[df["SEASON"].isin(["2022-23", "2023-24"])].copy()
test_df = df[df["SEASON"] == "2024-25"].copy()

X_train, y_train = train_df[FEATURES], train_df[TARGET]
X_test, y_test = test_df[FEATURES], test_df[TARGET]

print(f"Train rows (2022-23 & 2023-24): {len(train_df):,}")
print(f"Test rows  (2024-25):           {len(test_df):,}\n")


def eval_preds(name, y_true, y_pred):
    return {
        "Model": name,
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": root_mean_squared_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
    }


results = []

# 3. Simple Baselines
results.append(eval_preds("Baseline: Last Game", y_test, test_df["MIN_LAST1"]))
results.append(eval_preds("Baseline: Season Avg", y_test, test_df["SEASON_AVG_SO_FAR"]))
results.append(eval_preds("Baseline: Last-5 Avg", y_test, test_df["MIN_LAST5"]))

# 4. Machine Learning Models
models = {
    "Linear Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression()),
    ]),
    "Ridge Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", RidgeCV(alphas=[0.1, 1.0, 10.0, 100.0])),
    ]),
    "Random Forest": RandomForestRegressor(
        n_estimators=100, max_depth=12, min_samples_leaf=10, n_jobs=-1, random_state=42
    ),
    "HistGradientBoosting (Default)": HistGradientBoostingRegressor(
        random_state=42
    ),
    "HistGradientBoosting (Tuned)": HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.05,
        max_depth=6,
        min_samples_leaf=30,
        l2_regularization=1.0,
        random_state=42,
    ),
}

preds = {}
fitted = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    p = model.predict(X_test)
    preds[name] = p
    fitted[name] = model
    results.append(eval_preds(name, y_test, p))

res_df = pd.DataFrame(results).sort_values("MAE").reset_index(drop=True)
print("=== OVERALL TEST RESULTS (2024-25) ===")
print(res_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

best_name = res_df.iloc[0]["Model"]
best_pred = preds[best_name]
test_df["PRED"] = best_pred

# 5. Regular Season vs. Playoffs Breakdown
print(f"\n=== REGULAR SEASON VS. PLAYOFFS ({best_name}) ===")
season_stats = {}
for stype in ["Regular Season", "Playoffs"]:
    grp = test_df[test_df["SEASON_TYPE"] == stype]
    base_mae = mean_absolute_error(grp[TARGET], grp["MIN_LAST5"])
    mod_mae = mean_absolute_error(grp[TARGET], grp["PRED"])
    season_stats[stype] = (base_mae, mod_mae, len(grp))
    print(f"{stype:15s} (n={len(grp):5,}): Baseline Last-5 MAE = {base_mae:.3f} | {best_name} MAE = {mod_mae:.3f}")

# 6. Error by Player Role Breakdown
def assign_role(avg_min):
    if avg_min < 15:
        return "Bench (<15)"
    elif avg_min < 28:
        return "Rotation (15-28)"
    return "Starter (28+)"

test_df["ROLE"] = test_df["SEASON_AVG_SO_FAR"].apply(assign_role)
role_order = ["Starter (28+)", "Rotation (15-28)", "Bench (<15)"]
heatmap_data = []

print(f"\n=== ERROR BY PLAYER ROLE ({best_name}) ===")
for role in role_order:
    mask = test_df["ROLE"] == role
    grp = test_df[mask]
    base_mae = mean_absolute_error(grp[TARGET], grp["MIN_LAST5"])
    lr_mae = mean_absolute_error(grp[TARGET], preds["Linear Regression"][mask])
    mod_mae = mean_absolute_error(grp[TARGET], grp["PRED"])
    heatmap_data.append([base_mae, lr_mae, mod_mae])
    print(f"{role:18s} (n={len(grp):5,}): Last-5 MAE = {base_mae:.3f} | LinReg = {lr_mae:.3f} | Best = {mod_mae:.3f}")

# 7. Plot 1: Model Comparison (MAE)
plt.figure(figsize=(8.5, 5))
plot_df = res_df.sort_values("MAE", ascending=False)
colors = ["#9ecae1" if "Baseline" in m else "#2171b5" for m in plot_df["Model"]]
bars = plt.barh(plot_df["Model"], plot_df["MAE"], color=colors)
for bar in bars:
    w = bar.get_width()
    plt.text(w + 0.05, bar.get_y() + bar.get_height() / 2, f"{w:.2f}", va="center", fontsize=9)
plt.xlabel("Test MAE (minutes) — Lower is Better")
plt.title("Test Error by Model (2024–25 Season)")
plt.xlim(0, plot_df["MAE"].max() + 0.8)
plt.tight_layout()
plt.savefig("figures/model_comparison.png", dpi=150)
plt.close()

# 8. Plot 2: Predicted vs Actual (Hexbin)
plt.figure(figsize=(6.5, 6))
plt.hexbin(y_test, best_pred, gridsize=40, cmap="Blues", bins="log", mincnt=1)
plt.plot([0, 50], [0, 50], "r--", linewidth=1.5, label="Perfect Prediction (y = x)")
plt.xlabel("Actual Minutes Played")
plt.ylabel("Predicted Minutes Played")
plt.title(f"Predicted vs. Actual Minutes ({best_name})\nMAE = {res_df.iloc[0]['MAE']:.2f} min | R² = {res_df.iloc[0]['R2']:.3f}")
plt.colorbar(label="Log10(Player-Games)")
plt.legend()
plt.tight_layout()
plt.savefig("figures/predicted_vs_actual.png", dpi=150)
plt.close()

# 9. Plot 3: Feature Importance (Permutation Importance on Test Set)
perm = permutation_importance(
    fitted[best_name], X_test, y_test, n_repeats=5, scoring="neg_mean_absolute_error", random_state=42, n_jobs=-1
)
imp_df = pd.DataFrame({"Feature": FEATURES, "Importance": perm.importances_mean}).sort_values("Importance")

plt.figure(figsize=(8.5, 5.5))
plt.barh(imp_df["Feature"], imp_df["Importance"], color="#2171b5")
plt.xlabel("Increase in MAE (minutes) When Feature is Shuffled")
plt.title(f"Feature Importance ({best_name})")
plt.tight_layout()
plt.savefig("figures/feature_importance.png", dpi=150)
plt.close()

# 10. Plot 4: Regular Season vs. Playoffs MAE (Grouped Bar Chart)
categories = ["Regular Season", "Playoffs"]
base_vals = [season_stats[c][0] for c in categories]
mod_vals = [season_stats[c][1] for c in categories]
x = np.arange(len(categories))
width = 0.32

plt.figure(figsize=(7.5, 5))
b1 = plt.bar(x - width / 2, base_vals, width, label="Baseline: Last-5 Avg", color="#9ecae1")
b2 = plt.bar(x + width / 2, mod_vals, width, label=best_name, color="#2171b5")
for bars_grp in (b1, b2):
    for bar in bars_grp:
        h = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, h + 0.08, f"{h:.3f}", ha="center", va="bottom", fontsize=9)
plt.xticks(x, categories)
plt.ylabel("Mean Absolute Error (minutes) — Lower is Better")
plt.title("Model Performance: Regular Season vs. Playoffs (2024–25)")
plt.ylim(0, max(base_vals) + 1.0)
plt.legend()
plt.tight_layout()
plt.savefig("figures/playoff_vs_regular_mae.png", dpi=150)
plt.close()

# 11. Plot 5: Error by Player Role (Heatmap)
hm = np.array(heatmap_data)
col_labels = ["Last-5 Avg\nBaseline", "Linear\nRegression", best_name.replace(" ", "\n")]

plt.figure(figsize=(7.5, 4.8))
im = plt.imshow(hm, cmap="viridis", aspect="auto")
plt.colorbar(im, label="Test MAE (minutes) — Lower is Better")
plt.xticks(np.arange(len(col_labels)), col_labels)
plt.yticks(np.arange(len(role_order)), role_order)
for i in range(hm.shape[0]):
    for j in range(hm.shape[1]):
        text_color = "black" if hm[i, j] > (hm.min() + hm.max()) / 2 else "white"
        plt.text(j, i, f"{hm[i, j]:.3f}\nmin", ha="center", va="center", color=text_color, fontweight="bold")
plt.title("Test MAE by Player Role and Prediction Method (2024–25)")
plt.tight_layout()
plt.savefig("figures/role_error_heatmap.png", dpi=150)
plt.close()

print("\nSaved 5 modeling plots to figures/: model_comparison.png, predicted_vs_actual.png, feature_importance.png, playoff_vs_regular_mae.png, role_error_heatmap.png")

# 12. Plot 6: Error by Player Role (Grouped Bar Chart)
x_r = np.arange(len(role_order))
w_r = 0.25
plt.figure(figsize=(8.5, 5))
b_base = plt.bar(x_r - w_r, hm[:, 0], w_r, label="Baseline: Last-5 Avg", color="#9ecae1")
b_lr = plt.bar(x_r, hm[:, 1], w_r, label="Linear Regression", color="#fd8d3c")
b_best = plt.bar(x_r + w_r, hm[:, 2], w_r, label=best_name, color="#2171b5")
for grp_bars in (b_base, b_lr, b_best):
    for bar in grp_bars:
        h = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, h + 0.08, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5)
plt.xticks(x_r, role_order)
plt.ylabel("Test MAE (minutes) — Lower is Better")
plt.title("Test Error by Player Role Across Models (2024–25)")
plt.ylim(0, hm.max() + 1.0)
plt.legend()
plt.tight_layout()
plt.savefig("figures/role_error_bar.png", dpi=150)
plt.close()

# 13. Plot 7: Residual Error Distribution (Actual - Predicted)
residuals = y_test - best_pred
plt.figure(figsize=(8, 4.5))
plt.hist(residuals, bins=50, color="#2171b5", edgecolor="white", linewidth=0.4)
plt.axvline(0, color="red", linestyle="--", linewidth=1.5, label="Zero Error")
plt.xlabel("Prediction Error: Actual minus Predicted Minutes")
plt.ylabel("Number of Player-Games")
plt.title(f"Residual Error Distribution ({best_name}, Test n={len(residuals):,})")
plt.legend()
plt.tight_layout()
plt.savefig("figures/residual_distribution.png", dpi=150)
plt.close()

# 14. Plot 8: Single-Game Returning Starter Prediction Breakdown
returning = test_df[(test_df["GAMES_MISSED"] >= 8) & (test_df["SEASON_AVG_SO_FAR"] >= 25)].sort_values(["GAME_DATE", "PLAYER_ID"])
sample_row = returning.iloc[0] if len(returning) > 0 else test_df.iloc[0]
sample_X = pd.DataFrame([sample_row[FEATURES]])
base_medians = X_train.median()
sample_pred = fitted[best_name].predict(sample_X)[0]

# Measure each feature's local shift by comparing against replacing it with the training median
impacts = {}
for feat in FEATURES:
    cf = sample_X.copy()
    cf[feat] = base_medians[feat]
    impacts[feat] = sample_pred - fitted[best_name].predict(cf)[0]

imp_series = pd.Series(impacts).reindex(pd.Series(impacts).abs().sort_values(ascending=True).index).tail(10)
bar_colors = ["#d95f02" if v > 0 else "#2171b5" for v in imp_series.values]
p_name = sample_row["PLAYER_NAME"] if "PLAYER_NAME" in sample_row else f"Player {int(sample_row['PLAYER_ID'])}"
g_date = str(sample_row["GAME_DATE"])[:10]

plt.figure(figsize=(8.5, 5))
plt.barh(imp_series.index, imp_series.values, color=bar_colors)
plt.axvline(0, color="black", linewidth=0.8)
plt.xlabel("Local Impact on Predicted Minutes (vs. Median Feature Value)")
plt.title(
    f"{p_name} ({g_date}) — Returning After {int(sample_row['GAMES_MISSED'])} Missed Games\n"
    f"Predicted: {sample_pred:.1f} min | Actual: {sample_row['MIN']:.1f} min"
)
plt.tight_layout()
plt.savefig("figures/single_game_breakdown.png", dpi=150)
plt.close()

print("Saved 3 additional modeling plots (8 modeling plots + 11 EDA plots = 19 total in figures/)")