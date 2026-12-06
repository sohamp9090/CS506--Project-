import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)
df = pd.read_csv("data/processed/model_data.csv")

# Helper: assign player role based on their rolling 10-game average
def assign_role(m):
    if m < 15:
        return "Bench (<15)"
    elif m < 28:
        return "Rotation (15-28)"
    return "Starter (28+)"

df["ROLE"] = df["MIN_LAST10"].apply(assign_role)
df["MIN_DIFF"] = df["MIN"] - df["MIN_LAST10"]

# 1. Distribution of Minutes Played (Histogram)
plt.figure(figsize=(8, 4.5))
plt.hist(df["MIN"], bins=48, color="#2171b5", edgecolor="white", linewidth=0.5)
plt.xlabel("Minutes Played")
plt.ylabel("Number of Player-Games")
plt.title(f"Distribution of NBA Minutes Played (2022–25, n={len(df):,})")
plt.tight_layout()
plt.savefig("figures/minutes_distribution.png", dpi=150)
plt.close()

# 2. Today's Minutes vs. Last-5 Average (Log-Scaled Hexbin)
r_val = df["MIN"].corr(df["MIN_LAST5"])
plt.figure(figsize=(6.5, 6))
plt.hexbin(df["MIN_LAST5"], df["MIN"], gridsize=40, cmap="Blues", bins="log", mincnt=1)
plt.plot([0, 50], [0, 50], "r--", linewidth=1.5, label="Perfect Prediction (y = x)")
plt.xlabel("Average Minutes, Previous 5 Games")
plt.ylabel("Actual Minutes Played")
plt.title(f"Today's Minutes vs. Last-5 Average (r = {r_val:.3f})")
plt.colorbar(label="Log10(Player-Games)")
plt.legend()
plt.tight_layout()
plt.savefig("figures/last5_vs_actual.png", dpi=150)
plt.close()

# 3. Regular Season vs. Playoffs Average Minutes (Players with 8+ games in both)
cnt = df.groupby(["PLAYER_ID", "IS_PLAYOFF"])["MIN"].count().unstack().fillna(0)
keep = cnt[(cnt[0] >= 8) & (cnt[1] >= 8)].index
avg = df[df["PLAYER_ID"].isin(keep)].groupby(["PLAYER_ID", "IS_PLAYOFF"])["MIN"].mean().unstack()
playoff_diff = (avg[1] - avg[0]).mean()

plt.figure(figsize=(6.5, 6))
plt.scatter(avg[0], avg[1], alpha=0.65, color="#2171b5", edgecolors="white", linewidth=0.5)
plt.plot([0, 44], [0, 44], "r--", linewidth=1.5, label="No Change (y = x)")
plt.xlabel("Regular Season Avg Minutes")
plt.ylabel("Playoff Avg Minutes")
plt.title(f"Regular Season vs. Playoff Minutes (n={len(avg)} players)")
plt.legend()
plt.tight_layout()
plt.savefig("figures/regular_vs_playoff.png", dpi=150)
plt.close()

# 4. Impact of Returning from Missed Games by Player Role
bins_miss = [-1, 0, 1, 3, 9, 25]
labels_miss = ["Played Last", "Missed 1", "Missed 2-3", "Missed 4-9", "Missed 10+"]
df["MISS_BUCKET"] = pd.cut(df["GAMES_MISSED"], bins=bins_miss, labels=labels_miss)

roles = ["Starter (28+)", "Rotation (15-28)", "Bench (<15)"]
colors = ["#2171b5", "#fd8d3c", "#31a354"]

pivot_miss = df.groupby(["MISS_BUCKET", "ROLE"], observed=False)["MIN_DIFF"].mean().unstack()
x = np.arange(len(labels_miss))
width = 0.25

plt.figure(figsize=(9, 5))
for i, role in enumerate(roles):
    plt.bar(x + (i - 1) * width, pivot_miss[role], width, label=role, color=colors[i])
plt.axhline(0, color="black", linewidth=0.8)
plt.xticks(x, labels_miss)
plt.xlabel("Team Games Missed Immediately Before")
plt.ylabel("Minutes Today minus Own Last-10 Avg")
plt.title("First Game Back After Missing Games (Minute Restriction Effect)")
plt.legend()
plt.tight_layout()
plt.savefig("figures/absence_impact.png", dpi=150)
plt.close()

# 5. Impact of Vacated Teammate Minutes by Player Role
bins_vac = [-1, 10, 30, 50, 70, 300]
labels_vac = ["0-10", "10-30", "30-50", "50-70", "70+"]
df["VAC_BUCKET"] = pd.cut(df["VACATED_MIN"], bins=bins_vac, labels=labels_vac)

pivot_vac = df.groupby(["VAC_BUCKET", "ROLE"], observed=False)["MIN_DIFF"].mean().unstack()
x = np.arange(len(labels_vac))

plt.figure(figsize=(9, 5))
for i, role in enumerate(roles):
    plt.bar(x + (i - 1) * width, pivot_vac[role], width, label=role, color=colors[i])
plt.axhline(0, color="black", linewidth=0.8)
plt.xticks(x, labels_vac)
plt.xlabel("Vacated Teammate Minutes (240 minus Active Roster Last-10 Sum)")
plt.ylabel("Minutes Today minus Own Last-10 Avg")
plt.title("More Minutes When Teammates Are Out (Vacated Minutes Effect)")
plt.legend()
plt.tight_layout()
plt.savefig("figures/vacated_minutes_impact.png", dpi=150)
plt.close()

print(f"Pearson r (Last-5 vs Actual): {r_val:.3f}")
print(f"Playoff minus regular season mean ({len(avg)} players): {playoff_diff:+.2f} min")
print("Saved 5 EDA plots to figures/")

# 6. Lag Correlation Decay (How far back do minutes stay predictive?)
df_sorted = df.sort_values(["PLAYER_ID", "GAME_DATE"]).copy()
lags = list(range(1, 21))
lag_corrs = [
    df_sorted["MIN"].corr(df_sorted.groupby("PLAYER_ID")["MIN"].shift(k))
    for k in lags
]

plt.figure(figsize=(8, 4.5))
plt.plot(lags, lag_corrs, marker="o", color="#2171b5", linewidth=2)
for k in [1, 10, 20]:
    plt.text(k, lag_corrs[k - 1] + 0.02, f"{lag_corrs[k - 1]:.2f}", ha="center", fontsize=9)
plt.xlabel("Lag k (Previous Appearances)")
plt.ylabel("Pearson Correlation with Today's Minutes")
plt.title("How Far Back Do Minutes Stay Predictive? (Lag 1 to 20)")
plt.ylim(0, 1.0)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("figures/lag_correlation.png", dpi=150)
plt.close()

# 7. Minutes by Days Since Last Game (Rest Days Impact by Role)
df["REST_BUCKET"] = pd.cut(
    df["REST_DAYS"],
    bins=[0, 1, 2, 3, 10],
    labels=["1 day (B2B)", "2 days", "3 days", "4+ days"],
)
pivot_rest = df.groupby(["REST_BUCKET", "ROLE"], observed=False)["MIN_DIFF"].mean().unstack()
x_rest = np.arange(len(pivot_rest))

plt.figure(figsize=(8.5, 5))
for i, role in enumerate(roles):
    plt.bar(x_rest + (i - 1) * width, pivot_rest[role], width, label=role, color=colors[i])
plt.axhline(0, color="black", linewidth=0.8)
plt.xticks(x_rest, pivot_rest.index)
plt.xlabel("Days Since Player's Last Appearance")
plt.ylabel("Minutes Today minus Own Last-10 Avg")
plt.title("Minutes by Days Since Last Game (Rest & Conditioning Effect)")
plt.legend()
plt.tight_layout()
plt.savefig("figures/rest_days_impact.png", dpi=150)
plt.close()

# 8. Lopsided Matchups & Minutes (Recent Margin Buckets by Role)
df["ABS_PM_BUCKET"] = pd.cut(
    df["PM_LAST5"].abs(),
    bins=[-1, 3, 6, 10, 100],
    labels=["0-3 pts", "3-6 pts", "6-10 pts", "10+ pts"],
)
pivot_pm = df.groupby(["ABS_PM_BUCKET", "ROLE"], observed=False)["MIN_DIFF"].mean().unstack()
x_pm = np.arange(len(pivot_pm))

plt.figure(figsize=(8.5, 5))
for i, role in enumerate(roles):
    plt.bar(x_pm + (i - 1) * width, pivot_pm[role], width, label=role, color=colors[i])
plt.axhline(0, color="black", linewidth=0.8)
plt.xticks(x_pm, pivot_pm.index)
plt.xlabel("Absolute 5-Game Avg Plus-Minus Bucket")
plt.ylabel("Minutes Today minus Own Last-10 Avg")
plt.title("Lopsided Matchups and Minutes by Player Role")
plt.legend()
plt.tight_layout()
plt.savefig("figures/lopsided_matchups.png", dpi=150)
plt.close()

# 9. Extreme Workload Trends Across Seasons (36+ Min vs. <10 Min)
season_order = sorted(df["SEASON"].unique())
pct_36 = [(df[df["SEASON"] == s]["MIN"] >= 36).mean() * 100 for s in season_order]
pct_10 = [(df[df["SEASON"] == s]["MIN"] < 10).mean() * 100 for s in season_order]

plt.figure(figsize=(8, 4.5))
plt.plot(season_order, pct_36, marker="o", color="#2171b5", linewidth=2, label="36+ Minutes")
plt.plot(season_order, pct_10, marker="o", color="#fd8d3c", linewidth=2, label="Under 10 Minutes")
for i, s in enumerate(season_order):
    plt.text(i, pct_36[i] + 0.5, f"{pct_36[i]:.1f}%", ha="center", fontsize=9)
    plt.text(i, pct_10[i] + 0.5, f"{pct_10[i]:.1f}%", ha="center", fontsize=9)
plt.ylabel("Share of Player-Games (%)")
plt.title("Extreme Workload Trends Across Seasons (2022–25)")
plt.ylim(0, max(max(pct_36), max(pct_10)) + 4)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("figures/workload_trends.png", dpi=150)
plt.close()

# 10. Home vs. Away Average Minutes by Role
pivot_home = df.groupby(["ROLE", "IS_HOME"])["MIN"].mean().unstack().loc[roles]
x_h = np.arange(len(roles))

plt.figure(figsize=(7.5, 4.8))
plt.bar(x_h - 0.18, pivot_home[0], 0.35, label="Away", color="#9ecae1")
plt.bar(x_h + 0.18, pivot_home[1], 0.35, label="Home", color="#2171b5")
plt.xticks(x_h, roles)
plt.ylabel("Average Minutes Played")
plt.title("Home vs. Away Average Minutes by Player Role")
plt.legend()
plt.tight_layout()
plt.savefig("figures/home_vs_away_role.png", dpi=150)
plt.close()

# 11. Recent Scoring (Last-5 PPG) vs. Actual Minutes (Hexbin)
r_pts = df["PTS_LAST5"].corr(df["MIN"])
plt.figure(figsize=(6.5, 6))
plt.hexbin(df["PTS_LAST5"], df["MIN"], gridsize=40, cmap="Blues", bins="log", mincnt=1)
plt.xlabel("Average Points, Previous 5 Games")
plt.ylabel("Actual Minutes Played")
plt.title(f"Recent Scoring vs. Minutes Played (r = {r_pts:.3f})")
plt.colorbar(label="Log10(Player-Games)")
plt.tight_layout()
plt.savefig("figures/scoring_vs_minutes.png", dpi=150)
plt.close()

print("Saved 6 additional EDA plots (11 EDA plots total in figures/)")