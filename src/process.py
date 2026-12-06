import numpy as np
import pandas as pd

# 1. Load raw data
df = pd.read_csv("data/raw/player_games.csv")

# 2. Data Cleaning
df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
df["MIN"] = pd.to_numeric(df["MIN"], errors="coerce")
df = df.dropna(subset=["MIN"])
df = df[df["MIN"] > 0]  # drop DNPs (zero-minute games)

df["IS_HOME"] = df["MATCHUP"].str.contains("vs.", regex=False).astype(int)
df["IS_PLAYOFF"] = (df["SEASON_TYPE"] == "Playoffs").astype(int)

# Assign each team a sequential game number per season (for tracking games missed)
team_games = (
    df[["TEAM_ID", "SEASON", "GAME_ID", "GAME_DATE"]]
    .drop_duplicates()
    .sort_values(["TEAM_ID", "SEASON", "GAME_DATE", "GAME_ID"])
)
team_games["TEAM_GAME_NUM"] = team_games.groupby(["TEAM_ID", "SEASON"]).cumcount() + 1
df = df.merge(
    team_games[["TEAM_ID", "SEASON", "GAME_ID", "TEAM_GAME_NUM"]],
    on=["TEAM_ID", "SEASON", "GAME_ID"],
    how="left",
)

df = df.sort_values(["PLAYER_ID", "GAME_DATE", "GAME_ID"]).reset_index(drop=True)

# 3. Leakage-Free Player Features (strictly shifted by 1 game)
g = df.groupby("PLAYER_ID")
df["MIN_LAST1"] = g["MIN"].shift(1)
df["MIN_LAST5"] = g["MIN"].transform(lambda s: s.shift(1).rolling(5, min_periods=3).mean())
df["MIN_LAST10"] = g["MIN"].transform(lambda s: s.shift(1).rolling(10, min_periods=3).mean())
df["MIN_STD5"] = g["MIN"].transform(lambda s: s.shift(1).rolling(5, min_periods=3).std())

df["PTS_LAST5"] = g["PTS"].transform(lambda s: s.shift(1).rolling(5, min_periods=3).mean())
df["PF_LAST5"] = g["PF"].transform(lambda s: s.shift(1).rolling(5, min_periods=3).mean())
df["PM_LAST5"] = g["PLUS_MINUS"].transform(lambda s: s.shift(1).rolling(5, min_periods=3).mean())

df["REST_DAYS"] = g["GAME_DATE"].diff().dt.days.clip(upper=7)
df["BACK_TO_BACK"] = (df["REST_DAYS"] == 1).astype(int)

gs = df.groupby(["PLAYER_ID", "SEASON"])
df["SEASON_AVG_SO_FAR"] = gs["MIN"].transform(lambda s: s.shift(1).expanding().mean())
df["GAMES_MISSED"] = (gs["TEAM_GAME_NUM"].diff() - 1).fillna(0).clip(lower=0, upper=20)

# 4. Teammate & Roster Context Features (pre-game)
# Sum of active teammates' recent 10-game averages vs. 240 total game minutes
df["ROSTER_MIN_SUM"] = df.groupby(["TEAM_ID", "GAME_ID"])["MIN_LAST10"].transform("sum")
df["VACATED_MIN"] = (240.0 - df["ROSTER_MIN_SUM"]).clip(lower=0)
df["TEAM_MIN_RANK"] = df.groupby(["TEAM_ID", "GAME_ID"])["MIN_LAST5"].rank(
    ascending=False, method="min"
)

# 5. Drop early-season rows without enough rolling history and save
REQUIRED_COLS = [
    "MIN", "MIN_LAST1", "MIN_LAST5", "MIN_LAST10", "MIN_STD5",
    "SEASON_AVG_SO_FAR", "PTS_LAST5", "PF_LAST5", "PM_LAST5",
    "REST_DAYS", "BACK_TO_BACK", "IS_HOME", "IS_PLAYOFF",
    "GAMES_MISSED", "VACATED_MIN", "TEAM_MIN_RANK",
]
df = df.dropna(subset=REQUIRED_COLS).reset_index(drop=True)
df.to_csv("data/processed/model_data.csv", index=False)
print("Saved processed data:", df.shape)