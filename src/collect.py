import time
import pandas as pd
from nba_api.stats.endpoints import leaguegamelog

SEASONS = ["2022-23", "2023-24", "2024-25"]
SEASON_TYPES = ["Regular Season", "Playoffs"]

frames = []
for season in SEASONS:
    for stype in SEASON_TYPES:
        print(f"Pulling {season} {stype}...")
        df = leaguegamelog.LeagueGameLog(
            season=season,
            season_type_all_star=stype,
            player_or_team_abbreviation="P",
            timeout=60,
        ).get_data_frames()[0]
        df["SEASON"] = season
        df["SEASON_TYPE"] = stype
        frames.append(df)
        time.sleep(2)

raw = pd.concat(frames, ignore_index=True)
raw.to_csv("data/raw/player_games.csv", index=False)
print("Saved", raw.shape)