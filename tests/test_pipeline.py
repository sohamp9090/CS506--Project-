import os
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error


def test_shift_prevents_leakage():
    """Ensure rolling 5-game average only uses strictly prior games."""
    df = pd.DataFrame({
        "PLAYER_ID": [1] * 6,
        "MIN": [10.0, 20.0, 30.0, 40.0, 50.0, 0.0],
    })
    shifted_avg = df.groupby("PLAYER_ID")["MIN"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=3).mean()
    )
    # Row index 5 (actual MIN = 0.0) should average rows 0..4 = 30.0, never seeing row 5
    assert shifted_avg.iloc[5] == 30.0
    assert pd.isna(shifted_avg.iloc[0])


def test_vacated_minutes_calculation():
    """Ensure vacated minutes is clipped at 0 and reflects missing roster minutes."""
    roster_sum = pd.Series([200.0, 255.0, 180.0])
    vacated = (240.0 - roster_sum).clip(lower=0)
    assert list(vacated) == [40.0, 0.0, 60.0]


def test_model_beats_naive_baseline():
    """Ensure HistGradientBoosting trains cleanly and beats predicting the mean."""
    rng = np.random.default_rng(42)
    X = pd.DataFrame({
        "MIN_LAST5": rng.uniform(5, 38, size=200),
        "VACATED_MIN": rng.uniform(0, 60, size=200),
        "IS_PLAYOFF": rng.integers(0, 2, size=200),
    })
    y = (0.85 * X["MIN_LAST5"] + 0.05 * X["VACATED_MIN"] + rng.normal(0, 2, size=200)).clip(1, 48)

    model = HistGradientBoostingRegressor(random_state=42)
    model.fit(X.iloc[:150], y.iloc[:150])
    preds = model.predict(X.iloc[150:])

    model_mae = mean_absolute_error(y.iloc[150:], preds)
    mean_baseline_mae = mean_absolute_error(y.iloc[150:], np.full(50, y.iloc[:150].mean()))
    assert model_mae < mean_baseline_mae


def test_required_scripts_exist():
    """Verify all core pipeline scripts are present in src/."""
    for script in ["src/collect.py", "src/process.py", "src/visualize.py", "src/train.py"]:
        assert os.path.exists(script), f"Missing {script}"