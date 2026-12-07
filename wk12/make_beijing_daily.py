"""
Week 12 -- builds data/beijing_daily.csv from the hourly Beijing PM2.5 readings (UCI), one row per day, as in
notebook 13. Task: every day, predict whether ANY of the next 7 days will be unhealthy (daily mean PM2.5 > 150).

Every feature answers "at the moment of the prediction (the end of day t), could I have known this?" with yes:
  - the day's own weather and PM2.5 (the mean of its hourly readings; < 18 readings -> missing, a real gap left to
    the pipeline's imputer, never filled here from the future),
  - pm25_past7: the mean PM2.5 of the 7 days BEFORE t (shift(1) first, never a centred window),
  - month: the calendar.
The label looks 7 days ahead, so the last 7 days have no complete label yet and are dropped.

`leak=` builds the two leaky variants the experiments measure (never used by the pipeline itself):
  "interpolate" fills the PM2.5 gaps with interpolate() (uses the next reading), and "centred" replaces pm25_past7 by a
  centred 7-day window (3 days of the future).

    python wk12/make_beijing_daily.py          # writes data/beijing_daily.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HORIZON, THRESHOLD = 7, 150


def build_daily(hourly_path, leak: str = None) -> pd.DataFrame:
    hourly = pd.read_csv(hourly_path)
    hourly["date"] = pd.to_datetime(hourly[["year", "month", "day"]])
    by_day = hourly.groupby("date")
    df = by_day.agg(pm25=("pm2.5", "mean"), dewp=("DEWP", "mean"), temp=("TEMP", "mean"), pres=("PRES", "mean"),
                    wind=("Iws", "mean"), rain=("Ir", "sum"), wind_dir=("cbwd", lambda s: s.mode().iat[0]))
    df.loc[by_day["pm2.5"].count() < 18, "pm25"] = np.nan

    # the label: is any of the next HORIZON days above the threshold? (uses the real readings, gaps included)
    next_days = pd.concat([df["pm25"].shift(-k) for k in range(1, HORIZON + 1)], axis=1)
    label = (next_days.max(axis=1) > THRESHOLD).astype(int)

    if leak == "interpolate":
        df["pm25"] = df["pm25"].interpolate()                                 # uses the NEXT reading: a leak
    if leak == "centred":
        df["pm25_past7"] = df["pm25"].rolling(7, center=True, min_periods=1).mean()   # 3 future days: a leak
    else:
        df["pm25_past7"] = df["pm25"].shift(1).rolling(7, min_periods=1).mean()      # the 7 days before t
    df["month"] = df.index.month
    df["unhealthy_next_7d"] = label
    df = df.iloc[:-HORIZON]                                                    # no full future yet

    df.insert(0, "date", df.index.strftime("%Y-%m-%d"))
    df.insert(0, "id", df["date"])
    return df.reset_index(drop=True)


if __name__ == "__main__":
    out = build_daily(ROOT / "data" / "beijing_pm25_hourly.csv")
    out.to_csv(ROOT / "data" / "beijing_daily.csv", index=False)
    print(f"{len(out)} days, {out['pm25'].isna().sum()} with missing PM2.5, positive rate "
          f"{out['unhealthy_next_7d'].mean():.2f} -> data/beijing_daily.csv")
    sys.exit(0)
