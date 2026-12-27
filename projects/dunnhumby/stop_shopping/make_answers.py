"""Builds the answer sheet: each month, which recently active households make no purchase in the next 60 days?"""

import pandas as pd


def make_answers(tables, first_month="2020-06-01", last_month="2021-10-01", horizon_days=60, active_within_days=90):
    visits = tables["transactions"][["household_key", "date"]].drop_duplicates()
    horizon, lookback = pd.Timedelta(days=horizon_days), pd.Timedelta(days=active_within_days)
    months = []
    for as_of in pd.date_range(first_month, last_month, freq="MS"):
        recent = visits[(visits["date"] < as_of) & (visits["date"] >= as_of - lookback)]["household_key"].unique()
        came_back = visits[(visits["date"] >= as_of) & (visits["date"] < as_of + horizon)]["household_key"]
        month = pd.DataFrame({"household_key": recent, "as_of": as_of, "known_at": as_of + horizon})
        month["stopped"] = (~month["household_key"].isin(came_back)).astype(int)
        months.append(month)
    return pd.concat(months, ignore_index=True)
