"""Builds the answer sheet: for each campaign, which targeted households redeem one of its coupons?"""

import pandas as pd


def make_answers(tables):
    targeted = tables["campaigns"].rename(columns={"start_date": "as_of", "end_date": "known_at"})
    redeemed = tables["coupon_redemptions"][["household_key", "campaign"]].drop_duplicates().assign(redeemed=1)
    answers = targeted.merge(redeemed, on=["household_key", "campaign"], how="left")
    answers["redeemed"] = answers["redeemed"].fillna(0).astype(int)
    return answers[["household_key", "campaign", "campaign_type", "as_of", "known_at", "redeemed"]]
