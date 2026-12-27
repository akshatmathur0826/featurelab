"""Convert dunnhumby "The Complete Journey" CSVs into the tables featurelab reads.

The dataset numbers days (1-711) instead of giving dates, so day 1 is mapped to
2020-01-01. The calendar dates are made up; only the gaps between them are real.

Usage:
  python scripts/prepare_dunnhumby.py      # reads projects/dunnhumby/data/raw/, writes projects/dunnhumby/data/
"""

from pathlib import Path

import pandas as pd

RAW = Path("projects/dunnhumby/data/raw")
OUT = Path("projects/dunnhumby/data")
DAY_ONE = pd.Timestamp("2020-01-01")


def to_date(day):
    return DAY_ONE + pd.to_timedelta(day - 1, unit="D")


def main():
    tx = pd.read_csv(RAW / "transaction_data.csv")
    tx.columns = tx.columns.str.lower()
    tx["date"] = to_date(tx["day"])
    tx = tx.drop(columns=["day", "week_no"])  # replaced by date
    tx.to_parquet(OUT / "transactions.parquet", index=False)

    households = pd.read_csv(RAW / "hh_demographic.csv")
    households.columns = households.columns.str.lower()
    households.to_parquet(OUT / "households.parquet", index=False)

    products = pd.read_csv(RAW / "product.csv")
    products.columns = products.columns.str.lower()
    products.to_parquet(OUT / "products.parquet", index=False)

    # Which households were targeted by which campaign, dated by the campaign's start.
    campaigns = pd.read_csv(RAW / "campaign_table.csv").merge(pd.read_csv(RAW / "campaign_desc.csv"), on=["CAMPAIGN", "DESCRIPTION"])
    campaigns.columns = campaigns.columns.str.lower()
    campaigns = campaigns.rename(columns={"description": "campaign_type"})
    campaigns["start_date"] = to_date(campaigns["start_day"])
    campaigns["end_date"] = to_date(campaigns["end_day"])
    campaigns = campaigns.drop(columns=["start_day", "end_day"])
    campaigns.to_parquet(OUT / "campaigns.parquet", index=False)

    redemptions = pd.read_csv(RAW / "coupon_redempt.csv")
    redemptions.columns = redemptions.columns.str.lower()
    redemptions["date"] = to_date(redemptions["day"])
    redemptions = redemptions.drop(columns=["day"])
    redemptions.to_parquet(OUT / "coupon_redemptions.parquet", index=False)

    for name, df in [("transactions", tx), ("households", households), ("products", products),
                     ("campaigns", campaigns), ("coupon_redemptions", redemptions)]:
        print(f"{name:20s} {len(df):>10,} rows  {', '.join(df.columns)}")


if __name__ == "__main__":
    main()
