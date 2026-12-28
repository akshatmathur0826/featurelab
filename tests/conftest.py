import itertools
import shutil
from pathlib import Path

import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
DUNNHUMBY = ROOT / "projects" / "dunnhumby"
QUESTIONS = ROOT / "tests" / "questions"  # two questions written by hand, for the tests only
_copies = itertools.count()


@pytest.fixture(scope="session")
def small_dunnhumby(tmp_path_factory) -> Path:
    """The dunnhumby tables cut to 400 households, so tests run fast."""
    if not (DUNNHUMBY / "data" / "transactions.parquet").exists():
        pytest.skip("dunnhumby data not prepared: run python scripts/prepare_dunnhumby.py")
    root = tmp_path_factory.mktemp("dunnhumby")
    (root / "data").mkdir()
    keep = None
    for name in ("transactions", "campaigns", "coupon_redemptions", "households", "products"):
        df = pd.read_parquet(DUNNHUMBY / "data" / f"{name}.parquet")
        if "household_key" in df.columns:
            keep = keep if keep is not None else sorted(df["household_key"].unique())[:400]
            df = df[df["household_key"].isin(keep)]
        df.to_parquet(root / "data" / f"{name}.parquet")
    return root


@pytest.fixture
def question(small_dunnhumby):
    """A fresh copy of one dunnhumby question next to the small tables; `edit` changes its brief."""
    def copy(name, edit=None):
        folder = small_dunnhumby / f"{name}_{next(_copies)}"
        shutil.copytree(QUESTIONS / name, folder)
        brief = yaml.safe_load((folder / "brief.yaml").read_text())
        if edit:
            edit(brief)
        (folder / "brief.yaml").write_text(yaml.safe_dump(brief, sort_keys=False))
        return folder
    return copy

