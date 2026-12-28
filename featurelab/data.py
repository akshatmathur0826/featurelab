"""Load a project and check its answer sheet; save uploaded tables.

A project is a folder with brief.yaml and make_answers.py.
The answer sheet has one row per past case: the entity, `as_of` (the decision
moment), `known_at` (when the answer is known) and the target.
"""

import re
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import yaml
from sklearn.metrics import roc_auc_score


def load_brief(project):
    project = Path(project)
    brief = yaml.safe_load((project / "brief.yaml").read_text())
    brief["dir"] = project
    # The ID column (it links the tables) and hidden columns are never features, even if the brief lists them.
    never = {brief["entity"], *(brief.get("hidden_columns") or [])}
    brief["use_columns"] = {table: [c for c in columns if c not in never and f"{table}.{c}" not in never]
                            for table, columns in (brief.get("use_columns") or {}).items()}
    return brief


def read_tables(brief, hide=True):
    """All tables, with dated columns parsed. `hidden_columns` (they could give the answer away) are dropped."""
    forbidden = set(brief.get("hidden_columns") or []) if hide else set()
    tables = {}
    for name, spec in brief["tables"].items():
        df = pd.read_parquet(brief["dir"] / spec["path"])
        if spec.get("time_column"):
            df[spec["time_column"]] = pd.to_datetime(df[spec["time_column"]])
        tables[name] = df.drop(columns=[c for c in df.columns if c in forbidden or f"{name}.{c}" in forbidden])
    return tables


def save_tables(files, folder):
    """Save uploaded CSV or Parquet files as the .parquet tables featurelab reads. `files`: [(file name, open file)].
    Returns notes for the person. Nothing is saved unless every file can be read."""
    tables, notes = {}, []
    for filename, file in files:
        name = re.sub(r"\W+", "_", Path(filename).stem).strip("_").lower()
        if not name or name in tables or name == "cases" or name.startswith("answers"):
            raise ValueError(f"{filename}: rename this file. Each table needs its own name, and `cases` and `answers` are taken.")
        try:
            df = pd.read_parquet(file) if filename.lower().endswith(".parquet") else _read_csv(file)
        except Exception as e:
            raise ValueError(f"{filename} could not be read: {e}") from e
        if df.empty:
            raise ValueError(f"{filename} has no rows.")
        df.columns = [str(c).strip() for c in df.columns]
        tables[name], found = parse_dates(df)
        notes += [f"`{name}`: {note}" for note in found]
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_parquet(folder / f"{name}.parquet", index=False)
    return notes


def _read_csv(file):
    """A CSV split by commas, semicolons or tabs, in UTF-8 or the encoding Excel on Windows uses."""
    for encoding in ("utf-8", "cp1252"):
        try:
            file.seek(0)
            header = file.readline().decode(encoding)
            file.seek(0)
            return pd.read_csv(file, sep=max(",;\t", key=header.count), encoding=encoding, low_memory=False)
        except UnicodeDecodeError:
            continue
    raise ValueError("unknown text encoding; save it as CSV UTF-8")


DATE_TEXT = r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}|\d{1,2}[- ][A-Za-z]{3,9}[- ,]+\d{2,4}"


def parse_dates(df):
    """Turn columns that hold dates as text (2021-03-31, 31/03/2021, 31 Mar 2021) or as numbers (20210331) into real
    dates. Returns (table, notes about anything a person should check)."""
    df, notes = df.copy(), []
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_datetime64_any_dtype(s):
            df[col] = s.dt.tz_localize(None)  # featurelab compares dates without time zones
            continue
        values = pd.Series(s.dropna().unique())  # each different value once: much faster on big tables
        if values.empty or pd.api.types.is_bool_dtype(s):
            continue
        if pd.api.types.is_numeric_dtype(s):
            if not values.between(19000101, 21001231).all() or (values % 1 != 0).any():
                continue
            dates = pd.to_datetime(values.astype("int64").astype(str), format="%Y%m%d", errors="coerce")
            if dates.isna().any():  # a number that isn't a date, such as a product code
                continue
        else:
            text = values.astype(str).str.strip().str.replace(r"(:\d\d(?:\.\d+)?) ?(?:Z|[+-]\d\d:?\d\d)$", r"\1", regex=True)
            if text.str.match(DATE_TEXT).mean() < 0.95:
                continue
            year_first = text.str.match(r"\d{4}").all()
            dates = pd.to_datetime(text, format="mixed", dayfirst=not year_first, errors="coerce")
            parts = text.str.extract(r"^(\d{1,2})[-/.](\d{1,2})[-/.]").astype(float)
            if (parts[1] > 12).any() and not (parts[0] > 12).any():
                dates = pd.to_datetime(text, format="mixed", dayfirst=False, errors="coerce")
            elif parts[0].notna().any() and not (parts[0] > 12).any():
                notes.append(f"`{col}` could be day/month or month/day. It was read as day/month, "
                             f"so {text[0]} is {dates[0]:%d %B %Y}.")
            if dates.isna().mean() > 0.05:
                continue
        lost = int(s.isin(values[dates.isna()]).sum())
        if lost:
            notes.append(f"`{col}`: {lost:,} values are not dates and were left empty.")
        df[col] = s.map(dict(zip(values, dates))).astype("datetime64[ns]")
    return df, notes


def summarise(folder):
    """What is in a data folder, read quickly: each table's rows, columns and the columns that hold dates."""
    summary = []
    for path in sorted(Path(folder).glob("*.parquet")):
        file = pq.ParquetFile(path)
        sample = next(file.iter_batches(batch_size=200)).to_pandas() if file.metadata.num_rows else pd.DataFrame()
        sample, _ = parse_dates(sample)
        dates = [c for c in sample.columns if pd.api.types.is_datetime64_any_dtype(sample[c])]
        summary.append({"Table": path.stem, "Rows": file.metadata.num_rows, "Dates": ", ".join(dates),
                        "Columns": ", ".join(file.schema_arrow.names)})
    return summary


def split_cases(brief, answers):
    """Learn on early cases, compare features on later ones, keep the latest for one final test.
    A case is left out of learning if its answer only arrives after the compare period starts."""
    compare_from = pd.Timestamp(brief["periods"]["compare_from"])
    final_from = pd.Timestamp(brief["periods"]["final_test_from"])
    cases = answers.copy()
    cases["split"] = "unused"
    cases.loc[cases["known_at"] <= compare_from, "split"] = "learn"
    cases.loc[cases["as_of"] >= compare_from, "split"] = "compare"
    cases.loc[cases["as_of"] >= final_from, "split"] = "final_test"
    cases["final_learn"] = cases["known_at"] <= final_from  # the final model learns from these
    cases["period"] = cases["as_of"].dt.to_period("M").dt.start_time
    return cases


def describe_tables(tables, time_columns=None):
    """What the AI learns about the data: columns, types, a few example values. Never whole rows."""
    lines = []
    for name, df in tables.items():
        if time_columns is None:
            kind = ""
        elif time_columns.get(name):
            kind = f", dated by `{time_columns[name]}`: features only get rows before as_of"
        else:
            kind = ", no date: passed whole"
        lines.append(f"### `{name}` ({len(df):,} rows{kind})")
        for col in df.columns:
            s = df[col]
            if pd.api.types.is_datetime64_any_dtype(s):
                info = f"from {s.min():%Y-%m-%d} to {s.max():%Y-%m-%d}"
            else:
                info = "e.g. " + ", ".join(str(v) for v in s.dropna().unique()[:4])
            lines.append(f"- `{col}` ({s.dtype}, {s.nunique():,} distinct): {info}")
    return "\n".join(lines)


def check_answers(brief, answers, tables):
    """The automatic checks on the answer sheet. Returns a list of (passed, message)."""
    kind, target, entity = brief["answers"]["kind"], brief["answers"]["target"], brief["entity"]
    cases = split_cases(brief, answers)
    learn = cases[cases["split"] == "learn"]
    checks = [(len(cases) >= 500, f"{len(cases):,} cases (at least 500 needed)")]
    if kind == "yes_no":
        checks.append((learn[target].sum() >= 50, f"the answer was yes in {int(learn[target].sum()):,} of the cases to learn from (at least 50 needed)"))
    late = int((cases["known_at"] <= cases["as_of"]).sum())
    checks.append((late == 0, "every answer is measured after its case date" if not late
                   else f"{late:,} answers are known at or before their case date"))
    for part in ("learn", "compare", "final_test"):
        n = int((cases["split"] == part).sum())
        checks.append((n > 0, f"{part.replace('_', ' ')}: {n:,} cases"))
    compare_months = cases.loc[cases["split"] == "compare", "period"].nunique()
    checks.append((compare_months >= 2, f"the compare period has {compare_months} months (at least 2 needed)"))
    duplicates = int(cases.duplicated(brief["answers"].get("case_id", [entity]) + ["as_of"]).sum())
    checks.append((duplicates == 0, "no duplicate cases" if not duplicates else f"{duplicates:,} duplicate cases"))
    empty = len(pd.period_range(cases["as_of"].min(), cases["as_of"].max(), freq="M")) - cases["period"].nunique()
    checks.append((empty == 0, "no empty months" if not empty else f"{empty} months have no cases"))

    checks += [(False, f"`{name}` alone predicts the answer almost perfectly: an answer in disguise?")
               for name in too_good_columns(brief, cases, tables)]
    return checks


def too_good_columns(brief, cases, tables):
    """Columns that predict the answer almost perfectly on their own: probably the answer in disguise."""
    kind, target, entity = brief["answers"]["kind"], brief["answers"]["target"], brief["entity"]
    learn = cases[cases["split"] == "learn"]
    columns = {f"answers.{c}": learn[c] for c in learn.columns
               if c not in {entity, target, "as_of", "known_at", "split", "final_learn", "period"}}
    for name, df in tables.items():
        if brief["tables"][name].get("time_column") or entity not in df.columns or df[entity].duplicated().any():
            continue  # dated tables are cut by date; only undated tables with one row per entity are joined
        joined = learn[[entity]].merge(df, on=entity, how="left")
        columns |= {f"{name}.{c}": joined[c] for c in df.columns if c != entity}
    y = learn[target].reset_index(drop=True)
    return [name for name, values in columns.items() if _strength(values.reset_index(drop=True), y, kind) > 0.95]


def _strength(x, y, kind):
    """How well one column predicts the answer on its own: AUC for yes/no, rank correlation for numbers."""
    if not pd.api.types.is_numeric_dtype(x):
        if x.nunique() > 100:
            return 0.0
        x = y.groupby(x).transform("mean")  # score each category by its own answer rate
    keep = x.notna()
    if keep.sum() < 50 or x[keep].nunique() < 2 or y[keep].nunique() < 2:
        return 0.0
    if kind == "yes_no":
        auc = roc_auc_score(y[keep], x[keep].astype(float))
        return max(auc, 1 - auc)
    return abs(x[keep].astype(float).corr(y[keep], method="spearman"))
