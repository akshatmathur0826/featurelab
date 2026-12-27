"""Run AI-written code in a separate Python process.

Why a separate process: slow or broken code gets killed after a timeout
instead of freezing or crashing the whole run.

Three kinds of code run here:
  feature   compute(cases, tables, as_of): sees the cases (never the answers) and,
            for each decision moment, only the table rows dated before it
  answers   make_answers(tables): builds the answer sheet from all the data
  question  answer(tables): a question the framing agent asks about the data
"""

import json
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd


def write_setup(folder, table_paths, time_columns, entity=None, cases=None):
    """Describe the data the child process may load. Returns the setup file."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    setup = {"tables": {n: str(Path(p).resolve()) for n, p in table_paths.items()},
             "time_columns": time_columns, "entity": entity}
    if cases is not None:
        cases.to_parquet(folder / "cases.parquet")
        setup["cases"] = str((folder / "cases.parquet").resolve())
    (folder / "setup.json").write_text(json.dumps(setup))
    return folder / "setup.json"


def prepare(folder, brief, tables, cases):
    """Save the data features are allowed to see, once per run: tables without forbidden
    columns, and the cases without their answers."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_parquet(folder / f"{name}.parquet")
    keep = [c for c in cases.columns if c not in (brief["answers"]["target"], "known_at")]
    time_columns = {name: spec.get("time_column") for name, spec in brief["tables"].items()}
    return write_setup(folder, {n: folder / f"{n}.parquet" for n in tables}, time_columns,
                       brief["entity"], cases[keep])


def build_answers(brief, timeout=600):
    """Run the project's make_answers.py on all the data. Returns (answer sheet, error)."""
    with tempfile.TemporaryDirectory() as tmp:
        setup = write_setup(tmp, {n: brief["dir"] / s["path"] for n, s in brief["tables"].items()},
                            {n: s.get("time_column") for n, s in brief["tables"].items()})
        return run("answers", (brief["dir"] / "make_answers.py").read_text(), setup, timeout)


def run(kind, code, setup_file, timeout=120):
    """Returns (result, error). A feature gives one value per case, in the order of the cases."""
    with tempfile.TemporaryDirectory() as tmp:
        code_file, out_file = Path(tmp) / "code.py", Path(tmp) / "out"
        code_file.write_text(code)
        try:
            proc = subprocess.run([sys.executable, __file__, kind, str(setup_file), str(code_file), str(out_file)],
                                  capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return None, f"timed out after {timeout}s"
        if proc.returncode != 0:
            return None, (proc.stderr.strip().splitlines() or [f"exit code {proc.returncode}"])[-1]
        if kind == "feature":
            return pd.read_parquet(out_file)["value"], None
        if kind == "answers":
            return pd.read_parquet(out_file), None
        return out_file.read_text(), None


def _child(kind, setup_file, code_file, out_file):
    """Runs inside the child process."""
    setup = json.loads(Path(setup_file).read_text())
    tables = {name: pd.read_parquet(path) for name, path in setup["tables"].items()}
    for name, col in setup["time_columns"].items():
        if col:
            tables[name][col] = pd.to_datetime(tables[name][col])
    code = Path(code_file).read_text()
    if kind == "question" and "def answer" not in code:  # the AI sometimes writes only the inside of the function
        code = "def answer(tables):\n" + textwrap.indent(code, "    ")
    namespace = {"pd": pd, "np": np}  # the AI often forgets these two imports
    exec(code, namespace)

    if kind == "answers":
        answers = namespace["make_answers"](tables)
        answers["as_of"], answers["known_at"] = pd.to_datetime(answers["as_of"]), pd.to_datetime(answers["known_at"])
        answers.reset_index(drop=True).to_parquet(out_file)
        return
    if kind == "question":
        result = namespace["answer"](tables)
        if result is None:
            raise ValueError("the code ran but returned nothing")
        Path(out_file).write_text(str(result)[:3000])
        return

    entity, compute = setup["entity"], namespace["compute"]
    cases = pd.read_parquet(setup["cases"])
    cases["as_of"] = pd.to_datetime(cases["as_of"])
    pieces = []
    for as_of, rows in cases.groupby("as_of"):
        past = {name: df[df[col] < as_of] if (col := setup["time_columns"].get(name)) else df.copy()
                for name, df in tables.items()}
        rows = rows.reset_index()  # keeps the original row number in column "index"
        result = compute(rows.drop(columns="index"), past, as_of)
        if isinstance(result, pd.Series) and result.index.name == entity:
            values = rows[entity].map(result)  # one value per entity
        else:
            values = pd.Series(np.asarray(result).ravel())  # one value per case, in order
            if len(values) != len(rows):
                raise ValueError(f"returned {len(values)} values for {len(rows)} cases; index a Series by `{entity}`")
        values = pd.to_numeric(values, errors="coerce").astype(float).to_numpy()
        pieces.append(pd.Series(values, index=rows["index"].to_numpy()))
    values = pd.concat(pieces).sort_index()
    if values.isna().all():
        raise ValueError("feature is empty: every value is missing")
    pd.DataFrame({"value": values}).to_parquet(out_file)


if __name__ == "__main__":
    _child(*sys.argv[1:5])
