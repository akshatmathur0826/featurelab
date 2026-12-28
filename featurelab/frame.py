"""Step 1, the framing agent: turns a business idea (one sentence or a folder of documents)
into a question the data can answer, e.g. "will this household redeem a coupon?".

It reads the tables, asks the data a few questions (run on this computer; only the answers
go to the AI), then writes brief.yaml and make_answers.py. Two AI calls.
If the person says the question is wrong, it does the same again with their correction.
"""

import email
import email.policy
import os
import tempfile
from pathlib import Path

import pandas as pd
import yaml

from . import runner
from .agent import choose, list_of
from .data import check_answers, describe_tables, load_brief, split_cases, too_good_columns

DOCUMENT_TYPES = {".txt", ".md", ".eml", ".pdf", ".docx", ".pptx"}
MAX_DOCUMENT_CHARS = 300_000  # about 75k tokens; a bigger set is summarised one document at a time first
SYSTEM = ("You are a senior data scientist turning a business idea into a prediction problem on tabular data. "
          "You are careful about time: a prediction may only use what was known at its decision moment.")


def read_document(path):
    """Plain text of one document, with page or slide markers so the agent can cite them."""
    kind = path.suffix.lower()
    if kind == ".pdf":
        from pypdf import PdfReader
        return "\n".join(f"[page {i}]\n{page.extract_text() or ''}" for i, page in enumerate(PdfReader(path).pages, 1))
    if kind == ".docx":
        import docx
        return "\n".join(p.text for p in docx.Document(path).paragraphs)
    if kind == ".pptx":
        from pptx import Presentation
        return "\n".join(f"[slide {i}]\n" + "\n".join(s.text_frame.text for s in slide.shapes if s.has_text_frame)
                         for i, slide in enumerate(Presentation(path).slides, 1))
    if kind == ".eml":
        msg = email.message_from_bytes(path.read_bytes(), policy=email.policy.default)
        body = msg.get_body(("plain",))
        return f"From: {msg['from']}\nDate: {msg['date']}\nSubject: {msg['subject']}\n\n{body.get_content() if body else ''}"
    return path.read_text(errors="ignore")


def read_documents(folder, ask):
    docs = [{"file": p.name, "text": read_document(p)}
            for p in sorted(Path(folder).iterdir()) if p.suffix.lower() in DOCUMENT_TYPES]
    if not docs:
        raise SystemExit(f"No documents found in {folder} ({', '.join(sorted(DOCUMENT_TYPES))})")
    if sum(len(d["text"]) for d in docs) > MAX_DOCUMENT_CHARS:
        schema = _object({"summary": STRING})
        for d in docs:
            d["text"] = ask("You summarise business documents without losing facts.",
                            f"Summarise `{d['file']}`. Keep every fact about the goal, who to target, the outcome, "
                            f"timing, budget and margin, each with its page or slide."
                            f"\n\n{d['text'][:MAX_DOCUMENT_CHARS]}", schema)["summary"]
    return docs


def visible(tables, brief):
    hidden = set(brief["hidden_columns"])
    return {n: df.drop(columns=[c for c in df.columns if f"{n}.{c}" in hidden]) for n, df in tables.items()}


def _items(*names, enums=None):
    return list_of(names, enums)["properties"]["items"]


def _object(properties):
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


STRING, STRINGS = {"type": "string"}, {"type": "array", "items": {"type": "string"}}
PLAN_SCHEMA = _object({"entity": STRING, "time_columns": _items("table", "column"), "questions": _items("question", "code")})
FRAMING_SCHEMA = _object({
    "name": STRING, "goal": STRING, "prediction": STRING, "case": STRING, "case_id": STRINGS, "target": STRING,
    "kind": {"type": "string", "enum": ["yes_no", "number"]}, "make_answers_code": STRING,
    "columns": _items("table", "column", "decision", "reason", enums={"decision": ["use", "hide"]}),
    "hints": STRINGS,
})


DRAFT_FILES = ("brief.yaml", "make_answers.py")


def previous(file):
    """Where the draft before the last change is kept, for undo: brief.yaml -> brief.previous.yaml"""
    return file.with_name(f"{file.stem}.previous{file.suffix}")


def redraft(project, change, settings=None, ask=None, log=print):
    """Draft an existing project again with the person's correction, e.g. "use 30 days, not 60".
    If anything goes wrong, the draft stays as it was."""
    project = Path(project)
    old = {project / name: (project / name).read_text() for name in DRAFT_FILES}
    try:
        result = frame(project, settings=settings, ask=ask, log=log, change=change)
    except BaseException:  # also when the person stops it half way
        for file, text in old.items():
            file.write_text(text)
        raise
    for file, text in old.items():
        previous(file).write_text(text)
    return result


def undo_change(project):
    """Go back to the draft before the last change."""
    for name in DRAFT_FILES:
        previous(Path(project) / name).replace(Path(project) / name)


def frame(project, idea=None, docs=None, data=None, settings=None, ask=None, log=print, change=None):
    """Draft the project. Returns (brief, problems): problems are the checks that failed, in plain words.
    `change` is a correction to an existing draft: see `redraft`."""
    from .agent import ask as ask_ai, check_key
    if ask is None:
        check_key(settings)
        ask = lambda system, prompt, schema: ask_ai(system, prompt, schema, settings, log)  # noqa: E731
    project = Path(project)
    project.mkdir(parents=True, exist_ok=True)
    draft, old = "", {}
    if change:
        old = load_brief(project)
        idea = old["goal"]
        docs = project / "docs" if (project / "docs").is_dir() else None
        data = project / Path(next(iter(old["tables"].values()))["path"]).parent
        draft = (f"## Your earlier draft\n```yaml\n{(project / 'brief.yaml').read_text()}```\n"
                 f"```python\n{(project / 'make_answers.py').read_text()}```\n\n"
                 f"## What the person wants changed\n{change}\n\n"
                 "Make this change everywhere it matters: the goal, the prediction, the case and the code must all agree. "
                 "Keep the rest of the draft as it is.\n\n")
    data_dir = Path(data) if data else project / "data"
    paths = {p.stem: p for p in sorted(data_dir.glob("*.parquet")) if not p.stem.startswith("answers")}
    if not paths:
        raise SystemExit(f"No tables found: put .parquet files in {data_dir}, or pass --data <folder>")
    tables = {name: pd.read_parquet(path) for name, path in paths.items()}
    documents = read_documents(docs, ask) if docs else []
    context = (f"## Business idea\n{idea or '(see the documents)'}\n\n"
               + "".join(f"## Document `{d['file']}`\n{d['text']}\n\n" for d in documents)
               + f"## Tables\n{describe_tables(tables)}\n\n{draft}")

    log("reading the tables")
    plan = ask(SYSTEM, f"""{context}

First, read the tables. Which column identifies the entity (customer, household, account...) the business decides about?
Which column dates each table's rows? Use "" for a table with no date (profiles, product lists).
Then write up to 5 questions the data can answer to help frame the problem, e.g. the typical gap between purchases
(to choose how far ahead to predict). Each question is Python defining `answer(tables)` (a dict of pandas DataFrames,
all rows) that returns a short text.""", PLAN_SCHEMA)
    entity = plan["entity"]
    time_columns = {name: None for name in tables}
    time_columns |= {t["table"]: t["column"] or None for t in plan["time_columns"] if t["table"] in tables}
    findings = []
    with tempfile.TemporaryDirectory() as tmp:
        setup = runner.write_setup(tmp, paths, time_columns)
        for q in plan["questions"]:
            result, error = runner.run("question", q["code"], setup, timeout=300)
            findings.append(f"- {q['question']}: {result if not error else 'could not answer (' + error + ')'}")
            log(f"  {findings[-1]}")

    log("working out what to predict")
    f = ask(SYSTEM, f"""{context}

## What the data says
{chr(10).join(findings) or 'Nothing asked.'}

The entity is `{entity}`. Date columns: {time_columns}.

Turn the idea into one prediction:
- `prediction`: one plain sentence a business person understands, e.g. "Will a household stop shopping in the next 60 days?"
- One case = an entity at a decision moment `as_of`; `known_at` is when its answer is known (after as_of).
- `make_answers_code` defines `make_answers(tables)` (tables: dict of pandas DataFrames, all rows) returning a DataFrame
  with columns `{entity}`, `as_of`, `known_at`, the target, and any columns that identify or describe a case (only what
  is known at as_of). Use many past decision moments (e.g. every month) so there are thousands of cases.
  `case_id` lists the columns that, with as_of, identify a case (usually just `{entity}`).
- kind: yes_no (target 0/1) or number.
- columns: for EVERY column of every table without a date, except IDs that link tables (like `{entity}`), ask "would
  this column have had the same value at the decision moment?" `use` it if yes (it never changes), `hide` it if it is today's status, a total up to today,
  something that gives the answer away, or something that must not be used.
- hints: ideas from the documents that could suggest features (e.g. "a failed payment is an early sign").""",
          FRAMING_SCHEMA)

    use, hide = {}, []
    for table, column, decision in dict.fromkeys((c["table"], c["column"], c["decision"]) for c in f["columns"]):
        if table not in tables or column not in tables[table].columns or column == entity:
            continue  # the AI made up a column, or listed the ID, which links the tables and is never a feature
        if decision == "hide":
            hide.append(f"{table}.{column}")
        elif not time_columns[table] and entity in tables[table].columns and not tables[table][entity].duplicated().any():
            use.setdefault(table, []).append(column)
    brief = {
        "name": old.get("name") or f["name"], "goal": f["goal"], "prediction": f["prediction"], "entity": entity,
        "tables": {n: {"path": os.path.relpath(p, project), **({"time_column": time_columns[n]} if time_columns[n] else {})}
                   for n, p in paths.items()},
        "answers": {"kind": f["kind"], "target": f["target"], "case": f["case"],
                    "case_id": list(dict.fromkeys([entity] + [c for c in f["case_id"] if c]))},
        "periods": {"compare_from": "YYYY-MM-DD", "final_test_from": "YYYY-MM-DD"},
        "use_columns": use,
        "hidden_columns": hide,
        "hints": f["hints"],
        "loop": old.get("loop") or {"rounds": 6, "features_per_round": 5},
        "ai": choose(settings),
    }
    if old.get("measure") and f["kind"] == old["answers"]["kind"]:
        brief["measure"] = old["measure"]
    (project / "make_answers.py").write_text(f'"""Builds the answer sheet. Drafted by the framing agent: edit freely."""\n\n{f["make_answers_code"].strip()}\n')
    brief["dir"] = project
    answers, error = runner.build_answers(brief)
    if error:
        problems = [f"make_answers.py failed: {error}"]
    else:
        months = sorted(answers["as_of"].dt.to_period("M").unique())  # compare on ~25% of months, test on the last ~15%
        brief["periods"] = {"compare_from": str(months[int(len(months) * 0.6)].start_time.date()),
                            "final_test_from": str(months[int(len(months) * 0.85)].start_time.date())}
        # A table column that predicts the answer almost perfectly on its own is hidden automatically.
        too_good = [c for c in too_good_columns(brief, split_cases(brief, answers), visible(tables, brief))
                    if not c.startswith("answers.")]
        brief["hidden_columns"] += too_good
        problems = [m for ok, m in check_answers(brief, answers, visible(tables, brief)) if not ok]
        problems += [f"hid `{c}`: it predicts the answer almost perfectly on its own" for c in too_good]
    brief["warnings"] = problems
    del brief["dir"]
    (project / "brief.yaml").write_text(yaml.safe_dump(brief, sort_keys=False, allow_unicode=True, width=110))
    log(f"I'll predict: {brief['prediction']}")
    for problem in problems:
        log(f"  check: {problem}")
    return brief, problems
