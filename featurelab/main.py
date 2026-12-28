"""featurelab: a business idea and the data in, the best features out.

    featurelab run <project> "<idea>"   (or --docs <folder>)   work out what to predict, then find the best features
    featurelab run <project>                                    search again on a project that already exists
    featurelab ui                                               the same in the browser

`run` does this:
1. (New project only) the framing agent turns the idea into one prediction and writes brief.yaml + make_answers.py.
2. Build the answer sheet, check it, split the cases by date.
3. Each round the feature agent explores the data, proposes features as code and fixes any that crash.
   Fixed code tests each one on later months and keeps it only if it beats random noise.
   A blind AI review checks the kept ones for leaks.
4. Rank the kept features, score the final test once, and write the report.
"""

import argparse
import os
import re
import time
from datetime import datetime
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from . import agent, runner
from .data import check_answers, describe_tables, load_brief, read_tables, split_cases
from .frame import frame, redraft
from .judge import Judge


def run(project, rounds=None, ask=None, log=print, ai=None):
    """Search for features in a project. `log` receives one line per step, so a screen can follow along.
    `ai` ({"provider": ..., "model": ...}) replaces the one in brief.yaml for this search.
    The same lines, with times, go to runs/<time>/log.txt, also when the search stops early."""
    brief = load_brief(project)
    brief["ai"] = agent.choose(ai or brief.get("ai"))
    if ask is None:
        agent.check_key(brief["ai"])
    out = brief["dir"] / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    started = time.monotonic()

    def note(message):
        with open(out / "log.txt", "a") as f:
            f.write(f"{datetime.now():%H:%M:%S}  {message}\n")
        log(message)

    agent.usage.update(calls=0, input_tokens=0, output_tokens=0, ai_seconds=0.0, pause_seconds=0.0, models={})
    ask = ask or partial(agent.ask, settings=brief["ai"], log=note)
    try:
        return _search(brief, out, rounds, ask, note)
    except (Exception, SystemExit) as e:
        note(f"stopped: {e}")
        raise
    finally:
        total, ai, pause = time.monotonic() - started, agent.usage["ai_seconds"], agent.usage["pause_seconds"]
        note(f"where the time went: {ai:.0f} s waiting for the AI's answers, {pause:.0f} s pausing because it was busy, "
             f"{total - ai - pause:.0f} s working on this computer")


def _search(brief, out, rounds, ask, log):
    entity, target, kind = brief["entity"], brief["answers"]["target"], brief["answers"]["kind"]
    rounds = rounds or brief["loop"]["rounds"]

    log("building the answer sheet")
    answers, error = runner.build_answers(brief)
    if error:
        raise SystemExit(f"make_answers.py failed: {error}")
    answers.to_parquet(brief["dir"] / "answers.parquet")
    tables = read_tables(brief)
    for ok, message in check_answers(brief, answers, tables):
        if not ok:
            log(f"check: {message}")
    cases = split_cases(brief, answers)
    setup = runner.prepare(out / "data", brief, tables, cases)
    final = cases["split"] == "final_test"
    learn = cases["split"] == "learn"
    judge = Judge(cases, target, kind, brief.get("measure"))

    # X holds every feature, one row per case. Start with the columns used as they are.
    X = pd.DataFrame(index=cases.index)
    for table, columns in (brief.get("use_columns") or {}).items():
        for col in columns:
            values = cases[col] if table == "cases" else cases[[entity]].merge(tables[table][[entity, col]], on=entity, how="left")[col]
            X[col] = values.to_numpy()
            if not pd.api.types.is_numeric_dtype(X[col]):  # text; its type is called something else since pandas 3
                X[col] = X[col].astype("category")
    start_columns = list(X.columns)
    model_columns = list(start_columns)

    # The agent's data questions see the learning period only: dated rows before it ends, and its cases with answers.
    compare_from = pd.Timestamp(brief["periods"]["compare_from"])
    explore_dir = out / "explore"
    explore_dir.mkdir()
    time_columns = {name: spec.get("time_column") for name, spec in brief["tables"].items()}
    for name, df in tables.items():
        (df[df[time_columns[name]] < compare_from] if time_columns[name] else df).to_parquet(explore_dir / f"{name}.parquet")
    past_cases = cases.loc[learn].drop(columns=["split", "final_learn", "period"])
    past_cases.to_parquet(explore_dir / "cases.parquet")
    explore_setup = runner.write_setup(explore_dir, {n: explore_dir / f"{n}.parquet" for n in [*tables, "cases"]},
                                       time_columns | {"cases": "as_of"})

    data_description = describe_tables(tables, time_columns) + (
        f"\n\n{learn.sum():,} cases to learn from, decided at {cases.loc[learn, 'as_of'].nunique()} moments"
        + (f"; {cases.loc[learn, target].mean():.0%} are yes." if kind == "yes_no" else "."))
    hints = brief.get("hints") or []
    ledger, kept, rounds_without_progress = [], [], 0

    for round_no in range(1, rounds + 1):
        log(f"round {round_no}: looking at the data")
        findings = []
        questions = agent.explore(brief, model_columns, data_description, hints, ledger, list(past_cases.columns), ask)
        for n, q in enumerate(questions, 1):
            log(f"  asking the data: {q['question']}")
            (explore_dir / f"round{round_no}_question{n}.py").write_text(q["code"])  # to look into one that fails
            result, error = runner.run("question", q["code"], explore_setup, timeout=300)
            findings.append(f"- {q['question']}\n{result if not error else 'could not answer: ' + error}")
            if error:
                log(f"    could not answer: {error}")
        log(f"round {round_no}: proposing features")
        ideas = agent.propose(brief, model_columns, data_description, hints, ledger, "\n".join(findings),
                              brief["loop"]["features_per_round"], ask)
        for idea in ideas:
            name = re.sub(r"\W+", "_", idea["name"]).strip("_").lower() or "feature"
            while name in X.columns:
                name += "_2"
            idea["name"] = name

        # Run every idea; the agent gets one chance to fix any that crash.
        values = {}
        log(f"round {round_no}: running {len(ideas)} features on this computer")
        for idea in ideas:
            values[idea["name"]], idea["error"] = runner.run("feature", idea["code"], setup)
        broken = [i for i in ideas if i["error"]]
        if broken:
            log(f"  fixing {len(broken)} that crashed")
            fixed = agent.fix(brief, model_columns, data_description, broken, ask)
            for idea in broken:
                if idea["name"] in fixed:
                    idea["code"] = fixed[idea["name"]]
                    values[idea["name"]], idea["error"] = runner.run("feature", idea["code"], setup)
                    idea["fixed"] = True

        log(f"round {round_no}: testing them on later months")
        threshold = judge.noise_threshold(X, model_columns)
        kept_this_round = []
        for idea in ideas:
            row = {"round": round_no, "name": idea["name"], "meaning": idea["meaning"], "code": idea["code"]}
            if idea["error"]:
                ledger.append({**row, "status": "error", "reason": idea["error"]})
                log(f"  {idea['name']}: still broken")
                continue
            X[idea["name"]] = values[idea["name"]].reindex(X.index).to_numpy()
            keep, gain, reason = judge.check(X, model_columns, idea["name"], threshold)
            reason += " (fixed by the agent)" if idea.get("fixed") else ""
            ledger.append({**row, "status": "kept" if keep else "dropped", "reason": reason, "gain": gain})
            log(f"  {idea['name']}: {'kept' if keep else 'dropped'} ({reason})")
            if keep:
                model_columns.append(idea["name"])
                kept_this_round.append(idea)

        # Leak check straight away, so a leaky feature never influences later rounds.
        if kept_this_round:
            log(f"round {round_no}: checking the kept ones for leaks")
            verdicts = agent.review(brief, kept_this_round, ask)
            for idea in kept_this_round:
                verdict, why = verdicts.get(idea["name"], ("ok", "no verdict returned"))
                if verdict == "leak":
                    model_columns.remove(idea["name"])
                    entry = next(r for r in ledger if r["name"] == idea["name"])
                    entry["status"], entry["reason"] = "leak", why
                    log(f"  {idea['name']}: removed, it may use information from after the decision ({why})")
                else:
                    kept.append(idea)

        rounds_without_progress = 0 if any(i in kept for i in kept_this_round) else rounds_without_progress + 1
        if rounds_without_progress == 2:
            log("two rounds without a new feature, stopping")
            break

    # Rank the kept features by how much the model loses without each one. A feature that no longer helps once
    # the later ones are in (they say the same thing) is dropped, the weakest first.
    while kept:
        for idea in kept:
            idea["helps"] = judge.contribution(X, model_columns, idea["name"])
        kept.sort(key=lambda i: -i["helps"])
        if kept[-1]["helps"] > 0:
            break
        weakest = kept.pop()
        model_columns.remove(weakest["name"])
        entry = next(r for r in ledger if r["name"] == weakest["name"])
        entry["status"], entry["reason"] = "dropped", entry["reason"] + "; later features made it redundant"
        log(f"{weakest['name']}: dropped, later features already cover it")

    # Final test: learn on every case whose answer was known before it, score it once.
    if kind == "yes_no":
        first = ("Random picks", np.random.default_rng(0).random(final.sum()))
    else:
        first = ("Average of past answers", np.full(final.sum(), cases.loc[cases["final_learn"], target].mean()))
    results = {
        first[0]: judge.score(first[1], final),
        "Without new features": judge.fit_and_score(X, start_columns, cases["final_learn"], final),
        "With featurelab's features": judge.fit_and_score(X, model_columns, cases["final_learn"], final),
    }
    write_report(out, brief, results, kept, ledger)
    log(f"report: {out / 'report.md'}")
    return out, results, kept, ledger


def final_test(brief, results):
    """The final test in plain words, then as a table: what the new features changed."""
    without, with_ = results["Without new features"], results["With featurelab's features"]
    if brief["answers"]["kind"] == "number":
        lines = [f"On average, the prediction is off by **{with_['business'].mean():,.2f}** with the new features, "
                 f"vs **{without['business'].mean():,.2f}** without them. Lower is better.", "",
                 "| Approach | Off by, on average | As a share of the average answer |", "|---|---:|---:|"]
        return lines + [f"| {n} | {r['business'].mean():,.2f} | {-r['decision'].mean():.1%} |" for n, r in results.items()]

    measure = brief.get("measure") or {"top_share": 0.1}
    picks, cases, happened = (int(with_[c].sum()) for c in ("picks", "cases", "positives"))
    right, before = with_["business"].sum(), without["business"].sum()
    how_many = f"{measure['top_k']:,} most likely each month" if "top_k" in measure else f"{measure['top_share']:.0%} most likely"
    lines = [f"The model picked the {how_many}: {picks:,} out of {cases:,}. With the new features, **{right:,.0f} of those picks "
             f"were right**, vs **{before:,.0f}** without them (**{(right - before) / max(before, 1):+.0%}**).", "",
             f"*A pick is right if the answer to \"{brief['prediction']}\" turned out to be yes. "
             f"It was yes for {happened:,} of the {cases:,}.*", "",
             f"| Approach | Right picks | Share of the {happened:,} it found | Ranking score |", "|---|---:|---:|---:|"]
    lines += [f"| {n} | {r['business'].sum():,.0f} of {picks:,} | {r['business'].sum() / max(happened, 1):.0%} | {r['decision'].mean():.3f} |"
              for n, r in results.items()]
    return lines + ["", "*Ranking score: how well it orders the whole list, not just the picks (average precision; 1 is perfect).*"]


def write_report(out, brief, results, kept, ledger):
    lines = [f"# featurelab: {brief['name']}", "", f"**Idea:** {brief['goal'].strip()}", "",
             f"**Predicting:** {brief['prediction']}", "", "## Best features", ""]
    if kept:
        lines += ["| # | Feature | What it measures | How much it helps |", "|---:|---|---|---:|"]
        lines += [f"| {n} | `{f['name']}` | {f['meaning']} | {f['helps']:+.4f} |" for n, f in enumerate(kept, 1)]
        lines += ["", "*How much it helps: how much the ranking score drops on the compare months if this feature is "
                  "taken out.*"]
    else:
        lines += ["No feature beat random noise, so the data may not hold more than the starting columns already show."]
    lines += ["", "## Result on the final test (months never used while choosing features)", "", *final_test(brief, results)]
    lines += ["", "## Everything tried", "", "| Round | Feature | Result | Why |", "|---:|---|---|---|"]
    lines += [f"| {r['round']} | `{r['name']}` | {r['status']} | {str(r['reason']).replace('|', '/')} |" for r in ledger]
    provider, u = brief["ai"]["provider"], agent.usage
    lines += ["", f"AI: {', '.join(f'{m} ({n})' for m, n in u['models'].items()) or brief['ai'].get('model') or agent.PROVIDERS[provider]['model']}, "
              f"{u['calls']} calls, "
              f"{u['input_tokens']:,} tokens in, {u['output_tokens']:,} out" + (" (free tier)." if provider == "gemini" else ".")]
    (out / "report.md").write_text("\n".join(lines) + "\n")

    # The kept features as plain functions, best first, ready to reuse.
    code = ['"""Features chosen by featurelab, best first. Each takes (cases, tables, as_of) and returns a Series."""',
            "\nimport numpy as np\nimport pandas as pd"]
    for f in kept:
        code.append(f"\n# {f['meaning']}\n" + f["code"].replace("def compute(", f"def {f['name']}(", 1))
    (out / "features.py").write_text("\n".join(code) + "\n")
    pd.DataFrame(ledger).to_csv(out / "ledger.csv", index=False)


def load_env():
    """Load the API keys from .env if present."""
    if Path(".env").exists():
        for line in Path(".env").read_text().splitlines():
            key, _, value = line.partition("=")
            if value.strip() and not key.startswith("#"):
                os.environ.setdefault(key.strip(), value.strip())


def save_key(name, value):
    """Keep an API key in .env for next time, readable only by this user (.env is never committed). Empty removes it."""
    value, env = "".join(value.split()), Path(".env")
    lines = env.read_text().splitlines() if env.exists() else []
    lines = [line for line in lines if line.partition("=")[0].strip() != name] + ([f"{name}={value}"] if value else [])
    env.touch(mode=0o600)
    env.chmod(0o600)
    env.write_text("\n".join(lines) + "\n")
    os.environ.pop(name, None)
    if value:
        os.environ[name] = value


def cli():
    load_env()
    parser = argparse.ArgumentParser(prog="featurelab", description="A business idea and the data in, the best features out")
    commands = parser.add_subparsers(dest="command", required=True)
    r = commands.add_parser("run", help="find the best features (works out what to predict first, for a new project)")
    r.add_argument("project", help="project folder (created if new)")
    r.add_argument("idea", nargs="?", help="the business idea in one sentence (new project only)")
    r.add_argument("--docs", help="folder of business documents (Word, PDF, PowerPoint, Markdown, text, emails)")
    r.add_argument("--data", help="folder of .parquet tables (default: <project>/data)")
    r.add_argument("--rounds", type=int)
    r.add_argument("--yes", action="store_true", help="don't ask before searching")
    r.add_argument("--provider", choices=list(agent.PROVIDERS), help="which AI to use (default: the one in brief.yaml, else gemini)")
    r.add_argument("--model", help="AI model (default: the provider's default)")
    commands.add_parser("ui", help="open featurelab in the browser")
    args = parser.parse_args()
    if args.command == "ui":
        import subprocess
        import sys
        subprocess.run([sys.executable, "-m", "streamlit", "run", str(Path(__file__).with_name("app.py")),
                        "--browser.gatherUsageStats", "false", "--client.toolbarMode", "minimal",
                        "--server.maxUploadSize", "1000",  # MB, for data uploads
                        "--server.address", "localhost"])  # this computer only, not the local network
        return
    if not (Path(args.project) / "brief.yaml").exists():
        if not (args.idea or args.docs):
            parser.error("a new project needs an idea or --docs <folder>")
        frame(args.project, args.idea, args.docs, args.data, agent.choose(None, args.provider, args.model))
        while not args.yes:
            answer = input("Is this the right question? [Y/n, or say what to change] ").strip()
            if answer.lower() in ("", "y", "yes"):
                break
            if answer.lower() in ("n", "no"):
                print(f"Stopped. To search later: featurelab run {args.project}")
                return
            redraft(args.project, answer, agent.choose(None, args.provider, args.model))
    run(args.project, args.rounds, ai=agent.choose(load_brief(args.project).get("ai"), args.provider, args.model))


if __name__ == "__main__":
    cli()
