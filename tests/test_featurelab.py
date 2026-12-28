import io
import re
from pathlib import Path

import pandas as pd
import pytest
import yaml

from featurelab import agent, runner
from featurelab.data import check_answers, load_brief, parse_dates, read_tables, save_tables, split_cases, summarise
from featurelab.frame import frame, previous, redraft, undo_change
from featurelab.main import cli, run

GAP_RATIO = '''import pandas as pd
def compute(cases, tables, as_of):
    days = tables["transactions"][["household_key", "date"]].drop_duplicates()
    days = days[days.date >= as_of - pd.Timedelta(days=270)].sort_values(["household_key", "date"])
    days["gap"] = days.groupby("household_key").date.diff().dt.days
    since_last = (as_of - days.groupby("household_key").date.max()).dt.days
    return since_last / days.groupby("household_key").gap.mean()
'''
DAYS_SINCE_LAST = '''def compute(cases, tables, as_of):
    return (as_of - tables["transactions"].groupby("household_key").date.max()).dt.days
'''
NOISE = '''import pandas as pd
def compute(cases, tables, as_of):
    return pd.Series((cases["household_key"] % 7).to_numpy(), index=cases["household_key"])
'''
LEAK = '''def compute(cases, tables, as_of):
    households = tables["households"].set_index("household_key")
    return (households["homeowner_desc"] == "Homeowner").astype(int)  # the fake reviewer flags it by name
'''
BROKEN = "def compute(cases, tables, as_of):\n    return tables['nope']\n"
PER_CASE = '''import pandas as pd
def compute(cases, tables, as_of):
    redeemed = tables["coupon_redemptions"].groupby("household_key").size()
    return cases["household_key"].map(redeemed).fillna(0).to_numpy()  # one value per case, in order
'''
# A data question the agent asks: what it can see must end before the compare period.
LAST_DATE = '''def answer(tables):
    return f"last visit {tables['transactions'].date.max():%Y-%m-%d}, {len(tables['cases'])} cases with answers"
'''


# How a real run's questions crashed: no pandas import, and only the inside of the function.
NO_IMPORT = """def answer(tables):
    return f"{pd.Timestamp('2021-01-01'):%Y} {np.log(1):.0f}"
"""
NO_FUNCTION = """cases = tables["cases"]
return f"{len(cases)} rows"
"""


class FakeAI:
    """Stands in for the AI. Asks the given data questions, proposes the given batches of features,
    fixes broken ones from `fixes`, flags names with "status" as leaks, and remembers every prompt."""

    def __init__(self, batches, questions=(), fixes=None):
        self.batches, self.questions, self.fixes, self.prompts = list(batches), list(questions), fixes or {}, []

    def __call__(self, system, prompt, schema):
        self.prompts.append(prompt)
        if "leakage" in system:
            names = re.findall(r"^### `(\w+)`", prompt, flags=re.M)
            return {"items": [{"name": n, "verdict": "leak" if "status" in n else "ok", "reason": "test"} for n in names]}
        if "explore" in system:
            return {"items": [{"question": q, "code": c} for q, c in self.questions]}
        if "fix" in system:
            names = re.findall(r"^### `(\w+)`", prompt, flags=re.M)
            return {"items": [{"name": n, "code": self.fixes[n]} for n in names if n in self.fixes]}
        batch = self.batches.pop(0) if self.batches else []
        return {"items": [{"name": n, "meaning": f"test {n}", "code": c} for n, c in batch]}


def test_answer_sheet_splits_and_checks(question):
    brief = load_brief(question("stop_shopping"))
    answers, error = runner.build_answers(brief)
    assert error is None
    month = split_cases(brief, answers).groupby("as_of")["split"].first()
    assert month["2021-01-01"] == "learn"
    assert month["2021-02-01"] == "unused"  # its 60-day answer arrives after the compare period starts
    assert month["2021-04-01"] == "compare"
    assert month["2021-09-01"] == "final_test"
    assert all(ok for ok, _ in check_answers(brief, answers, read_tables(brief)))

    disguised = answers.assign(account_closed=answers["stopped"])  # the answer in disguise
    messages = [m for ok, m in check_answers(brief, disguised, read_tables(brief)) if not ok]
    assert any("answers.account_closed" in m for m in messages)


def test_features_only_see_the_past_and_no_answers(question, tmp_path):
    brief = load_brief(question("stop_shopping"))
    tables = read_tables(brief)
    cases = split_cases(brief, runner.build_answers(brief)[0])
    setup = runner.prepare(tmp_path, brief, tables, cases)

    peeks_ahead = "def compute(cases, tables, as_of):\n    return (tables['transactions'].groupby('household_key').date.max() >= as_of).astype(int)\n"
    values, error = runner.run("feature", peeks_ahead, setup)
    assert error is None and values.max() == 0 and len(values) == len(cases)

    looks_for_answers = "def compute(cases, tables, as_of):\n    return cases['stopped']\n"
    assert "KeyError" in runner.run("feature", looks_for_answers, setup)[1]
    assert "KeyError" in runner.run("feature", BROKEN, setup)[1]
    assert "timed out" in runner.run("feature", "def compute(c, t, a):\n    while True: pass\n", setup, timeout=3)[1]


def test_questions_survive_common_mistakes(question, tmp_path):
    data = question("coupon_response").parent / "data"
    setup = runner.write_setup(tmp_path, {"cases": data / "campaigns.parquet"}, {"cases": "start_date"})
    assert runner.run("question", NO_IMPORT, setup) == ("2021 0", None)
    assert runner.run("question", NO_FUNCTION, setup)[0].endswith(" rows")
    assert "returned nothing" in runner.run("question", "x = 1", setup)[1]  # not passed on as the answer "None"
    assert "KeyError" in runner.run("question", "return tables['nope']", setup)[1]


def upload_as_csv(tables, folder):
    return save_tables([(f"{name.title()}.csv", io.BytesIO(df.to_csv(index=False).encode())) for name, df in tables.items()], folder)


def test_uploaded_csvs_become_tables(small_dunnhumby, tmp_path):
    """dunnhumby as CSVs, the way people have them, gives back the same tables."""
    originals = {p.stem: pd.read_parquet(p) for p in (small_dunnhumby / "data").glob("*.parquet")}
    assert upload_as_csv(originals, tmp_path / "data") == []
    for name, df in originals.items():
        pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "data" / f"{name}.parquet"), df.reset_index(drop=True),
                                      check_dtype=False)
    dates = {t["Table"]: t["Dates"] for t in summarise(tmp_path / "data")}
    assert dates == {"transactions": "date", "campaigns": "start_date, end_date", "coupon_redemptions": "date",
                     "households": "", "products": ""}


def test_dates_are_recognised():
    df, notes = parse_dates(pd.DataFrame({
        "iso": ["2021-03-31T10:00:00+10:00", "2021-04-01T00:00:00Z"], "au": ["31/03/2021", "01/04/2021"],
        "us": ["03/31/2021", "04/01/2021"], "words": ["31 Mar 2021", None], "number": [20210331, 20210401],
        "unclear": ["03/04/2021", "05/06/2021"], "product_code": [20219999, 20210401], "price": [1.5, 2.0],
        "phone": ["0412-345-678", "0498-765-432"], "size": ["1-2", "3/4"], "flag": [True, False]}))
    found = {c: df[c][0].strftime("%Y-%m-%d") for c in df if pd.api.types.is_datetime64_any_dtype(df[c])}
    assert found == {**dict.fromkeys(["iso", "au", "us", "words", "number"], "2021-03-31"), "unclear": "2021-04-03"}
    assert len(notes) == 1 and "`unclear`" in notes[0] and "03 April 2021" in notes[0]


def test_bad_uploads_save_nothing(tmp_path):
    good = ("shops.csv", io.BytesIO("id;city\n1;Orléans\n".encode("cp1252")))  # Excel on Windows, semicolons
    for bad, message in [(("empty.csv", io.BytesIO(b"")), "could not be read"), (("cases.csv", io.BytesIO(b"a\n1\n")), "rename"),
                         (("Shops.csv", io.BytesIO(b"a\n1\n")), "rename"), (("none.csv", io.BytesIO(b"a,b\n")), "no rows")]:
        with pytest.raises(ValueError, match=message):
            save_tables([good, bad], tmp_path / "data")
        assert not (tmp_path / "data").exists()
    save_tables([good], tmp_path / "data")
    assert pd.read_parquet(tmp_path / "data" / "shops.parquet").city[0] == "Orléans"


def test_full_run_with_fake_ai(question):
    project = question("stop_shopping", lambda b: b.update(hints=["lapsing shoppers visit less often"]))
    ai = FakeAI([[("gap_ratio", GAP_RATIO), ("status_flag", LEAK), ("recency", BROKEN), ("hopeless", BROKEN)],
                 [("id_mod_7", NOISE)]],
                questions=[("when does the data I can see end?", LAST_DATE)],
                fixes={"recency": DAYS_SINCE_LAST})
    out, results, kept, ledger = run(project, rounds=2, ask=ai)

    status = {r["name"]: r["status"] for r in ledger}
    assert status["hopeless"] == "error"                # the agent couldn't fix it
    assert "fixed by the agent" in next(r["reason"] for r in ledger if r["name"] == "recency")
    assert status["status_flag"] in ("leak", "dropped")
    assert status["id_mod_7"] == "dropped"
    assert "status_flag" not in [f["name"] for f in kept]
    assert [f["helps"] for f in kept] == sorted((f["helps"] for f in kept), reverse=True)  # best first
    for name in ("report.md", "features.py", "ledger.csv"):
        assert (out / name).exists()
    assert set(results) == {"Random picks", "Without new features", "With featurelab's features"}
    assert "lapsing shoppers" in ai.prompts[0]
    assert "`as_of`, `known_at`, `stopped`" in ai.prompts[0]  # it is told which columns the past cases have
    # The agent's data question ran on the learning period only, and its answer reached the proposer.
    seen = re.search(r"last visit (\S+), (\d+) cases", ai.prompts[1])
    assert seen and seen.group(1) < "2021-04-01"


def test_second_question_needs_only_a_new_answer_sheet(question):
    out, results, kept, ledger = run(question("coupon_response"), rounds=1, ask=FakeAI([[("past_redemptions", PER_CASE)]]))
    assert ledger[0]["status"] in ("kept", "dropped")  # it ran: one value per case, in order
    report = (out / "report.md").read_text()
    picks, right = results["Random picks"]["picks"].sum(), results["With featurelab's features"]["business"].sum()
    assert "picked the 10% most likely" in report and f"**{right} of those picks were right**" in report
    assert f"| With featurelab's features | {right} of {picks} |" in report


def test_number_answers(question):
    def spend_next_30_days(brief):
        brief["answers"] |= {"kind": "number", "target": "spend"}
        brief["prediction"] = "How much will a household spend in the next 30 days?"
    project = question("stop_shopping", spend_next_30_days)
    (project / "make_answers.py").write_text('''import pandas as pd
def make_answers(tables):
    tx = tables["transactions"]
    months = []
    for as_of in pd.date_range("2020-06-01", "2021-10-01", freq="MS"):
        future = tx[(tx.date >= as_of) & (tx.date < as_of + pd.Timedelta(days=30))]
        spend = future.groupby("household_key").sales_value.sum()
        who = tx[(tx.date < as_of) & (tx.date >= as_of - pd.Timedelta(days=90))].household_key.unique()
        months.append(pd.DataFrame({"household_key": who, "as_of": as_of, "known_at": as_of + pd.Timedelta(days=30),
                                    "spend": spend.reindex(who, fill_value=0).to_numpy()}))
    return pd.concat(months, ignore_index=True)
''')
    out, results, kept, ledger = run(project, rounds=1, ask=FakeAI([[("gap_ratio", GAP_RATIO)]]))
    assert set(results) == {"Average of past answers", "Without new features", "With featurelab's features"}
    assert results["With featurelab's features"]["business"].mean() > 0  # an average error in dollars
    assert "On average, the prediction is off by" in (out / "report.md").read_text()


class FakeFramer:
    """Stands in for the framing agent's two calls. `days`: how far ahead it predicts, 30 when asked to change it."""

    def __init__(self, days=60):
        self.days = days

    def __call__(self, system, prompt, schema):
        if self.days == 30:  # it sees the earlier draft and what the person said
            assert "Use 30 days, not 60." in prompt and "in the next 60 days" in prompt and "def make_answers" in prompt
        if "First, read the tables" in prompt:
            if self.days == 60:
                assert "5,000 cards" in prompt and "4,000 cards" in prompt  # both documents were read
            return {"entity": "household_key",
                    "time_columns": [{"table": "transactions", "column": "date"}, {"table": "campaigns", "column": "start_date"},
                                     {"table": "coupon_redemptions", "column": "date"}],
                    "questions": [{"question": "households", "code": "def answer(tables):\n    return tables['transactions'].household_key.nunique()"}]}
        assert "households: 400" in prompt  # the data question ran locally and its answer was sent
        stop_shopping = (Path(__file__).parents[1] / "projects/dunnhumby/stop_shopping/make_answers.py").read_text()
        return {
            "name": "win_back", "goal": "Win back households before they leave.",
            "prediction": f"Will a household make no purchase in the next {self.days} days?",
            "case": "a recently active household on the 1st of a month", "case_id": ["household_key"],
            "target": "stopped", "kind": "yes_no", "make_answers_code": stop_shopping.split('"""', 2)[2].replace("60", str(self.days)),
            "columns": [{"table": "households", "column": "homeowner_desc", "decision": "use", "reason": "stable"},
                        {"table": "households", "column": "kid_category_desc", "decision": "hide", "reason": "changes"},
                        # mistakes a real AI makes: the ID column, the same column twice, a column that isn't there
                        {"table": "households", "column": "household_key", "decision": "use", "reason": "the ID"},
                        {"table": "households", "column": "household_key", "decision": "hide", "reason": "an ID"},
                        {"table": "households", "column": "homeowner_desc", "decision": "use", "reason": "stable"},
                        {"table": "households", "column": "age", "decision": "use", "reason": "made up"}],
            "hints": ["lapsing households visit less often"],
        }


def test_the_id_and_hidden_columns_are_never_features(question):
    """A brief that lists the ID or a hidden column among the columns to use still runs, without them."""
    def mistakes(brief):
        brief["use_columns"]["households"].insert(0, "household_key")
        brief["hidden_columns"] = ["households.homeowner_desc"]
    project = question("coupon_response", mistakes)
    assert not {"household_key", "homeowner_desc"} & set(load_brief(project)["use_columns"]["households"])
    out, *_ = run(project, rounds=1, ask=FakeAI([[("gap_ratio", GAP_RATIO)]]))
    assert (out / "report.md").exists()


def test_change_a_question(question):
    """The person's correction gives a new draft that keeps their settings; a failure or an undo leaves the old one."""
    project = question("stop_shopping")
    files = [project / "brief.yaml", project / "make_answers.py"]
    before = [f.read_text() for f in files]

    def broken(system, prompt, schema):
        raise RuntimeError("busy")
    with pytest.raises(RuntimeError):
        redraft(project, "Use 30 days, not 60.", ask=broken)
    assert [f.read_text() for f in files] == before and not previous(files[0]).exists()

    brief, problems = redraft(project, "Use 30 days, not 60.", ask=FakeFramer(days=30))
    assert "30 days" in brief["prediction"] and problems == []
    assert "30" in files[1].read_text() and "60" not in files[1].read_text()
    assert brief["name"] == "stop_shopping" and brief["loop"] == yaml.safe_load(before[0])["loop"]
    undo_change(project)
    assert [f.read_text() for f in files] == before and not previous(files[0]).exists()


def test_frame_then_run(small_dunnhumby, tmp_path):
    docs = tmp_path / "brief"
    docs.mkdir()
    (docs / "deck.md").write_text("[slide 2] Win back lapsing households. Budget: 5,000 cards.")
    (docs / "budget.eml").write_text("From: finance@example.com\nSubject: cards\n\nWe can only afford 4,000 cards.\n")
    project = tmp_path / "win_back"
    upload_as_csv({p.stem: pd.read_parquet(p) for p in (small_dunnhumby / "data").glob("*.parquet")}, tmp_path / "data")
    brief, problems = frame(project, docs=docs, data=tmp_path / "data", ask=FakeFramer())

    assert sorted(p.name for p in project.iterdir()) == ["brief.yaml", "make_answers.py"]
    saved = yaml.safe_load((project / "brief.yaml").read_text())
    assert saved["prediction"].startswith("Will a household")
    assert saved["hidden_columns"] == ["households.kid_category_desc"]
    assert saved["use_columns"] == {"households": ["homeowner_desc"]}
    assert saved["periods"]["compare_from"] < saved["periods"]["final_test_from"] and problems == []
    out, results, kept, ledger = run(project, rounds=1, ask=FakeAI([[("gap_ratio", GAP_RATIO)]]))
    assert (out / "report.md").exists()


OK = {"id": "i1", "status": "completed", "usage": {"total_input_tokens": 10, "total_output_tokens": 2},
      "steps": [{"type": "model_output", "content": [{"type": "text", "text": '{"ok": true}'}]}]}
DAILY = ("Rate limit exceeded for model x (limit: 20 requests per day on Free Tier). Please retry in 5h48m9s or upgrade")


@pytest.fixture
def gemini(monkeypatch):
    """The real Google SDK talking to a fake server. `replies` maps a model to its answers in order: a status
    code, a (code, message) or "stuck"; the last one repeats. Also returns the requests, the waits and the log."""
    import json
    from types import SimpleNamespace

    from google import genai
    try:
        import httpx
    except ImportError:
        import httpx2 as httpx  # what the Google SDK now installs

    from featurelab import agent

    g = SimpleNamespace(replies={}, sent=[], waits=[], log=[])

    def server(request):
        body = json.loads(request.content)
        g.sent.append(body)
        replies = g.replies.get(body["model"], [200])
        reply = replies.pop(0) if len(replies) > 1 else replies[0]
        if reply == "stuck":
            raise httpx.ReadTimeout("no answer")
        code, message = reply if isinstance(reply, tuple) else (reply, "high demand")
        return httpx.Response(code, json=OK if code == 200 else {"error": {"code": code, "message": message}})

    real_client = genai.Client
    monkeypatch.setattr(genai, "Client", lambda http_options: real_client(api_key="test", http_options={
        **http_options, "httpx_client": httpx.Client(transport=httpx.MockTransport(server))}))
    monkeypatch.setattr(agent.time, "sleep", g.waits.append)
    monkeypatch.setattr(agent, "_used_up", {})
    monkeypatch.setattr(agent, "_busy", {})
    monkeypatch.setattr(agent, "FREE_GEMINI_MODELS", ["a", "b", "c"])
    g.ask = lambda: agent.ask("system", "prompt", {"type": "object"}, {"model": "a"}, log=g.log.append)
    g.models = lambda: [r["model"] for r in g.sent]
    return g


def test_gemini_waits_when_busy(gemini):
    """A short busy spell (503) or the limit per minute (429) is waited out on the same model."""
    gemini.replies = {"a": [503, 200, (429, "limit per minute"), 200]}
    assert gemini.ask() == {"ok": True} and gemini.ask() == {"ok": True}
    assert gemini.waits == [15, 60] and gemini.models() == ["a"] * 4  # every request is logged, no hidden retries
    assert sum("sent to" in m for m in gemini.log) == 4
    last = gemini.sent[-1]
    assert last["system_instruction"] == "system" and last["input"] == "prompt" and last["store"] is False
    assert last["response_format"] == {"type": "text", "mime_type": "application/json", "schema": {"type": "object"}}


def test_gemini_switches_model(gemini):
    """Used up for the day: move on at once and don't ask that model again. Stuck or busy twice: move on too."""
    gemini.replies = {"a": [(429, DAILY)], "b": ["stuck", 200], "c": [200]}
    assert gemini.ask() == {"ok": True} and gemini.ask() == {"ok": True}
    assert gemini.models() == ["a", "b", "c", "c"] and gemini.waits == []


def test_gemini_skips_a_spare_that_does_not_exist(gemini):
    gemini.replies = {"a": [503], "b": [(404, "model not found")]}
    assert gemini.ask() == {"ok": True}
    assert gemini.models() == ["a", "a", "b", "c"]


def test_gemini_wrong_key_is_not_retried(gemini):
    gemini.replies = {"a": [(400, "API key not valid")]}
    with pytest.raises(Exception, match="API key not valid"):
        gemini.ask()
    assert gemini.models() == ["a"]


def test_gemini_says_so_when_nothing_is_left(gemini):
    gemini.replies = {m: [(429, DAILY)] for m in "abc"}
    with pytest.raises(RuntimeError, match="Used up for today: a, b, c"):
        gemini.ask()
    assert gemini.models() == ["a", "b", "c"] and gemini.waits == []


PAID = {  # provider: (library, its client, a good answer, what changes in one that stopped early)
    "claude": ("anthropic", "Anthropic",
               {"id": "m", "type": "message", "role": "assistant", "model": "x", "stop_reason": "end_turn", "stop_sequence": None,
                "content": [{"type": "text", "text": '{"ok": true}'}], "usage": {"input_tokens": 10, "output_tokens": 2}},
               {"stop_reason": "max_tokens"}),
    "openai": ("openai", "OpenAI",
               {"id": "r", "object": "response", "created_at": 0, "model": "x", "status": "completed", "error": None,
                "incomplete_details": None, "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
                "output": [{"type": "message", "id": "m", "role": "assistant", "status": "completed",
                            "content": [{"type": "output_text", "text": '{"ok": true}', "annotations": []}]}],
                "usage": {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12,
                          "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 0}}},
               {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}}),
}


@pytest.mark.parametrize("provider", PAID)
def test_claude_and_openai(provider, monkeypatch):
    """The real Claude and OpenAI libraries talking to a fake server: the request is right and the answer is read."""
    import importlib
    import json

    from featurelab import agent

    library, client_name, good, stopped = PAID[provider]
    module = importlib.import_module(library)
    http = importlib.import_module(module.DefaultHttpxClient.__mro__[1].__module__.split(".")[0])  # httpx or httpx2
    sent, reply = [], dict(good)

    def server(request):
        sent.append(json.loads(request.content))
        return http.Response(200, json=reply)

    real_client = getattr(module, client_name)
    monkeypatch.setattr(module, client_name, lambda **options: real_client(
        api_key="test", http_client=http.Client(transport=http.MockTransport(server)), **options))
    schema, log = agent.list_of(["name"]), []
    monkeypatch.setitem(agent.usage, "models", {})
    assert agent.ask("system", "prompt", schema, {"provider": provider}, log=log.append) == {"ok": True}
    assert sent[0]["model"] == agent.PROVIDERS[provider]["model"] and agent.usage["models"] == {sent[0]["model"]: 1}
    assert schema in (sent[0].get("output_config", {}).get("format", {}).get("schema"),
                      sent[0].get("text", {}).get("format", {}).get("schema"))
    assert any("10 tokens in, 2 out" in m for m in log)

    reply.update(stopped)
    with pytest.raises(RuntimeError, match="stopped early|no answer"):
        agent.ask("system", "prompt", schema, {"provider": provider, "model": "other"}, log=log.append)
    assert sent[-1]["model"] == "other"


def test_which_ai_is_used(monkeypatch):
    """What the person picks wins over brief.yaml; a saved model is not sent to another provider."""
    from featurelab import agent
    saved = {"provider": "claude", "model": "my-claude"}
    assert agent.choose() == {"provider": "gemini"}
    assert agent.choose(saved) == agent.choose(saved, "claude") == saved
    assert agent.choose(saved, "openai") == {"provider": "openai"}
    assert agent.choose(saved, "openai", "my-gpt") == {"provider": "openai", "model": "my-gpt"}
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="OPENAI_API_KEY"):
        agent.check_key({"provider": "openai"})
    with pytest.raises(SystemExit, match="Unknown AI provider"):
        agent.check_key({"provider": "opnai"})


def test_retry_time_is_read_from_the_message():
    from featurelab.agent import _retry_seconds
    assert _retry_seconds(DAILY) == 5 * 3600 + 48 * 60 + 9
    assert _retry_seconds("no time given") == 3600


def test_slow_request_says_it_is_waiting(monkeypatch):
    """A request that takes long reports progress while it runs."""
    import time

    from featurelab import agent

    real_join = agent.threading.Thread.join
    monkeypatch.setattr(agent.threading.Thread, "join", lambda self, timeout=None: real_join(self, 0.05))
    messages = []
    assert agent._send(lambda: time.sleep(0.2) or "done", "model", 10, messages.append) == "done"
    assert any("still waiting" in m for m in messages) and "answered in" in messages[-1]


def test_command_line_change_then_stop(small_dunnhumby, tmp_path, monkeypatch, capsys):
    """On the command line, the answer to "Is this the right question?" can be a correction."""
    drafts = iter([60, 60, 30, 30])
    monkeypatch.setenv("GEMINI_API_KEY", "not-used")
    monkeypatch.setattr(agent, "ask", lambda system, prompt, schema, *_, **__: FakeFramer(next(drafts))(system, prompt, schema))
    answers = iter(["Use 30 days, not 60.", "n"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    idea = "Win back households. Budget: 5,000 cards, or 4,000 cards."
    monkeypatch.setattr("sys.argv", ["featurelab", "run", str(tmp_path / "win_back"), idea, "--data", str(small_dunnhumby / "data")])
    cli()
    assert "in the next 30 days" in load_brief(tmp_path / "win_back")["prediction"]
    assert "Stopped" in capsys.readouterr().out and not (tmp_path / "win_back" / "runs").exists()
