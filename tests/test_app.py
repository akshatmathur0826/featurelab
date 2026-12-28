"""The browser app, driven like a person would: pick a dunnhumby question and find its best features.
The AI is faked, so no key is needed."""

import shutil
from pathlib import Path

from streamlit.testing.v1 import AppTest

from conftest import QUESTIONS
from featurelab import agent
from test_featurelab import GAP_RATIO, FakeAI, FakeFramer

APP = str(Path(__file__).resolve().parents[1] / "featurelab" / "app.py")


YES = "Yes, find the best features"


def button(at, label):
    return next(b for b in at.button if b.label == label)


def test_app_from_question_to_best_features(small_dunnhumby, tmp_path, monkeypatch):
    shutil.copytree(small_dunnhumby / "data", tmp_path / "dunnhumby" / "data")
    shutil.copytree(QUESTIONS / "stop_shopping", tmp_path / "dunnhumby" / "stop_shopping")
    monkeypatch.setenv("FEATURELAB_PROJECTS", str(tmp_path))
    monkeypatch.chdir(tmp_path)  # a typed key is saved in .env here, not in the real one
    monkeypatch.setenv("GEMINI_API_KEY", "not-used")  # the AI below is fake
    fake = FakeAI([[("gap_ratio", GAP_RATIO)]])
    monkeypatch.setattr(agent, "ask", lambda system, prompt, schema, **_: fake(system, prompt, schema))

    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    assert "New question" in [h.value for h in at.header]

    assert at.selectbox(key="data").value == "Upload your data"  # the example data is a choice, not the default
    button(at, "Save the data").click().run()
    assert "Add at least one" in at.error[0].value and not at.exception
    at.selectbox(key="data").select("dunnhumby/data").run()
    assert [t["Dates"] for t in at.dataframe[0].value.to_dict("records")].count("") == 2  # households and products
    button(at, "Work out what to predict").click().run()
    assert "Give the project a name" in at.error[0].value
    # A name is typed the way people write it and becomes a folder name.
    monkeypatch.setattr(agent, "ask", lambda system, prompt, schema, *_: FakeFramer()(system, prompt, schema))
    at.text_area[0].set_value("Win back lapsing households. Budget: 5,000 cards, or 4,000 cards.").run()
    at.text_input(key="question_name").set_value("Customers leaving!").run()
    button(at, "Work out what to predict").click().run()
    assert not at.exception and at.selectbox(key="question").value == "dunnhumby/customers_leaving"
    monkeypatch.setattr(agent, "ask", lambda system, prompt, schema, **_: fake(system, prompt, schema))

    at.selectbox(key="question").select("dunnhumby/stop_shopping").run()
    assert any("make no purchase in the next 60 days" in m.value for m in at.markdown)
    # Another AI can be picked. Without its key the search doesn't start, and nothing of Gemini's is lost.
    monkeypatch.setenv("OPENAI_API_KEY", "")  # monkeypatch puts back whatever the app changes
    at.selectbox(key="ai_dunnhumby/stop_shopping").select("openai").run()
    assert "costs money" in at.sidebar.caption[-1].value
    button(at, YES).click().run()
    assert "OPENAI_API_KEY" in at.error[0].value
    # A typed key is saved for next time and can be changed or removed.
    (tmp_path / ".env").write_text("# my keys\nOTHER=1\nOPENAI_API_KEY=old\n")
    at.text_input(key="key_openai").set_value(" typed ").run()
    assert (tmp_path / ".env").read_text() == "# my keys\nOTHER=1\nOPENAI_API_KEY=typed\n"
    assert (tmp_path / ".env").stat().st_mode & 0o777 == 0o600
    assert not [t for t in at.text_input if t.label == "API key"]
    at.selectbox(key="ai_dunnhumby/stop_shopping").select("gemini").run()
    assert "Public data only" in at.sidebar.caption[-1].value
    at.selectbox(key="ai_dunnhumby/stop_shopping").select("openai").run()
    button(at, "Change").click().run()
    button(at, "Cancel").click().run()
    assert "OPENAI_API_KEY=typed" in (tmp_path / ".env").read_text()
    button(at, "Change").click().run()
    button(at, "Remove key").click().run()
    assert "OPENAI" not in (tmp_path / ".env").read_text()
    at.text_input(key="key_openai").set_value("typed").run()

    at.slider[0].set_value(1).run()
    button(at, YES).click().run()
    assert not at.exception and not at.error
    page = "\n".join(m.value for m in at.markdown)
    assert [t.label for t in at.tabs] == ["Best features", "Final test", "All tried", "Code"]
    assert len(at.metric) == 3 and "gap_ratio" in page
    assert "AI: gpt-6.2-sol" in page  # the report names the AI that was picked

    # "No, change it": the AI drafts the question again, the old results say they are old, and it can be undone.
    monkeypatch.setattr(agent, "ask", lambda system, prompt, schema, *_: FakeFramer(days=30)(system, prompt, schema))
    button(at, "No, change it").click().run()
    button(at, "Change it").click().run()
    assert "Say what should change" in at.error[0].value
    at.text_area(key="change").set_value("Use 30 days, not 60.").run()
    button(at, "Change it").click().run()
    assert not at.exception and [e.value for e in at.error] == []
    assert "**Will a household make no purchase in the next 30 days?**" in [m.value for m in at.markdown]
    assert any("before the question changed" in w.value for w in at.warning)
    button(at, "Undo last change").click().run()
    at.run()  # older Streamlit versions keep removed buttons in the test's page until the next run
    assert any("in the next 60 days" in m.value for m in at.markdown)
    assert not at.warning and "Undo last change" not in [b.label for b in at.button]
