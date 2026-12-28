"""featurelab in the browser: a business idea and the data in, the best features out.

    featurelab ui          (run it from the repository folder)

New question: describe the idea, the AI works out what to predict, you click "Find the best features".
Existing question: click "Find the best features", or read the results of earlier runs.
"""

import os
import re
import shutil
import time
from datetime import datetime
from pathlib import Path

import streamlit as st

from featurelab.agent import PROVIDERS, check_key, choose
from featurelab.data import load_brief, save_tables, summarise
from featurelab.frame import DOCUMENT_TYPES, frame, previous, redraft, undo_change
from featurelab.main import load_env, run, save_key

PROJECTS = Path(os.environ.get("FEATURELAB_PROJECTS", "projects")).resolve()
NEW = "New question"
UPLOAD = "Upload your data"

st.set_page_config(page_title="featurelab", page_icon="🧪", layout="centered")
st.html("""<style>
[data-testid="stDecoration"] {display: none}
[data-testid="stMainBlockContainer"] {padding-top: 3.5rem; max-width: 54rem}
[data-testid="stMetricValue"] {font-size: 1.9rem; font-weight: 600}
</style>""")
load_env()


def title(name):
    """my_shop/customers_leaving -> Customers leaving"""
    return Path(name).name.replace("_", " ").capitalize()


def has_key():
    try:
        check_key(ai)
    except SystemExit as e:
        st.error(str(e))
        return False
    return True


def show_error(e):
    st.error(str(e) if isinstance(e, SystemExit) else f"{type(e).__name__}: {e}")


def live_log(status):
    """One block of log lines, each with the minutes:seconds since the start. "Still waiting" updates its line in place."""
    started, lines, block = time.monotonic(), [], status.empty()

    def write(message):
        seconds = int(time.monotonic() - started)
        if lines and "still waiting" in message and "still waiting" in lines[-1]:
            lines.pop()
        lines.append(f"{seconds // 60:02d}:{seconds % 60:02d}  {message}")
        block.code("\n".join(lines), language=None, wrap_lines=True)
    return write


# ---------- sidebar: pick a question, the AI and its key ----------
if "next" in st.session_state:  # set after a new question is drafted, applied before the picker is drawn
    st.session_state["question"] = st.session_state.pop("next")
with st.sidebar:
    st.title("🧪 featurelab")
    questions = sorted(str(p.parent.relative_to(PROJECTS)) for p in PROJECTS.glob("*/*/brief.yaml"))
    choice = st.selectbox("Question", [NEW] + questions, key="question",
                          format_func=lambda q: q if q == NEW else f"{title(q)} ({Path(q).parent})")
    saved_ai = {} if choice == NEW else load_brief(PROJECTS / choice).get("ai")
    provider = st.selectbox("AI", list(PROVIDERS), index=list(PROVIDERS).index(choose(saved_ai)["provider"]),
                            format_func=lambda p: PROVIDERS[p]["name"], key=f"ai_{choice}")
    ai, info = choose(saved_ai, provider), PROVIDERS[provider]
    st.caption(ai.get("model") or info["model"])

    saved, changing = os.environ.get(info["key"]), st.session_state.get("changing") == provider
    if saved and not changing:
        c1, c2 = st.columns([3, 2], vertical_alignment="center")
        c1.markdown(":green[:material/check_circle:] Key saved")
        if c2.button("Change", use_container_width=True):
            st.session_state["changing"] = provider
            st.rerun()
    else:
        key = st.text_input("API key", type="password", key=f"key_{provider}", placeholder="Paste it here, then press Enter",
                            help=f"Saved in the .env file on this computer. Get one at {info['get_key']}")
        c1, c2 = st.columns(2)
        remove = saved and c1.button("Remove key", use_container_width=True)
        cancel = saved and c2.button("Cancel", use_container_width=True)
        if key.strip() or remove:
            save_key(info["key"], "" if remove else key)
        if key.strip() or remove or cancel:
            st.session_state.pop("changing", None)
            st.rerun()
        if not saved:
            st.markdown(f"[Get a key]({info['get_key']})")
    st.caption("Public data only: Google may use it." if provider == "gemini"
               else "Each search costs money on your account.",
               help="Sent to the AI: column names, a few example values, short summaries of the data, your documents and the "
                    "feature code. Never whole tables. For company data, get the company's approval first.")


def name_box(label, key):
    """A name typed by a person, as a folder name: "Customers leaving" -> customers_leaving"""
    return re.sub(r"\W+", "_", st.text_input(label, key=key)).strip("_").lower()


# ---------- your own data ----------
def upload_data():
    files = st.file_uploader("Data tables, one file per table", accept_multiple_files=True, type=["csv", "parquet"],
                             help="The files stay on this computer.")
    name = name_box("Name this data", "data_name")
    if st.button("Save the data", type="primary"):
        folder = PROJECTS / name / "data"
        if not files:
            return st.error("Add at least one CSV or Parquet file.")
        if not name:
            return st.error("Give the data a name.")
        if folder.exists():
            return st.error(f"There is already data called {name}: pick another name.")
        try:
            with st.spinner("Reading the files…"):
                notes = save_tables([(f.name, f) for f in files], folder)
        except ValueError as e:
            return st.error(str(e))
        st.session_state["next_data"], st.session_state["upload_notes"] = f"{name}/data", notes
        st.rerun()


# ---------- a new question ----------
def new_question():
    st.header("New question")
    datasets = sorted(str(p.relative_to(PROJECTS)) for p in PROJECTS.glob("*/data") if any(p.glob("*.parquet")))
    if "next_data" in st.session_state:  # just uploaded: select it
        st.session_state["data"] = st.session_state.pop("next_data")
    data = st.selectbox("Data", [UPLOAD] + datasets, key="data",
                        format_func=lambda d: d if d == UPLOAD else title(Path(d).parent))
    if data == UPLOAD:
        return upload_data()
    tables = summarise(PROJECTS / data)
    with st.expander(f"{len(tables)} table{'s' * (len(tables) != 1)}", expanded="upload_notes" in st.session_state):
        st.dataframe(tables, hide_index=True)
    for note in st.session_state.pop("upload_notes", []):
        st.info(note)
    if not any(t["Dates"] for t in tables):
        st.warning("No dates found. At least one table needs them, such as the date of each purchase.")
    idea = st.text_area("What does the business want to decide?",
                        placeholder="Example: we can call 200 customers a month. Which ones are about to leave?")
    uploads = st.file_uploader("Documents that explain the idea, such as a brief, email or slides (optional)",
                               accept_multiple_files=True, type=sorted(t[1:] for t in DOCUMENT_TYPES))
    name = name_box("Project name", "question_name")

    if st.button("Work out what to predict", type="primary"):
        project = PROJECTS / Path(data).parent / name
        if not name:
            return st.error("Give the project a name.")
        if project.exists():
            return st.error(f"projects/{project.relative_to(PROJECTS)} already exists: pick another name.")
        if not (idea.strip() or uploads):
            return st.error("Write the idea or add documents.")
        if not has_key():
            return
        docs = None
        if uploads:
            docs = project / "docs"
            docs.mkdir(parents=True)
            for f in uploads:
                (docs / f.name).write_bytes(f.getvalue())
        with st.status("Working out what to predict… keep this page open", expanded=True) as status:
            try:
                frame(project, idea.strip() or None, docs, PROJECTS / data, ai, log=live_log(status))
            except (Exception, SystemExit) as e:
                status.update(label="Stopped", state="error")
                if not (project / "brief.yaml").exists():
                    shutil.rmtree(project, ignore_errors=True)
                return show_error(e)
        st.session_state["next"] = str(project.relative_to(PROJECTS))
        st.rerun()


# ---------- is the prediction right? ----------
def check_question(project):
    """Yes starts the search (returns True). No asks what is wrong and has the AI draft the question again."""
    if st.session_state.get("changing_question") != choice:
        st.markdown("**Is this the right question?**")
        yes, no, undo = st.columns([4, 3, 3])
        if no.button("No, change it", use_container_width=True):
            st.session_state["changing_question"] = choice
            st.rerun()
        if previous(project / "brief.yaml").exists() and undo.button("Undo last change", use_container_width=True):
            undo_change(project)
            st.rerun()
        return yes.button("Yes, find the best features", type="primary", use_container_width=True)

    change = st.text_area("What should change?", placeholder="Use the next 30 days, not 60.", key="change")
    c1, c2, _ = st.columns([3, 2, 5])
    apply = c1.button("Change it", type="primary", use_container_width=True)
    if c2.button("Cancel", key="cancel_change", use_container_width=True):
        st.session_state.pop("changing_question")
        st.rerun()
    if apply and not change.strip():
        st.error("Say what should change.")
    elif apply and has_key():
        with st.status("Changing the question… keep this page open", expanded=True) as status:
            try:
                redraft(project, change.strip(), ai, log=live_log(status))
            except (Exception, SystemExit) as e:
                status.update(label="Stopped: the question is unchanged", state="error")
                return show_error(e)
        st.session_state.pop("changing_question")
        st.toast("Changed. Check the prediction again.")
        st.rerun()


# ---------- a question: predict line, search, results ----------
def question(project):
    brief = load_brief(project)
    a = brief["answers"]
    st.header(title(brief["name"]))
    st.write(brief["goal"])
    with st.container(border=True):
        st.caption("Prediction")
        st.markdown(f"**{brief['prediction']}**")
    for warning in brief.get("warnings") or []:
        st.warning(warning)
    with st.expander("Details"):
        used = [f"{t}.{c}" for t, cols in (brief.get("use_columns") or {}).items() for c in cols]
        p = brief["periods"]
        st.markdown(f"- Answer: {'yes or no' if a['kind'] == 'yes_no' else 'a number'}, for each {a['case']}\n"
                    f"- Columns used as they are: {', '.join(used) or 'none'}\n"
                    f"- Hidden (could give the answer away): {', '.join(brief.get('hidden_columns') or []) or 'none'}\n"
                    f"- Learns before {p['compare_from']}, tests features from {p['compare_from']}, "
                    f"final check from {p['final_test_from']}\n"
                    f"- Files: `{project.relative_to(PROJECTS.parent)}/brief.yaml` and `make_answers.py`")

    loop = brief["loop"]
    rounds = st.slider("Rounds", 1, 10, loop["rounds"],
                       help=f"The AI writes {loop['features_per_round']} features a round. It stops early after two rounds "
                            "with nothing new worth keeping.")
    search = check_question(project)
    if search and has_key():
        with st.status("Searching… keep this page open", expanded=True) as status:
            try:
                run(project, rounds, log=live_log(status), ai=ai)
                status.update(label="Done", state="complete", expanded=False)
            except (Exception, SystemExit) as e:
                status.update(label="Stopped", state="error")
                show_error(e)

    reports = sorted((project / "runs").glob("*/report.md"), reverse=True)
    if not reports:
        return
    st.divider()
    c1, c2 = st.columns([3, 2], vertical_alignment="bottom")
    c1.subheader("Results")
    label = lambda r: datetime.strptime(r.parent.name, "%Y%m%d-%H%M%S").strftime("%d %b %Y, %H:%M")  # noqa: E731
    out = c2.selectbox("Run", reports, format_func=label, label_visibility="collapsed").parent
    report, code = (out / "report.md").read_text(), (out / "features.py").read_text()
    predicted = re.search(r"\*\*Predicting:\*\* (.*)", report)
    if predicted and predicted[1].strip() != brief["prediction"].strip():
        st.warning(f"This run is from before the question changed. It predicted: {predicted[1]}")
    # The report's sections as tabs: best features, final test, everything tried.
    sections = dict(s.split("\n", 1) for s in report.split("\n## ")[1:])
    final = next((text for name, text in sections.items() if name.startswith("Result")), "")
    rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in final.splitlines() if line.startswith("|")]
    if rows:  # the final test in big numbers, one per approach
        st.caption(f"Final test: {rows[0][1][0].lower() + rows[0][1][1:]}")
        for column, row in zip(st.columns(len(rows) - 2), rows[2:]):
            column.metric(row[0].replace("With featurelab's", "With new"), row[1], border=True)
    names = {"Result": "Final test", "Everything": "All tried"}
    tabs = st.tabs([names.get(name.split()[0], name) for name in sections] + ["Code"])
    for tab, text in zip(tabs, sections.values()):
        tab.markdown(text)
    tabs[-1].code(code, language="python")
    c1, c2, c3 = st.columns(3)
    for column, name, text in [(c1, "report.md", report), (c2, "features.py", code), (c3, "ledger.csv", (out / "ledger.csv").read_text())]:
        column.download_button(name, text, name, icon=":material/download:", use_container_width=True)


if choice == NEW:
    new_question()
else:
    question(PROJECTS / choice)
