"""Everything that talks to the AI during the search: the feature agent (explore, propose, fix)
and the blind leakage reviewer.
The framing agent's prompts are in frame.py; all of them go through `ask`.

The AI never runs code itself. Its data questions run on this computer, on the learning period only,
so it never sees the months features are judged on.
The provider is a setting in brief.yaml (`ai: {provider: gemini | claude | openai, model: ...}`), or picked in the app.
"""

import json
import os
import re
import threading
import time

# To add a provider: a line here, and a function like _ask_openai that returns (text, tokens in, tokens out).
PROVIDERS = {
    "gemini": {"name": "Google Gemini (free)", "model": "gemini-3.8-flash", "key": "GEMINI_API_KEY",
               "get_key": "https://aistudio.google.com/apikey"},
    "claude": {"name": "Claude (paid)", "model": "claude-opus-5-6", "key": "ANTHROPIC_API_KEY",
               "get_key": "https://platform.claude.com/keys/api-keys"},
    "openai": {"name": "OpenAI (paid)", "model": "gpt-6.2-sol", "key": "OPENAI_API_KEY",
               "get_key": "https://platform.openai.com/api-keys"},
}
# Free models to switch to when the chosen one is used up or busy, strongest first by Google's descriptions.
FREE_GEMINI_MODELS = ["gemini-4-hydrogen", "gemini-helium", "gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite"]
TIMEOUT = 180  # seconds before a Gemini request counts as stuck
PAID_TIMEOUT = 300  # the same for Claude and OpenAI, which get one more try
_used_up, _busy = {}, {}  # model -> the time from which it is worth trying again
# Totals for one run: for the end of the report and the "where the time went" line.
usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "ai_seconds": 0.0, "pause_seconds": 0.0,
         "models": {}}


def choose(saved=None, provider=None, model=None):
    """The AI to use: what the person picked, else what brief.yaml says, else free Gemini."""
    saved = {"provider": "gemini", **(saved or {})}
    if provider and provider != saved["provider"]:
        saved = {"provider": provider}  # the saved model belongs to another provider
    return {**saved, **({"model": model} if model else {})}


def check_key(settings=None):
    """Stop early, with instructions, if the AI provider is unknown or has no key."""
    provider = choose(settings)["provider"]
    if provider not in PROVIDERS:
        raise SystemExit(f"Unknown AI provider `{provider}`: use {', '.join(PROVIDERS)}.")
    p = PROVIDERS[provider]
    if not os.environ.get(p["key"]):
        raise SystemExit(f"No key for {p['name']}: get one at {p['get_key']}, then paste it in the app's sidebar "
                         f"or put {p['key']}=... in .env (see .env.example).")


def ask(system, prompt, schema, settings=None, log=print):
    """One AI call that returns JSON matching `schema`. `log` hears when the request is sent, every 15 s while
    it waits, and when the answer arrives."""
    settings = choose(settings)
    provider = settings["provider"]
    model = settings.get("model") or PROVIDERS[provider]["model"]
    if provider == "gemini":
        text, tokens_in, tokens_out = _ask_gemini(model, system, prompt, schema, log)
    else:
        call = {"claude": _ask_claude, "openai": _ask_openai}[provider]
        text, tokens_in, tokens_out = _send(lambda: call(model, system, prompt, schema), model, len(system) + len(prompt), log)
        log(f"  {tokens_in:,} tokens in, {tokens_out:,} out")
        usage["models"][model] = usage["models"].get(model, 0) + 1
    usage["calls"] += 1
    usage["input_tokens"] += tokens_in
    usage["output_tokens"] += tokens_out
    return json.loads(text)


def _send(call, model, size, log):
    """Send one request and wait for it, saying so every 15 s, so a slow request never looks like a frozen app."""
    result = {}

    def work():
        try:
            result["value"] = call()
        except Exception as e:
            result["error"] = e

    log(f"  sent to {model} ({size:,} characters), waiting for the answer")
    started = time.monotonic()
    request = threading.Thread(target=work, daemon=True)
    request.start()
    try:
        while True:
            request.join(15)
            seconds = time.monotonic() - started
            if not request.is_alive():
                break
            log(f"  still waiting for {model}: {seconds:.0f} s")
    finally:
        usage["ai_seconds"] += time.monotonic() - started
    if "error" in result:
        log(f"  {model} failed after {seconds:.0f} s")
        raise result["error"]
    log(f"  {model} answered in {seconds:.0f} s")
    return result["value"]


def _ask_gemini(model, system, prompt, schema, log=print):
    """Ask `model`, or the next free Gemini model if it is used up for the day, busy or stuck.
    Each model has its own daily limit. Returns (text, tokens in, tokens out)."""
    from google import genai

    # Reads GEMINI_API_KEY. By default the library has no time limit and quietly retries 5 times: here every
    # try is made below instead, where it is logged.
    client = genai.Client(http_options={"retry_options": {"attempts": 1}})
    models = [model] + [m for m in FREE_GEMINI_MODELS if m != model]
    for sweep in range(3):  # go through the models up to 3 times, with a break in between
        if sweep:
            if all(_used_up.get(m, 0) > time.time() for m in models):
                break
            log("  every Gemini model left is busy: trying them again in 120 s")
            _pause(120)
        for name in models:
            if _used_up.get(name, 0) > time.time() or (sweep == 0 and _busy.get(name, 0) > time.time()):
                continue
            for last_try in (False, True):
                try:
                    response = _send(lambda: client.interactions.create(
                        model=name,
                        system_instruction=system,
                        input=prompt,
                        response_format={"type": "text", "mime_type": "application/json", "schema": schema},
                        store=False,  # each call stands alone, so Google need not keep a copy of it
                        timeout=TIMEOUT,
                    ), name, len(system) + len(prompt), log)
                except Exception as e:  # the Interactions API's error classes are not public, so go by the status code
                    code, said = getattr(e, "status_code", None), " ".join(str(e).split())
                    stuck = "timeout" in type(e).__name__.lower()
                    if code == 429 and "per day" in said.lower():
                        _used_up[name] = time.time() + _retry_seconds(said)
                        log(f"  {name} is used up for today, moving on to the next model. Google says: {said[:200]}")
                        break
                    if code in (400, 404) and name != model:  # one of our spares, not the model that was asked for
                        _used_up[name] = time.time() + 86400
                        log(f"  {name} can't be used, moving on to the next model. Google says: {said[:200]}")
                        break
                    if code not in (429, 500, 503, 504) and not stuck:
                        raise
                    if stuck or last_try:
                        _busy[name] = time.time() + 600
                        log(f"  {name} {f'gave no answer in {TIMEOUT} s' if stuck else f'is still busy (error {code})'}, "
                            "moving on to the next model (this one gets a 10-minute rest)")
                        break
                    wait = 60 if code == 429 else 15  # 429 here is the limit per minute
                    log(f"  {name} is {'at its limit per minute' if code == 429 else 'busy'} (error {code}): "
                        f"trying again in {wait} s. Google says: {said[:200]}")
                    _pause(wait)
                    continue
                if response.status != "completed" or not response.output_text:
                    raise RuntimeError(f"Gemini returned no answer: status {response.status}, {response.errors or 'no error given'}")
                u = response.usage
                log(f"  {u.total_input_tokens or 0:,} tokens in, {u.total_thought_tokens or 0:,} thinking, "
                    f"{u.total_output_tokens or 0:,} written")
                usage["models"][name] = usage["models"].get(name, 0) + 1
                return (response.output_text, u.total_input_tokens or 0,
                        (u.total_output_tokens or 0) + (u.total_thought_tokens or 0))
    used_up = [m for m in models if _used_up.get(m, 0) > time.time()]
    raise RuntimeError("No free Gemini model could answer. " + (f"Used up for today: {', '.join(used_up)}. " if used_up else "")
                       + (f"Busy: {', '.join(m for m in models if m not in used_up)}. " if len(used_up) < len(models) else "")
                       + "Try again later.")


def _pause(seconds):
    time.sleep(seconds)
    usage["pause_seconds"] += seconds


def _retry_seconds(message):
    """Google's "Please retry in 5h48m9s" in seconds; an hour if it doesn't say."""
    found = re.search(r"retry in (?:(\d+)h)?(?:(\d+)m)?(?:([\d.]+)s)?", message)
    hours, minutes, seconds = (float(x or 0) for x in found.groups()) if found else (0, 0, 0)
    return hours * 3600 + minutes * 60 + seconds or 3600


def _ask_claude(model, system, prompt, schema):
    import anthropic

    client = anthropic.Anthropic(timeout=PAID_TIMEOUT, max_retries=1)  # reads ANTHROPIC_API_KEY
    response = client.beta.messages.create(
        model=model,
        max_tokens=16000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",  # if this model declines, the API retries on a fallback model
        output_config={"effort": "high", "format": {"type": "json_schema", "schema": schema}},
        system=system,
        messages=[{"role": "user", "content": prompt}],
    )
    if response.stop_reason in ("refusal", "max_tokens"):
        raise RuntimeError(f"Claude stopped early: {response.stop_reason}")
    text = next(block.text for block in response.content if block.type == "text")
    return text, response.usage.input_tokens, response.usage.output_tokens


def _ask_openai(model, system, prompt, schema):
    import openai

    client = openai.OpenAI(timeout=PAID_TIMEOUT, max_retries=1)  # reads OPENAI_API_KEY
    response = client.responses.create(
        model=model,
        instructions=system,
        input=prompt,
        text={"format": {"type": "json_schema", "name": "answer", "schema": schema, "strict": True}},
        store=False,  # each call stands alone, so OpenAI need not keep a copy of it
    )
    if response.status != "completed" or not response.output_text:
        raise RuntimeError(f"OpenAI returned no answer: status {response.status}, "
                           f"{response.error or response.incomplete_details or 'it may have declined'}")
    return response.output_text, response.usage.input_tokens, response.usage.output_tokens


def list_of(item_properties, enums=None):
    """JSON schema for {"items": [ {item_properties...}, ... ]}; every property is a string."""
    props = {k: {"type": "string", **({"enum": enums[k]} if enums and k in enums else {})} for k in item_properties}
    item = {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}
    return {"type": "object", "properties": {"items": {"type": "array", "items": item}},
            "required": ["items"], "additionalProperties": False}


def _setting(brief, model_columns, data_description, hints):
    """What the feature agent always knows: the question, the data, and how features are written."""
    entity, answers = brief["entity"], brief["answers"]
    extra = [c for c in answers.get("case_id", [entity]) if c != entity]
    return f"""Business idea: {brief['goal'].strip()}
We predict: {brief['prediction']} ({'yes/no' if answers['kind'] == 'yes_no' else 'a number'})
One case = {answers['case']}, decided at the moment `as_of`. The answer column is `{answers['target']}`.
A LightGBM model learns on earlier cases and is judged on later ones.
It already has these columns: {', '.join(model_columns) or 'none yet'}.

## Data
{data_description}

## Ideas from the business
{chr(10).join(f'- {h}' for h in hints) or 'None.'}

## How a feature is written
```python
import pandas as pd

def compute(cases, tables, as_of):
    # cases: the cases decided at this as_of (columns: `{entity}`, `as_of`{''.join(f', `{c}`' for c in extra)}); never the answer
    # tables: dict of DataFrames; dated tables only contain rows before as_of
    # return: a pandas Series of numbers indexed by `{entity}` (index named `{entity}`),
    #         or one number per row of `cases`, in order
```
- pandas and numpy only. Return numbers (counts, ratios, days, shares), not text.
- Use lookback windows relative to as_of (e.g. last 30 / 90 / 180 days).
- Undated tables are passed whole: don't use columns that could describe a later state.
- Keep it vectorised; it runs once per decision moment."""


def _tried(ledger):
    return "\n".join(f"- `{r['name']}` ({r['status']}): {r['meaning']} -> {r['reason']}" for r in ledger) or "Nothing yet."


def explore(brief, model_columns, data_description, hints, ledger, case_columns, ask):
    """The agent looks at the data before it proposes. Returns up to 3 {question, code}; the code runs on this
    computer, on the learning period only, and only its short text answer goes back to the agent."""
    prompt = f"""{_setting(brief, model_columns, data_description, hints)}

## Features tried so far
{_tried(ledger)}

Before proposing new features, check the data. Write up to 3 questions whose answers would help you find features
that add information, e.g. "do households who redeemed before shop differently in the weeks before a campaign?".
`tables` holds the learning period only: dated tables up to its end, and `tables["cases"]`, one row per past case with
the columns {', '.join(f'`{c}`' for c in case_columns)}; the answer is `{brief['answers']['target']}`.
Each question is a complete Python function that returns a short text (a few numbers or a small table):
```python
import pandas as pd

def answer(tables):
    cases = tables["cases"]
    return cases["{brief['answers']['target']}"].describe().to_string()
```
When you merge a table into `cases`, take only the columns you need from it: pandas renames columns that both have
(`x` becomes `x_x` and `x_y`)."""
    system = "You explore data before engineering features. You write small pandas snippets that summarise what you need to know."
    return ask(system, prompt, list_of(["question", "code"]))["items"][:3]


def propose(brief, model_columns, data_description, hints, ledger, findings, how_many, ask):
    """Ask for new features. Returns a list of {name, meaning, code}."""
    prompt = f"""{_setting(brief, model_columns, data_description, hints)}

## What you found in the data
{findings or 'Nothing asked.'}

## Features tried so far
{_tried(ledger)}

Propose {how_many} new features that add information the model doesn't have yet. Don't repeat earlier ideas.
`meaning` says in one plain sentence what the feature measures, for a business reader."""
    system = "You are an expert feature engineer for tabular machine learning. You write features as small pandas functions."
    return ask(system, prompt, list_of(["name", "meaning", "code"]))["items"][:how_many]


def fix(brief, model_columns, data_description, broken, ask):
    """The agent repairs features whose code crashed. `broken`: [{name, code, error}]. Returns {name: new code}."""
    listing = "\n\n".join(f"### `{b['name']}`\n```python\n{b['code']}\n```\nError: {b['error']}" for b in broken)
    prompt = f"""{_setting(brief, model_columns, data_description, [])}

These features crashed. Fix each one so it runs, keeping its idea.

{listing}"""
    system = "You fix broken pandas feature code. Keep the idea, change only what is needed to make it run."
    return {f["name"]: f["code"] for f in ask(system, prompt, list_of(["name", "code"]))["items"]}


def review(brief, features, ask):
    """A separate call that checks features for leakage, without seeing any scores.
    Returns {feature name: (verdict, reason)}; verdict is "ok" or "leak"."""
    code = "\n\n".join(f"### `{f['name']}`\n```python\n{f['code']}\n```" for f in features)
    tables = "\n".join(f"- `{name}`: " + (f"dated by `{spec['time_column']}`, only rows before as_of" if spec.get("time_column")
                                         else "undated, NOT filtered by date") for name, spec in brief["tables"].items())
    prompt = f"""These features predict, for each case at its decision moment `as_of`: {brief['prediction']}

Tables:
{tables}

{code}

For each feature, answer "leak" if it uses information that would not be known at as_of
(for example an undated column holding today's status, an all-time total, or the answer in disguise), otherwise "ok"."""
    system = "You review machine-learning features for leakage only. You never see performance numbers."
    answers = ask(system, prompt, list_of(["name", "verdict", "reason"], {"verdict": ["ok", "leak"]}))["items"]
    return {a["name"]: (a["verdict"], a["reason"]) for a in answers}
