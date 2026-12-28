# featurelab

Give it a business idea and the data; it finds the best features.

- **An AI agent works out what to predict** from your idea (a sentence or documents), e.g. "Will a customer buy nothing in the next 60 days?"
- **An AI agent invents the features.** Each round it looks at the data, writes features as pandas code, fixes any that crash, and learns from what worked.
- **Fixed code judges them.** Each feature is tested on later months and kept only if it beats random noise; a second AI checks the kept ones for leaks.

It runs on Google Gemini's free tier by default. Claude and OpenAI (both paid) are a choice in the app.

After each search you get three files, which you can download in the app:

- `report.md`: the best features ranked, what each one measures and how much it helps, and the result on a final test nobody tuned against
- `features.py`: the best features as plain functions
- `ledger.csv`: every idea tried, its code, and why it was kept or dropped

## Try it in the browser

featurelab was built and tested on [dunnhumby's "The Complete Journey"](https://www.dunnhumby.com/source-files/): real grocery shopping by 2,500 households over two years. It is only the example; featurelab isn't tied to grocery data, and you can [use your own](#your-own-data). The dataset is free, but you download it yourself (registration needed): dunnhumby's terms don't allow it to be shared in this repo.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
featurelab ui
```

To try it with the dunnhumby data, download it from the link above and unzip its CSVs into `projects/dunnhumby/data/raw/` (create the folder), then run this before opening the app:

```bash
python scripts/prepare_dunnhumby.py     # turns the CSVs into the tables featurelab reads
```

In the app:

1. **Pick the AI** in the sidebar and paste its key once. Gemini's is free: https://aistudio.google.com/apikey. It is saved in `.env` on your computer, which git ignores.
2. **Choose the data:** "Dunnhumby" once you have prepared it, or upload your own tables.
3. **Say what the business wants to decide**, e.g. "We can call 200 customers a month. Which ones are about to leave?", and click **Work out what to predict**.
4. **Check the question.** If it is wrong, click **No, change it** and say what to change ("use 30 days, not 60"). If it is right, click **Yes, find the best features**.

![A question in the browser app](docs/ui.jpg)

## Your own data

In the app, choose **New question** and add your tables under **Upload your data**: one CSV or Parquet file per table (purchases, customers, products...). featurelab saves them in `projects/<name>/data/` on your computer and shows which columns it read as dates. You can also put `.parquet` files in that folder yourself.

- **Dates are needed.** At least one table must say when things happened, over several months: featurelab learns from the past and tests on later months. Tables that only describe something (customers, products) don't need one.
- **Tables need a shared ID**, such as a customer number.
- Dates like 03/04/2021 are read as day/month unless the column shows otherwise; the app tells you when it had to guess.

## From the command line

Same install. If you haven't saved a key in the app, put it in `.env` yourself:

```bash
cp .env.example .env     # then paste the key of the AI you use; Gemini's is free: https://aistudio.google.com/apikey
```

```bash
featurelab run projects/my_shop/leaving "Which customers will leave in the next 60 days?" --data projects/my_shop/data
featurelab run projects/my_shop/gift_cards --docs brief/ --data projects/my_shop/data   # Word, PDF, PowerPoint, Markdown, text or emails
featurelab run projects/my_shop/leaving     # a project that already exists: search again
featurelab run projects/my_shop/leaving --provider openai   # the same with another AI (gemini, claude or openai)
```

A new project shows what it will predict and asks before searching (`--yes` skips the question).
From a notebook: `from featurelab.main import run; run("projects/my_shop/leaving", rounds=3)`.

Tests (offline, with a fake AI, on 400 dunnhumby households): `pytest`. They skip until the dunnhumby data is prepared.

## A project

| File | Written by | What it is |
|---|---|---|
| `brief.yaml` | the AI (to correct it, use **No, change it** or edit it) | the idea, what to predict, the tables, which columns to use or hide; every field is explained in [`projects/brief.template.yaml`](projects/brief.template.yaml) |
| `make_answers.py` | the AI (edit if needed) | builds the answer sheet: one row per past case with the entity, the decision date, and what happened |
| `answers.parquet` | featurelab | the answer sheet |
| `runs/` | featurelab | the results: one folder per search, named after its start time, e.g. `runs/20261228-144231/` |

Answers can be yes/no or a number. Git ignores everything you add to `projects/`, so your data, questions and results stay on your computer.

## The code

| File | What it does |
|---|---|
| `featurelab/main.py` | The search loop, the ranking, the final test, the report, the commands. Read this first |
| `featurelab/frame.py` | The framing agent: reads the idea or documents and the tables, works out what to predict |
| `featurelab/agent.py` | The feature agent (explore the data, propose features, fix broken ones), the leak reviewer, and the calls to Gemini, Claude or OpenAI |
| `featurelab/judge.py` | Fixed LightGBM model; tests each feature on later months against random noise |
| `featurelab/runner.py` | Runs AI-written code in a separate process with a timeout; features only see past rows, never answers |
| `featurelab/data.py` | Reads the brief and tables; saves uploaded tables and finds their dates; splits cases by date; automatic checks |
| `featurelab/app.py` | The browser app; it calls the same functions as the command |
| `scripts/prepare_dunnhumby.py` | Turns the dunnhumby CSVs into tables with dates |

## AI provider

Pick one in the app's sidebar, with `--provider` on the command line, or in a project's `brief.yaml` (`ai: {provider: claude}`). You need a key for only the one you use.

| Provider | Cost | Default model | Key in `.env` |
|---|---|---|---|
| `gemini` (default) | free, with daily limits | `gemini-3.8-flash` | `GEMINI_API_KEY`: https://aistudio.google.com/apikey |
| `claude` | paid | `claude-opus-5-6` | `ANTHROPIC_API_KEY`: https://platform.claude.com/keys/api-keys |
| `openai` | paid | `gpt-6.2-sol` | `OPENAI_API_KEY`: https://platform.openai.com/api-keys |

For another model, use `--model` or add `model: ...` in `brief.yaml`. Gemini has been used for real searches; Claude and OpenAI have so far only been tested against a stand-in server.

Google changes which Gemini models are free: check https://aistudio.google.com. Each free model has its own daily limit (20 requests for some). When one is used up, stays busy or gives no answer within 3 minutes, featurelab moves on to the next in `FREE_GEMINI_MODELS` (`featurelab/agent.py`); the report says which models answered. The log on screen (also saved as `runs/<time>/log.txt`) shows every request, how long it took, and at the end where the time went.

On the free tier Google may use what is sent to improve its products, and its terms say not to send confidential data. featurelab sends column names, a few example values, short summaries the agent asks for (counts and averages from the learning period), the documents and the feature code, never whole tables. That is fine for public data like dunnhumby; company data needs a paid provider and the company's approval.

## Design

How it works and why: [`docs/design.md`](docs/design.md).

## Limits

- It answers yes/no and "how much" questions only.
- At least one table must have dates, over several months.
- Very large data won't work: all the tables must fit in the computer's memory.
- The AI's code runs on your computer with a time limit, but nothing stops it from opening other files or using the internet. Don't run it on a computer that holds sensitive files.

The [design doc](docs/design.md#limits) explains these and the others, and what to do about each.
