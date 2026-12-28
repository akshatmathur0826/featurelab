# featurelab: design document

> Updated 24 Dec 2026.

## Summary

Give featurelab a business idea and the data; it finds the best features.

**The problem.** Feature engineering takes a lot of a modelling project's time, and many good ideas are never tested. Automated features are also hard to trust, because some look good only by luck or because they accidentally use information from the future.

**What featurelab does.** AI agents work out what to predict, study the data and write the features. Fixed Python code tests every feature on later months, so the AI never decides what is kept on performance.

**What it can't do.** It can't find a pattern that isn't in the data. Sometimes the right answer is "no feature helped".

## Who uses it

| Who | What they do |
| --- | --- |
| Business teams | Bring the idea, as one sentence or existing documents, and read the report |
| Data scientists and analysts | Prepare the tables, check the prediction makes sense, run the search, reuse the best features |

It runs in the browser (`featurelab ui`) or from the command line (`featurelab run`).

The data is one table per file. In the browser, people upload CSV or Parquet files; featurelab saves them on their computer and shows which columns hold dates.

## How it works

```mermaid
flowchart TD
    A["Business idea + tables"] --> B["AI works out what to predict"]
    B --> C{"Person: is this the right question?"}
    C -- "No, change it" --> B
    C -- Yes --> D["AI looks at the data"]
    D --> E["AI writes a few new features"]
    E --> F["Code runs them, AI fixes any that crash"]
    F --> G["Code tests each one on later months"]
    G --> H["A second AI checks the kept ones for leaks"]
    H -- next round --> D
    H -- finished --> I["Rank the best features and run one final test"]
    I --> J["Report + feature code"]
```

## Step 1: work out what to predict

The **framing agent** reads the idea and the tables, asks the data up to 5 questions, and turns the idea into one plain prediction:

> **Idea:** "We want to win back customers before we lose them."
> **I'll predict:** Will a customer leave in the next 60 days?

The idea can be a sentence or a folder of documents (Word, PDF, PowerPoint, Markdown, text or emails). The agent writes two files, both editable:

- `brief.yaml`: the idea, the prediction, the tables, and which columns to use or hide
- `make_answers.py`: code that builds the **answer sheet**

### The answer sheet

**Why we need it.** A model learns from past examples where the outcome is already known. Business data records events, such as sales, payments or visits, but it often doesn't hold the answer to the question being asked.

**What it does.** It turns the raw data into a list of past cases, each with its answer. Every row has the same three parts, whatever the question:

| Business question | Who or what | Prediction date | What happened next (the answer) |
| --- | --- | --- | --- |
| Which customers will leave? | a customer | the 1st of each month | left within 60 days (yes/no) |
| Which invoices will be paid late? | an invoice | the day it is sent | paid late (yes/no) |
| How much will each store sell? | a store | the start of each week | sales that week (number) |

**How it helps.**

- **The model learns from it.** The earlier rows are its examples.
- **It shows which features work.** The later rows are like an exam's answer key: the model predicts, then its predictions are compared with what really happened.
- **It keeps the test fair.** Each row records the prediction date (`as_of`) and when the answer became known (`known_at`), so the model can't learn from an answer before it was known.

### Automatic checks

Code checks that there are enough cases, that each answer comes after its prediction date, that there are no duplicates or empty months, and that no single column gives the answer away. Failed checks are shown to the person; they don't stop the search.

### The person's check

Before any search, the app shows the prediction and asks **"Is this the right question?"** If it isn't, the person says what to change in plain words, such as "use 30 days, not 60". The framing agent then drafts both files again and shows the new prediction to check. The last change can be undone.

## Step 2: search for features

The **feature agent** works in rounds, up to 6 by default. It writes 5 features per round by default, which is a starting guess you can change in `brief.yaml`. The number kept depends on how many pass the tests. Each round:

1. **Look.** It asks the data up to 3 questions, such as "do customers become less active before they leave?"
2. **Write.** It proposes features, each with a name, a plain-language meaning and pandas code.
3. **Fix.** If a feature crashes, the agent sees the error and gets one chance to repair it.
4. **Test.** Fixed code decides whether each feature is kept (Step 3).
5. **Review.** A second AI call, which sees no scores, reads the code of the kept features and removes any that use information from the future.

The agent sees the results of every earlier feature, so later rounds build on what worked. The search stops early after two rounds in a row with nothing new.

A round uses at most 4 AI calls, so a full search uses at most 24, plus 2 or more to work out the prediction for a new project, and the same again each time the person changes it.

## Step 3: decide which features are kept

Past cases are split by date. For a new project this is automatic:

| Period | Used for |
| --- | --- |
| First 60% of months | Learning, and the agent's data questions during the search |
| Next 25% | Comparing features |
| Last 15% | One final test, never used to choose features |

Each comparison month is predicted by a model that has learned only from answers already known by then, as in real use.

A feature is kept only if it passes both tests:

- **It beats luck.** Code adds columns of random numbers and measures how much they seem to help. A real feature must help more than that.
- **It helps consistently.** It must improve more than half the comparison months.

At the end, kept features that no longer add anything because others cover the same information are removed. The rest are ranked by how much worse the model gets without each one.

The model is the same for every feature: LightGBM with fixed settings (150 trees, learning rate 0.05, 15 leaves, at least 50 cases per leaf).

## Step 4: report

| File | What it is |
| --- | --- |
| `report.md` | The best features ranked, what each measures, how much it helps, and the final test |
| `features.py` | The best features as Python functions, ready to reuse |
| `ledger.csv` | Every idea tried, its code, and why it was kept or dropped |

The final test compares the model with featurelab's features against the same model without them, and against random picks (or the average of past answers when predicting a number).

## Keeping the future out

We test by pretending it is an old date, say 1 March last year. But the data was pulled today, so it also holds what happened after 1 March. A feature that uses any of that looks excellent in testing and fails in real use. This is called a **leak**.

| Risk | What stops it |
| --- | --- |
| Rows from after the prediction date | Code removes them before a feature runs |
| Columns with no date, such as "current loyalty tier" | The framing agent asks "would this have been the same back then?" and hides the column if not |
| A column that is really the answer in disguise | During framing, code hides table columns that predict the answer almost perfectly |
| A feature copying the answer | Features are never given the answers |
| A subtle leak in a feature's code | The second AI reviews every kept feature |
| A feature that looks good by luck | The random-number test, and the final test |

## Where AI is used

| Job | Done by |
| --- | --- |
| Work out what to predict | AI (framing agent), checked by a person |
| Study the data, write and fix features | AI (feature agent) |
| Check for leaks | AI (separate reviewer), plus code |
| Run features, test, choose and rank them | Fixed Python code |

The AI can come from any of three providers. The person picks one in the app, with `--provider`, or in `brief.yaml`, and needs a key for only that one:

| Provider | Cost | Default model |
| --- | --- | --- |
| Google Gemini (the default) | Free, with a daily limit per model | `gemini-3.8-flash` |
| Claude | Paid | `claude-opus-5-6` |
| OpenAI | Paid | `gpt-6.2-sol` |

Everything else stays the same whichever is used: the same prompts, the same tests and the same report. When a free Gemini model is used up for the day, busy or stuck, featurelab moves to the next free one, and the report says which models answered.

**What is sent to the AI:** column names, a few example values, the answers to its data questions, the documents, and feature code. Whole tables are never sent. On Gemini's free tier Google may use this to improve its products, so it is for public data only. Company data needs a paid provider and the company's approval.

## Example: dunnhumby grocery data

dunnhumby's "The Complete Journey" covers 2,500 households over about two years. The same tables answer two different questions.

On the final test, the model picks the 10% most likely: 231 for the coupon question, 464 for the other. The table shows how many of those picks were right. The hand-written features are a few simple ones we wrote as a tougher comparison.

| Question | Without new features | With hand-written features | With the AI's features |
| --- | ---: | ---: | ---: |
| Who will redeem a campaign's coupons? | 77 | 112 | 119 |
| Who will stop shopping in the next 60 days? | 17 | 158 | not run yet |

"Without new features" uses only basic household details, which exist for 801 of the 2,500 households, so it is easy to beat. The AI's result is from one search on 23 Dec 2026 that tried 25 features and kept 5. Another search can give different features and a different number.

## Limits

1. **It answers only two kinds of question.** Yes or no ("will this customer leave?") and how much ("how much will they spend?"). It can't choose from a list ("which product will they buy?") or tell who would buy only because they got an offer. *What to do:* reword the question as yes/no or a number.
2. **The data must have dates.** At least one table must say when things happened, over several months. Without that, featurelab can't learn from the past and test on later months. *What to do:* ask for data with dates.
3. **Some columns can give away the future.** A table may say a customer is a "Gold member" but not since when. If they became Gold last week, using that to test a prediction for last year is cheating. The AI hides columns like this, but it can miss one. *What to do:* before searching, open **Details** and check the used and hidden columns.
4. **The final score may be slightly too good.** When the AI works out what to predict, it can look at the whole history, including the months saved for the final test. It's like seeing part of the exam before setting it. *What to do:* treat the score as a good estimate, not a promise.
5. **A customer's details could reach the AI.** The AI is shown a few example values from the columns. It also asks questions about the data, and nothing blocks an answer that includes one person's record. *What to do:* remove names and contact details first, and get approval before using company data.
6. **Very large data won't work.** All the tables are loaded into the computer's memory at once. *What to do:* use fewer customers or a shorter period.
7. **The AI's code isn't fully locked away.** It runs on your computer, and nothing stops it from opening other files or using the internet. *What to do:* don't run it on a computer that holds sensitive files.
