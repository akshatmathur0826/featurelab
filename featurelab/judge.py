"""Score features with a fixed model and fixed settings, so the AI can't influence the result.

Each compare month is scored by a model that learned from every case whose answer was known
by the start of that month. Two numbers per month:
  decision  a smooth score that drives keep/drop, higher is better:
            average precision for yes/no, minus the relative average error for numbers
  business  what the report leads with: how many of the model's picks were right (it picks the top k,
            or the top x%, 10% by default), or the average error in the answer's own units
"""

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

# Fixed settings and seed, no random sampling: the same features always give the same score.
# A modest model, so it can't memorise small data.
MODEL_SETTINGS = dict(n_estimators=150, learning_rate=0.05, num_leaves=15, min_child_samples=50, random_state=0, verbose=-1)


class Judge:
    def __init__(self, cases, target, kind, measure=None):
        self.cases, self.target, self.kind = cases, target, kind
        self.measure = measure or {"top_share": 0.1}
        self.compare = cases["split"] == "compare"
        self._cache = {}

    def score(self, predictions, rows):
        """Per-month decision and business scores for predictions on the `rows` cases."""
        df = self.cases.loc[rows, ["period", self.target]].assign(pred=np.asarray(predictions, dtype=float))
        out = []
        for period, p in df.groupby("period"):
            y = p[self.target]
            if self.kind == "yes_no":
                pred = p["pred"].fillna(p["pred"].min() - 1)
                ranked = y[pred.sort_values(ascending=False, kind="stable").index]
                top = self.measure["top_k"] if "top_k" in self.measure else max(1, round(len(p) * self.measure["top_share"]))
                out.append({"period": period, "decision": average_precision_score(y, pred) if y.any() else np.nan,
                            "business": ranked.head(top).sum(), "picks": min(top, len(p)), "positives": y.sum(), "cases": len(p)})
            else:
                error = (p["pred"].fillna(p["pred"].median()) - y).abs().mean()
                out.append({"period": period, "decision": -error / max(y.abs().mean(), 1e-9),
                            "business": error})
        return pd.DataFrame(out).set_index("period")

    def fit_and_score(self, X, columns, learn, test):
        """Train on the `learn` cases using `columns`, then score the `test` cases."""
        y = self.cases.loc[learn, self.target]
        if not columns:  # nothing to learn from: everyone gets the average
            return self.score(np.full(test.sum(), y.mean()), test)
        model = (lgb.LGBMClassifier if self.kind == "yes_no" else lgb.LGBMRegressor)(**MODEL_SETTINGS)
        model.fit(X.loc[learn, columns], y)
        pred = model.predict_proba(X.loc[test, columns])[:, 1] if self.kind == "yes_no" else model.predict(X.loc[test, columns])
        return self.score(pred, test)

    def compare_scores(self, X, columns):
        """Decision score per compare month, each month learning from everything known before it."""
        key = tuple(columns)
        if key not in self._cache or "_noise" in key:
            months = sorted(self.cases.loc[self.compare, "period"].unique())
            self._cache[key] = pd.concat(
                self.fit_and_score(X, columns, self.cases["known_at"] <= month, self.compare & (self.cases["period"] == month))
                for month in months)["decision"]
        return self._cache[key]

    def noise_threshold(self, X, columns, tries=5):
        """How much a column of random numbers *appears* to improve the model.
        A real feature has to beat this clearly to be kept."""
        without = self.compare_scores(X, columns)
        rng = np.random.default_rng(0)
        fake_gains = [(self.compare_scores(X.assign(_noise=rng.normal(size=len(X))), columns + ["_noise"]) - without).mean()
                      for _ in range(tries)]
        return max(0.002, np.mean(fake_gains) + 2 * np.std(fake_gains))

    def check(self, X, columns, candidate, threshold):
        """Keep the candidate only if adding it beats the noise threshold on average
        AND improves more than half the months. Returns (keep, average gain, reason)."""
        gain = self.compare_scores(X, columns + [candidate]) - self.compare_scores(X, columns)
        better = int((gain > 0).sum())
        keep = gain.mean() > threshold and better > len(gain) / 2
        reason = f"gain {gain.mean():+.4f} (noise {threshold:.4f}), better in {better}/{len(gain)} months"
        return keep, float(gain.mean()), reason

    def contribution(self, X, columns, feature):
        """How much the model loses on the compare months if this one feature is taken out."""
        rest = [c for c in columns if c != feature]
        return float((self.compare_scores(X, columns) - self.compare_scores(X, rest)).mean())
