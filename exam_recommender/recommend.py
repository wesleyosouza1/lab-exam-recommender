"""Turn past orders into a short list of new exams for each laboratory."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .rules import mine_rules
from .segments import segment_labs
from .volume import expected_monthly_volume


@dataclass(frozen=True)
class Settings:
    """Values chosen with `python evaluate.py --dev`, never with the final months."""

    top_n: int = 5
    min_confidence: float = 0.1
    min_lift: float = 1.5
    rank_by: str = "opportunity"
    use_segments: bool = True
    min_orders: int = 15
    rule_months: int = 12
    recent_months: int = 3


class History:
    """Orders up to and including `last_month`, as a True/False matrix."""

    def __init__(self, labs, exams, orders, last_month):
        past = orders[orders["month"] <= last_month]
        self.labs = labs["lab"].to_numpy()
        self.exams = exams["exam"].to_numpy()
        self.families = exams["family"].to_numpy()
        self.matrix = (
            past["exams"].str.get_dummies("|").reindex(columns=self.exams, fill_value=0)
        ).to_numpy(dtype=bool)
        self.order_labs = pd.Index(self.labs).get_indexer(past["lab"])
        months = pd.PeriodIndex(past["month"], freq="M")
        # 0 is the last known month, 1 is the month before it, and so on.
        self.age = np.array(
            [(pd.Period(last_month, "M") - month).n for month in months]
        )

    def lab_counts(self, months):
        """Orders per laboratory and exam in exactly the last `months` months."""
        recent = self.age < months
        counts = np.zeros((len(self.labs), len(self.exams)), dtype=int)
        np.add.at(counts, self.order_labs[recent], self.matrix[recent])
        return counts


def recommend(history, settings=Settings()):
    """Return the recommendations with the reason and the expected volume."""
    in_window = history.age < settings.rule_months
    matrix, order_labs = history.matrix[in_window], history.order_labs[in_window]
    bought_before = history.lab_counts(settings.rule_months) > 0
    # Two orders or more: a single one may be an exception, not a habit.
    buys_now = history.lab_counts(settings.recent_months) >= 2

    segments = segment_labs(matrix, order_labs, history.families)
    volume = expected_monthly_volume(history, segments, settings.recent_months)
    rule_group = segments if settings.use_segments else np.zeros_like(segments)

    rows = []
    for group in np.unique(rule_group):
        rules = mine_rules(
            matrix[rule_group[order_labs] == group],
            settings.min_orders,
            settings.min_confidence,
            settings.min_lift,
        )
        if rules.empty:
            continue
        orders_with = {
            left: _orders_with(history, left, settings.recent_months)
            for left in set(rules["antecedent"])
        }
        for lab in np.flatnonzero(rule_group == group):
            suggested = set()
            # Opportunity: orders per month where the new exam would be expected.
            matching = np.array([orders_with[x][lab] for x in rules["antecedent"]])
            ranked = rules.assign(
                opportunity=rules["confidence"] * matching / settings.recent_months
            ).sort_values([settings.rank_by, "orders"], ascending=False)
            for rule in ranked.itertuples():
                if len(suggested) == settings.top_n:
                    break
                exam = rule.consequent
                if exam in suggested or bought_before[lab, exam]:
                    continue
                if not buys_now[lab, list(rule.antecedent)].all():
                    continue
                suggested.add(exam)
                rows.append(
                    {
                        "lab": history.labs[lab],
                        "segment": int(segments[lab]),
                        "rank": len(suggested),
                        "exam": history.exams[exam],
                        "because_of": " + ".join(
                            history.exams[list(rule.antecedent)]
                        ),
                        "confidence": round(float(rule.confidence), 3),
                        "lift": round(float(rule.lift), 2),
                        "monthly_volume": round(float(volume[lab, exam]), 1),
                    }
                )
    return pd.DataFrame(rows)


def _orders_with(history, exams, months):
    """Recent orders per laboratory that contain all the given exams."""
    rows = (history.age < months) & history.matrix[:, list(exams)].all(axis=1)
    return np.bincount(history.order_labs[rows], minlength=len(history.labs))


def recommend_popular(history, settings=Settings(), segments=None):
    """Baseline: the most common exams that the laboratory does not buy yet.

    With `segments`, "most common" is measured inside the laboratory's segment.
    """
    bought_before = history.lab_counts(settings.rule_months) > 0
    if segments is None:
        segments = np.zeros(len(history.labs), dtype=int)
    rows = []
    for lab in range(len(history.labs)):
        buyers = bought_before[segments == segments[lab]].mean(axis=0)
        order = np.argsort(-buyers, kind="stable")
        new = [exam for exam in order if not bought_before[lab, exam]]
        for rank, exam in enumerate(new[: settings.top_n], start=1):
            rows.append((history.labs[lab], rank, history.exams[exam]))
    return pd.DataFrame(rows, columns=["lab", "rank", "exam"])
