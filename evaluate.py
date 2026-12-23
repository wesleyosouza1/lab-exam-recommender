"""Hide three months, recommend with the months before them, and compare.

python evaluate.py --dev   compares settings on the development months
python evaluate.py         measures the chosen settings on the final months
"""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from exam_recommender.recommend import (
    History,
    Settings,
    recommend,
    recommend_popular,
)
from exam_recommender.segments import segment_labs
from exam_recommender.synthetic import load
from exam_recommender.volume import expected_monthly_volume

# Last known month -> the three hidden months that follow it.
DEV_LAST_MONTH = "2024-06"
FINAL_LAST_MONTH = "2024-09"
RESULTS_FILE = Path(__file__).parent / "results.json"


def hidden_purchases(orders, last_month, history, settings):
    """New (lab, exam) pairs in the next three months, with orders per month."""
    months = [str(pd.Period(last_month, "M") + i) for i in (1, 2, 3)]
    future = orders[orders["month"].isin(months)]
    counts = (
        future.assign(exam=future["exams"].str.split("|"))
        .explode("exam")
        .groupby(["lab", "exam"])
        .size()
    )
    old = history.lab_counts(settings.rule_months) > 0
    lab_at = {lab: i for i, lab in enumerate(history.labs)}
    exam_at = {exam: i for i, exam in enumerate(history.exams)}
    is_new = [not old[lab_at[lab], exam_at[exam]] for lab, exam in counts.index]
    return counts[is_new] / 3


def score(recommendations, purchases):
    """Precision, share of new purchases found and labs with at least one hit."""
    pairs = pd.MultiIndex.from_frame(recommendations[["lab", "exam"]])
    hit = pairs.isin(purchases.index)
    return {
        "recommendations": len(pairs),
        "hits": int(hit.sum()),
        "precision": round(float(hit.mean()), 4) if len(pairs) else 0.0,
        "recall": round(float(hit.sum() / len(purchases)), 4),
        "labs_with_a_hit": int(recommendations["lab"][hit].nunique()),
    }


def precision_interval(recommendations, purchases, repeats=2000):
    """95% interval for the precision, resampling whole laboratories."""
    pairs = pd.MultiIndex.from_frame(recommendations[["lab", "exam"]])
    hit = pd.Series(pairs.isin(purchases.index), index=recommendations["lab"])
    by_lab = hit.groupby(level=0).agg(["sum", "count"]).to_numpy()
    draws = np.random.default_rng(0).integers(len(by_lab), size=(repeats, len(by_lab)))
    totals = by_lab[draws].sum(axis=1)
    low, high = np.percentile(totals[:, 0] / totals[:, 1], [2.5, 97.5])
    return [round(float(low), 4), round(float(high), 4)]


def extra_hits_interval(ours, baseline, purchases, labs, repeats=2000):
    """95% interval for our hits minus the baseline's, resampling laboratories."""

    def hits_by_lab(recommendations):
        pairs = pd.MultiIndex.from_frame(recommendations[["lab", "exam"]])
        hit = pd.Series(pairs.isin(purchases.index), index=recommendations["lab"])
        return hit.groupby(level=0).sum().reindex(labs, fill_value=0).to_numpy()

    extra = hits_by_lab(ours) - hits_by_lab(baseline)
    draws = np.random.default_rng(0).integers(len(extra), size=(repeats, len(extra)))
    return [int(x) for x in np.percentile(extra[draws].sum(axis=1), [2.5, 97.5])]


def wmape(actual, predicted):
    return round(float(np.abs(actual - predicted).sum() / actual.sum()), 4)


def volume_scores(history, segments, purchases, settings):
    """Volume error on every new purchase, recommended or not."""
    lab_at = pd.Index(history.labs).get_indexer(purchases.index.get_level_values(0))
    exam_at = pd.Index(history.exams).get_indexer(purchases.index.get_level_values(1))
    counts = history.lab_counts(settings.recent_months)
    monthly = counts / settings.recent_months
    average_buyer = monthly.sum(axis=0) / np.maximum((counts > 0).sum(axis=0), 1)
    ours = expected_monthly_volume(history, segments, settings.recent_months)
    actual = purchases.to_numpy()
    return {
        "new_purchases": len(actual),
        "wmape_average_buyer": wmape(actual, average_buyer[exam_at]),
        "wmape_this_project": wmape(actual, ours[lab_at, exam_at]),
        "bias_this_project": round(
            float((ours[lab_at, exam_at] - actual).sum() / actual.sum()), 4
        ),
    }


def evaluate(last_month, settings=Settings()):
    labs, exams, orders = load()
    history = History(labs, exams, orders, last_month)
    purchases = hidden_purchases(orders, last_month, history, settings)
    in_window = history.age < settings.rule_months
    segments = segment_labs(
        history.matrix[in_window], history.order_labs[in_window], history.families
    )
    lists = {
        "most_popular": recommend_popular(history, settings),
        "popular_in_segment": recommend_popular(history, settings, segments),
        "this_project": recommend(history, settings),
    }
    result = {"last_known_month": last_month, "segments": int(segments.max() + 1)}
    for name, recommendations in lists.items():
        result[name] = score(recommendations, purchases)
        result[name]["precision_95"] = precision_interval(recommendations, purchases)
    result["extra_hits_vs_popular_in_segment_95"] = extra_hits_interval(
        lists["this_project"], lists["popular_in_segment"], purchases, history.labs
    )
    result["volume"] = volume_scores(history, segments, purchases, settings)
    return result


def compare_settings():
    labs, exams, orders = load()
    history = History(labs, exams, orders, DEV_LAST_MONTH)
    purchases = hidden_purchases(orders, DEV_LAST_MONTH, history, Settings())
    rows = []
    for confidence, lift, rank_by, use_segments in product(
        (0.1, 0.2, 0.3, 0.5),
        (1.5, 3),
        ("opportunity", "confidence", "lift"),
        (True, False),
    ):
        settings = Settings(
            min_confidence=confidence,
            min_lift=lift,
            rank_by=rank_by,
            use_segments=use_segments,
        )
        found = score(recommend(history, settings), purchases)
        rows.append((confidence, lift, rank_by, use_segments, *found.values()))
    names = ["confidence", "lift", "rank_by", "segments", *found]
    table = pd.DataFrame(rows, columns=names).sort_values("hits", ascending=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", action="store_true")
    if parser.parse_args().dev:
        compare_settings()
        print(json.dumps(evaluate(DEV_LAST_MONTH), indent=2))
    else:
        final = evaluate(FINAL_LAST_MONTH)
        RESULTS_FILE.write_text(json.dumps(final, indent=2) + "\n")
        print(json.dumps(final, indent=2))
