import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from exam_recommender.recommend import History, Settings, recommend
from exam_recommender.rules import mine_rules
from exam_recommender.synthetic import generate, load
from exam_recommender.volume import expected_monthly_volume

ROOT = Path(__file__).resolve().parent.parent
LAST_MONTH = "2024-09"


@pytest.fixture(scope="module")
def tables():
    return load()


@pytest.fixture(scope="module")
def history(tables):
    return History(*tables, LAST_MONTH)


@pytest.fixture(scope="module")
def recommendations(history):
    return recommend(history)


def test_changing_the_future_does_not_change_the_recommendations(
    tables, recommendations
):
    labs, exams, orders = tables
    changed = orders.copy()
    changed.loc[changed["month"] > LAST_MONTH, "exams"] = "Karyotype"
    again = recommend(History(labs, exams, changed, LAST_MONTH))
    pd.testing.assert_frame_equal(recommendations, again)


def test_never_recommends_an_exam_the_lab_already_buys(history, recommendations):
    bought = history.lab_counts(Settings().rule_months) > 0
    lab = pd.Index(history.labs).get_indexer(recommendations["lab"])
    exam = pd.Index(history.exams).get_indexer(recommendations["exam"])
    assert not bought[lab, exam].any()


def test_list_has_no_repeats_and_respects_the_limit(recommendations):
    assert not recommendations.duplicated(["lab", "exam"]).any()
    assert recommendations.groupby("lab").size().max() <= Settings().top_n


def test_three_months_means_exactly_three_months(tables, history):
    orders = tables[2]
    months = ["2024-07", "2024-08", "2024-09"]
    expected = orders[orders["month"].isin(months)]["exams"].str.count(r"\|") + 1
    assert history.lab_counts(3).sum() == expected.sum()


def test_rule_numbers_match_a_case_done_by_hand():
    # A appears in 4 orders, 3 of them with B. B appears in 3 of 6 orders.
    matrix = np.array([[1, 1], [1, 1], [1, 1], [1, 0], [0, 0], [0, 0]], dtype=bool)
    rules = mine_rules(matrix, min_orders=2, min_confidence=0.1, min_lift=1)
    rule = rules[rules["antecedent"] == (0,)].iloc[0]
    assert rule["orders"] == 3
    assert rule["confidence"] == pytest.approx(3 / 4)
    assert rule["lift"] == pytest.approx((3 / 4) / (3 / 6))


def test_volume_never_exceeds_the_orders_of_the_lab(history):
    segments = np.zeros(len(history.labs), dtype=int)
    volume = expected_monthly_volume(history, segments)
    recent = history.order_labs[history.age < 3]
    orders = np.bincount(recent, minlength=len(history.labs)) / 3
    assert (volume.max(axis=1) <= orders + 1e-9).all()


def test_saved_data_is_what_the_generator_creates(tables):
    for saved, created in zip(tables, generate()):
        pd.testing.assert_frame_equal(saved, created, check_dtype=False)


def test_readme_shows_the_saved_results():
    results = json.loads((ROOT / "results.json").read_text())
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for name in ("most_popular", "popular_in_segment", "this_project"):
        row = results[name]
        assert f"{row['precision']:.1%} | {row['recall']:.1%}" in readme
    for name in ("wmape_average_buyer", "wmape_this_project"):
        assert f"{results['volume'][name]:.1%}" in readme
