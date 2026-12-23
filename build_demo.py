"""Write demo_data.js, the pre-computed recommendations shown by index.html."""

import json
from pathlib import Path

import pandas as pd

from evaluate import FINAL_LAST_MONTH, hidden_purchases
from exam_recommender.recommend import History, Settings, recommend
from exam_recommender.synthetic import load

OUTPUT = Path(__file__).parent / "demo_data.js"


def main():
    labs, exams, orders = load()
    history = History(labs, exams, orders, FINAL_LAST_MONTH)
    purchases = hidden_purchases(orders, FINAL_LAST_MONTH, history, Settings())
    recommendations = recommend(history)
    pairs = pd.MultiIndex.from_frame(recommendations[["lab", "exam"]])
    recommendations["bought"] = pairs.isin(purchases.index)
    recommendations["actual"] = purchases.reindex(pairs).fillna(0).round(1).to_numpy()

    monthly = history.lab_counts(3) / 3
    recent = orders[orders["month"].isin(["2024-07", "2024-08", "2024-09"])]
    lab_orders = recent.groupby("lab").size() / 3
    output = []
    for i, lab in labs.iterrows():
        top = (-monthly[i]).argsort(kind="stable")[:8]
        rows = recommendations[recommendations["lab"] == lab["lab"]]
        output.append(
            {
                "lab": lab["lab"],
                "region": lab["region"],
                "orders": round(float(lab_orders.get(lab["lab"], 0)), 1),
                "exams": int((monthly[i] > 0).sum()),
                "top": [history.exams[e] for e in top if monthly[i][e] > 0],
                "items": rows.drop(columns=["lab", "segment", "lift"]).to_dict(
                    "records"
                ),
            }
        )
    text = json.dumps(output, separators=(",", ":"))
    OUTPUT.write_text(f"const LABS = {text};\n", encoding="utf-8")
    print(f"{OUTPUT.name}: {len(output)} laboratories")


if __name__ == "__main__":
    main()
