"""Create the fictional laboratories, exams and orders used in this repository.

Run `python -m exam_recommender.synthetic` to write the files in data/ again.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
N_LABS = 240
MONTHS = pd.period_range("2023-01", periods=24, freq="M").astype(str)

# Exams that doctors tend to order together. The first ones are the most common.
PANELS = {
    "Routine": ["CBC", "Glucose", "Creatinine", "Urea", "Urinalysis", "CRP"],
    "Lipids": ["Total cholesterol", "HDL", "LDL", "Triglycerides", "ApoB", "Lp(a)"],
    "Liver": ["AST", "ALT", "GGT", "Alkaline phosphatase", "Bilirubin", "Albumin"],
    "Thyroid": ["TSH", "Free T4", "Total T3", "Anti-TPO", "Anti-TG", "TRAb"],
    "Hormones": ["FSH", "LH", "Estradiol", "Prolactin", "Testosterone", "SHBG", "AMH"],
    "Vitamins": ["Vitamin D", "Vitamin B12", "Folate", "Ferritin", "Zinc"],
    "Infection": ["HIV", "HBsAg", "Anti-HCV", "Syphilis", "Toxoplasma IgG", "CMV IgG"],
    "Autoimmune": ["ANA", "Rheumatoid factor", "Anti-CCP", "Anti-dsDNA", "C3", "C4"],
    "Tumor markers": ["PSA", "CEA", "CA 125", "CA 19-9", "AFP"],
    "Genetics": ["Karyotype", "BRCA panel", "Factor V Leiden", "HLA-B27"],
}

# How often each type of laboratory orders from each panel, in the order above.
PROFILES = {
    "general": [9, 6, 5, 3, 1, 2, 2, 0.5, 1, 0.1],
    "women's health": [4, 2, 1, 4, 7, 3, 5, 0.5, 2, 0.6],
    "chronic care": [6, 7, 5, 4, 1, 3, 1, 1, 2, 0.1],
    "specialty": [2, 1, 2, 3, 3, 2, 3, 6, 4, 1.0],
}


def generate(seed=7):
    """Return (labs, exams, orders). The same seed always gives the same data."""
    rng = np.random.default_rng(seed)
    exams = pd.DataFrame(
        [(exam, panel) for panel, names in PANELS.items() for exam in names],
        columns=["exam", "family"],
    )
    panel_of = exams["family"].map({p: i for i, p in enumerate(PANELS)}).to_numpy()
    rank = exams.groupby("family").cumcount().to_numpy()
    include_rate = np.clip(0.85 - 0.12 * rank, 0.2, None)

    profile_names = list(PROFILES)
    labs, orders = [], []
    for lab_number in range(1, N_LABS + 1):
        lab = f"LAB-{lab_number:03d}"
        profile = rng.choice(profile_names, p=[0.4, 0.2, 0.25, 0.15])
        # Mixing in noise keeps the types from being perfectly separable.
        weights = np.array(PROFILES[profile]) * rng.lognormal(0, 0.5, len(PANELS))
        weights /= weights.sum()
        monthly_orders = rng.lognormal(2.6, 0.6)
        labs.append((lab, rng.choice(["North", "South", "East", "West"])))

        appeal = weights[panel_of] * include_rate
        buys = rng.random(len(exams)) < np.clip(6 * appeal + 0.05, 0, 0.95)
        for month in MONTHS:
            in_panel = np.bincount(panel_of, buys, len(PANELS))
            coverage = (in_panel / np.bincount(panel_of))[panel_of]
            starts = 0.002 + 0.15 * appeal + 0.02 * coverage
            stops = 0.006
            draw = rng.random(len(exams))
            buys = np.where(buys, draw > stops, draw < starts)
            for panel in rng.choice(
                len(PANELS), size=rng.poisson(monthly_orders), p=weights
            ):
                rate = np.where(panel_of == panel, include_rate, 0.015)
                chosen = buys & (rng.random(len(exams)) < rate)
                if chosen.any():
                    orders.append((lab, month, "|".join(exams["exam"][chosen])))

    labs = pd.DataFrame(labs, columns=["lab", "region"])
    orders = pd.DataFrame(orders, columns=["lab", "month", "exams"])
    orders.insert(0, "order_id", np.arange(1, len(orders) + 1))
    return labs, exams, orders


def load():
    """Read the files in data/."""
    return tuple(
        pd.read_csv(DATA_DIR / f"{name}.csv") for name in ("labs", "exams", "orders")
    )


if __name__ == "__main__":
    for name, table in zip(("labs", "exams", "orders"), generate()):
        table.to_csv(DATA_DIR / f"{name}.csv", index=False)
        print(f"{name}: {len(table):,} rows")
