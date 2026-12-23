"""Find association rules: orders that contain A (and B) also tend to contain C."""

from itertools import combinations

import numpy as np
import pandas as pd

COLUMNS = ["antecedent", "consequent", "orders", "confidence", "lift"]


def mine_rules(order_matrix, min_orders=15, min_confidence=0.3, min_lift=1.5):
    """Return the rules with one or two exams on the left side.

    `order_matrix` has one row per order and one column per exam (True/False).
    `min_orders` is a count, not a percentage, so rare exams such as the genetic
    ones are not discarded just because the segment has many orders.
    """
    matrix = order_matrix.astype(np.float32)
    total = len(matrix)
    frequency = matrix.sum(axis=0) / max(total, 1)
    pair_counts = matrix.T @ matrix
    n_exams = matrix.shape[1]

    left_sides = [(a,) for a in range(n_exams) if pair_counts[a, a] >= min_orders]
    left_sides += [
        (a, b)
        for a, b in combinations(range(n_exams), 2)
        if pair_counts[a, b] >= min_orders
    ]

    found = []
    for left in left_sides:
        has_left = order_matrix[:, list(left)].all(axis=1)
        together = matrix[has_left].sum(axis=0)
        confidence = together / has_left.sum()
        lift = confidence / np.maximum(frequency, 1e-9)
        keep = (
            (together >= min_orders)
            & (confidence >= min_confidence)
            & (lift >= min_lift)
        )
        keep[list(left)] = False
        for right in np.flatnonzero(keep):
            found.append(
                (left, right, int(together[right]), confidence[right], lift[right])
            )
    return pd.DataFrame(found, columns=COLUMNS)
