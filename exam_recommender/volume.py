"""Estimate how many orders a laboratory would send for an exam it does not buy."""

import numpy as np


def expected_monthly_volume(history, segments, months=3):
    """Return a laboratory x exam table with the expected orders per month.

    The laboratory's own number of orders is multiplied by the typical share of
    orders with that exam among the buyers of the same segment. This way a small
    laboratory does not receive the volume of its whole region.
    """
    counts = history.lab_counts(months)
    recent = history.age < months
    lab_orders = np.bincount(history.order_labs[recent], minlength=len(history.labs))
    share = counts / np.maximum(lab_orders, 1)[:, None]

    typical = np.zeros_like(share)
    for segment in np.unique(segments):
        members = segments == segment
        typical[members] = _median_of_buyers(share[members], share)
    return typical * (lab_orders / months)[:, None]


def _median_of_buyers(segment_share, all_share, min_buyers=3):
    """Median share among buyers, using all laboratories if the segment has few."""
    result = np.zeros(segment_share.shape[1])
    for exam in range(segment_share.shape[1]):
        buyers = segment_share[segment_share[:, exam] > 0, exam]
        if len(buyers) < min_buyers:
            buyers = all_share[all_share[:, exam] > 0, exam]
        result[exam] = np.median(buyers) if len(buyers) else 0.0
    return result
