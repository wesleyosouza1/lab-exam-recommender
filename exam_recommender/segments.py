"""Group laboratories that buy similar exams."""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def segment_labs(order_matrix, order_labs, exam_families, k_options=range(3, 9)):
    """Return one segment number per laboratory (0, 1, 2...).

    Each laboratory is described by the share of its volume in each exam family.
    The number of segments is the one with the best silhouette score.
    """
    families = np.unique(exam_families)
    by_family = np.column_stack(
        [order_matrix[:, exam_families == f].sum(axis=1) for f in families]
    )
    volume = np.zeros((order_labs.max() + 1, len(families)))
    np.add.at(volume, order_labs, by_family)
    shares = volume / np.maximum(volume.sum(axis=1, keepdims=True), 1)

    best_score, best_labels = -1.0, None
    for k in k_options:
        labels = KMeans(k, n_init=10, random_state=0).fit_predict(shares)
        score = silhouette_score(shares, labels)
        if score > best_score:
            best_score, best_labels = score, labels
    return best_labels
