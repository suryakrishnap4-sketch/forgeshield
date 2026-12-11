import numpy as np


def compute_auroc(y_true: list[int | float], y_score: list[float]) -> float:
    """Exact AUROC via rank-sum (Mann-Whitney U), pure NumPy with zero C-extension DLL dependencies."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_s = np.asarray(y_score, dtype=np.float64)

    n_pos = int(np.sum(y_t == 1))
    n_neg = int(np.sum(y_t == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5

    # Compute average ranks (handling ties identically to scipy/sklearn)
    order = np.argsort(y_s)
    ranks = np.empty_like(y_s, dtype=np.float64)
    sorted_scores = y_s[order]

    i = 0
    n = len(y_s)
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j

    pos_rank_sum = float(np.sum(ranks[y_t == 1]))
    return (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)