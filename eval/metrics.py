"""Pure metric and statistics functions for the eval."""
from itertools import product

import numpy as np
from scipy.stats import beta

from eval.common import doc_id


def hit_at_k(ranked: list[str], gold: set[str], k: int) -> float:
    """1 if any gold chunk is in the top k (DECISIONS section 8 calls this recall@k)."""
    return float(any(c in gold for c in ranked[:k]))


def mrr_at_k(ranked: list[str], gold: set[str], k: int) -> float:
    """1 / rank of the first gold chunk in the top k, in the order returned; 0 if none."""
    return next((1 / rank for rank, c in enumerate(ranked[:k], start=1) if c in gold), 0.0)


def precision_at_k(ranked: list[str], gold: set[str], k: int) -> float:
    """Share of the k places filled with gold chunks (an empty place counts as a miss)."""
    return sum(c in gold for c in ranked[:k]) / k


def doc_hit_at_k(ranked: list[str], gold: set[str], k: int) -> float:
    """1 if a top-k chunk comes from the same SA answer, paper or official page as a gold chunk."""
    gold_docs = {doc_id(c) for c in gold}
    return float(any(doc_id(c) in gold_docs for c in ranked[:k]))


def judged_at_k(ranked: list[str], judged: set[str], k: int) -> float:
    top = ranked[:k]
    return sum(c in judged for c in top) / len(top) if top else 1.0


def condensed(ranked: list[str], judged: set[str]) -> list[str]:
    """The ranking with unjudged chunks removed (Sakai's condensed list)."""
    return [c for c in ranked if c in judged]


def bootstrap_ci(values, n_boot: int = 10_000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile interval of the mean, resampling questions with replacement."""
    v = np.asarray(values, dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(v), size=(n_boot, len(v)))
    means = v[idx].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def ratio_bootstrap_ci(nums, dens, n_boot: int = 10_000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile interval of sum(nums) / sum(dens), resampling clusters (answers) with replacement:
    statements of one answer are not independent. A resample with no denominator is dropped."""
    num, den = np.asarray(nums, dtype=float), np.asarray(dens, dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(num), size=(n_boot, len(num)))
    top, bottom = num[idx].sum(axis=1), den[idx].sum(axis=1)
    ratios = top[bottom > 0] / bottom[bottom > 0]
    return float(np.quantile(ratios, alpha / 2)), float(np.quantile(ratios, 1 - alpha / 2))


def paired_bootstrap_ci(a, b, n_boot: int = 10_000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Interval of mean(a - b), resampling questions (pairs) with replacement."""
    return bootstrap_ci(np.asarray(a, dtype=float) - np.asarray(b, dtype=float), n_boot, seed, alpha)


def randomization_test(a, b, n_perm: int = 100_000, seed: int = 0, exact_max: int = 16) -> float:
    """Two-sided paired randomization test: swap the two scores of each question at random.
    Exact enumeration when at most `exact_max` questions differ, Monte Carlo otherwise."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    d = d[d != 0]                                    # swapping equal scores changes nothing
    if len(d) == 0:
        return 1.0
    observed = abs(d.sum()) - 1e-12
    if len(d) <= exact_max:
        signs = np.array(list(product((1, -1), repeat=len(d))))
        return float(np.mean(np.abs(signs @ d) >= observed))
    signs = np.random.default_rng(seed).choice((1, -1), size=(n_perm, len(d)))
    return float((np.sum(np.abs(signs @ d) >= observed) + 1) / (n_perm + 1))


def clopper_pearson(successes: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact binomial interval; unlike the bootstrap it does not collapse when all n succeed."""
    lo = 0.0 if successes == 0 else beta.ppf(alpha / 2, successes, n - successes + 1)
    hi = 1.0 if successes == n else beta.ppf(1 - alpha / 2, successes + 1, n - successes)
    return float(lo), float(hi)


def cohen_kappa(a: list[bool], b: list[bool]) -> float:
    """Cohen's kappa of two binary labelings of the same items; nan when chance agreement is 1."""
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    chance = pa * pb + (1 - pa) * (1 - pb)
    return float("nan") if chance == 1 else (observed - chance) / (1 - chance)
