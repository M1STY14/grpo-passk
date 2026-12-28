import numpy as np

K_VALUES = [1, 2, 4, 8, 16, 32, 64, 128]


def pass_at_k(n, c, k):
    """Unbiased estimator from the Codex paper (Chen et al., 2021).

    n - number of answers, c - number of correct answers
    The formula is 1 - C(n-c, k) / C(n, k). It is written as a product here
    so we do not have to work with huge numbers.
    """
    if n - c < k:
        return 1.0
    product = 1.0
    for i in range(n - c + 1, n + 1):
        product *= 1 - k / i
    return 1 - product


def pass_at_k_table(correct_counts, n):
    """Table with one row per problem and one column per k."""
    # pass@k only makes sense if we have at least k answers
    k_values = [k for k in K_VALUES if k <= n]
    table = []
    for c in correct_counts:
        table.append([pass_at_k(n, c, k) for k in k_values])
    return np.array(table)


def bootstrap_ci(table, repeats=5000, seed=0):
    """95% confidence interval for the mean of each column."""
    # choose problems at random (with repetition) many times and see how much the mean changes
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(repeats):
        rows = rng.integers(0, len(table), len(table))
        means.append(table[rows].mean(axis=0))
    low = np.percentile(means, 2.5, axis=0)
    high = np.percentile(means, 97.5, axis=0)
    return low, high


def compare_models(table_a, table_b):
    """Difference between models B and A. Both need the same problems in the same order."""
    difference = table_b - table_a
    low, high = bootstrap_ci(difference)
    return difference.mean(axis=0), low, high
