"""0/1 Knapsack Blitz — fastest exact solver.

Reads the batch from /input/<id>.in, writes answers to /output/<id>.out
(standard input is closed and standard output is not read in grading).
For local testing, optional argv: main.py <input-file> <output-file>.

Per case the solver picks the cheapest exact method among:
  * every usable item fits -> sum of values
  * DP over capacities (n * W <= 2,000,000)
  * DP over values    (n * total value <= 2,000,000)
  * meet in the middle (n <= 30)
DP loops use list-comprehension + map() so the hot work runs at C speed.
"""

import os
import sys
from bisect import bisect_right


def dp_capacity(items, W):
    # dp[c] = best value with capacity exactly c (or at most c, monotone).
    dp = [0] * (W + 1)
    for w, v in items:
        # dp[w:] = max(dp[w:], dp[:-w] + v); list comprehension is the
        # fastest form measured here (beats map(max, ...) and plain loops).
        src = dp[: W + 1 - w]
        dp[w:] = [a if a > b else b for a, b in zip(dp[w:], map(v.__add__, src))]
    return dp[W]


def dp_value(items, total_value, W):
    # dp[v] = min weight achieving value v (INF if impossible).
    INF = 1 << 62
    dp = [INF] * (total_value + 1)
    dp[0] = 0
    for w, v in items:
        src = dp[: total_value + 1 - v]
        dp[v:] = [a if a < b else b for a, b in zip(dp[v:], map(w.__add__, src))]
    # largest v whose min weight fits is the answer; scan from the top.
    best = 0
    for val in range(total_value, -1, -1):
        if dp[val] <= W:
            best = val
            break
    return best


def mitm(items, W):
    n = len(items)
    half = n // 2
    left = items[:half]
    right = items[half:]

    def subsets(part):
        res = [(0, 0)]
        for w, v in part:
            res += [(sw + w, sv + v) for sw, sv in res
                    if sw + w <= W]
        return res

    L = subsets(left)
    R = subsets(right)
    # Keep only Pareto-optimal (weight, value) pairs of R, sorted by weight.
    R.sort()
    pruned_w = []
    pruned_v = []
    best_v = -1
    for w, v in R:
        if v > best_v:
            best_v = v
            pruned_w.append(w)
            pruned_v.append(v)
    best = 0
    for w, v in L:
        i = bisect_right(pruned_w, W - w) - 1
        if i >= 0:
            tot = v + pruned_v[i]
            if tot > best:
                best = tot
    return best


_W = 0  # (unused; kept for reference)


def solve_case(items, W):
    # Drop items that never fit and items worth nothing.
    usable = [(w, v) for w, v in items if w <= W and v > 0]
    if not usable:
        return 0
    total_w = 0
    total_v = 0
    for w, v in usable:
        total_w += w
        total_v += v
    if total_w <= W:
        return total_v
    n = len(usable)
    cost_cap = n * (W + 1)
    cost_val = n * (total_v + 1)
    if cost_cap <= 2_000_000 and cost_cap <= cost_val:
        return dp_capacity(usable, W)
    if cost_val <= 2_000_000:
        return dp_value(usable, total_v, W)
    if n <= 30:
        return mitm(usable, W)
    # Rules guarantee one bound holds; fall back to the cheaper DP anyway.
    if W <= 5_000_000:
        return dp_capacity(usable, W)
    return dp_value(usable, total_v)


def main():
    if len(sys.argv) >= 3:
        in_path, out_path = sys.argv[1], sys.argv[2]
    else:
        in_files = [f for f in os.listdir('/input')
                    if f.endswith('.in')]
        in_path = os.path.join('/input', in_files[0])
        out_name = in_files[0][:-3] + '.out'
        out_path = os.path.join('/output', out_name)
        os.makedirs('/output', exist_ok=True)
    data = list(map(int, open(in_path, 'rb').read().split()))
    it = iter(data)
    t = next(it)
    out = []
    for _ in range(t):
        n = next(it)
        W = next(it)
        items = [(next(it), next(it)) for _ in range(n)]
        out.append(str(solve_case(items, W)))
    with open(out_path, 'w') as f:
        f.write('\n'.join(out) + '\n')


if __name__ == '__main__':
    main()
