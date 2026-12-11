import os
import sys
from bisect import bisect_right
from itertools import repeat
from operator import add

# Frontier points are packed into one int: weight << 45 | (MASK - value).
# Sorting packed ints orders by weight ascending, then value descending,
# which is exactly the order a Pareto prune wants.  Total value per case
# is at most 20000 * 10^9 < MASK, so the packed arithmetic never carries
# between the two fields: adding an item is adding (w << 45) - v.
MASK = (1 << 45) - 1


def solve_capacity(items, cap, frontier=None):
    """DP over capacities; dp[c] = best value using weight exactly c.

    Exact-weight semantics (unreachable entries stay at a very negative
    sentinel) makes the reached-window update sound: only capacities up
    to the total weight seen so far can change.
    """
    dp = [-10 ** 18] * (cap + 1)
    dp[0] = 0
    reached = 0
    if frontier is not None:
        for x in frontier:
            dp[x >> 45] = MASK - (x & MASK)
        reached = cap
    for w, v in items:
        top = reached + w
        if top > cap:
            top = cap
        dp[w:top + 1] = map(max, dp[w:top + 1],
                            map(add, dp[:top + 1 - w], repeat(v)))
        reached = top
    return max(dp)


def solve_value(items, cap, total_value, frontier=None, reached=0):
    """DP over values; dp[v] = least weight achieving value exactly v."""
    dp = [cap + 1] * (total_value + 1)
    dp[0] = 0
    if frontier is not None:
        for x in frontier:
            v = MASK - (x & MASK)
            w = x >> 45
            if w < dp[v]:
                dp[v] = w
    for w, v in items:
        top = reached + v
        dp[v:top + 1] = map(min, dp[v:top + 1],
                            map(add, dp[:top + 1 - v], repeat(w)))
        reached = top
    ans = total_value
    while dp[ans] > cap:
        ans -= 1
    return ans


def solve_frontier(items, cap, total_value):
    """Keep the Pareto frontier of (weight, value) pairs, item by item.

    Heaviest items first keeps the frontier small for longer.  If the
    frontier ever grows past the point where a plain DP over the
    remaining items is cheaper, hand over to that DP seeded with the
    frontier.
    """
    items.sort(reverse=True)
    frontier = [MASK]  # the empty set: weight 0, value 0
    for idx, (wi, vi) in enumerate(items):
        # Candidates are the frontier prefix light enough to add wi to.
        k = bisect_right(frontier, ((cap - wi + 1) << 45) - 1)
        delta = (wi << 45) - vi
        merged = sorted(frontier + [x + delta for x in frontier[:k]])
        out = []
        append = out.append
        best = -1
        for x in merged:
            v = MASK - (x & MASK)
            if v > best:
                append(x)
                best = v
        frontier = out
        if len(frontier) > 5000 and idx + 1 < len(items):
            rest = items[idx + 1:]
            if cap < 2 * len(frontier) and cap <= 200000:
                return solve_capacity(rest, cap, frontier)
            if total_value < 2 * len(frontier) and total_value <= 200000:
                rest_value = sum(v for _, v in rest)
                return solve_value(rest, cap, total_value, frontier,
                                   total_value - rest_value)
    return MASK - (frontier[-1] & MASK)


def solve_bnb(items, cap, budget=100000):
    """Branch and bound by value density, fractional-knapsack bound.

    Returns the optimum, or None if the node budget runs out (the
    caller then falls back to meet in the middle).
    """
    its = sorted(items, key=lambda x: -x[1] / x[0])
    n = len(its)
    ws = [w for w, _ in its]
    vs = [v for _, v in its]
    prefix_w = [0] * (n + 1)
    prefix_v = [0] * (n + 1)
    for i in range(n):
        prefix_w[i + 1] = prefix_w[i] + ws[i]
        prefix_v[i + 1] = prefix_v[i] + vs[i]
    # Greedy by density, and the best single item, seed the incumbent.
    best = 0
    room = cap
    for w, v in its:
        if w <= room:
            room -= w
            best += v
    for w, v in its:
        if v > best and w <= cap:
            best = v
    nodes = 0
    bisect = bisect_right

    def dfs(i, room, value):
        nonlocal best, nodes
        nodes += 1
        if nodes > budget:
            raise TimeoutError
        if value > best:
            best = value
        if i == n:
            return
        # Fractional bound: whole items i..j-1 fit, item j fractionally.
        j = bisect(prefix_w, prefix_w[i] + room, i, n + 1) - 1
        bound = value + (prefix_v[j] - prefix_v[i])
        if j < n:
            bound += vs[j] * (room - (prefix_w[j] - prefix_w[i])) / ws[j]
        # Values are integers and float error here is far below 0.01,
        # so a bound this close to the incumbent cannot hide a better
        # integer solution.
        if bound <= best + 0.01:
            return
        w = ws[i]
        if w <= room:
            dfs(i + 1, room - w, value + vs[i])
        dfs(i + 1, room, value)

    try:
        dfs(0, cap, 0)
    except TimeoutError:
        return None
    return best


def _pruned_subsets(items, cap):
    """Pareto frontier of all subset sums, as parallel weight/value lists."""
    packed = [MASK]
    for w, v in items:
        delta = (w << 45) - v
        packed += [x + delta for x in packed]
    limit = ((cap + 1) << 45) - 1
    packed = sorted(x for x in packed if x <= limit)
    weights = []
    values = []
    best = -1
    for x in packed:
        v = MASK - (x & MASK)
        if v > best:
            weights.append(x >> 45)
            values.append(v)
            best = v
    return weights, values


def solve_mitm(items, cap):
    """Meet in the middle: prune both halves, then sweep with two pointers."""
    half = len(items) // 2
    fw, fv = _pruned_subsets(items[:half], cap)
    gw, gv = _pruned_subsets(items[half:], cap)
    ans = 0
    j = len(fw) - 1
    for w, v in zip(gw, gv):
        room = cap - w
        while fw[j] > room:
            j -= 1
        total = v + fv[j]
        if total > ans:
            ans = total
    return ans


def solve_case(items, cap):
    # items: usable (weight <= cap), positive value only.
    if not items:
        return 0
    total_w = 0
    total_v = 0
    for w, v in items:
        total_w += w
        total_v += v
    if total_w <= cap:
        return total_v
    n = len(items)
    if cap <= 2000 and n > 4 * cap:
        # At most cap // w copies of weight w can ever be taken; keep
        # only the most valuable ones.  This collapses cases with very
        # many items and a tiny capacity.
        buckets = [[] for _ in range(cap + 1)]
        for w, v in items:
            buckets[w].append(v)
        items = []
        for w in range(1, cap + 1):
            vals = buckets[w]
            if vals:
                vals.sort(reverse=True)
                items += [(w, v) for v in vals[:cap // w]]
        n = len(items)
        total_w = sum(w for w, _ in items)
        total_v = sum(v for _, v in items)
        if total_w <= cap:
            return total_v
    cap_cells = n * (cap if cap < total_w else total_w)
    val_cells = n * total_v
    if n <= 34 and cap > 20000 and total_v > 20000:
        # Neither DP dimension is small: branch and bound first, with
        # meet in the middle as the guaranteed fallback.
        ans = solve_bnb(items, cap)
        if ans is not None:
            return ans
        return solve_mitm(items, cap)
    if val_cells <= 700000 and val_cells <= cap_cells:
        return solve_value(items, cap, total_v)
    if cap_cells <= 4000:
        # Lightest first: the reached window (and so each DP slice)
        # grows as slowly as possible.
        items.sort()
        return solve_capacity(items, cap)
    return solve_frontier(items, cap, total_v)


def main():
    if len(sys.argv) > 2:
        in_path, out_path = sys.argv[1], sys.argv[2]
    else:
        name = os.listdir(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))[0]
        in_path = os.environ.get("MAKEFUN_INPUT_DIR", "/input") + "/" + name
        out_path = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output") + "/" + name[:-3] + ".out"
    with open(in_path, "rb") as f:
        nums = list(map(int, f.read().split()))
    answers = []
    if nums:
        pos = 1
        for _ in range(nums[0]):
            n = nums[pos]
            cap = nums[pos + 1]
            pos += 2
            items = []
            append = items.append
            for _ in range(n):
                w = nums[pos]
                v = nums[pos + 1]
                pos += 2
                if w <= cap and v:
                    append((w, v))
            answers.append(solve_case(items, cap))
    with open(out_path, "w") as f:
        if answers:
            f.write("\n".join(map(str, answers)))
            f.write("\n")


if __name__ == "__main__":
    main()
