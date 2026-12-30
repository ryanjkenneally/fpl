"""Picks squads by solving an integer programme with SciPy's HiGHS solver.

It does not try combinations one at a time. The FPL rules are written as linear
constraints, and the solver returns the legal squad with the highest expected points.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from .rules import HIT_COST, MAX_PER_CLUB, SQUAD_SHAPE, SQUAD_SIZE, XI_MAX, XI_MIN


@dataclass
class Plan:
    squad: list          # player rows, 15 of them
    value: float         # what the solver maximised
    bought: list
    sold: list
    hits: int


def choose_squad(ep, pos, club, price, budget, eligible, *, owned=(), sell=None,
                 free=None, weights=None, bench=0.12, transfer_value=0.0, max_hits=2,
                 locked=()):
    """The best legal squad for the coming gameweeks.

    ep       [player, week] expected points
    budget   money in the bank (the whole budget when nothing is owned)
    owned    rows of the players held now
    sell     {row: selling price} for the players held now
    free     free transfers available, or None for unlimited (GW1, Wildcard, Free Hit)
    locked   rows of held players who must stay in the squad
    """
    weeks = ep.shape[1]
    weights = np.ones(weeks) if weights is None else np.asarray(weights, float)
    owned = list(owned)
    held = np.zeros(len(pos), bool)
    held[owned] = True
    # Leave out players nobody would buy, which keeps each solve well under a second.
    score = ep @ weights
    keep = held.copy()
    for p in SQUAD_SHAPE:
        idx = np.where((pos == p) & eligible)[0]
        keep[idx[np.argsort(-score[idx])[:60]]] = True
        keep[idx[np.argsort(price[idx], kind="stable")[:12]]] = True
    ids = np.where(keep)[0]
    n = len(ids)
    e, q, k, c = ep[ids], pos[ids], held[ids], club[ids]
    cost = np.array([sell[i] if held[i] else price[i] for i in ids], float)

    # Variables: s (in squad), then x (starts) and cap (captain) per week,
    # then hits, then the number of free transfers used.
    S = lambda i: i
    X = lambda i, w: n + w * 2 * n + i
    C = lambda i, w: n + w * 2 * n + n + i
    HITS = n + 2 * n * weeks
    USED = HITS + 1
    total = USED + 1
    obj = np.zeros(total)
    obj[:n] = -(e @ weights) * bench
    a = np.arange(n)
    for w in range(weeks):
        obj[X(a, w)] = -weights[w] * e[:, w] * (1 - bench)
        obj[C(a, w)] = -weights[w] * e[:, w]
    obj[HITS] = HIT_COST
    obj[USED] = transfer_value

    R, K, V, lo, hi = [], [], [], [], []

    def add(cols, vals, low, high):
        R.append(np.full(len(cols), len(lo)))
        K.append(np.asarray(cols))
        V.append(np.broadcast_to(np.asarray(vals, float), (len(cols),)))
        lo.append(low)
        hi.append(high)

    for p, need in SQUAD_SHAPE.items():
        add(a[q == p], 1, need, need)
    for t in np.unique(c):
        here = a[c == t]
        # A real-life transfer can leave four from one club. FPL lets you keep them
        # until you make a transfer, so the limit only bites once one is made.
        over = max(int(k[here].sum()) - MAX_PER_CLUB, 0)
        if over and free is not None:
            add(np.append(here, [HITS, USED]), np.append(np.ones(len(here)), [over, over]),
                0, MAX_PER_CLUB + over)
        else:
            add(here, 1, 0, MAX_PER_CLUB)
    # Money: buying costs the price, keeping a player "costs" the sale you give up.
    add(a, cost, 0, budget + sum(sell[i] for i in owned) if owned else budget)
    if owned and free is not None:
        # transfers made = players sold = 15 - players kept = free ones used + hits
        kept = a[k]
        add(np.append(kept, [HITS, USED]), np.ones(len(kept) + 2), SQUAD_SIZE, SQUAD_SIZE)
    for w in range(weeks):
        add(X(a, w), 1, 11, 11)
        add(C(a, w), 1, 1, 1)
        for p in SQUAD_SHAPE:
            add(X(a[q == p], w), 1, XI_MIN[p], XI_MAX[p])
    rows, m = [np.concatenate(R)], len(lo)
    cols, vals = [np.concatenate(K)], [np.concatenate(V)]
    for w in range(weeks):
        for left, right in ((X(a, w), S(a)), (C(a, w), X(a, w))):    # left <= right
            r = m + a
            rows += [r, r]
            cols += [left, right]
            vals += [np.ones(n), -np.ones(n)]
            lo += [-1.0] * n
            hi += [0.0] * n
            m += n
    A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                   shape=(m, total)).tocsr()
    top = np.ones(total)
    limited = bool(owned) and free is not None
    top[HITS], top[USED] = (max_hits, free) if limited else (0, 0)
    low = np.zeros(total)
    low[:n] = np.isin(ids, list(locked))
    whole = np.zeros(total)
    whole[:n] = 1
    whole[[HITS, USED]] = 1
    res = milp(obj, constraints=LinearConstraint(A, lo, hi), bounds=Bounds(low, top),
               integrality=whole, options={"time_limit": 30, "mip_rel_gap": 1e-4})
    if res.x is None:
        raise RuntimeError(f"No legal squad could be found: {res.message}")
    squad = [int(ids[i]) for i in a if res.x[i] > .5]
    return Plan(squad, -res.fun, bought=sorted(set(squad) - set(owned)),
                sold=sorted(set(owned) - set(squad)), hits=int(round(res.x[HITS])))


def pick_lineup(squad, ep, pos):
    """(starting eleven, bench in order, captain, vice-captain) for one gameweek."""
    best = sorted(squad, key=lambda i: (-ep[i], i))
    keepers = [i for i in best if pos[i] == 1]
    xi = [keepers[0]]
    for p in (2, 3, 4):                       # the legal minimum in each position
        xi += [i for i in best if pos[i] == p][:XI_MIN[p]]
    for i in best:                            # then the best of the rest
        if len(xi) == 11:
            break
        if i not in xi and pos[i] != 1 and sum(pos[j] == pos[i] for j in xi) < XI_MAX[pos[i]]:
            xi.append(i)
    xi.sort(key=lambda i: (pos[i], -ep[i], i))
    bench = [keepers[1]] + [i for i in best if i not in xi and pos[i] != 1]
    leaders = sorted(xi, key=lambda i: (-ep[i], i))
    return xi, bench, leaders[0], leaders[1]
