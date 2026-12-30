"""Suggestions for your own team, from the same forecast and solver Autopilot uses.

Every plan is scored in one currency: expected points over the next six gameweeks,
where later weeks count a little less, the captain counts twice and the bench counts a
little. That makes a transfer, a hit and a saved free transfer comparable.
"""
import numpy as np

from .myteam import TeamError
from .optimiser import choose_squad, pick_lineup
from .rules import (CHIPS, HIT_COST, LAST_GW, MAX_PER_CLUB, POS_NAME, chip_window,
                    next_free_transfers)
from .simulator import Manager, score_gameweek

BENCH = 0.12           # the share of a bench player's points that is counted
CLOSE = 1.0            # a lead smaller than this is called a close decision


def squad_value(squad, ep, pos, weights, bench=BENCH):
    """What the solver maximises, for one given squad."""
    total = 0.0
    for w in range(ep.shape[1]):
        xi, rest, cap, _ = pick_lineup(squad, ep[:, w], pos)
        total += weights[w] * (ep[xi, w].sum() + bench * ep[rest, w].sum() + ep[cap, w])
    return float(total)


def advise(season, last_season, team):
    """Everything the suggestions page shows, as plain data."""
    gw = season.next_gw
    if gw > LAST_GW:
        raise TeamError("The season is over, so there is nothing left to plan.")
    boss = Manager(season, last_season)
    st, pos = boss.strategy, boss.pos
    weeks = min(st.horizon, LAST_GW - gw + 1)
    ep = boss.forecaster.expected(gw, weeks)
    weights = st.discount ** np.arange(weeks)
    price = np.nan_to_num(season.price[:, gw]).astype(int)
    club = np.nan_to_num(season.club[:, gw]).astype(int)
    eligible = (price > 0) & (season.players.status.to_numpy() != "u")
    row = {int(p): i for i, p in enumerate(season.players.id)}
    owned = [row[p["id"]] for p in team.players]
    sell = {row[p["id"]]: int(price[row[p["id"]]] if p["sell"] is None else
                              min(p["sell"], price[row[p["id"]]])) for p in team.players}
    locked = [row[p["id"]] for p in team.players if p["keep"]]
    number, first, last = chip_window(boss.rules, gw)
    boss.chips = {(number, c): 0 for c in CHIPS if c not in team.chips}

    def solve(**k):
        args = dict(ep=ep, weights=weights, pos=pos, club=club, price=price, budget=team.bank,
                    eligible=eligible, owned=owned, sell=sell, bench=BENCH, locked=locked)
        try:
            return choose_squad(**{**args, **k})
        except RuntimeError as e:
            raise TeamError("No legal squad fits these choices. Check your bank and selling "
                            "prices, and that you are not keeping more than three players "
                            "from one club.") from e
    value = lambda squad: squad_value(squad, ep, pos, weights)
    saved = lambda used: next_free_transfers(team.free, used, None, gw + 1, boss.rules) \
        if gw < LAST_GW else 0

    # ---------------------------------------------- the best plan for each number of transfers
    base, options = value(owned), []
    for n in range(team.free + team.max_hits + 1):
        plan = solve(free=min(n, team.free), max_hits=max(n - team.free, 0),
                     transfer_value=.02)
        used = len(plan.bought)
        if n and used <= options[-1]["used"]:
            break                                # another transfer would not add points
        gain, lost = value(plan.squad) - base, saved(0) - saved(used)
        options.append({"plan": plan, "used": used, "gain": gain, "hit": HIT_COST * plan.hits,
                        "lost": lost, "net": gain - HIT_COST * plan.hits
                        - st.transfer_value * lost})
    ranked = sorted(options, key=lambda o: (-o["net"], o["used"]))
    best = ranked[0]
    lead = best["net"] - ranked[1]["net"] if len(ranked) > 1 else None

    # ---------------------------------------------- chips
    gains, bars, plans, spare = boss.chip_gains(gw, ep, best["plan"], solve, weights)
    chip = max(gains, key=lambda c: gains[c] / bars[c], default=None)
    if chip and gains[chip] < bars[chip] and not (spare == 0 and gains[chip] > 0):
        chip = None
    final = plans.get(chip, best["plan"])
    rebuilt = chip in ("wildcard", "freehit")
    hits = 0 if rebuilt else final.hits

    # ---------------------------------------------- how it is shown
    names, short = season.players["name"].to_numpy(), dict(zip(season.teams.id, season.teams.short))
    news = season.players.news.to_numpy()
    games = [boss.fixtures_text(gw + w) for w in range(weeks)]
    begin = boss.forecaster.parts["start"] * boss.forecaster._availability(
        gw, season.last_finished + 1)

    def card(i):
        return {"id": int(season.players.id[i]), "name": str(names[i]), "pos": POS_NAME[pos[i]],
                "club": short.get(club[i], "?"), "price": int(price[i]),
                "sell": sell.get(i), "ep": round(float(ep[i, 0]), 2),
                "sum": round(float(ep[i].sum()), 1), "start": round(float(begin[i]) * 100),
                "fixture": games[0].get(club[i], "no game"),
                "fixtures": [g.get(club[i], "no game") for g in games],
                "news": news[i] if isinstance(news[i], str) else "", "keep": i in locked}

    def moves(plan):
        out = []
        for p in POS_NAME:
            by_ep = lambda rows: sorted((i for i in rows if pos[i] == p),
                                        key=lambda i: -ep[i].sum())
            out += [{"out": card(a), "in": card(b)}
                    for a, b in zip(by_ep(plan.sold), by_ep(plan.bought))]
        return out

    def bank_after(plan):
        return int(team.bank + sum(sell[i] for i in plan.sold)
                   - sum(int(price[i]) for i in plan.bought))

    def expected(squad, played=None, cost=0):
        xi, bench, cap, vice = pick_lineup(squad, ep[:, 0], pos)
        return score_gameweek(xi, bench, cap, vice, ep[:, 0], np.ones(len(pos)), pos,
                              played)[0] - cost

    xi, bench, cap, vice = pick_lineup(final.squad, ep[:, 0], pos)
    return {
        "gw": gw, "last_gw": gw + weeks - 1, "weeks": weeks, "deadline": season.deadlines.get(gw),
        "results_to": season.last_finished, "transfer_value": st.transfer_value,
        "chip": chip, "chip_gain": round(float(gains[chip]), 1) if chip else None,
        "moves": moves(final), "hits": hits, "used": len(final.bought),
        "bank": bank_after(final), "rebuilt": rebuilt, "net": round(best["net"], 1),
        "close": lead is not None and lead < CLOSE, "lead": lead,
        "free_next": next_free_transfers(team.free, len(final.bought), chip, gw + 1, boss.rules)
        if gw < LAST_GW else None,
        "runner_up": ranked[1]["used"] if len(ranked) > 1 else None,
        "options": [{"used": o["used"], "moves": moves(o["plan"]), "bank": bank_after(o["plan"]),
                     "gain": round(o["gain"], 1), "hit": o["hit"], "lost": o["lost"],
                     "net": round(o["net"], 1), "best": o is best,
                     "expected": round(float(expected(o["plan"].squad, cost=o["hit"])), 1)}
                    for o in options],
        "more_allowed": team.free + team.max_hits > options[-1]["used"],
        "swaps": [{"out": card(a), "in": card(b), "gain": round(g, 1),
                   "now": round(float(expected([b if i == a else i for i in owned])
                                      - expected(owned)), 1),
                   "bank": int(team.bank + sell[a] - price[b])}
                  for g, a, b in single_swaps(owned, locked, sell, team.bank, ep, pos, club, price,
                                              eligible, weights)],
        "chips": [{"name": CHIPS[c], "best": c == chip, "gain": round(float(gains[c]), 1),
                   "bar": round(float(bars[c]), 1), "later": gains[c] < 0
                   and c in ("3xc", "bboost")} for c in gains],
        "chips_end": last, "chips_spare": spare,
        "xi": [card(i) for i in xi], "bench": [card(i) for i in bench],
        "captain": int(season.players.id[cap]), "vice": int(season.players.id[vice]),
        "captains": [card(i) for i in sorted(xi, key=lambda i: -ep[i, 0])[:4]],
        "expected": round(float(expected(final.squad, chip, HIT_COST * hits)), 1),
        "expected_now": round(float(expected(owned)), 1),
        "squad": [card(i) for i in sorted(owned, key=lambda i: (pos[i], -ep[i].sum()))],
    }


def single_swaps(owned, locked, sell, bank, ep, pos, club, price, eligible, weights,
                 show=8, each=2):
    """The best one-for-one transfers: [(gain, player out, player in)], best first."""
    base, score, held, found = squad_value(owned, ep, pos, weights), ep @ weights, set(owned), []
    for out in owned:
        if out in locked:
            continue
        rest = [i for i in owned if i != out]
        clubs = np.bincount(club[rest], minlength=club.max() + 1)
        if clubs.max() > MAX_PER_CLUB:
            continue                             # still four from one club: not a legal move
        ok = np.where(eligible & (pos == pos[out]) & (price <= bank + sell[out])
                      & (clubs[club] < MAX_PER_CLUB))[0]
        ok = [i for i in ok[np.argsort(-score[ok], kind="stable")] if i not in held][:8]
        gains = [(squad_value(rest + [i], ep, pos, weights) - base, out, int(i)) for i in ok]
        found += sorted(gains, reverse=True)[:each]
    return [f for f in sorted(found, reverse=True)[:show] if f[0] > 0.05]
