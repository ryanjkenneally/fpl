"""Plays a season gameweek by gameweek, making every decision from the statistics.

Finished gameweeks are scored with the real results. Gameweeks still to come are
scored with expected points, and are always marked as projections.
"""
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .forecast import Forecaster
from .optimiser import choose_squad, pick_lineup
from .rules import (BUDGET, CHIPS, HIT_COST, LAST_GW, MAX_FREE_TRANSFERS, POS_NAME, XI_MAX,
                    XI_MIN, check_squad, chip_window, next_free_transfers, rules_for,
                    selling_price)

RESULTS = Path(os.environ.get("FPL_RESULTS", Path(__file__).resolve().parent.parent / "results"))


@dataclass(frozen=True)
class Strategy:
    """How the manager behaves. Chosen on 2024/25, like the forecast settings."""
    horizon: int = 6               # gameweeks looked ahead when buying
    discount: float = 0.88         # how much less each further week counts
    transfer_value: float = 1.2    # points a saved free transfer is thought to be worth
    max_hits: int = 1              # most extra transfers (4 points each) in one week
    # Gain needed to play a chip: (early in its window, near the end of its window)
    wildcard: tuple = (16.0, 6.0)
    freehit: tuple = (18.0, 7.0)
    bboost: tuple = (16.0, 8.0)
    triple: tuple = (10.0, 6.0)


# ------------------------------------------------------------------ scoring

def score_gameweek(xi, bench, captain, vice, points, minutes, pos, chip=None):
    """Points for the week after automatic substitutions and the captain's armband.

    Returns (total, players who counted, [(off, on), ...], who wore the armband).
    """
    played = lambda i: minutes[i] > 0
    team, subs = list(xi), []
    if chip == "bboost":
        team = list(xi) + list(bench)
    else:
        spare = [b for b in bench if played(b)]
        for off in [i for i in xi if not played(i)]:
            for on in spare:
                after = [on if t == off else t for t in team]
                counts = {p: sum(pos[t] == p for t in after) for p in XI_MIN}
                if all(XI_MIN[p] <= counts[p] <= XI_MAX[p] for p in XI_MIN):
                    team, subs = after, subs + [(off, on)]
                    spare.remove(on)
                    break
    armband = captain if played(captain) else vice if played(vice) else None
    total = sum(points[i] for i in team)
    if armband is not None:
        total += points[armband] * (2 if chip == "3xc" else 1)
    return total, team, subs, armband


# ------------------------------------------------------------------ the season

class Manager:
    """The state an FPL manager carries from week to week, and the decisions."""

    def __init__(self, season, last_season=None, strategy=Strategy()):
        self.s, self.strategy = season, strategy
        self.rules = rules_for(season.name)
        self.pos = season.players.pos.to_numpy()
        self.forecaster = Forecaster(season, last_season)
        self.squad, self.paid = [], {}       # player rows, and what each one cost
        self.bank, self.free = BUDGET, 1
        self.chips = {}                      # (window number, chip) -> gameweek used

    def play(self, gw):
        s, st, pos = self.s, self.strategy, self.pos
        ep = self.forecaster.expected(gw, st.horizon)
        real = gw <= s.last_finished
        price = np.nan_to_num(s.price[:, gw], nan=0)
        club = np.nan_to_num(s.club[:, gw], nan=0).astype(int)
        eligible = price > 0
        if gw > s.last_finished:             # do not buy a player who has left the league
            eligible &= s.players.status.to_numpy() != "u"
        weights = st.discount ** np.arange(st.horizon)
        weights[max(LAST_GW - gw + 1, 1):] = 0
        old, old_paid, old_bank = list(self.squad), dict(self.paid), self.bank
        sell = {i: int(selling_price(self.paid[i], price[i])) for i in old}
        common = dict(pos=pos, club=club, price=price, budget=self.bank,
                      eligible=eligible, owned=old, sell=sell)
        solve = lambda **k: choose_squad(**{**common, "ep": ep, "weights": weights, **k})
        # A transfer you cannot save is free to use.
        saveable = self.free < MAX_FREE_TRANSFERS and gw < LAST_GW and \
            self.rules.transfer_topups.get(gw + 1, 0) <= self.free
        free = self.free if old else None
        plan = solve(free=free, transfer_value=st.transfer_value if saveable else 0.05,
                     max_hits=st.max_hits)
        chip, gain = (None, 0.0)
        if old:
            chip, gain, plan = self._chip(gw, ep, plan, solve, weights)
        hits = plan.hits if chip not in ("wildcard", "freehit") else 0

        # Carry out the transfers.
        self.bank += sum(sell[i] for i in plan.sold) - int(sum(price[i] for i in plan.bought))
        self.squad = plan.squad
        for i in plan.sold:
            self.paid.pop(i)
        for i in plan.bought:
            self.paid[i] = int(price[i])

        now = ep[:, 0]
        xi, bench, cap, vice = pick_lineup(self.squad, now, pos)
        if real:
            pts = np.nan_to_num(s.stats["points"][:, gw])
            mins = np.nan_to_num(s.stats["minutes"][:, gw])
        else:
            pts, mins = now, np.ones(len(now))
        total, counted, subs, armband = score_gameweek(xi, bench, cap, vice, pts, mins, pos, chip)
        expected = score_gameweek(xi, bench, cap, vice, now, np.ones(len(now)), pos, chip)[0]
        week = self._record(gw, real, plan, chip, gain, hits, xi, bench, cap, vice, armband, subs,
                            counted, pts, mins, ep, price, club, total, expected, old, sell)
        legal = check_squad(self.squad, pos, club)
        if plan.bought and legal or self.bank < 0:
            raise RuntimeError(f"GW{gw} broke the rules: {legal or 'overspent'}")

        used = len(plan.bought) if old else 0
        if chip == "freehit":                # the old team comes back afterwards
            self.squad, self.paid, self.bank = old, old_paid, old_bank
        if old:
            self.free = next_free_transfers(self.free, used, chip, gw + 1, self.rules)
        else:
            self.free = 1
        week["state"] = self.state()
        return week

    # ------------------------------------------------------------ keeping past decisions
    def state(self):
        ids = self.s.players.id.to_numpy()
        return {"squad": [[int(ids[i]), int(self.paid[i])] for i in self.squad],
                "bank": int(self.bank), "free": int(self.free),
                "chips": [[n, c, g] for (n, c), g in self.chips.items()]}

    def restore(self, state):
        row = {int(p): i for i, p in enumerate(self.s.players.id)}
        self.squad = [row[p] for p, _ in state["squad"]]
        self.paid = {row[p]: paid for p, paid in state["squad"]}
        self.bank, self.free = state["bank"], state["free"]
        self.chips = {(n, c): g for n, c, g in state["chips"]}

    def settle(self, week):
        """Score a decision that was made before the deadline, now the results are in."""
        s, gw = self.s, week["gw"]
        if week["real"] or gw > s.last_finished:
            return week
        row = {int(p): i for i, p in enumerate(s.players.id)}
        cards = week["xi"] + week["bench"]
        xi, bench = [row[c["id"]] for c in week["xi"]], [row[c["id"]] for c in week["bench"]]
        pts = np.nan_to_num(s.stats["points"][:, gw])
        mins = np.nan_to_num(s.stats["minutes"][:, gw])
        total, counted, subs, armband = score_gameweek(
            xi, bench, row[week["captain"]], row[week["vice"]], pts, mins, self.pos, week["chip"])
        for c in cards:
            i = row[c["id"]]
            c.update(points=float(pts[i]), minutes=int(mins[i]), counted=i in counted)
        names = s.players.name.to_numpy()
        week.update(real=True, gross=float(total), points=float(total) - HIT_COST * week["hits"],
                    subs=[[str(names[a]), str(names[b])] for a, b in subs],
                    armband=None if armband is None else int(s.players.id[armband]),
                    average=s.averages.get(gw))
        return week

    # ------------------------------------------------------------ chips
    def _chip(self, gw, ep, plan, solve, weights):
        """Play a chip when its gain beats a bar that drops as its window runs out."""
        gains, bars, plans, spare = self.chip_gains(gw, ep, plan, solve, weights)
        if not gains:
            return None, 0.0, plan
        ratio = {c: gains[c] / bars[c] for c in gains}
        best = max(ratio, key=ratio.get)
        if ratio[best] < 1 and not (spare == 0 and gains[best] > 0):
            return None, 0.0, plan
        self.chips[(chip_window(self.rules, gw)[0], best)] = gw
        return best, float(gains[best]), plans.get(best, plan)

    def chip_gains(self, gw, ep, plan, solve, weights):
        """What each chip still in hand is worth this week, and the gain it needs.

        Returns ({chip: gain}, {chip: bar}, {chip: squad plan}, spare weeks). A gain of
        -1 means a later gameweek inside the forecast looks better for that chip.
        """
        st = self.strategy
        number, first, last = chip_window(self.rules, gw)
        left = [c for c in CHIPS if (number, c) not in self.chips]
        if any(g == gw - 1 and c == "freehit" for (_, c), g in self.chips.items()) \
                and "freehit" in left:
            left.remove("freehit")           # not allowed two weeks in a row
        if not left:
            return {}, {}, {}, 0
        ahead = min(last - gw + 1, ep.shape[1])
        lineup = lambda squad, w: pick_lineup(squad, ep[:, w], self.pos)

        def week_value(squad, w):
            xi, _, cap, _ = lineup(squad, w)
            return ep[xi, w].sum() + ep[cap, w]
        gains, plans = {}, {}
        if "3xc" in left:
            best = [ep[lineup(plan.squad, w)[2], w] for w in range(ahead)]
            gains["3xc"] = best[0] if best[0] >= max(best) - 1e-9 else -1
        if "bboost" in left:
            best = [ep[lineup(plan.squad, w)[1], w].sum() for w in range(ahead)]
            gains["bboost"] = best[0] if best[0] >= max(best) - 1e-9 else -1
        if "freehit" in left:
            plans["freehit"] = solve(ep=ep[:, :1], weights=[1.0], free=None, bench=.03)
            gains["freehit"] = week_value(plans["freehit"].squad, 0) \
                - week_value(plan.squad, 0) + HIT_COST * plan.hits
        if "wildcard" in left:
            plans["wildcard"] = p = solve(free=None)
            gains["wildcard"] = HIT_COST * plan.hits + sum(
                weights[w] * (week_value(p.squad, w) - week_value(plan.squad, w))
                for w in range(ep.shape[1]))
        bars = {"3xc": st.triple, "bboost": st.bboost, "freehit": st.freehit,
                "wildcard": st.wildcard}
        # Chips cannot share a week, so leave a week for each of the others.
        spare = max(last - gw + 1 - len(left), 0)
        share = spare / max(last - first + 1 - len(left), 1)
        bar = {c: bars[c][1] + (bars[c][0] - bars[c][1]) * share for c in gains}
        return gains, bar, plans, spare

    # ------------------------------------------------------------ the report
    def _record(self, gw, real, plan, chip, gain, hits, xi, bench, cap, vice, armband, subs,
                counted, pts, mins, ep, price, club, total, expected, old, sell):
        s, pos = self.s, self.pos
        short = dict(zip(s.teams.id, s.teams.short))
        names = s.players.name.to_numpy()
        games = self.fixtures_text(gw)

        def card(i):
            return {"id": int(s.players.id[i]), "name": str(names[i]), "pos": POS_NAME[pos[i]],
                    "club": short.get(club[i], "?"), "price": int(price[i]),
                    "ep": round(float(ep[i, 0]), 2), "points": round(float(pts[i]), 2),
                    "minutes": int(mins[i]) if real else None,
                    "fixture": games.get(club[i], "no game"), "counted": i in counted}
        look = 1 if chip == "freehit" else min(ep.shape[1], LAST_GW - gw + 1)
        moves = []
        if old:
            for p in POS_NAME:               # pair sales and purchases by position
                out = [i for i in plan.sold if pos[i] == p]
                new = [i for i in plan.bought if pos[i] == p]
                for a, b in zip(sorted(out, key=lambda i: -ep[i].sum()),
                                sorted(new, key=lambda i: -ep[i].sum())):
                    moves.append({"out": card(a), "in": card(b), "sold_for": int(sell[a]),
                                  "bought_for": int(price[b]), "weeks": look,
                                  "gain": round(float(ep[b, :look].sum() - ep[a, :look].sum()), 1)})
        worth = sum(selling_price(self.paid[i], price[i]) for i in self.squad)
        return {
            "gw": gw, "real": real, "chip": chip, "chip_name": CHIPS.get(chip),
            "chip_gain": round(gain, 1), "xi": [card(i) for i in xi],
            "bench": [card(i) for i in bench], "captain": int(s.players.id[cap]),
            "vice": int(s.players.id[vice]),
            "armband": None if armband is None else int(s.players.id[armband]),
            "subs": [[str(names[a]), str(names[b])] for a, b in subs], "transfers": moves,
            "hits": hits, "free_before": self.free if old else None,
            "gross": round(float(total), 1), "points": round(float(total) - HIT_COST * hits, 1),
            "expected": round(float(expected) - HIT_COST * hits, 1),
            "bank": int(self.bank), "value": int(worth + self.bank),
            "average": s.averages.get(gw), "deadline": s.deadlines.get(gw)}

    def fixtures_text(self, gw):
        short, out = dict(zip(self.s.teams.id, self.s.teams.short)), {}
        for f in self.s.fixtures[self.s.fixtures.gw == gw].itertuples():
            out.setdefault(f.home, []).append(f"{short[f.away]} (H)")
            out.setdefault(f.away, []).append(f"{short[f.home]} (A)")
        return {t: ", ".join(v) for t, v in out.items()}


def simulate(season, last_season=None, strategy=Strategy(), log=lambda m: None,
             until=LAST_GW, earlier=None):
    """Play the whole season and return everything the website shows.

    earlier: the last saved result for this season. Decisions whose deadline has
    passed are kept from it, so the team you were shown on Friday is the team that
    gets scored on Monday. Without it, every past week is decided afresh.
    """
    boss = Manager(season, last_season, strategy)
    kept = {}
    if earlier and earlier["season"] == season.name and earlier["strategy"] == _plain(strategy):
        ids = set(season.players.id)
        for w in earlier["weeks"]:
            if w["gw"] > min(earlier["next_gw"], season.next_gw - 1) or \
                    not {c["id"] for c in w["xi"] + w["bench"]} <= ids or \
                    not {p for p, _ in w["state"]["squad"]} <= ids:
                break
            kept[w["gw"]] = w
    weeks, total = [], 0.0
    for gw in range(1, until + 1):
        if gw in kept:
            week = boss.settle(kept[gw])
            boss.restore(week["state"])
        else:
            week = boss.play(gw)
        total += week["points"]
        week["total"] = round(total, 1)
        weeks.append(week)
        kind = "played" if week["real"] else "projected"
        log(f"GW{gw} {kind}: {week['points']:.0f} points, {total:.0f} in total")
    real = [w for w in weeks if w["real"]]
    return {"season": season.name, "source": season.source, "fetched": season.fetched,
            "last_finished": season.last_finished, "next_gw": season.next_gw,
            "strategy": _plain(strategy), "weeks": weeks,
            "real_total": round(sum(w["points"] for w in real), 1),
            "projected_total": round(total, 1),
            "average_total": sum(w["average"] or 0 for w in real) or None,
            "players": player_table(boss)}


def _plain(strategy):
    """The settings as they look after a trip through JSON, so two can be compared."""
    return json.loads(json.dumps(asdict(strategy)))


def player_table(boss):
    """Forecast for every player over the next weeks (or the season's final numbers)."""
    s, pos = boss.s, boss.pos
    short = dict(zip(s.teams.id, s.teams.short))
    done = s.next_gw > LAST_GW
    weeks = 1 if done else min(6, LAST_GW - s.next_gw + 1)
    gw = LAST_GW if done else s.next_gw
    ep = boss.forecaster.expected(gw, weeks)
    pts, mins = np.nansum(s.stats["points"], 1), np.nansum(s.stats["minutes"], 1)
    return {"gw": gw, "weeks": weeks, "rows": [
        {"id": int(p.id), "name": p.name_, "club": short.get(p.team, "?"),
         "pos": POS_NAME[p.pos], "price": int(p.price), "points": int(pts[i]),
         "minutes": int(mins[i]), "next": round(float(ep[i, 0]), 2),
         "sum": round(float(ep[i].sum()), 1),
         "news": p.news if isinstance(p.news, str) else ""}
        for i, p in enumerate(s.players.rename(columns={"name": "name_"}).itertuples())]}


def save(result):
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{result['season']}.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(result), encoding="utf-8")
    temp.replace(path)
    return path


def load_result(name):
    path = RESULTS / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
