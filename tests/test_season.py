"""Whole-season checks on real 2025/26 data (downloaded the first time, then cached)."""
import json

import numpy as np
import pytest

from fpl import data
from fpl.forecast import Forecaster, exponential_smoothing
from fpl.rules import BUDGET, HIT_COST, chip_window, rules_for, selling_price
from fpl.simulator import simulate

NAME = "2025-26"


@pytest.fixture(scope="module")
def seasons():
    try:
        return data.load(NAME), data.load(data.previous(NAME))
    except data.DataError as e:
        pytest.skip(str(e))


@pytest.fixture(scope="module")
def result(seasons):
    return simulate(*seasons)


def test_every_week_obeys_the_rules(result):
    squad, bank, free, used = {}, BUDGET, None, set()
    for w in result["weeks"]:
        cards = w["xi"] + w["bench"]
        now = {c["id"]: c for c in cards}
        assert len(now) == 15
        assert sorted(c["pos"] for c in cards) == sorted(
            ["GK"] * 2 + ["DEF"] * 5 + ["MID"] * 5 + ["FWD"] * 3)
        moves = len(set(now) - set(squad)) if squad else 0
        if squad:                                    # money, recomputed independently
            sold = sum(selling_price(squad[i], t["out"]["price"])
                       for t in w["transfers"] for i in [t["out"]["id"]])
            spent = sum(t["in"]["price"] for t in w["transfers"])
            assert w["bank"] == bank + sold - spent
            assert moves == len(w["transfers"])
        else:
            assert w["bank"] == BUDGET - sum(c["price"] for c in cards)
        assert w["bank"] >= 0
        if moves or not squad:
            clubs = [c["club"] for c in cards]
            assert max(clubs.count(c) for c in clubs) <= 3
        if w["chip"]:
            key = (chip_window(rules_for(NAME), w["gw"])[0], w["chip"])
            assert key not in used
            used.add(key)
        if squad and w["chip"] not in ("wildcard", "freehit"):
            assert w["hits"] == max(moves - free, 0)
        assert w["points"] == w["gross"] - HIT_COST * w["hits"]
        squad = dict(w["state"]["squad"])
        bank, free = w["state"]["bank"], w["state"]["free"]
        assert 1 <= free <= 5


def test_decisions_do_not_use_the_future(seasons, result):
    """Delete every result from GW12 on. The first 12 decisions must not change."""
    cut = simulate(data.as_of(seasons[0], 12), seasons[1], until=12)
    pick = lambda w: ([c["id"] for c in w["xi"]], [c["id"] for c in w["bench"]],
                      w["captain"], w["chip"])
    assert [pick(w) for w in cut["weeks"]] == [pick(w) for w in result["weeks"][:12]]


def test_live_pick_is_kept_and_scored_later(seasons):
    early = json.loads(json.dumps(simulate(data.as_of(seasons[0], 6), seasons[1], until=9)))
    assert not early["weeks"][5]["real"]
    # Change the shown captain by hand: the later run must respect what was shown.
    w = early["weeks"][5]
    w["captain"], w["vice"] = w["vice"], w["captain"]
    late = simulate(data.as_of(seasons[0], 8), seasons[1], until=8, earlier=early)
    assert late["weeks"][5]["captain"] == w["captain"] and late["weeks"][5]["real"]
    assert late["weeks"][5]["points"] == int(late["weeks"][5]["points"])
    assert late["weeks"][6]["real"] and not late["weeks"][7]["real"]


def test_forecast_beats_the_old_one(seasons):
    s, last = seasons
    f, new, old = Forecaster(s, last), [], []
    for gw in range(4, 39):
        a, b = f.expected(gw)[:, 0], exponential_smoothing(s, gw)
        real, m = np.nan_to_num(s.stats["points"][:, gw]), (a > 1.5) | (b > 1.5)
        new.append(((a - real)[m] ** 2).mean())
        old.append(((b - real)[m] ** 2).mean())
    assert np.mean(new) < .85 * np.mean(old)
