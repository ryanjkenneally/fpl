"""Rule checks that need no internet connection."""
import numpy as np
import pytest

from fpl.optimiser import choose_squad, pick_lineup
from fpl.rules import (BUDGET, SeasonRules, check_squad, chip_window, next_free_transfers,
                       rules_for, selling_price, valid_xi)
from fpl.simulator import score_gameweek


@pytest.mark.parametrize("bought,now,sale", [
    (50, 50, 50), (50, 51, 50), (50, 52, 51), (50, 55, 52), (50, 47, 47)])
def test_selling_price(bought, now, sale):
    assert selling_price(bought, now) == sale


def test_free_transfers():
    r = SeasonRules("x")
    assert next_free_transfers(1, 0, None, 5, r) == 2
    assert next_free_transfers(5, 0, None, 5, r) == 5          # five at most
    assert next_free_transfers(1, 3, None, 5, r) == 1          # after hits
    assert next_free_transfers(3, 9, "wildcard", 5, r) == 3    # kept, none added
    assert next_free_transfers(1, 1, None, 16, rules_for("2025-26")) == 5
    assert next_free_transfers(1, 1, None, 16, rules_for("2026-27")) == 1


def test_chip_windows():
    r = rules_for("2026-27")
    assert chip_window(r, 19)[0] == 0 and chip_window(r, 20)[0] == 1


def market(seed=0, n=300):
    rng = np.random.default_rng(seed)
    pos = rng.choice([1, 2, 3, 4], n, p=[.12, .34, .4, .14])
    club = rng.integers(1, 21, n)
    price = rng.integers(40, 130, n)
    ep = np.clip(price[:, None] / 25 + rng.normal(0, 1.2, (n, 3)), 0, None)
    return ep, pos, club, price


@pytest.mark.parametrize("seed", range(5))
def test_first_squad_is_legal(seed):
    ep, pos, club, price = market(seed)
    p = choose_squad(ep, pos, club, price, BUDGET, np.ones(len(pos), bool))
    assert check_squad(p.squad, pos, club) == []
    assert price[p.squad].sum() <= BUDGET


@pytest.mark.parametrize("free,max_hits", [(1, 0), (2, 0), (1, 1), (5, 2)])
def test_transfers_stay_inside_the_limits(free, max_hits):
    ep, pos, club, price = market(1)
    ok = np.ones(len(pos), bool)
    first = choose_squad(ep, pos, club, price, BUDGET, ok).squad
    bank = BUDGET - price[first].sum()
    ep2 = market(2)[0]
    p = choose_squad(ep2, pos, club, price, bank, ok, owned=first,
                     sell={i: price[i] for i in first}, free=free, max_hits=max_hits)
    assert len(p.bought) == len(p.sold) <= free + max_hits
    assert p.hits == max(len(p.bought) - free, 0)
    assert check_squad(p.squad, pos, club) == []
    assert bank + price[p.sold].sum() - price[p.bought].sum() >= 0


def test_four_from_one_club_after_a_real_transfer():
    ep, pos, club, price = market(1)
    ok = np.ones(len(pos), bool)
    first = choose_squad(ep, pos, club, price, BUDGET, ok).squad
    club = club.copy()
    club[first[:4]] = 7
    args = dict(owned=first, sell={i: price[i] for i in first})
    stay = choose_squad(ep, pos, club, price, 0, ok, free=1, transfer_value=99, **args)
    assert stay.bought == []                               # allowed to hold four
    move = choose_squad(market(2)[0], pos, club, price, 50, ok, free=5, max_hits=0, **args)
    if move.bought:
        assert check_squad(move.squad, pos, club) == []


def test_lineup_is_a_legal_formation():
    for seed in range(20):
        ep, pos, club, price = market(seed)
        squad = choose_squad(ep, pos, club, price, BUDGET, np.ones(len(pos), bool)).squad
        x = np.random.default_rng(seed).random(len(pos))
        xi, bench, cap, vice = pick_lineup(squad, x, pos)
        assert valid_xi([pos[i] for i in xi]) and sorted(xi + bench) == sorted(squad)
        assert x[cap] == max(x[i] for i in xi) and cap != vice


POS = np.array([1, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 1, 2, 3, 2])     # 3-4-3 and a bench
XI, BENCH = list(range(11)), [11, 13, 12, 14]


def score(missing=(), chip=None):
    pts, mins = np.arange(1, 16), np.full(15, 90)
    mins[list(missing)] = 0
    pts[list(missing)] = 0
    return score_gameweek(XI, BENCH, 10, 9, pts, mins, POS, chip)


def test_captain_and_chips():
    assert score()[0] == 66 + 11
    assert score(chip="3xc")[0] == 66 + 22
    assert score(chip="bboost")[0] == 120 + 11


def test_vice_captain_steps_in():
    total, team, subs, armband = score(missing=[10])
    assert armband == 9 and subs == [(10, 13)]
    assert total == 66 - 11 + 14 + 10


def test_substitution_keeps_three_defenders():
    # The first bench player is a midfielder, but only a defender may replace one here.
    assert score(missing=[1])[2] == [(1, 12)]


def test_goalkeeper_only_swaps_with_goalkeeper():
    assert score(missing=[0])[2] == [(0, 11)]
    assert score(missing=[0, 11])[2] == []
