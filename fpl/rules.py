"""The rules of Fantasy Premier League, in one place.

Money is held in whole tenths of a million (55 means £5.5m), the same way the
FPL API does it, so there are no floating point rounding errors.
"""
from dataclasses import dataclass, field

GK, DEF, MID, FWD = 1, 2, 3, 4
POS_NAME = {GK: "GK", DEF: "DEF", MID: "MID", FWD: "FWD"}

BUDGET = 1000
SQUAD_SIZE = 15
SQUAD_SHAPE = {GK: 2, DEF: 5, MID: 5, FWD: 3}
XI_MIN = {GK: 1, DEF: 3, MID: 2, FWD: 1}
XI_MAX = {GK: 1, DEF: 5, MID: 5, FWD: 3}
MAX_PER_CLUB = 3
MAX_FREE_TRANSFERS = 5
HIT_COST = 4
LAST_GW = 38

GOAL_POINTS = {GK: 10, DEF: 6, MID: 5, FWD: 4}
CLEAN_SHEET_POINTS = {GK: 4, DEF: 4, MID: 1, FWD: 0}
ASSIST_POINTS = 3
DEFCON_POINTS = 2
DEFCON_THRESHOLD = {GK: 10**6, DEF: 10, MID: 12, FWD: 12}

CHIPS = {"wildcard": "Wildcard", "freehit": "Free Hit",
         "bboost": "Bench Boost", "3xc": "Triple Captain"}


@dataclass(frozen=True)
class SeasonRules:
    """What differs from one season to the next."""
    name: str
    # Each chip can be used once inside each window (first GW, last GW).
    chip_windows: tuple = ((1, 19), (20, 38))
    # {gameweek: free transfers are topped up to this number}
    transfer_topups: dict = field(default_factory=dict)


SEASONS = {
    # Extra transfers were given in GW16 of 2025/26 for the Africa Cup of Nations.
    "2025-26": SeasonRules("2025-26", transfer_topups={16: 5}),
    "2026-27": SeasonRules("2026-27"),
}


def rules_for(season):
    return SEASONS.get(season, SeasonRules(season))


def selling_price(bought_for, price_now):
    """You keep half of any rise, rounded down to £0.1m, and take the full loss of any fall."""
    if price_now <= bought_for:
        return price_now
    return bought_for + (price_now - bought_for) // 2


def next_free_transfers(free, used, chip, next_gw, rules):
    """Free transfers available for the next gameweek."""
    if chip in ("wildcard", "freehit"):
        left = free            # saved transfers are kept, and none is added
    else:
        left = min(MAX_FREE_TRANSFERS, max(0, free - used) + 1)
    return max(left, rules.transfer_topups.get(next_gw, 0))


def chip_window(rules, gw):
    for i, (a, b) in enumerate(rules.chip_windows):
        if a <= gw <= b:
            return i, a, b
    raise ValueError(f"GW{gw} is not in a chip window")


def valid_xi(positions):
    """True if a list of 11 positions is a legal formation."""
    return len(positions) == 11 and all(
        XI_MIN[p] <= positions.count(p) <= XI_MAX[p] for p in SQUAD_SHAPE)


def check_squad(squad, pos, team):
    """Return a list of broken squad rules (empty when the squad is legal)."""
    problems = []
    if len(set(squad)) != SQUAD_SIZE:
        problems.append("squad must be 15 different players")
    for p, n in SQUAD_SHAPE.items():
        have = sum(pos[i] == p for i in squad)
        if have != n:
            problems.append(f"{have} {POS_NAME[p]} instead of {n}")
    clubs = [team[i] for i in squad]
    for c in set(clubs):
        if clubs.count(c) > MAX_PER_CLUB:
            problems.append(f"{clubs.count(c)} players from club {c}")
    return problems
