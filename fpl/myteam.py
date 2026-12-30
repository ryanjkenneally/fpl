"""Your own FPL team: reading it from the FPL site or the form, and keeping it on disk.

The team is saved in results/my_team.json on this computer and nowhere else.
"""
import json
import re
import unicodedata
from dataclasses import asdict, dataclass, field

import numpy as np

from . import data, simulator
from .rules import (CHIPS, LAST_GW, MAX_FREE_TRANSFERS, POS_NAME, SQUAD_SHAPE, SQUAD_SIZE,
                    chip_window, next_free_transfers, rules_for, selling_price)

MAX_EXTRA = 3          # most points hits the form lets you allow


class TeamError(ValueError):
    """Something about the team is wrong. Holds messages written for the user."""

    def __init__(self, *problems):
        super().__init__(" ".join(problems))
        self.problems = list(problems)


@dataclass
class Team:
    gw: int                      # the gameweek the team was entered for
    players: list                # [{"id", "sell" (tenths, or None for today's price), "keep"}]
    bank: int = 0                # tenths of a million
    free: int = 1
    chips: list = field(default_factory=list)    # chips that can still be played now
    max_hits: int = 1            # extra transfers, at 4 points each, you would accept
    entry: int | None = None     # FPL team ID, when it was read from the FPL site
    name: str = ""


# ------------------------------------------------------------------ on disk

def _path():
    return simulator.RESULTS / "my_team.json"


def save(team):
    simulator.RESULTS.mkdir(parents=True, exist_ok=True)
    temp = _path().with_suffix(".tmp")
    temp.write_text(json.dumps(asdict(team)), encoding="utf-8")
    temp.replace(_path())


def load(season):
    """The saved team, or None when there is none or it is from another season."""
    try:
        team = Team(**json.loads(_path().read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError):
        return None
    known = set(season.players.id)
    return team if all(p["id"] in known for p in team.players) else None


# ------------------------------------------------------------------ from the FPL site

def entry_id(text):
    """The team ID from a number, or from the address of an FPL page."""
    m = re.search(r"entry/(\d+)", text) or re.fullmatch(r"\s*(\d+)\s*", text)
    if not m:
        raise TeamError("Enter your team ID as a number, or paste the address of your "
                        "Points page on the FPL site.")
    return int(m[1])


def read_entry(entry, season):
    """A manager's squad as it stood at the last deadline, from the public FPL API.

    Transfers made since that deadline are private until the next one, so FPL does
    not include them.
    """
    base = f"{data.API}entry/{entry}/"
    try:
        info = data._get(base).json()
        history = data._get(base + "history/").json()
        moves = data._get(base + "transfers/").json()
        weeks = {w["event"]: w for w in history["current"]}
        if not weeks:
            raise TeamError("This team has not played a gameweek yet. Enter it by hand below.")
        used = [(c["name"], c["event"]) for c in history["chips"]]
        freehit = {g for c, g in used if c == "freehit"}
        # The squad goes back to the week before after a Free Hit.
        gw = max((g for g in weeks if g not in freehit), default=max(weeks))
        picks = data._get(f"{base}event/{gw}/picks/").json()["picks"]
    except data.DataError as e:
        raise TeamError(f"No team with the ID {entry} could be read from the FPL site. "
                        "Check the number, or enter your team by hand below. FPL also goes "
                        "offline for a while around each deadline.") from e
    except (KeyError, ValueError) as e:
        if isinstance(e, TeamError):
            raise
        raise TeamError("The FPL site is updating. Try again later, or enter your team "
                        "by hand below.") from e

    row = {int(p): i for i, p in enumerate(season.players.id)}
    now = season.players.price.to_numpy()
    start = min(weeks)
    paid = {}
    for m in sorted(moves, key=lambda m: m["time"]):
        if m["event"] not in freehit:
            paid[m["element_in"]] = m["element_in_cost"]
    players = []
    for p in picks:
        if p["element"] not in row:
            raise TeamError("Your squad has a player who is missing from the FPL player "
                            "list. Enter your team by hand below.")
        i = row[p["element"]]
        first = season.price[i, start]
        cost = paid.get(p["element"], now[i] if np.isnan(first) else first)
        players.append({"id": int(p["element"]), "keep": False,
                        "sell": int(selling_price(int(cost), int(now[i])))})
    plan_for = min(season.next_gw, LAST_GW)
    return Team(gw=plan_for, players=players, bank=int(weeks[gw]["bank"]),
                free=free_transfers(weeks, dict((g, c) for c, g in used), season),
                chips=chips_left(used, plan_for, season), entry=int(entry),
                name=str(info.get("name", "")))


def free_transfers(weeks, chips, season):
    """Work out the free transfers now by replaying every gameweek so far."""
    rules, free = rules_for(season.name), 1
    first = min(weeks)
    for g in sorted(weeks):
        if g > first:
            free = next_free_transfers(free, weeks[g]["event_transfers"], chips.get(g),
                                       g + 1, rules)
    return free


def chips_left(used, gw, season):
    """Chips that can be played in gameweek gw, given [(chip, gameweek used)]."""
    _, a, b = chip_window(rules_for(season.name), gw)
    gone = {c for c, g in used if a <= g <= b}
    if ("freehit", gw - 1) in used:              # not allowed two weeks in a row
        gone.add("freehit")
    return [c for c in CHIPS if c not in gone]


# ------------------------------------------------------------------ from the form

_LETTERS = str.maketrans({"ø": "o", "æ": "ae", "ð": "d", "þ": "th", "ß": "ss", "ł": "l",
                          "đ": "d", "ı": "i", "œ": "oe"})


def plain(text):
    """Lower case without accents, so Odegaard finds Ødegaard."""
    text = unicodedata.normalize("NFKD", text.lower().translate(_LETTERS))
    return " ".join("".join(c for c in text if not unicodedata.combining(c)).split())


def labels(season):
    """{player id: "Name (CLUB)"}, with the ID added where two would look the same."""
    short = dict(zip(season.teams.id, season.teams.short))
    p = season.players
    text = [f"{n} ({short.get(t, '?')})" for n, t in zip(p["name"], p["team"])]
    keys = list(zip(p.pos, map(plain, text)))
    return {int(i): (f"{t[:-1]}, {i})" if keys.count(k) > 1 else t)
            for i, t, k in zip(p.id, text, keys)}


def tenths(text, what):
    """£m typed by a person ("2.9", "£2.9m") as whole tenths."""
    t = text.strip().lower().replace("£", "").replace("m", "").replace(",", ".").strip()
    if not re.fullmatch(r"\d{1,3}(\.\d)?", t):
        raise TeamError(f"{what} should be an amount such as 2.5.")
    return round(float(t) * 10)


def slots():
    """[(name used in the form, position)] for the 15 squad places."""
    return [(f"{POS_NAME[p]}{n}", p) for p, need in SQUAD_SHAPE.items()
            for n in range(1, need + 1)]


def from_form(form, season):
    """A checked Team from the submitted form. Raises TeamError listing every problem."""
    problems, players = [], []
    names, p = labels(season), season.players
    pos, price = dict(zip(p.id, p.pos)), dict(zip(p.id, p.price))
    status = dict(zip(p.id, p.status))
    for slot, want in slots():
        typed = form.get(slot, "").strip()
        if not typed:
            problems.append(f"{slot} is empty.")
            continue
        here = {i: plain(t) for i, t in names.items() if pos[i] == want}
        key = plain(typed)
        found = [i for i, t in here.items() if t == key] \
            or [i for i, t in here.items() if t.rsplit(" (", 1)[0] == key] \
            or [i for i, t in here.items() if key in t]
        if len(found) > 1:                       # prefer players still in the league
            found = [i for i in found if status[i] != "u"] or found
        if len(found) != 1:
            some = ", ".join(names[i] for i in found[:4])
            problems.append(f"{slot}: “{typed}” matches {some}. Pick one." if found else
                            f"{slot}: no {POS_NAME[want]} called “{typed}” was found.")
            continue
        i, sell = found[0], None
        # A price left over from the player who was in this place before does not count.
        was, _, old_price = form.get(f"{slot}_was", "").rpartition("|")
        stale = was and was != str(i) and form.get(f"{slot}_sell", "") == old_price
        if form.get(f"{slot}_sell", "").strip() and not stale:
            try:
                sell = tenths(form[f"{slot}_sell"], f"{names[i]}'s selling price")
                if sell > price[i] or sell < 30:
                    problems.append(f"{names[i]} costs £{price[i] / 10:.1f}m now, so the selling "
                                    "price cannot be higher than that or below £3.0m.")
            except TeamError as e:
                problems += e.problems
        players.append({"id": int(i), "sell": sell, "keep": f"{slot}_keep" in form})
    ids = [x["id"] for x in players]
    problems += [f"{names[i]} is in the squad twice." for i in sorted(set(ids))
                 if ids.count(i) > 1]
    bank = 0
    try:
        bank = tenths(form.get("bank", "") or "0", "Money in the bank")
    except TeamError as e:
        problems += e.problems

    def number(key, default, top):
        text = form.get(key, str(default))
        if not text.isdecimal() or int(text) > top:
            problems.append(f"{key.replace('_', ' ').capitalize()} should be from 0 to {top}.")
            return default
        return int(text)
    free, hits = number("free", 1, MAX_FREE_TRANSFERS), number("max_hits", 1, MAX_EXTRA)
    if problems:
        raise TeamError(*problems)
    assert len(players) == SQUAD_SIZE
    entry = form.get("entry", "")
    return Team(gw=min(season.next_gw, LAST_GW), players=players, bank=bank, free=free,
                chips=[c for c in CHIPS if f"chip_{c}" in form], max_hits=hits,
                entry=int(entry) if entry.isdecimal() else None,
                name=form.get("name", "")[:60])


def to_form(team, season):
    """The form fields that describe a team, the reverse of from_form."""
    names, p = labels(season), season.players
    pos, price = dict(zip(p.id, p.pos)), dict(zip(p.id, p.price))
    out = {"bank": f"{team.bank / 10:.1f}", "free": str(team.free),
           "max_hits": str(team.max_hits), "entry": str(team.entry or ""), "name": team.name}
    out.update({f"chip_{c}": "on" for c in team.chips})
    left = list(team.players)
    for slot, want in slots():
        x = next((x for x in left if pos[x["id"]] == want), None)
        if x is None:
            continue
        left.remove(x)
        out[slot] = names[x["id"]]
        if x["sell"] is not None:
            out[f"{slot}_sell"] = f"{min(x['sell'], price[x['id']]) / 10:.1f}"
        out[f"{slot}_was"] = f"{x['id']}|{out.get(f'{slot}_sell', '')}"
        if x["keep"]:
            out[f"{slot}_keep"] = "on"
    return out
