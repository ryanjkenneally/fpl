"""Getting the data and turning every source into the same shape.

Live season    1. the official FPL API
               2. FPL Core Insights on GitHub (refreshed twice a day), used only
                  if the official API cannot be reached
Past seasons   vaastav/Fantasy-Premier-League on GitHub, because the official
               API throws away gameweek detail when a new season starts
"""
import io
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .rules import DEFCON_THRESHOLD, LAST_GW

LIVE_SEASON = "2026-27"
PAST_SEASONS = ["2025-26"]
API = "https://fantasy.premierleague.com/api/"
VAASTAV = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data/"
CORE = "https://raw.githubusercontent.com/olbauday/FPL-Core-Insights/main/data/"
CACHE = Path(os.environ.get("FPL_CACHE", Path(__file__).resolve().parent.parent / "cache"))
HEADERS = {"User-Agent": "Mozilla/5.0 (fpl-autopilot)"}

# One value per player per gameweek for each of these.
STATS = ["minutes", "starts", "points", "goals", "assists", "clean_sheets", "conceded",
         "saves", "bonus", "xg", "xa", "defcon", "yellow", "red", "nfix"]
RENAME = {"total_points": "points", "goals_scored": "goals", "goals_conceded": "conceded",
          "expected_goals": "xg", "expected_assists": "xa", "defensive_contribution": "defcon",
          "yellow_cards": "yellow", "red_cards": "red"}


class DataError(RuntimeError):
    """The data could not be fetched. The message is written for the user."""


@dataclass
class Season:
    name: str
    players: pd.DataFrame     # id, code, name, pos, team, price, status, chance, news
    teams: pd.DataFrame       # id, code, name, short
    fixtures: pd.DataFrame    # gw, home, away, kickoff, finished, hg, ag, hxg, axg
    stats: dict               # name -> array [player, gameweek 0..38], NaN if not in the game
    price: np.ndarray         # [player, gameweek]
    club: np.ndarray          # [player, gameweek], team id
    last_finished: int        # last gameweek whose results are in
    next_gw: int              # first gameweek whose deadline has not passed (39 when over)
    deadlines: dict = field(default_factory=dict)
    averages: dict = field(default_factory=dict)   # average manager score per gameweek
    source: str = ""
    has_defcon: bool = True
    fetched: str = ""


# ------------------------------------------------------------------ fetching

def _get(url, tries=3):
    for i in range(tries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=30)
            if r.status_code == 404:
                raise DataError(f"Not found: {url}")
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            error = e
            if i < tries - 1:
                time.sleep(1.5 * (i + 1))
    raise DataError(f"Could not download {url} ({type(error).__name__}).")


def _csv(url, cache_name=None, max_age_hours=None):
    """Read a CSV, through the cache folder when cache_name is given."""
    path = CACHE / cache_name if cache_name else None
    if path is not None and path.exists():
        age = (time.time() - path.stat().st_mtime) / 3600
        if max_age_hours is None or age < max_age_hours:
            return pd.read_csv(path, low_memory=False)
    text = _get(url).content.decode("utf-8")
    frame = pd.read_csv(io.StringIO(text), low_memory=False)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return frame


# ------------------------------------------------------------------ shared assembly

def _assemble(name, players, teams, fixtures, rows, **kw):
    """Build a Season from tidy frames.

    rows: one line per player per match (or per gameweek) with id, gw, team,
    price, nfix and the STATS columns. Double gameweeks are added together.
    """
    players = players.sort_values("id").reset_index(drop=True)
    index = {pid: i for i, pid in enumerate(players.id)}
    rows = rows[rows.id.isin(index)].copy()
    for c in STATS:
        if c not in rows:
            rows[c] = 0.0
        rows[c] = pd.to_numeric(rows[c], errors="coerce").fillna(0.0)
    # Hitting the defensive contribution mark is decided match by match.
    posn = rows.id.map(dict(zip(players.id, players.pos)))
    rows["defcon"] = (rows.defcon >= posn.map(DEFCON_THRESHOLD)).astype(float)
    grouped = rows.groupby(["id", "gw"])
    totals = grouped[STATS].sum().reset_index()
    last = grouped[["team", "price"]].last().reset_index()
    i, g = totals.id.map(index).to_numpy(), totals.gw.astype(int).to_numpy()
    shape = (len(players), LAST_GW + 1)
    stats = {}
    for c in STATS:
        stats[c] = np.full(shape, np.nan)
        stats[c][i, g] = totals[c]
    price, club = np.full(shape, np.nan), np.full(shape, np.nan)
    price[i, g], club[i, g] = last.price, last.team
    # A blank gameweek has no row, so carry the last known price and club forward.
    price = pd.DataFrame(price).ffill(axis=1).to_numpy(copy=True)
    club = pd.DataFrame(club).ffill(axis=1).to_numpy(copy=True)
    return Season(name=name, players=players, teams=teams, fixtures=fixtures,
                  stats=stats, price=price, club=club,
                  fetched=time.strftime("%Y-%m-%d %H:%M"), **kw)


def _add_live_prices(season):
    """Use today's price and club for every gameweek that is still to come."""
    first = season.last_finished + 1
    if first <= LAST_GW:
        season.price[:, first:] = season.players.price.to_numpy()[:, None]
        season.club[:, first:] = season.players.team.to_numpy()[:, None]
    return season


def _progress(fixtures, deadlines):
    """(last finished gameweek, next gameweek to plan)"""
    done = 0
    for gw in range(1, LAST_GW + 1):
        f = fixtures[fixtures.gw == gw]
        if len(f) and not f.finished.all():
            break
        if len(f):
            done = gw
    now = pd.Timestamp.now(tz="UTC")
    ahead = [gw for gw, t in deadlines.items() if pd.Timestamp(t) > now]
    return done, max(min(ahead, default=LAST_GW + 1), done + 1)


# ------------------------------------------------------------------ past seasons

def load_past(name):
    base = f"{VAASTAV}{name}/"
    get = lambda f: _csv(base + f, f"{name}/{Path(f).name}")
    raw, tm, fx, gw = (get("players_raw.csv"), get("teams.csv"),
                       get("fixtures.csv"), get("gws/merged_gw.csv"))
    teams = tm[["id", "code", "name", "short_name"]].rename(columns={"short_name": "short"})
    players = raw[raw.element_type <= 4]
    players = pd.DataFrame({
        "id": players.id, "code": players.code, "name": players.web_name,
        "pos": players.element_type, "team": players.team, "price": players.now_cost,
        "status": "a", "chance": 100.0, "news": ""})
    gw = gw.drop_duplicates(["element", "fixture"], keep="last")
    home = gw.was_home.astype(str).str.lower().eq("true")
    fmap = fx.set_index("id")
    gw = gw.rename(columns=RENAME)
    gw["id"], gw["gw"], gw["price"], gw["nfix"] = gw.element, gw["round"], gw.value, 1
    gw["team"] = np.where(home, gw.fixture.map(fmap.team_h), gw.fixture.map(fmap.team_a))
    xg = gw.groupby(["fixture", "team"]).xg.sum()
    fixtures = _fixtures_from_api_shape(fx, xg)
    averages = {}
    try:
        long = f"{name[:4]}-20{name[-2:]}"
        s = _csv(f"{CORE}{long}/gameweek_summaries.csv", f"{name}/summaries.csv")
        averages = {int(a): float(b) for a, b in zip(s.id, s.average_entry_score) if b > 0}
    except (DataError, AttributeError, KeyError):
        pass     # only used for the comparison line on the chart
    deadlines = {int(g): str(pd.Timestamp(t.min()) - pd.Timedelta(minutes=90))
                 for g, t in pd.to_datetime(fixtures.kickoff).groupby(fixtures.gw)}
    return _assemble(name, players, teams, fixtures, gw, last_finished=LAST_GW,
                     next_gw=LAST_GW + 1, deadlines=deadlines, averages=averages,
                     source="vaastav/Fantasy-Premier-League",
                     has_defcon="defcon" in gw.columns)


def _fixtures_from_api_shape(fx, xg):
    fx = fx[fx.event.notna()]
    get = lambda f, t: xg.get((f, t), np.nan)
    return pd.DataFrame({
        "gw": fx.event.astype(int), "home": fx.team_h, "away": fx.team_a,
        "kickoff": fx.kickoff_time, "finished": fx.finished.astype(bool),
        "hg": fx.team_h_score, "ag": fx.team_a_score,
        "hxg": [get(f, t) for f, t in zip(fx.id, fx.team_h)],
        "axg": [get(f, t) for f, t in zip(fx.id, fx.team_a)]}).reset_index(drop=True)


# ------------------------------------------------------------------ live season

def load_live(log=lambda m: None, refresh=False):
    """The current season, from the official API or the GitHub mirror."""
    try:
        log("Contacting the official FPL API")
        return _load_api(log, refresh)
    except DataError as official:
        log("Official API unavailable, using the GitHub mirror")
        try:
            return _load_core(log)
        except DataError as mirror:
            raise DataError("No live data source could be reached. Check your internet "
                            f"connection and try again.\n{official}\n{mirror}") from mirror


def season_name(events):
    year = int(events[0]["deadline_time"][:4])
    return f"{year}-{(year + 1) % 100:02d}"


def _load_api(log, refresh=False):
    try:
        boot = _get(API + "bootstrap-static/").json()
        fx = pd.DataFrame(_get(API + "fixtures/").json())
    except ValueError as e:
        raise DataError("The FPL API is updating and gave no data.") from e
    if not boot.get("elements"):
        raise DataError("The FPL API is updating and gave no data.")
    events = boot["events"]
    name = season_name(events)
    # finished_provisional turns true at full time; bonus points can still move.
    finished = {e["id"] for e in events if e["finished"]}
    fx["finished"] = fx.event.isin(finished)
    teams = pd.DataFrame(boot["teams"])[["id", "code", "name", "short_name"]].rename(
        columns={"short_name": "short"})
    el = pd.DataFrame([e for e in boot["elements"] if e["element_type"] <= 4])
    players = _live_players(el)
    done = max(finished, default=0)

    path = CACHE / name / f"api_history_gw{done}.json"
    history = {}
    if path.exists() and not refresh:
        history = json.loads(path.read_text(encoding="utf-8"))
    todo = [int(i) for i in players.id if str(i) not in history] if done else []
    if todo:
        log(f"Downloading match history for {len(todo)} players")

        def one(pid):
            return str(pid), _get(f"{API}element-summary/{pid}/").json()["history"]
        with ThreadPoolExecutor(6) as pool:
            for n, (pid, h) in enumerate(pool.map(one, todo), 1):
                history[pid] = h
                if n % 100 == 0:
                    log(f"Downloaded {n} of {len(todo)} players")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(history), encoding="utf-8")
    rows = pd.DataFrame([r for h in history.values() for r in h if r["round"] <= done])
    if len(rows):
        rows = rows.rename(columns=RENAME)
        fmap = fx.set_index("id")
        rows["id"], rows["gw"], rows["price"], rows["nfix"] = (
            rows.element, rows["round"], rows.value, 1)
        rows["team"] = np.where(rows.was_home.astype(bool), rows.fixture.map(fmap.team_h),
                                rows.fixture.map(fmap.team_a))
        for c in ("xg", "xa"):
            rows[c] = rows[c].astype(float)
        xg = rows.groupby(["fixture", "team"]).xg.sum()
    else:
        rows, xg = pd.DataFrame(columns=["id", "gw", "team", "price"]), {}
    deadlines = {e["id"]: e["deadline_time"] for e in events}
    fixtures = _fixtures_from_api_shape(fx, xg)
    done, nxt = _progress(fixtures, deadlines)
    return _add_live_prices(_assemble(
        name, players, teams, fixtures, rows, last_finished=done, next_gw=nxt,
        deadlines=deadlines, source="official FPL API",
        averages={e["id"]: e["average_entry_score"] for e in events if e["finished"]}))


def _live_players(el):
    chance = pd.to_numeric(el.chance_of_playing_next_round, errors="coerce")
    chance = chance.fillna(el.status.map({"a": 100, "d": 50}).fillna(0)).astype(float)
    return pd.DataFrame({
        "id": el.id, "code": el.code, "name": el.web_name, "pos": el.element_type,
        "team": el.team, "price": el.now_cost, "status": el.status,
        "chance": chance, "news": el.news.fillna("")})


def _load_core(log):
    name = LIVE_SEASON
    base = f"{CORE}{name[:4]}-20{name[-2:]}/"
    get = lambda f, n: _csv(base + f, f"{name}/core_{n}", max_age_hours=1)
    info, tm, ps, sm = (get("players.csv", "players.csv"), get("teams.csv", "teams.csv"),
                        get("playerstats.csv", "playerstats.csv"),
                        get("gameweek_summaries.csv", "summaries.csv"))
    teams = tm[["id", "code", "name", "short_name"]].rename(columns={"short_name": "short"})
    by_code = dict(zip(teams.code, teams.id))
    log("Downloading fixtures")

    def one(gw):
        frame = get(f"By%20Gameweek/GW{gw}/fixtures.csv", f"fixtures_gw{gw}.csv")
        return frame.copy().assign(gw=gw)
    with ThreadPoolExecutor(6) as pool:
        fx = pd.concat(pool.map(one, range(1, LAST_GW + 1)), ignore_index=True)
    fx = fx[fx.tournament == "prem"].drop_duplicates("match_id")
    fixtures = pd.DataFrame({
        "gw": fx.gw, "home": fx.home_team.map(by_code), "away": fx.away_team.map(by_code),
        "kickoff": fx.kickoff_time.astype(str) + "Z",
        "finished": fx.finished.astype(str).str.lower().eq("true"),
        "hg": fx.home_score, "ag": fx.away_score, "hxg": fx.home_expected_goals_xg,
        "axg": fx.away_expected_goals_xg}).reset_index(drop=True)

    info = info.assign(team=info.team_code.map(by_code), pos=info.position.map(
        {"Goalkeeper": 1, "Defender": 2, "Midfielder": 3, "Forward": 4}))
    info = info[info.team.notna() & info.pos.notna()]
    ps = ps.sort_values(["id", "gw"]).drop_duplicates(["id", "gw"], keep="last")
    latest = ps.groupby("id").last().reset_index()
    el = latest.merge(info[["player_id", "player_code", "team", "pos"]],
                      left_on="id", right_on="player_id")
    # Status must be the newest row's own value, not an older non-blank one.
    newest = ps.groupby("id").tail(1).set_index("id")
    el["chance_of_playing_next_round"] = el.id.map(newest.chance_of_playing_next_round)
    el["news"] = el.id.map(newest.news)
    el = el.rename(columns={"player_code": "code", "pos": "element_type"})
    players = _live_players(el)
    # Prices may be stored in millions (15.5); the game itself counts tenths.
    scale = 10 if players.price.max() < 30 else 1
    players["price"] = (players.price * scale).round().astype(int)

    deadlines = {int(i): t for i, t in zip(sm.id, sm.deadline_time)}
    done, nxt = _progress(fixtures, deadlines)
    # The file holds running totals, so take differences to get each gameweek.
    rows = ps.rename(columns=RENAME).copy()
    totals = [c for c in STATS if c in rows and c != "points"]
    rows[totals] = rows[totals].astype(float).fillna(0)
    rows[totals] = (rows[totals] - rows.groupby("id")[totals].shift().fillna(0)).clip(lower=0)
    rows["points"] = rows.event_points
    rows["price"] = (rows.now_cost * scale).round()
    rows["team"] = rows.id.map(dict(zip(players.id, players.team)))
    count = pd.concat([fixtures.groupby(["gw", "home"]).size(),
                       fixtures.groupby(["gw", "away"]).size()]).groupby(level=[0, 1]).sum()
    rows["nfix"] = [count.get((g, t), 0) for g, t in zip(rows.gw, rows.team)]
    rows = rows[(rows.gw <= done) & (rows.nfix > 0)]
    averages = {int(i): float(a) for i, a in zip(sm.id, sm.average_entry_score) if a > 0}
    return _add_live_prices(_assemble(
        name, players, teams, fixtures, rows, last_finished=done, next_gw=nxt,
        deadlines=deadlines, averages=averages,
        source="FPL Core Insights (GitHub mirror of the FPL API)"))


def as_of(season, gw):
    """The season as it looked just before gameweek gw. Later results are removed."""
    stats = {k: v.copy() for k, v in season.stats.items()}
    for v in stats.values():
        v[:, gw:] = np.nan
    fx = season.fixtures.copy()
    later = fx.gw >= gw
    fx["finished"] = fx.finished & ~later
    fx.loc[later, ["hg", "ag", "hxg", "axg"]] = np.nan
    return replace(season, stats=stats, fixtures=fx, last_finished=gw - 1, next_gw=gw,
                   averages={g: a for g, a in season.averages.items() if g < gw})


def previous(name):
    year = int(name[:4]) - 1
    return f"{year}-{(year + 1) % 100:02d}"


def load(name, log=lambda m: None, refresh=False):
    if name == LIVE_SEASON:
        season = load_live(log, refresh)
        if season.name != LIVE_SEASON:
            log(f"The FPL API has moved on to {season.name}")
        return season
    log(f"Loading {name}")
    return load_past(name)
