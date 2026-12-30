"""The local website. Flask and Jinja only: every page is built in Python."""
import json
import threading
import time
from dataclasses import asdict
from datetime import datetime, timezone

from flask import Flask, abort, redirect, render_template, request, url_for
from markupsafe import Markup

from . import charts, data, myteam
from .advice import advise
from .rules import CHIPS, LAST_GW, MAX_FREE_TRANSFERS, chip_window, rules_for
from .simulator import load_result, save, simulate

app = Flask(__name__)
SEASONS = [data.LIVE_SEASON] + data.PAST_SEASONS

_lock = threading.Lock()
_job = {"season": None, "log": [], "error": None}

LIVE_FOR = 15 * 60          # seconds before prices and injury news are fetched again
_live_lock = threading.Lock()
_live = {"seasons": None, "at": 0.0, "note": ""}
_advice = {}                # the last suggestions, so a reload does not solve again


def run_season(name, log=print, fresh=False):
    """Fetch, simulate and save one season."""
    season = data.load(name, log, refresh=fresh)
    last = data.load(data.previous(season.name), log)
    if name == data.LIVE_SEASON:
        _keep_live(season, last)
    result = simulate(season, last, log=log, earlier=None if fresh else load_result(name))
    save(result)
    return result


def _keep_live(season, last):
    _live.update(seasons=(season, last), at=time.monotonic(), note="")


def live_seasons():
    """(this season, last season) for My team, fetched again once they are old.

    None while the first download is still running in the background.
    """
    with _live_lock:
        if _live["seasons"] and time.monotonic() - _live["at"] > LIVE_FOR:
            try:
                season = data.load(data.LIVE_SEASON)
                _keep_live(season, data.load(data.previous(season.name)))
            except data.DataError:
                _live.update(at=time.monotonic(), note="FPL could not be reached just now, so "
                             f"this uses data from {_live['seasons'][0].fetched}.")
        return _live["seasons"]


def start_job(name, fresh=False):
    """Run a season in the background. Only one runs at a time."""
    with _lock:
        if _job["season"]:
            return False
        _job.update(season=name, log=[], error=None)

    def work():
        try:
            run_season(name, _job["log"].append, fresh)
        except Exception as e:          # shown on the page instead of being lost
            app.logger.exception("The run failed")
            _job["error"] = str(e) if isinstance(e, data.DataError) else \
                f"Something went wrong: {type(e).__name__}: {e}"
        finally:
            _job["season"] = None
    threading.Thread(target=work, daemon=True).start()
    return True


@app.template_filter("money")
def money(tenths):
    return f"£{tenths / 10:.1f}m"


@app.template_filter("pts")
def pts(v):
    return f"{v:,.0f}"


@app.template_filter("when")
def when(iso):
    if not iso:
        return ""
    t = datetime.fromisoformat(str(iso).replace("Z", "+00:00"))
    t = (t if t.tzinfo else t.replace(tzinfo=timezone.utc)).astimezone()
    return f"{t:%a} {t.day} {t:%b}, {t:%H:%M}"


@app.context_processor
def shared():
    return {"seasons": SEASONS, "live": data.LIVE_SEASON, "job": _job, "chips": CHIPS}


def result_or_none(name):
    if name not in SEASONS:
        abort(404)
    return load_result(name)


def page(template, name, **kw):
    r = result_or_none(name)
    if r is None or _job["season"] == name:
        return render_template("wait.html", season=name, has_result=r is not None)
    return render_template(template, season=name, r=r, **{
        k: (v(r) if callable(v) else v) for k, v in kw.items()})


@app.get("/")
def home():
    return redirect(url_for("season", name=data.LIVE_SEASON))


@app.get("/<name>/")
def season(name):
    r = result_or_none(name)
    gw = 1 if r is None else min(r["next_gw"], LAST_GW)
    return week_page(name, gw, home=True)


@app.get("/<name>/gw/<int:gw>")
def week(name, gw):
    if not 1 <= gw <= LAST_GW:
        abort(404)
    return week_page(name, gw)


def week_page(name, gw, home=False):
    return page("week.html", name, home=home, w=lambda r: r["weeks"][gw - 1],
                chart=lambda r: Markup(charts.weekly_points(
                    r["weeks"], lambda g: url_for("week", name=name, gw=g) + "#team")))


@app.get("/<name>/season")
def table(name):
    return page("season.html", name)


@app.get("/<name>/players")
def players(name):
    pos, sort = request.args.get("pos", ""), request.args.get("sort", "sum")
    q = request.args.get("q", "").strip().lower()
    if sort not in ("sum", "next", "points", "price"):
        sort = "sum"

    def rows(r):
        out = [p for p in r["players"]["rows"]
               if pos in ("", p["pos"]) and (q in p["name"].lower() or q == p["club"].lower())]
        return sorted(out, key=lambda p: -p[sort])[:100]
    return page("players.html", name, rows=rows, pos=pos, sort=sort, q=q)


@app.get("/my-team")
def my_team():
    """Your own squad, and what the statistics suggest doing with it."""
    seasons = live_seasons()
    if seasons is None:
        if not _job["season"] and not _job["error"]:
            start_job(data.LIVE_SEASON)
        return render_template("wait.html", season=data.LIVE_SEASON, mine=True)
    team = myteam.load(seasons[0])
    return my_team_page(seasons, team, myteam.to_form(team, seasons[0]) if team else {})


@app.post("/my-team")
def save_my_team():
    seasons = live_seasons()
    if seasons is None:
        return redirect(url_for("my_team"))
    season = seasons[0]
    try:
        if "team_id" in request.form:
            team = myteam.read_entry(myteam.entry_id(request.form["team_id"]), season)
        else:
            team = myteam.from_form(request.form, season)
    except myteam.TeamError as e:
        old = myteam.load(season)
        form = request.form if "team_id" not in request.form else \
            {**(myteam.to_form(old, season) if old else {}), "entry": request.form["team_id"]}
        return my_team_page(seasons, None, form, e.problems), 400
    myteam.save(team)
    return redirect(url_for("my_team"))


def my_team_page(seasons, team, form, problems=()):
    season, advice, problems = seasons[0], None, list(problems)
    if team:
        key = (json.dumps(asdict(team)), id(season))
        try:
            if _advice.get("key") != key:
                _advice.update(key=key, value=advise(*seasons, team))
            advice = _advice["value"]
        except myteam.TeamError as e:
            problems += e.problems
    names, gw = myteam.labels(season), min(season.next_gw, LAST_GW)
    p = season.players
    choices = {pos: [] for pos in (1, 2, 3, 4)}
    for i, pos, price, name in sorted(zip(p.id, p.pos, p.price, p["name"]), key=lambda x: -x[2]):
        choices[pos].append((names[i], f"{myteam.plain(name)} {money(price)}"))
    return render_template(
        "my_team.html", season=data.LIVE_SEASON, a=advice, team=team, form=form,
        problems=problems, note=_live["note"], fetched=season.fetched, gw=gw,
        slots=myteam.slots(), choices=choices, max_free=MAX_FREE_TRANSFERS,
        max_extra=myteam.MAX_EXTRA, window=chip_window(rules_for(season.name), gw))


@app.get("/how-it-works")
def method():
    return render_template("method.html", season=data.LIVE_SEASON)


@app.post("/<name>/run")
def run(name):
    if name not in SEASONS:
        abort(404)
    start_job(name, fresh=request.form.get("fresh") == "1")
    return redirect(url_for("season", name=name))
