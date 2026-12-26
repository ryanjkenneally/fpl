"""The local website. Flask and Jinja only: every page is built in Python."""
import threading
from datetime import datetime, timezone

from flask import Flask, abort, redirect, render_template, request, url_for
from markupsafe import Markup

from . import charts, data
from .rules import CHIPS, LAST_GW
from .simulator import load_result, save, simulate

app = Flask(__name__)
SEASONS = [data.LIVE_SEASON] + data.PAST_SEASONS

_lock = threading.Lock()
_job = {"season": None, "log": [], "error": None}


def run_season(name, log=print, fresh=False):
    """Fetch, simulate and save one season."""
    season = data.load(name, log, refresh=fresh)
    last = data.load(data.previous(season.name), log)
    result = simulate(season, last, log=log, earlier=None if fresh else load_result(name))
    save(result)
    return result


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


@app.get("/how-it-works")
def method():
    return render_template("method.html", season=data.LIVE_SEASON)


@app.post("/<name>/run")
def run(name):
    if name not in SEASONS:
        abort(404)
    start_job(name, fresh=request.form.get("fresh") == "1")
    return redirect(url_for("season", name=name))
