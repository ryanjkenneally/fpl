"""Expected points for every player in every upcoming gameweek.

This is ordinary statistics: decayed averages, shrinkage towards a prior, and the
Poisson distribution. There is no machine learning model and no AI service.

For a gameweek g the forecast reads results from gameweeks before g only, plus the
season before. That rule is what makes a simulated season a fair test.

  1. Team strength   how many goals each team should score and concede, per fixture
  2. Minutes         chance of starting, and minutes if they do
  3. Rates           goals, assists, saves, bonus and so on per 90 minutes
  4. Points          1 to 3 combined using the FPL scoring rules
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .rules import (ASSIST_POINTS, CLEAN_SHEET_POINTS, DEF, DEFCON_POINTS, FWD, GK,
                    GOAL_POINTS, LAST_GW, MID)


@dataclass(frozen=True)
class Settings:
    """Settings were chosen on the 2024/25 season, so 2025/26 is a fair test."""
    rate_half_life: float = 14.0      # gameweeks for old attacking numbers to count half
    minutes_half_life: float = 2.5    # playing time changes faster, so forget faster
    team_half_life: float = 14.0
    team_prior_games: float = 7.0     # how many games last season's strength is worth
    rate_prior_90s: float = 7.0       # how many full games a player's prior is worth
    minutes_prior_games: float = 1.0
    xg_weight: float = 0.8            # expected goals against actual goals
    promoted_attack: float = 0.78     # promoted teams start weaker than average
    promoted_defence: float = 1.25


RATES = ("goal", "assist", "bonus", "saves", "yellow")
# Share of starts that earn defensive contribution points, used when the
# season before did not record them.
DEFCON_DEFAULT = {GK: 0.0, DEF: 0.27, MID: 0.14, FWD: 0.02}


def _decay(gw, half_life):
    """Weights for gameweeks 0..38 as seen from just before gameweek gw."""
    k = np.arange(LAST_GW + 1)
    return np.where((k >= 1) & (k < gw), 0.5 ** ((gw - 1 - k) / half_life), 0.0)


class Forecaster:
    def __init__(self, season, last_season=None, settings=Settings()):
        self.s, self.last, self.cfg = season, last_season, settings
        self.pos = season.players.pos.to_numpy()
        self._link_last_season()
        self._team_priors()
        self._player_priors()

    # -------------------------------------------------------------- priors
    def _link_last_season(self):
        n = len(self.s.players)
        self.last_index = np.full(n, -1)
        if self.last is not None:
            where = {c: i for i, c in enumerate(self.last.players.code)}
            self.last_index = np.array([where.get(c, -1) for c in self.s.players.code])

    def _team_priors(self):
        c = self.cfg
        self.n_teams = int(self.s.teams.id.max()) + 1
        self.att0, self.def0 = np.ones(self.n_teams), np.ones(self.n_teams)
        self.mu0, self.home0 = 1.40, 1.12
        if self.last is None:
            return
        n = int(self.last.teams.id.max()) + 1
        att, dfn, self.mu0, self.home0 = self._fit_teams(
            self.last, LAST_GW + 1, np.ones(n), np.ones(n), 1.40, 1.12)
        old = dict(zip(self.last.teams.code, self.last.teams.id))
        for t in self.s.teams.itertuples():
            if t.code in old:        # pull a quarter of the way back to average
                self.att0[t.id] = 1 + 0.75 * (att[old[t.code]] - 1)
                self.def0[t.id] = 1 + 0.75 * (dfn[old[t.code]] - 1)
            else:
                self.att0[t.id], self.def0[t.id] = c.promoted_attack, c.promoted_defence

    def _player_priors(self):
        """What to expect of a player before seeing them this season.

        A blend of their own last season and what players of the same position and
        price usually do. New signings get the position and price part only.
        """
        n, K = len(self.pos), 8.0
        first_price = np.array([p[~np.isnan(p)][0] if (~np.isnan(p)).any() else 45.0
                                for p in self.s.price])
        self.prior = {k: np.zeros(n) for k in RATES}
        self.prior_start = np.zeros(n)
        self.prior_defcon = np.array([DEFCON_DEFAULT[p] for p in self.pos])
        L = self.last
        if L is None:
            x = np.clip((first_price - 45) / 50, 0, 1.6)
            slope = {GK: (0, 0), DEF: (.04, .07), MID: (.12, .13), FWD: (.33, .10)}
            for p, (g, a) in slope.items():
                m = self.pos == p
                self.prior["goal"][m] = g + .35 * x[m] * (p > DEF)
                self.prior["assist"][m] = a + .12 * x[m]
            self.prior["bonus"] = .15 + .5 * x
            self.prior["saves"] = np.where(self.pos == GK, 2.9, 0)
            self.prior["yellow"] = np.full(n, .15)
            self.prior_start = np.clip(.25 + x, 0, .9)
            return
        tot = {k: np.nansum(v, axis=1) for k, v in L.stats.items()}
        nineties = tot["minutes"] / 90
        cfg = self.cfg
        count = {"goal": cfg.xg_weight * tot["xg"] + (1 - cfg.xg_weight) * tot["goals"],
                 "assist": cfg.xg_weight * tot["xa"] * self._assist_scale(L)
                 + (1 - cfg.xg_weight) * tot["assists"],
                 "bonus": tot["bonus"], "saves": tot["saves"], "yellow": tot["yellow"]}
        old_price = np.array([p[~np.isnan(p)][0] if (~np.isnan(p)).any() else 45.0
                              for p in L.price])
        old_pos = L.players.pos.to_numpy()
        # Start share over the last 12 gameweeks says more about next season.
        with np.errstate(invalid="ignore"):
            recent = (np.nansum(L.stats["starts"][:, 27:], axis=1)
                      / np.maximum(np.nansum(L.stats["nfix"][:, 27:], axis=1), 1))
            whole = tot["starts"] / 38
        old_start = .5 * recent + .5 * whole
        li = self.last_index
        known = li >= 0
        for p in (GK, DEF, MID, FWD):
            here, there = self.pos == p, (old_pos == p) & (nineties >= 5)
            every = (old_pos == p)
            for k in RATES:
                self.prior[k][here] = _line(old_price[there], count[k][there]
                                            / nineties[there], nineties[there], first_price[here])
            self.prior_start[here] = np.clip(
                _line(old_price[every], old_start[every], None, first_price[here]), 0, .85)
            if L.has_defcon:
                base = L.stats["defcon"][there].copy()
                self.prior_defcon[here] = np.nansum(base) / max(tot["starts"][there].sum(), 1)
        for k in RATES:
            own = count[k][li]
            self.prior[k] = np.where(
                known, (own + K * self.prior[k]) / (nineties[li] + K), self.prior[k])
        played = np.minimum(nineties[li] / 15, 1) * .7
        self.prior_start = np.where(known, played * old_start[li]
                                    + (1 - played) * self.prior_start, self.prior_start * .8)
        if L.has_defcon:
            self.prior_defcon = np.where(known, (tot["defcon"][li] + K * self.prior_defcon)
                                         / (tot["starts"][li] + K), self.prior_defcon)

    @staticmethod
    def _assist_scale(season, upto=LAST_GW + 1):
        """FPL awards more assists than xA suggests (rebounds, won penalties...)."""
        a = np.nansum(season.stats["assists"][:, :upto])
        x = np.nansum(season.stats["xa"][:, :upto])
        return float((a + 130) / (x + 100)) if x + 100 > 0 else 1.3

    # -------------------------------------------------------------- team strength
    def _fit_teams(self, season, gw, att0, def0, mu0, home0):
        """Weighted Poisson fit of attack and defence, shrunk towards the prior.

        Goals expected = average x attack(team) x defence(opponent) x home effect.
        """
        c, f = self.cfg, season.fixtures
        f = f[(f.gw < gw) & f.finished & f.hg.notna()]
        att, dfn, mu, home = att0.copy(), def0.copy(), mu0, home0
        if not len(f):
            return att, dfn, mu, home
        w = 0.5 ** ((gw - 1 - f.gw.to_numpy()) / c.team_half_life)
        H, A = f.home.to_numpy(int), f.away.to_numpy(int)
        mix = lambda g, x: np.where(np.isnan(x), g, c.xg_weight * x + (1 - c.xg_weight) * g)
        gh = mix(f.hg.to_numpy(float), f.hxg.to_numpy(float))
        ga = mix(f.ag.to_numpy(float), f.axg.to_numpy(float))
        n, K = len(att), c.team_prior_games
        add = lambda i, v: np.bincount(i, v, minlength=n)
        for _ in range(25):
            top = add(H, w * gh) + add(A, w * ga)
            low = add(H, w * mu * dfn[A] * home) + add(A, w * mu * dfn[H] / home)
            att = (top + K * mu * att0) / (low + K * mu)
            top = add(A, w * gh) + add(H, w * ga)
            low = add(A, w * mu * att[H] * home) + add(H, w * mu * att[A] / home)
            dfn = (top + K * mu * def0) / (low + K * mu)
            eh, ea = att[H] * dfn[A], att[A] * dfn[H]
            mu = ((w * (gh + ga)).sum() + 60 * mu0) / ((w * (eh * home + ea / home)).sum() + 60)
            ratio = ((w * gh).sum() + 60) / ((w * ga).sum() + 60 / home0 ** 2)
            home = np.sqrt(ratio * ea.sum() / eh.sum())
        return att, dfn, mu, home

    # -------------------------------------------------------------- the forecast
    def expected(self, gw, horizon=1, results_to=None):
        """Array [player, horizon] of expected points for gw, gw+1, ...

        results_to: read results before this gameweek only (default gw). Looking
        past the last finished gameweek freezes the evidence there.
        """
        s, c = self.s, self.cfg
        cut = min(gw if results_to is None else results_to, gw, s.last_finished + 1)
        self.parts = self._rates(cut, gw)
        att, dfn, mu, home = self._fit_teams(s, cut, self.att0, self.def0, self.mu0, self.home0)
        r, pos = self.parts, self.pos
        now = min(gw, LAST_GW)
        club = np.nan_to_num(s.club[:, now], nan=0).astype(int)
        out = np.zeros((len(pos), horizon))
        self.fixture_text = {}
        for h in range(horizon):
            g = gw + h
            if g > LAST_GW:
                break
            avail = self._availability(g, cut)
            start, sub = r["start"] * avail, r["sub"] * avail
            for f in s.fixtures[s.fixtures.gw == g].itertuples():
                for me, opp, edge in ((f.home, f.away, home), (f.away, f.home, 1 / home)):
                    i = np.where(club == me)[0]
                    scored_factor = dfn[opp] * edge
                    against = mu * att[opp] * dfn[me] / edge
                    out[i, h] += self._fixture_points(
                        i, start[i], sub[i], scored_factor, against, against / (mu * dfn[me]))
        out[np.isnan(s.price[:, now])] = 0       # not in the game yet
        return out

    def _rates(self, cut, gw):
        s, c, st = self.s, self.cfg, self.s.stats
        wr, wm = _decay(cut, c.rate_half_life), _decay(cut, c.minutes_half_life)
        dec = lambda k, w: np.nansum(st[k] * w, axis=1)
        n90 = dec("minutes", wr) / 90
        K = c.rate_prior_90s
        scale = self._assist_scale(s, cut) if cut > 6 else 1.3
        x = c.xg_weight
        count = {"goal": x * dec("xg", wr) + (1 - x) * dec("goals", wr),
                 "assist": x * dec("xa", wr) * scale + (1 - x) * dec("assists", wr),
                 "bonus": dec("bonus", wr), "saves": dec("saves", wr),
                 "yellow": dec("yellow", wr)}
        r = {k: (v + K * self.prior[k]) / (n90 + K) for k, v in count.items()}
        starts = dec("starts", wr)
        r["defcon"] = (dec("defcon", wr) + K * self.prior_defcon) / (starts + K)
        # minutes
        games, k0 = dec("nfix", wm), c.minutes_prior_games
        r["start"] = np.clip((dec("starts", wm) + k0 * self.prior_start) / (games + k0), 0, .97)
        started = np.where(st["starts"] > 0, st["starts"], 0)
        mins = np.where(st["starts"] > 0, np.minimum(st["minutes"], 90 * st["nfix"]), 0)
        sw, s90 = (started * wr).sum(1), (mins * wr).sum(1)
        r["mins"] = np.clip((s90 + 4 * 80) / (sw + 4), 45, 90)
        came_on = np.where((st["starts"] == 0) & (st["minutes"] > 0), 1.0, 0.0)
        r["sub"] = (1 - r["start"]) * np.clip(
            ((came_on * wm).sum(1) + k0 * .25) / (np.maximum(games - dec("starts", wm), 0) + k0),
            0, .8)
        return r

    def _availability(self, gw, cut):
        """Injury news, which only exists for the present, never for a replayed week."""
        s = self.s
        ones = np.ones(len(self.pos))
        if s.last_finished >= LAST_GW or cut <= s.last_finished:
            return ones
        ahead = max(gw - max(s.next_gw, 1), 0)
        chance = s.players.chance.to_numpy(float) / 100
        status = s.players.status.to_numpy()
        # Players out now drift back towards their usual role as the weeks pass.
        back = {"i": .12, "s": .5, "d": .4, "n": .3, "u": 0.0}
        rate = np.array([back.get(x, 1.0) for x in status])
        return chance + (1 - chance) * (1 - (1 - rate) ** ahead)

    def _fixture_points(self, i, start, sub, att_factor, against, conceded_factor):
        r, pos = self.parts, self.pos[i]
        table = lambda d: np.array([d[p] for p in pos], float)
        full = r["mins"][i]
        long = np.clip((full - 45) / 40, .3, .97)          # chance a starter reaches 60'
        m = (start * full + sub * 22) / 90                 # expected 90s
        pts = start * (1 + long) + sub
        pts = pts + m * att_factor * (r["goal"][i] * table(GOAL_POINTS)
                                      + r["assist"][i] * ASSIST_POINTS)
        pts += start * long * np.exp(-against) * table(CLEAN_SHEET_POINTS)
        # E[floor(goals / 2)] when goals are Poisson
        lost = against / 2 - (1 - np.exp(-2 * against)) / 4
        pts -= np.where(pos <= DEF, start * lost * full / 90, 0)
        shots = r["saves"][i] * (.4 + .6 * conceded_factor)
        pts += np.where(pos == GK, start * _third(shots), 0)
        pts += m * r["bonus"][i] * (.5 + .5 * att_factor)
        pts -= m * r["yellow"][i]
        if self.s.has_defcon:
            pts += start * r["defcon"][i] * DEFCON_POINTS
        return pts


def _third(lam):
    """E[floor(saves / 3)] when saves are Poisson."""
    k = np.arange(16)
    logf = np.concatenate([[0], np.cumsum(np.log(np.arange(1, 16)))])
    lam = np.maximum(np.asarray(lam, float), 1e-9)[:, None]
    return (np.exp(k * np.log(lam) - lam - logf) * (k // 3)).sum(1)


def _line(x, y, w, at):
    """Weighted straight line fit of y on x, never below zero."""
    if len(x) < 8 or np.ptp(x) == 0:
        return np.full(len(at), float(np.average(y, weights=w)) if len(x) else 0.0)
    b, a = np.polyfit(x, y, 1, w=None if w is None else np.sqrt(w))
    return np.maximum(a + b * np.clip(at, x.min(), x.max()), 0)


def exponential_smoothing(season, gw, alpha=0.3):
    """The original project's forecast, kept as a yardstick for the new one."""
    pts, mins = season.stats["points"][:, 1:gw], season.stats["minutes"][:, 1:gw]
    out = np.zeros(len(pts))
    for i in range(len(pts)):
        seen = pts[i][mins[i] > 0]
        if len(seen):
            f = seen[0]
            for p in seen[1:]:
                f = alpha * p + (1 - alpha) * f
            out[i] = f
    return out
