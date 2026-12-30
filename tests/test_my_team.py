"""Suggestions for a team the user enters. Uses 2025/26 as if gameweek 12 were next."""
import numpy as np
import pytest

from fpl import data, myteam, simulator, web
from fpl.advice import advise, squad_value
from fpl.myteam import Team, TeamError
from fpl.optimiser import choose_squad
from fpl.rules import check_squad

GW = 12


@pytest.fixture(scope="module")
def seasons():
    try:
        s, last = data.load("2025-26"), data.load("2024-25")
    except data.DataError as e:
        pytest.skip(str(e))
    s = data.as_of(s, GW)
    s.players = s.players.assign(price=np.nan_to_num(s.price[:, GW]).astype(int))
    return s, last


@pytest.fixture(scope="module")
def team(seasons):
    """A legal but poor squad: the solver told to like cheap players."""
    s = seasons[0]
    price = s.players.price.to_numpy()
    rows = choose_squad(100.0 / np.maximum(price, 1)[:, None], s.players.pos.to_numpy(),
                        np.nan_to_num(s.club[:, GW]).astype(int), price, 1000, price > 0).squad
    ids = s.players.id.to_numpy()
    return Team(gw=GW, bank=200, free=2, chips=["wildcard", "3xc"], max_hits=2,
                players=[{"id": int(ids[i]), "sell": None, "keep": False} for i in rows])


def ids(cards):
    return {c["id"] for c in cards}


def test_every_plan_is_legal_and_affordable(seasons, team):
    s, a = seasons[0], advise(*seasons, team)
    row = {int(p): i for i, p in enumerate(s.players.id)}
    pos, club = s.players.pos.to_numpy(), s.club[:, GW]
    price = s.players.price.to_numpy()
    mine = {p["id"] for p in team.players}
    for o in a["options"]:
        out, new = ids(m["out"] for m in o["moves"]), ids(m["in"] for m in o["moves"])
        assert out <= mine and not new & mine and len(new) == o["used"]
        assert check_squad([row[i] for i in mine - out | new], pos, club) == []
        assert o["bank"] == 200 + sum(price[row[i]] for i in out) \
            - sum(price[row[i]] for i in new) >= 0
        assert o["hit"] == 4 * max(o["used"] - 2, 0)
    assert [o["used"] for o in a["options"]][:3] == [0, 1, 2]
    assert sum(o["best"] for o in a["options"]) == 1
    assert max(a["options"], key=lambda o: o["net"])["net"] == \
        next(o for o in a["options"] if o["best"])["net"]
    assert len(a["xi"]) == 11 and len(a["bench"]) == 4


def test_best_single_swap_matches_the_solver(seasons, team):
    """Two independent routes to the best single transfer must agree."""
    a = advise(*seasons, team)
    one, top = a["options"][1], a["swaps"][0]
    assert abs(one["gain"] - top["gain"]) < .11


def test_solver_and_scorer_use_the_same_points(seasons, team):
    s = seasons[0]
    rng = np.random.default_rng(0)
    ep, pos = rng.random((len(s.players), 3)) * 6, s.players.pos.to_numpy()
    w = np.array([1, .9, .8])
    p = choose_squad(ep, pos, np.nan_to_num(s.club[:, GW]).astype(int),
                     s.players.price.to_numpy(), 1000, s.players.price.to_numpy() > 0, weights=w)
    assert abs(p.value - squad_value(p.squad, ep, pos, w)) < .01


def test_choices_are_respected(seasons, team):
    kept = [{**p, "keep": True} for p in team.players]
    none = advise(*seasons, Team(**{**team.__dict__, "players": kept, "chips": []}))
    assert not none["moves"] and not none["swaps"] and none["chip"] is None
    frugal = advise(*seasons, Team(**{**team.__dict__, "free": 0, "max_hits": 0, "chips": []}))
    assert not frugal["moves"] and not frugal["hits"]
    # The selling price typed in is the money that is used.
    poor = [{**p, "sell": 30} for p in team.players]
    a = advise(*seasons, Team(**{**team.__dict__, "players": poor, "bank": 0, "chips": []}))
    for o in a["options"]:
        assert sum(m["in"]["price"] for m in o["moves"]) <= 30 * o["used"]


def test_form_round_trip_and_errors(seasons, team):
    s = seasons[0]
    form = myteam.to_form(team, s)
    back = myteam.from_form(form, s)
    assert sorted(p["id"] for p in back.players) == sorted(p["id"] for p in team.players)
    assert (back.bank, back.free, back.chips, back.max_hits) == (200, 2, team.chips, 2)
    with pytest.raises(TeamError) as e:
        myteam.from_form({**form, "MID1": "", "MID2": form["MID3"], "bank": "lots",
                          "DEF1": "nobody at all"}, s)
    assert len(e.value.problems) == 4
    # Accents are optional, and a price left behind by another player is ignored.
    form.update(MID1="odegaard", MID1_sell="4.1", MID1_was="1|4.1")
    got = myteam.from_form(form, s).players
    who = int(s.players.id[s.players["name"] == "Ødegaard"].iloc[0])
    assert {"id": who, "sell": None, "keep": False} in got


class Reply:
    def __init__(self, body):
        self.body = body

    def json(self):
        return self.body


def test_reading_a_team_from_fpl(seasons, team, monkeypatch):
    s = seasons[0]
    squad = [p["id"] for p in team.players]
    row = {int(p): i for i, p in enumerate(s.players.id)}
    new = squad[0]
    now = int(s.players.price[row[new]])
    # GW1 start, one transfer in GW3, nothing since; Free Hit in GW11 (the last deadline).
    weeks = [{"event": g, "event_transfers": int(g == 3), "bank": g} for g in range(1, 12)]
    asked = []

    def get(url, tries=3):
        asked.append(url)
        if "history" in url:
            return Reply({"current": weeks, "chips": [{"name": "freehit", "event": 11},
                                                      {"name": "3xc", "event": 5}]})
        if "transfers" in url:
            return Reply([{"event": 11, "time": "2", "element_in": new, "element_in_cost": 1},
                          {"event": 3, "time": "1", "element_in": new,
                           "element_in_cost": now - 3}])
        if "picks" in url:
            return Reply({"picks": [{"element": i} for i in squad]})
        return Reply({"name": "Test FC"})
    monkeypatch.setattr(data, "_get", get)
    t = myteam.read_entry(7, s)
    assert asked[-1].endswith("entry/7/event/10/picks/")        # the squad before the Free Hit
    assert [p["id"] for p in t.players] == squad and t.bank == 10
    assert t.players[0]["sell"] == now - 2                      # half of a 0.3 rise, rounded down
    assert t.free == 5 and t.chips == ["wildcard", "bboost"] and t.name == "Test FC"


def test_team_id_forms():
    assert myteam.entry_id(" 123 ") == 123
    assert myteam.entry_id("https://fantasy.premierleague.com/entry/45/event/18") == 45
    with pytest.raises(TeamError):
        myteam.entry_id("Ryan")


def test_page(seasons, team, monkeypatch, tmp_path):
    monkeypatch.setattr(simulator, "RESULTS", tmp_path)
    monkeypatch.setattr(web, "live_seasons", lambda: seasons)
    c = web.app.test_client()
    assert b"Load my team" in c.get("/my-team").data
    assert c.post("/my-team", data={"GK1": "nobody"}).status_code == 400
    assert not (tmp_path / "my_team.json").exists()
    assert c.post("/my-team", data=myteam.to_form(team, seasons[0])).status_code == 302
    page = c.get("/my-team").data.decode()
    assert f"Suggestions for gameweek {GW}" in page
    assert all(f"id=\"{slot}\"" in page for slot, _ in myteam.slots())
