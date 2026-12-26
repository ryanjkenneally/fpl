"""The official API reader and the website, without contacting the FPL servers."""
import json

import numpy as np
import pandas as pd
import pytest

from fpl import data, simulator, web

NAME = "2025-26"


class Reply:
    def __init__(self, body):
        self.body = body

    def json(self):
        return self.body


@pytest.fixture(scope="module")
def past():
    try:
        return data.load(NAME)
    except data.DataError as e:
        pytest.skip(str(e))


@pytest.fixture
def fake_api(past, monkeypatch, tmp_path):
    """Answers like the FPL API would have after gameweek 10 of 2025/26."""
    folder = data.CACHE / NAME
    raw = pd.read_csv(folder / "players_raw.csv").query("element_type <= 4")
    gws = pd.read_csv(folder / "merged_gw.csv").drop_duplicates(["element", "fixture"], keep="last")
    fx, tm = pd.read_csv(folder / "fixtures.csv"), pd.read_csv(folder / "teams.csv")
    clean = lambda f: json.loads(f.to_json(orient="records"))
    events = [{"id": g, "deadline_time": f"{2025 if g < 11 else 2099}-08-01T10:{g:02d}:00Z",
               "finished": g <= 10, "average_entry_score": 50} for g in range(1, 39)]
    boot = {"events": events, "elements": clean(raw), "teams": clean(tm)}
    history = {int(k): clean(v) for k, v in gws.groupby("element")}

    def get(url, tries=3):
        if "bootstrap" in url:
            return Reply(boot)
        if "fixtures" in url:
            return Reply(clean(fx))
        return Reply({"history": history.get(int(url.rstrip("/").split("/")[-1]), [])})
    monkeypatch.setattr(data, "_get", get)
    monkeypatch.setattr(data, "CACHE", tmp_path)


def test_api_gives_the_same_season_as_the_archive(past, fake_api):
    s = data.load_live()
    assert (s.source, s.name, s.last_finished, s.next_gw) == ("official FPL API", NAME, 10, 11)
    assert list(s.players.id) == list(past.players.id)
    for k in data.STATS:
        np.testing.assert_allclose(s.stats[k][:, 1:11], past.stats[k][:, 1:11], err_msg=k)
        assert np.isnan(s.stats[k][:, 11:]).all()          # nothing from the future
    np.testing.assert_allclose(s.price[:, 1:11], past.price[:, 1:11])


def test_falls_back_when_the_api_is_down(monkeypatch):
    def down(*a):
        raise data.DataError("down")
    monkeypatch.setattr(data, "_load_api", down)
    monkeypatch.setattr(data, "_load_core", lambda log: "mirror")
    assert data.load_live() == "mirror"


def test_pages(past, monkeypatch, tmp_path):
    monkeypatch.setattr(simulator, "RESULTS", tmp_path)
    c = web.app.test_client()
    assert b"not been simulated" in c.get(f"/{NAME}/").data
    simulator.save(simulator.simulate(data.as_of(past, 4), until=38))
    for path in ("", "gw/2", "gw/38", "season", "players", "players?pos=DEF&sort=price&q=ars"):
        assert c.get(f"/{NAME}/{path}").status_code == 200, path
    assert c.get("/how-it-works").status_code == 200
    assert c.get("/1999-00/").status_code == 404
    assert c.get(f"/{NAME}/gw/39").status_code == 404
