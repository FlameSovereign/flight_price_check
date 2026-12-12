import json
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from flightcheck import collect, config, dashboard, forecast, google, playbook, report

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "watchlist_japan.toml"
TODAY = date(2026, 12, 7)
FAR_RETURN = date(2027, 6, 21)  # more than 28 days after every outbound date


def _watchlist():
    wl = config.load(FIXTURE)
    wl.request_delay = 0
    wl.strategies = [s for s in wl.strategies if s.key in ("sea-any", "sea-full", "lax-any")]
    wl.outbound = config.DateRange(date(2027, 5, 8), date(2027, 5, 16), 4)
    wl.inbound = config.DateRange(date(2027, 5, 22), FAR_RETURN, 4)  # overlaps the stays, like the real windows
    return wl


def _fetch(search):
    """Los Angeles has the cheapest outbound and Seattle the cheapest return, so mixing airports would win;
    a $900 return to Seattle is too long after every outbound."""
    s = search.slices[0]
    if len(search.slices) > 1:
        price = 5000
    elif s.origins[0] in ("SEA", "LAX"):
        price = {"SEA": 2600, "LAX": 2000}[s.origins[0]]
    else:
        price = 900 if s.date == FAR_RETURN and s.destinations[0] == "SEA" else {"SEA": 1500, "LAX": 2600}[s.destinations[0]]
    it = google.Itinerary(price, ["Japan Airlines"], f"{s.origins[0]}-{s.destinations[0]}", ["JL1"], 0, 600, None, None)
    filtered = bool(s.airlines)
    # the full-service search's history is far lower, so leaving it out of leg_history shows
    hist = [(TODAY - timedelta(days=i), (100 if filtered else price) + 10 * i) for i in range(5)]
    return google.Result([it], google.Insight(price, price, price - 500, price + 500, 3, hist))


def _past_fares(path):
    path.write_text(
        "year,month_posted,origin,destination,trip,price_usd,airline,travel_window,max_stay,source_url,quote\n"
        "2026,2026-01-14 (cheapflights),Los Angeles (LAX),Tokyo Haneda (HND) nonstop,round-trip,3820,Japan Airlines,Summer,,https://a,q\n"
        '2025,2025-12 (data),"US (all origins) [aggregate statistic, not a single fare]",Tokyo (TYO),round-trip,5175,various,,,https://b,q\n'
        '2022,2022-08-09,"Los Angeles (LAX) [market level, not a single fare]",Tokyo,round-trip,4000,various,,,https://c,q\n'
        "2026,2026-06-18,Seattle (SEA),Tokyo Narita (NRT),one-way,2160,United,,,https://d,q\n"
        "2022,2022-10-22,New York (JFK),Tokyo then Jakarta (CGK),round-trip (multi-city),2699,ANA,,,https://e,q\n"
        "2023,2023-02 (Common Crawl),Atlanta (ATL),Tokyo (all airports),unknown,4718,not stated,,,https://f,q\n"
        "2026,2026-12 (Kayak page),Boston (BOS),Tokyo Narita (NRT) / Haneda (HND) via Hong Kong,round-trip,3735,Cathay Pacific,,,https://g,q\n"
        "2021,2021-11-18,Honolulu (HNL) [Hawaii],Tokyo Narita (NRT) nonstop,round-trip,1177,ZIPAIR,,,https://h,q\n"
        "2024,~late Nov 2024,Seattle (SEA),Tokyo Haneda (HND),round-trip,3900,Delta,,,https://i,q\n"
    )


def test_dashboard_files_follow_the_collected_data(tmp_path, monkeypatch):
    wl = _watchlist()
    data, reports, out = tmp_path / "data", tmp_path / "reports", tmp_path / "dash"
    collect.collect(wl, data, today=TODAY, fetch=_fetch, log=lambda *_: None)
    monkeypatch.setattr(forecast, "N_PATHS", 50)
    report.build(wl, data, reports)
    _past_fares(tmp_path / "past.csv")

    counts = dashboard.build(wl, data, reports, tmp_path / "past.csv", out)
    files = {name: json.loads((out / f"{name}.json").read_text()) for name in counts}
    assert set(files) == set(dashboard.DATASETS) and counts == {name: len(rows) for name, rows in files.items()}

    (day,) = files["daily"]
    assert day["day"] == TODAY.isoformat() and day["call"] in dashboard.CALLS.values()
    # the cheapest pair from one airport within the stays: Seattle both ways, not LAX out + SEA back
    assert (day["best_out"], day["best_back"], day["pair_bare"], day["best_rt"]) == (2600, 1500, 4100, 5000)

    order = [s.key for s in wl.strategies]
    names = {s.key: s.short for s in wl.strategies}
    for leg, (lo, hi) in (("out_today", ("2027-05-08", "2027-05-16")), ("back_today", ("2027-05-22", FAR_RETURN.isoformat()))):
        rows = files[leg]
        assert rows and all(lo <= r["depart"] <= hi for r in rows)
        # one row per date and strategy, the strategy's place in the watchlist kept for the legend colors
        assert len({(r["depart"], r["strategy"]) for r in rows}) == len(rows)
        assert {r["strategy_idx"] for r in rows} == set(range(len(order)))
        assert all(r["strategy"] == names[order[r["strategy_idx"]]] for r in rows)
        assert {r["strategy"] for r in rows} == {"西雅图·任意航司", "西雅图·全服务航司", "洛杉矶·任意航司"}
        assert {r["origin"] for r in rows} == {"SEA", "LAX"}
        assert {"depart", "strategy", "strategy_idx", "price", "city", "route", "airlines"} <= set(rows[0])

    rts = files["rt_today"]
    assert rts and all(r["depart"] < r["ret"] and r["stay"] in wl.stays for r in rts)
    assert {"depart", "ret", "price", "strategy", "city", "route", "airlines"} <= set(rts[0])

    history = files["leg_history"]
    assert {r["city"] for r in history} == {report.CITY_NAMES[c] for c in wl.destinations} == {"东京", "大阪"}
    assert all(r["city_idx"] == list(wl.destinations).index("tokyo" if r["city"] == "东京" else "osaka") for r in history)
    assert max(r["day"] for r in history) <= TODAY.isoformat()
    assert min(r["price"] for r in history) >= 1500  # the full-service searches' history is not mixed in
    assert {r["origin"] for r in history if r["leg"] == "out"} == {"LAX"}  # the cheapest over the origins
    assert set(history[0]) >= {"day", "leg", "city", "city_idx", "price"}

    # the city order comes from the watchlist
    wl.destinations = dict(reversed(list(wl.destinations.items())))
    flipped = dashboard._leg_history(data / "history.csv", TODAY.isoformat(), ("2027-05-08", "2027-05-16"),
                                     ("2027-05-22", FAR_RETURN.isoformat()), wl)
    assert {r["city_idx"] for r in flipped if r["city"] == "大阪"} == {0}

    # only US-mainland round trips to Japan that are one published fare with a posting month
    assert [(r["month"], r["price"]) for r in files["past_fares"]] == [("2026-01", 3820), ("2026-12", 3735)]
    assert set(files["past_fares"][0]) == {"month", "price", "origin", "destination", "airline", "travel", "source"}


def test_dashboard_pair_pays_the_transfer_between_cities():
    def legs(osaka_back):
        return pd.DataFrame([
            {"run_date": "2026-12-07", "leg": "out", "origin": "SEA", "depart": "2027-05-08", "city": "tokyo", "total_price": 2400.0},
            {"run_date": "2026-12-07", "leg": "back", "origin": "SEA", "depart": "2027-05-22", "city": "tokyo", "total_price": 2150.0},
            {"run_date": "2026-12-07", "leg": "back", "origin": "SEA", "depart": "2027-05-22", "city": "osaka", "total_price": osaka_back},
        ])

    best = dashboard._best_pairs(legs(2100.0), _watchlist()).loc["2026-12-07"]
    assert (best["out"], best["back"], best["pair"]) == (2400, 2150, 4550)  # Osaka is $50 cheaper, but not all-in
    best = dashboard._best_pairs(legs(1900.0), _watchlist()).loc["2026-12-07"]
    assert (best["out"], best["back"], best["pair"]) == (2400, 1900, 2400 + 1900 + playbook.TRANSFER_COST)


def test_dashboard_on_an_empty_data_dir_and_the_configured_past_fares(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)  # [reference] past_fares is relative to the working directory, like --data
    wl = _watchlist()
    counts = dashboard.build(wl, tmp_path / "data", tmp_path / "reports", None, tmp_path / "dash")
    assert set(counts) == set(dashboard.DATASETS)
    assert all(n == 0 for name, n in counts.items() if name != "past_fares") and counts["past_fares"] > 40
    past = json.loads((tmp_path / "dash" / "past_fares.json").read_text())
    assert not any("[aggregate statistic" in r["origin"] or "[market level" in r["origin"] for r in past)
    assert all(len(r["month"]) == 7 and r["month"][4] == "-" for r in past)
    assert len(past) == len(report.past_fares(ROOT / "reference" / "past_fares_japan.csv"))


def test_dashboard_skips_a_forecast_made_for_another_setup(tmp_path):
    fc = {"status": "ok", "split": [2500, 2000], "checkpoints": ["2027-01-01"], "pair_hit": [0.5],
          "legs": [{"strategy": "atl-any"}]}
    path = tmp_path / "forecast.json"
    path.write_text(json.dumps(fc))
    assert dashboard._outlook(path, ["sea-any"]) == []
    fc["legs"] = [{"strategy": "sea-any"}]
    path.write_text(json.dumps(fc))
    assert dashboard._outlook(path, ["sea-any"]) == [
        {"checkpoint": "2027-01-01", "pair_chance": 0.5, "out_target": 2500, "back_target": 2000, "origin": ""}]


def test_cli_dashboard_takes_the_past_fares_from_the_watchlist(tmp_path, monkeypatch):
    from flightcheck import cli

    seen = {}
    monkeypatch.setattr(dashboard, "build", lambda wl, data, reports, past, out: seen.update(past=past, wl=wl) or {})
    cli.main(["--config", str(FIXTURE), "dashboard", "--out", str(tmp_path)])
    assert seen["past"] is None and seen["wl"].past_fares == Path("reference/past_fares_japan.csv")
    cli.main(["--config", str(FIXTURE), "dashboard", "--out", str(tmp_path), "--past-fares", "x.csv"])
    assert seen["past"] == Path("x.csv")
