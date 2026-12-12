import re
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from flightcheck import collect, config, google, playbook, report

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "watchlist_japan.toml"
CHINA = Path(__file__).resolve().parent / "fixtures" / "watchlist.toml"
TODAY = date(2026, 12, 7)  # a Monday; May 8 2027 is 152 days out
ALLOW = ("JL", "NH", "UA", "DL", "AA", "AS", "HA", "AC", "SQ", "KE", "OZ", "CX", "BR", "CI")
SETTINGS = config.PlaybookSettings(good=5000, ok=5500, carrier_lines={}, allow=ALLOW)


def _watchlist(**trip):
    wl = config.load(FIXTURE)
    wl.request_delay = 0
    wl.alerts = {"round_trip": 4500, "one_way": 2300}
    wl.playbook = SETTINGS
    wl.trip = config.TripSettings(**trip)
    return wl


def _obs(rows):
    base = {"kind": "rt", "series_key": "sea-any:tokyo", "strategy": "sea-any", "city": "tokyo", "ret": "",
            "url": "", "airlines": "Delta", "route": "SEA-HND", "flights": "DL167",
            "position_price": np.nan, "trip_depart": ""}
    df = pd.DataFrame([base | r for r in rows], columns=[*base, "depart", "total_price"])
    df["price"] = df["total_price"]
    return df


def _its(rows):
    base = {"series_key": "sea-any:tokyo", "ret": "", "rank": "1", "airlines": "Delta",
            "route": "SEA-HND", "flights": "DL167", "run_date": TODAY.isoformat()}
    df = pd.DataFrame([base | r for r in rows])
    df["price"] = df["price"].astype(float)
    return df


def _rt(depart, ret, total, **kw):
    return {"kind": "rt", "depart": depart, "ret": ret, "total_price": float(total)} | kw


def _back(depart, total, route="HND-SEA", flights="JL68", strategy="sea-any", city="tokyo", **kw):
    return {"kind": "back", "series_key": f"{strategy}:{city}:back", "strategy": strategy, "city": city,
            "depart": depart, "total_price": float(total), "route": route, "flights": flights} | kw


def _out(depart, total, route="SEA-HND", flights="JL67", strategy="sea-any", city="tokyo", **kw):
    return {"kind": "out", "series_key": f"{strategy}:{city}", "strategy": strategy, "city": city,
            "depart": depart, "total_price": float(total), "route": route, "flights": flights} | kw


def _decide(obs, wl, today=TODAY, its=None, quotes=None, bad=0):
    return playbook.decide(obs, its, wl, today, quotes, {}, bad)


def _pairs(obs, wl, today=TODAY):
    return playbook._pairs(obs, playbook._tier_a_daily(None, ALLOW), wl, today, {})


def test_tiers_follow_one_ticket_one_airline():
    # West Coast to Japan
    assert playbook.tier("DL167", "SEA-HND", ALLOW) == "A1"  # nonstop
    assert playbook.tier("AS153", "SEA-NRT", ALLOW) == "A1"
    assert playbook.tier("UA875 UA837", "SEA-SFO-NRT", ALLOW) == "A1"  # one airline, one stop
    assert playbook.tier("AS330 JL1", "SEA-SFO-HND", ALLOW) == "A2"  # oneworld, SFO feeder
    assert playbook.tier("UA1 NH7 NH2177", "SEA-SFO-NRT-ITM", ALLOW) == "A2"  # Star Alliance, SFO feeder, two stops
    assert playbook.tier("AS800 HA449", "SEA-HNL-KIX", ALLOW) == "A2"  # Alaska + Hawaiian via Honolulu
    assert playbook.tier("ZG25", "SFO-NRT", ALLOW) == "B"  # ZIPAIR is not on the allow list
    assert playbook.tier("PR103 PR428", "LAX-MNL-NRT", ALLOW) == "B"
    assert playbook.tier("KE12 KE703", "LAX-ICN-NRT", ALLOW) == "A1"  # an allowed Asian carrier backtracking
    assert playbook.tier("KE12 KE703", "LAX-ICN-NRT", ("JL", "NH")) == "B"  # ... is tier B once it is not allowed
    # the rules themselves
    assert playbook.tier("AA1812 CX875 CX346", "ATL-DFW-HKG-SHA", ALLOW) == "A2"  # oneworld, DFW feeder
    assert playbook.tier("AC8504 AC33 AC29", "ATL-YYZ-YVR-PEK", ALLOW) == "A2"  # one airline, Toronto feeder
    assert playbook.tier("UA100 NH11", "ATL-ORD-HND", ALLOW) == "A2"  # one stop, but two airlines: feeder needed
    assert playbook.tier("DL27 KE2051", "ATL-ICN-PEK", ALLOW) == "B"  # same alliance, connection not a feeder
    assert playbook.tier("AC8502 AC61 KE863", "ATL-YYZ-ICN-PEK", ALLOW) == "B"  # two alliances
    assert playbook.tier("WS1601 CI31 CI517", "ATL-YVR-TPE-PEK", ALLOW) == "B"  # WestJet is in no alliance
    assert playbook.tier("KE36 KE851 KE111", "ATL-ICN-PUS-PEK", ALLOW) == "B"  # second stop is not a feeder
    assert playbook.tier("", "", ALLOW) == "B"


def test_phases_count_back_from_departure():
    dep = date(2027, 5, 19)
    cases = {131: "watch", 130: "window", 96: "window", 95: "last_call", 81: "last_call", 80: "fallback", 64: "fallback", 63: "out"}
    for days, expected in cases.items():
        assert playbook.phase(dep, dep - timedelta(days=days)) == expected
    assert playbook.milestones(dep)["fallback"] == date(2027, 2, 28)


def _opt(total, kind="rt", carriers=("JL",), grade="A1", at_floor=None, lower=False, legs=None, back_rose=False):
    return playbook.Option(kind, total, grade, carriers, date(2027, 5, 20), date(2027, 6, 10), "tokyo", "x",
                           at_floor=at_floor, lower_lately=lower, legs=legs, back_rose=back_rose, origin="SEA")


def _judge(o, ph, days=200, rt=None, pair=None, cap=None, pb=SETTINGS):
    return playbook._judge(o, ph, days, 4500, pb, cap, rt, pair)[0]


def test_decision_table():
    assert _judge(_opt(4490), "watch") == "buy"  # under the target: any phase
    assert _judge(_opt(4900, carriers=("JL", "JL"), at_floor=False, lower=True), "window") == "wait"  # no carrier lines by default
    line = replace(SETTINGS, carrier_lines={"JL": 4900})
    assert _judge(_opt(4900, carriers=("JL", "JL"), at_floor=False, lower=True), "window", pb=line) == "buy"  # the JAL line
    assert _judge(_opt(4900, carriers=("JL", "AA"), at_floor=False, lower=True), "window", pb=line) == "wait"  # no line for mixed
    assert _judge(_opt(4800, at_floor=True, lower=True), "window") == "buy"
    assert _judge(_opt(4800, at_floor=False, lower=True), "window") == "wait"  # a lower step was just seen
    assert _judge(_opt(4800, at_floor=False, lower=False), "window") == "buy"  # nothing to wait for
    assert _judge(_opt(4800), "watch") == "buy"  # no history: the 24-hour hold is the wait
    assert _judge(_opt(4800, at_floor=False, lower=True), "last_call") == "buy"  # from D-95 stop waiting
    assert _judge(_opt(5300), "window") == "pass"
    assert _judge(_opt(5300), "last_call", pair=_opt(5100, "pair")) == "buy"
    assert _judge(_opt(5300), "last_call", pair=_opt(4500, "pair")) == "pass"  # two one-ways $800 cheaper
    assert _judge(_opt(4000, grade="B"), "watch") == "pass"  # tier B never triggers


def test_fallback_buys_the_cheaper_of_round_trip_and_pair():
    rt = _opt(5900)
    pair = _opt(5700, "pair", legs=5550)
    cap = 10000
    assert _judge(rt, "fallback", 75, rt=rt, pair=pair, cap=cap) == "pass"
    assert _judge(pair, "fallback", 75, rt=rt, pair=pair, cap=cap) == "buy"  # above `ok` no single-ticket premium applies
    other = _opt(6000)
    assert _judge(other, "fallback", 75, rt=rt, pair=pair, cap=cap) == "pass"  # the date has a cheaper round trip
    pricey_pair = _opt(6100, "pair", legs=5950)
    assert _judge(rt, "fallback", 75, rt=rt, pair=pricey_pair, cap=cap) == "buy"
    assert _judge(pricey_pair, "fallback", 75, rt=rt, pair=pricey_pair, cap=cap) == "pass"
    within_ok = _opt(5400)
    assert _judge(_opt(5200, "pair", legs=5050), "fallback", 75, rt=within_ok, cap=cap) == "pass"  # one ticket worth $200 more


def test_pairs_before_the_fallback():
    assert playbook.early_pair(4500, SETTINGS) == 4800  # 60% of the way from the target to `good`
    assert playbook.early_pair(5000, config.PlaybookSettings(good=5500, ok=6000)) == 5300  # the old China line
    assert _judge(_opt(4550, "pair", legs=4400), "watch") == "buy"  # legs under the target; the allowance is not a price
    assert _judge(_opt(4900, "pair", legs=4750, back_rose=True), "window", days=120) == "hold"  # before D-110
    assert _judge(_opt(4900, "pair", legs=4750, back_rose=True), "window", days=109) == "buy"
    assert _judge(_opt(5000, "pair", legs=4850, back_rose=True), "window", days=109) == "hold"  # above the early-pair line
    assert _judge(_opt(4900, "pair", legs=4750, back_rose=False), "window", days=109) == "hold"


def test_cap_blocks_buys_and_asks_only_at_the_fallback():
    over = _opt(4800)
    assert _judge(over, "window", cap=4700) == "pass"
    assert _judge(over, "fallback", 75, rt=over, cap=4700) == "ask"
    big = _opt(9800)
    assert _judge(big, "fallback", 75, rt=big) == "ask"  # no cap set: a fallback buy above `ok` is your call
    assert _judge(big, "fallback", 75, rt=big, cap=10000) == "buy"
    obs = _obs([_rt("2027-05-20", "2027-06-10", 5300),
                _rt("2027-05-24", "2027-06-14", 7000, flights="NH7", route="SFO-NRT", strategy="sfo-full", series_key="sfo-full:tokyo")])
    d = _decide(obs, _watchlist(committed=True, cap=6000))
    assert d.action == "pass" and "$5,300" in d.headline  # the over-cap fare does not take over months early


def test_nothing_is_bought_before_the_trip_is_committed():
    obs = _obs([_rt("2027-05-12", "2027-06-02", 4400)])
    d = _decide(obs, _watchlist(committed=False, decide_by=date(2026, 12, 29)))
    assert d.options[0].action == "buy" and d.action == "hold"
    assert any("本来会" in n for n in d.notes) and any("2026-12-29" in n for n in d.notes)
    assert any("14/21/28 天" in n and "SEA/SFO/LAX" in n for n in d.notes)
    # and where each choice goes: [trip] only takes committed / cap, stays live in [dates], airports in [[strategy]]
    assert any("[trip]" in n and "[dates] stays" in n and "[[strategy]]" in n for n in d.notes)
    assert not any(word in " ".join(d.notes) for word in ("回国", "回不回", "中国"))

    d = _decide(obs, _watchlist(committed=True))
    assert d.action == "buy" and d.headline.startswith("买：$4,400")
    assert [o.total for o in d.buys] == [4400.0] and d.buys[0].origin == "SEA"
    assert any("cap" in n for n in d.notes)  # committed without a cap: say so

    d = _decide(obs, _watchlist(committed=True, purchased=True))
    assert d.action == "pass" and not d.buys


def test_a_buy_on_a_dearer_date_is_not_lost_among_cheaper_passes():
    today = date(2027, 2, 8)  # May 8 is at D-89, the dates from May 16 still before D-95
    rows = [_rt(f"2027-05-{d:02d}", f"2027-06-{d - 10:02d}", 5100 + i * 30) for i, d in enumerate(range(16, 31, 2))]
    rows.append(_rt("2027-05-08", "2027-05-22", 5450))
    d = _decide(_obs(rows), _watchlist(committed=True), today=today)
    assert [(o.depart, o.action) for o in d.buys] == [(date(2027, 5, 8), "buy")]
    assert d.action == "buy" and d.subject.depart == date(2027, 5, 8)
    assert any(o.depart == date(2027, 5, 8) for o in d.shown())


def test_tier_a_fare_behind_a_cheaper_tier_b_one_counts():
    sfo = {"series_key": "sfo-any:tokyo", "strategy": "sfo-any"}
    obs = _obs([_rt("2027-05-12", "2027-06-02", 4000, flights="ZG25", route="SFO-NRT", airlines="ZIPAIR", **sfo)])
    its = _its([
        {"series_key": "sfo-any:tokyo", "depart": "2027-05-12", "ret": "2027-06-02", "rank": "1", "price": 4000,
         "flights": "ZG25", "route": "SFO-NRT"},
        {"series_key": "sfo-any:tokyo", "depart": "2027-05-12", "ret": "2027-06-02", "rank": "2", "price": 4400,
         "flights": "JL1", "route": "SFO-HND"},
    ])
    d = _decide(obs, _watchlist(committed=True), its=its)
    assert [(o.total, o.tier, o.action, o.origin) for o in d.options] == [(4400.0, "A1", "buy", "SFO")]


def _days(n, end=TODAY):
    return [(end - timedelta(days=n - 1 - i)).isoformat() for i in range(n)]


def test_floor_uses_tier_a_prices_and_calendar_days():
    key = {"depart": "2027-05-12", "ret": "2027-06-02"}
    obs = _obs([_rt("2027-05-12", "2027-06-02", 4900)])
    wl = _watchlist(committed=True)

    prices = [4800] * 10 + [4500, 4900, 4900, 4900]  # a lower step 3 days ago
    its = _its([key | {"run_date": d, "price": p} for d, p in zip(_days(14), prices)])
    o = _decide(obs, wl, its=its).options[0]
    assert o.at_floor is False and o.lower_lately and o.action == "wait"

    prices[10] = 4800  # without the dip the floor is $4,800, and $4,900 is within one step of it
    its = _its([key | {"run_date": d, "price": p} for d, p in zip(_days(14), prices)])
    assert _decide(obs, wl, its=its).options[0].action == "buy"

    # every other day observed: the $4,500 low was 12 days ago, past the 7-day wait
    days = [(TODAY - timedelta(days=2 * (13 - i))).isoformat() for i in range(14)]
    prices = [4800] * 7 + [4500] + [4900] * 6
    its = _its([key | {"run_date": d, "price": p} for d, p in zip(days, prices)])
    o = _decide(obs, wl, its=its).options[0]
    assert not o.lower_lately and o.action == "buy"

    # a cheaper tier-B fare on other days is not a tier-A floor
    its = _its([key | {"run_date": d, "price": 4900} for d in _days(14)]
               + [key | {"run_date": d, "price": 4500, "flights": "PR103 PR428", "route": "SEA-MNL-NRT"} for d in _days(13)[:-1]])
    o = _decide(obs, wl, its=its).options[0]
    assert o.at_floor is True and not o.lower_lately


def test_pairs_are_per_outbound_date_and_skip_dates_already_out():
    today = date(2027, 3, 17)  # May 16 is at D-60 (out), May 28 at D-72 (fallback)
    obs = _obs([
        _out("2027-05-16", 2000),
        _out("2027-05-28", 2700),
        _out("2027-05-24", 1900, flights="PR105 PR428", route="SEA-MNL-NRT"),  # tier B
        _back("2027-06-18", 2200),
        _rt("2027-05-28", "2027-06-18", 6000),
    ])
    d = _decide(obs, _watchlist(committed=True, cap=8000), today=today)
    pairs = [o for o in d.options if o.kind == "pair"]
    assert [(o.depart, o.total, o.origin) for o in pairs] == [(date(2027, 5, 28), 2700 + 2200 + playbook.PAIR_ALLOWANCE, "SEA")]
    assert {o.kind: o.action for o in d.options} == {"pair": "buy", "rt": "pass"}


def test_japan_airports_map_to_their_city():
    wl = _watchlist()
    assert wl.city_of("HND") == wl.city_of("NRT") == "tokyo"
    assert wl.city_of("KIX") == wl.city_of("ITM") == "osaka"
    assert wl.city_of("SEA") == "SEA"  # not a destination: its own city
    wl.destinations = {"japan": ("HND", "NRT", "KIX", "ITM"), **wl.destinations}
    assert wl.city_of("NRT") == "tokyo" and wl.city_of("KIX") == "osaka"  # a catch-all never hides the cities


def test_pairs_add_the_transfer_when_cities_differ():
    wl = _watchlist()
    (pair,) = _pairs(_obs([_out("2027-05-12", 2500), _back("2027-06-02", 2200, route="KIX-SEA", city="osaka")]), wl)
    assert pair.legs == 2500 + 2200 + playbook.TRANSFER_COST and "换城市" in pair.desc and pair.city == "tokyo/osaka"
    # Haneda in, Narita out (or Kansai in, Itami out) is the same city: no transfer
    (pair,) = _pairs(_obs([_out("2027-05-12", 2500), _back("2027-06-02", 2200, route="NRT-SEA")]), wl)
    assert pair.legs == 2500 + 2200 and "换城市" not in pair.desc
    (pair,) = _pairs(_obs([_out("2027-05-12", 2500, route="SEA-KIX", city="osaka"),
                           _back("2027-06-02", 2200, route="ITM-SFO-SEA", flights="UA38 UA2001", city="osaka")]), wl)
    assert pair.legs == 2500 + 2200


def test_pairs_never_mix_origins():
    wl = _watchlist()
    rows = [_out("2027-05-12", 2400),
            _back("2027-06-02", 2000, route="HND-SFO", strategy="sfo-any"),  # cheaper, but it lands in San Francisco
            _back("2027-06-02", 2600)]
    (pair,) = _pairs(_obs(rows), wl)
    assert pair.legs == 5000 and pair.origin == "SEA" and "HND-SEA" in pair.desc
    assert _pairs(_obs(rows[:2]), wl) == []

    obs = _obs(rows)
    o, b, total = report._two_one_ways(wl, obs[obs["kind"] == "out"], obs[obs["kind"] == "back"], "tokyo")
    assert total == 5000 and b["route"] == "HND-SEA" and o["home"] == b["home"] == "SEA"
    only_sfo = _obs(rows[:2])
    assert report._two_one_ways(wl, only_sfo[only_sfo["kind"] == "out"], only_sfo[only_sfo["kind"] == "back"], "tokyo") is None


def test_pair_alerts_never_mix_origins(tmp_path):
    wl = _watchlist()
    rows = [_out("2027-05-12", 2400), _back("2027-06-02", 2000, route="HND-SFO", strategy="sfo-any")]
    obs = _obs(rows)
    text = report._alerts(obs, wl, {}, tmp_path / "a.csv", TODAY, _decide(obs, wl))
    assert "### 两张单程合计" not in text and "HND-SFO" in text  # the return alone is under the one-way line
    obs = _obs(rows + [_back("2027-06-02", 2050)])
    text = report._alerts(obs, wl, {}, tmp_path / "a.csv", TODAY, _decide(obs, wl))
    assert "### 两张单程合计" in text and "东京（SEA）" in text


def test_pairs_stay_within_stays():
    wl = _watchlist()
    obs = _obs([_out("2027-05-12", 2400),
                _back("2027-05-22", 1000),  # 10 days: too short
                _back("2027-06-02", 2500),  # 21 days
                _back("2027-07-11", 900)])  # 60 days: too long
    (pair,) = _pairs(obs, wl)
    assert pair.ret == date(2027, 6, 2)
    assert wl.stay_ok("2027-05-12", "2027-05-26") and wl.stay_ok(date(2027, 5, 12), date(2027, 6, 9))
    assert not wl.stay_ok("2027-05-12", "2027-05-25") and not wl.stay_ok("2027-05-12", "2027-06-10")


def test_a_tier_b_return_is_not_used_in_a_pair():
    wl = _watchlist()
    b_return = _back("2027-06-02", 1500, route="NRT-MNL-SEA", flights="PR427 PR104")
    (pair,) = _pairs(_obs([_out("2027-05-12", 2400), b_return, _back("2027-06-02", 2200)]), wl)
    assert pair.legs == 4600 and pair.tier == "A1"
    assert _pairs(_obs([_out("2027-05-12", 2400), b_return]), wl) == []
    (pair,) = _pairs(_obs([_out("2027-05-12", 2400), _back("2027-06-02", 2200, route="HND-SFO-SEA", flights="JL2 AS1951")]), wl)
    assert pair.tier == "A2"  # an A2 return makes the pair A2


def test_pairs_pick_the_return_by_its_all_in_price():
    wl = _watchlist(committed=True)
    rows = [_out("2027-05-08", 2200), _back("2027-05-22", 2300),
            _back("2027-05-22", 2250, route="KIX-SEA", city="osaka")]  # $50 cheaper, but $150 to get to Osaka
    (pair,) = _pairs(_obs(rows), wl)
    assert pair.legs == 4500 and pair.city == "tokyo" and "换城市" not in pair.desc
    assert [o.action for o in _decide(_obs(rows), wl).options if o.kind == "pair"] == ["buy"]  # at the target
    rows[2] = _back("2027-05-22", 2100, route="KIX-SEA", city="osaka")  # $200 cheaper: worth the transfer
    (pair,) = _pairs(_obs(rows), wl)
    assert pair.legs == 2200 + 2100 + playbook.TRANSFER_COST and pair.city == "tokyo/osaka"


def test_return_legs_are_graded_as_mirror_images(tmp_path):
    assert playbook.tier("AS330 JL1 JL123", "SEA-SFO-HND-ITM", ALLOW) == "A2"
    assert playbook.tier("JL124 JL2 AS331", "ITM-HND-SFO-SEA", ALLOW, "back") == "A2"  # the same trip home
    assert playbook.tier("JL124 JL2 AS331", "ITM-HND-SFO-SEA", ALLOW) == "B"  # read as an outbound it is not
    assert playbook.tier("UA1 NH7 NH2177", "SEA-SFO-NRT-KIX", ALLOW) == "A2"
    assert playbook.tier("NH2178 NH8 UA2", "KIX-NRT-SFO-SEA", ALLOW, "back") == "A2"
    assert playbook.tier("KE704 KE11", "NRT-ICN-LAX", ALLOW, "back") == "A1"
    assert playbook.tier("ZG26", "NRT-SFO", ALLOW, "back") == "B"
    assert playbook.tier("JL124 JL2 AS331", "ITM-HND-SFO-SEA", ALLOW, "rt") == "B"  # a round trip's flights are outbound

    wl = _watchlist()
    back = _back("2027-06-02", 2200, route="ITM-HND-SFO-SEA", flights="JL124 JL2 AS331", city="osaka")
    obs = _obs([_out("2027-05-12", 2400, route="SEA-KIX", city="osaka"), back])
    (pair,) = _pairs(obs, wl)
    assert pair.tier == "A2" and pair.legs == 4600
    assert "JL124" in report._alerts(obs, wl, {}, tmp_path / "a.csv", TODAY, _decide(obs, wl))  # under the one-way line
    its = _its([{"series_key": "sea-any:osaka:back", "depart": "2027-06-02", "price": 2200,
                 "route": "ITM-HND-SFO-SEA", "flights": "JL124 JL2 AS331"}])
    assert list(playbook._tier_a_daily(its, ALLOW)["tier"]) == ["A2"]


def test_rolling_grid_pairs_only_with_their_own_return():
    wl = _watchlist()
    wl.outbound = wl.inbound = None
    wl.stays = ()
    rows = [_out("2027-05-10", 2300, trip_depart="2027-05-10"),
            _back("2027-05-12", 2000, trip_depart="2027-03-28"),  # cheaper, but searched for another outbound
            _back("2027-06-24", 2400, trip_depart="2027-05-10"),
            _back("2027-06-24", 1500, route="HND-LAX", strategy="lax-any", trip_depart="2027-05-10")]  # lands in LA
    obs = _obs(rows)
    (pair,) = _pairs(obs, wl)
    assert (pair.ret, pair.legs, pair.origin) == (date(2027, 6, 24), 4700, "SEA")
    o, b, total = report._two_one_ways(wl, obs[obs["kind"] == "out"], obs[obs["kind"] == "back"], "tokyo")
    assert (o["home"], b["home"], b["depart"], total) == ("SEA", "SEA", "2027-06-24", 4700)

    # an outbound from Los Angeles pairs with the Los Angeles return searched for it, and that pair is cheaper
    obs = _obs(rows + [_out("2027-05-10", 2100, route="LAX-HND", strategy="lax-any", trip_depart="2027-05-10")])
    (pair,) = _pairs(obs, wl)
    assert (pair.legs, pair.origin) == (3600, "LAX")
    o, b, total = report._two_one_ways(wl, obs[obs["kind"] == "out"], obs[obs["kind"] == "back"], "tokyo")
    assert (o["home"], b["home"], total) == ("LAX", "LAX", 3600)
    table = "\n".join(report._paired_legs(wl, obs[obs["kind"] == "out"], obs[obs["kind"] == "back"], {}))
    assert "| LAX |" in table and "**$3,600**" in table and "| SEA |" in table and "$4,700" in table


def test_fallback_pair_on_a_date_without_a_round_trip_search():
    today = date(2027, 2, 21)  # D-80 of May 12
    wl = _watchlist(committed=True, cap=8000)
    legs = [_out("2027-05-12", 2700), _back("2027-05-30", 2500)]  # $5,350 with the allowance

    def pair(rows):
        (o,) = [o for o in _decide(_obs(legs + rows), wl, today=today).options if o.kind == "pair"]
        return o.action, o.reason

    # no round trip was searched for May 12, but May 16 has a $4,900 one: not "no tier-A round trip"
    action, reason = pair([_rt("2027-05-16", "2027-05-30", 4900)])
    assert action == "pass" and "这个日期没查往返" in reason and "5/16" in reason
    # nothing searched within four days either
    action, reason = pair([_rt("2027-05-24", "2027-06-07", 4900)])
    assert action == "buy" and "这个日期没查往返" in reason and "没有 A 类往返" in reason
    # searched, but only a tier-B round trip
    action, reason = pair([_rt("2027-05-12", "2027-05-26", 3000, flights="ZG25", route="SEA-NRT")])
    assert action == "buy" and "这个日期没有 A 类往返" in reason


def test_open_jaw_pairs_in_the_overview_and_the_price_alerts(tmp_path):
    wl = _watchlist()
    obs = _obs([_out("2027-05-12", 2000), _out("2027-05-12", 3000, route="SEA-KIX", city="osaka"),
                _back("2027-06-02", 2000, route="KIX-SEA", city="osaka"), _back("2027-06-02", 3000)])
    out, back = obs[obs["kind"] == "out"], obs[obs["kind"] == "back"]
    assert report._two_one_ways(wl, out, back, "tokyo")[2] == report._two_one_ways(wl, out, back, "osaka")[2] == 5000
    o, b, total = report._two_one_ways(wl, out, back, report.OPEN_JAW)
    assert (o["at"], b["at"], o["home"], total) == ("tokyo", "osaka", "SEA", 4000 + playbook.TRANSFER_COST)
    (pair,) = _pairs(obs, wl)
    assert pair.legs == total  # the playbook prices it the same way and buys it

    text = report._alerts(obs, wl, {}, tmp_path / "a.csv", TODAY, _decide(obs, wl))
    assert "### 两张单程合计" in text and "东京进、大阪出，含换城市 $150（SEA）" in text and "**$4,150**" in text
    assert report._alerts(obs, wl, {}, tmp_path / "a.csv", TODAY, _decide(obs, wl)) == ""  # once
    md = report._render(wl, TODAY, obs, {}, {}, "")
    assert "一个城市进、另一个城市出" in md and "两张单程最低合计 **$4,150**" in md and "另加换城市费 $150" in md


def test_option_key_includes_origin(tmp_path):
    wl = _watchlist(committed=True)
    lax = {"series_key": "lax-full:tokyo", "strategy": "lax-full", "route": "LAX-HND", "flights": "JL15"}
    obs = _obs([_rt("2027-05-12", "2027-06-02", 4400, route="SEA-HND", flights="JL67"),
                _rt("2027-05-12", "2027-06-02", 4400, **lax)])
    d = _decide(obs, wl)
    assert sorted(o.origin for o in d.buys) == ["LAX", "SEA"]
    text = report._alerts(obs, wl, {}, tmp_path / "a.csv", TODAY, d)
    assert "SEA-HND" in text and "LAX-HND" in text
    # the same fare found by the any-airline and the full-service search of one airport is one buy
    full = {"series_key": "sea-full:tokyo", "strategy": "sea-full"}
    obs = _obs([_rt("2027-05-12", "2027-06-02", 4400, flights="JL67"), _rt("2027-05-12", "2027-06-02", 4400, flights="JL67", **full)])
    assert len(_decide(obs, wl).buys) == 1


def test_hand_checked_quotes(tmp_path):
    (tmp_path / "manual_quotes.csv").write_text(
        "date,origin,carrier,depart,ret,city,price,stops,via,source\n"
        "2026-12-06,SEA,JL,2027-05-20,2027-06-10,tokyo,4450,1,,jal.co.jp\n"
        "2026-12-07,SEA,AS+JL,2027-05-20,2027-06-10,tokyo,4800,2,SFO,jal.co.jp\n"
        "2026-12-07,SFO,NH,2027-05-20,2027-06-03,tokyo,4850,2,,ana.co.jp\n"  # two stops, no via: a feeder is assumed
        "2026-12-07,LAX,DL+KE,2027-05-20,2027-06-10,tokyo,4300,1,ICN,koreanair.com\n"
        "2026-11-28,SEA,JL,2027-05-20,2027-06-10,tokyo,3900,1,,jal.co.jp\n"  # stale
        "2026-12-07,SEA,KE,May 20,2027-06-10,tokyo,4000,1,,koreanair.com\n"  # unreadable date
        "2026-12-07,SEA,JL,2027-05-20,2027-06-10,tokyo,4,300,1,,jal.co.jp\n"  # thousands separator
    )
    quotes, bad = playbook.load_quotes(tmp_path)
    d = _decide(_obs([]), _watchlist(committed=True), quotes=quotes, bad=bad)
    got = {(o.total, o.tier, o.action, o.origin) for o in d.options}
    assert got == {(4450.0, "A1", "buy", "SEA"), (4800.0, "A2", "buy", "SEA"), (4850.0, "A2", "buy", "SFO"),
                   (4300.0, "B", "pass", "LAX")}
    assert all(o.desc.startswith(f"{o.origin} · ") for o in d.options)
    assert any("2 行读不了" in n for n in d.notes)


def test_checklist_names_three_outbound_dates_from_its_start():
    wl = _watchlist(committed=True)
    obs = _obs([_out(f"2027-05-{d:02d}", 3000.0 + d) for d in (12, 16, 20, 24)] + [_back("2027-06-05", 2700)])
    assert _decide(obs, wl).checklist == []  # before checks_from
    wl.playbook = replace(SETTINGS, checks_from=date(2026, 12, 1))
    lines = _decide(obs, wl).checklist  # TODAY is a Monday
    assert lines[0].startswith("今天是手查日") and "SEA 5/12 去 6/5 回、SEA 5/16 去 6/5 回、SEA 5/20 去 6/5 回" in lines[0]
    assert "alaskaair.com" in lines[0] and "jal.co.jp" in lines[0] and "turkishairlines" not in lines[0]
    assert "date,origin,carrier" in lines[1]
    lines = _decide(_obs([]), wl, today=date(2026, 12, 8)).checklist
    assert lines[0].startswith("每周一、周四手查") and "5/8–8/1 出发、停 14/21/28 天的几组日期" in lines[0]


def test_after_the_last_date_leaves_the_call_is_yours():
    obs = _obs([_rt("2027-05-20", "2027-06-10", 5700)])
    wl = _watchlist(committed=True)
    wl.outbound = config.DateRange(date(2027, 5, 8), date(2027, 5, 20), 4)
    d = _decide(obs, wl, today=date(2027, 4, 1))
    assert d.action == "ask" and "$5,700" in d.headline and "你来拍板" in d.headline


def test_decisions_log_the_recommended_option_once_per_day(tmp_path):
    today = date(2027, 2, 8)
    obs = _obs([_rt("2027-05-20", "2027-06-10", 5200), _rt("2027-05-08", "2027-05-22", 5400)])
    for _ in range(2):
        playbook.log_decision(_decide(obs, _watchlist(committed=True), today=today), tmp_path)
    rows = pd.read_csv(tmp_path / "decisions.csv")
    assert len(rows) == 1 and rows.loc[0, "action"] == "buy" and rows.loc[0, "total"] == 5400
    assert rows.loc[0, "origin"] == "SEA" and list(rows.columns)[-1] == "origin"


def test_config_reads_trip_and_playbook(tmp_path):
    path = tmp_path / "w.toml"
    path.write_text(CHINA.read_text() + '\n[trip]\ncommitted = true\ncap = 6500\n\n[playbook]\ngood = 5400\nallow = ["jl", "nh"]\n')
    wl = config.load(path)
    assert wl.trip.committed and wl.trip.cap == 6500 and wl.playbook.good == 5400 and wl.playbook.allow == ("JL", "NH")
    assert wl.playbook.carrier_lines == {}  # no carrier lines unless the watchlist sets them

    path.write_text(CHINA.read_text().replace("round_trip = 5000", "round_trip = 6000"))
    wl = config.load(path)  # no [playbook]: the default lines follow a higher target
    assert (wl.playbook.good, wl.playbook.ok) == (6000, 6000)

    wl = config.load(FIXTURE)
    assert (wl.alerts["round_trip"], wl.playbook.good, wl.playbook.ok) == (4500, 5000, 5500)
    assert wl.playbook.carrier_lines == {} and "AS" in wl.playbook.allow and not {"ZG", "PR", "TK"} & set(wl.playbook.allow)

    for bad in ('\n[trip]\nsoon = true\n', '\n[trip]\ncommitted = "false"\n', '\n[playbook]\ngood = 4000\n',
                '\n[playbook]\ngood = 6500\nok = 6000\n'):
        path.write_text(CHINA.read_text() + bad)
        with pytest.raises(ValueError):
            config.load(path)
    path.write_text(FIXTURE.read_text().replace("good = 5000", "good = 4400"))
    with pytest.raises(ValueError):
        config.load(path)  # the $4,500 target is above `good`


def _fetch(price_rt):
    def fetch(search):
        s = search.slices[0]
        price = price_rt if len(search.slices) == 2 else 2900
        it = google.Itinerary(price, ["Japan Airlines"], f"{s.origins[0]}-{s.destinations[0]}", ["JL1"], 0, 600, None, None)
        return google.Result([it], None)
    return fetch


def _small(wl):
    wl.strategies = [s for s in wl.strategies if s.key == "sea-any"]
    wl.destinations = {"tokyo": wl.destinations["tokyo"]}
    wl.outbound = config.DateRange(date(2027, 5, 8), date(2027, 5, 16), 4)
    wl.inbound = config.DateRange(date(2027, 5, 22), date(2027, 6, 13), 4)
    return wl


def test_alerts_follow_the_trip_state(tmp_path):
    def run(name, price, **trip):
        wl = _small(_watchlist(**trip))
        data, reports = tmp_path / name / "data", tmp_path / name / "reports"
        collect.collect(wl, data, today=TODAY, fetch=_fetch(price), log=lambda *_: None)
        report.build(wl, data, reports)
        alerts = reports / "alerts.md"
        return wl, data, reports, (alerts.read_text() if alerts.exists() else "")

    # not committed: plain price alerts, no playbook calls
    _, _, reports, text = run("prices", 4300)
    assert "往返票" in text and "按你的买法" not in text
    assert "## 今天该做什么（按你的买法）" in (reports / "latest.md").read_text()

    # committed: playbook buys only (the $4,800 fare is not listed twice), with their own header
    wl, data, reports, text = run("live", 4800, committed=True)
    assert "按你的买法：现在该买" in text and "### 往返票" not in text and "跌破提醒价" not in text
    report.build(wl, data, reports)  # same prices on the next run: nothing new
    assert not (reports / "alerts.md").exists()
    assert (data / "decisions.csv").exists()

    # purchased: nothing at all
    _, _, _, text = run("done", 4300, committed=True, purchased=True)
    assert text == ""


def test_a_buy_that_goes_away_and_comes_back_alerts_again(tmp_path):
    wl = _small(_watchlist(committed=True))
    state = tmp_path / "alerted.csv"
    obs = _obs([_rt("2027-05-12", "2027-06-02", 4800)])
    for price, expected in ((4800, True), (6000, False), (4800, True)):
        obs["total_price"] = obs["price"] = float(price)
        d = _decide(obs, wl)
        assert bool(report._alerts(obs, wl, {}, state, TODAY, d)) == expected


def test_price_alerts_skip_tier_b(tmp_path):
    wl = _watchlist()
    obs = _obs([_rt("2027-05-12", "2027-06-02", 4000, flights="ZG25", route="SFO-NRT", strategy="sfo-any", series_key="sfo-any:tokyo")])
    assert report._alerts(obs, wl, {}, tmp_path / "a.csv", TODAY, _decide(obs, wl)) == ""


def test_one_fare_found_by_several_searches_alerts_once(tmp_path):
    wl = _watchlist()
    state = tmp_path / "alerted.csv"
    back = _back("2027-06-02", 2215)
    first = _obs([back])
    text = report._alerts(first, wl, {}, state, TODAY, _decide(first, wl))
    assert "JL68" in text
    full = _back("2027-06-02", 2215, strategy="sea-full")
    both = _obs([back, full])
    assert report._alerts(both, wl, {}, state, TODAY, _decide(both, wl)) == ""  # the full-service search finds the same fare
    cheaper = _obs([_back("2027-06-02", 2100, strategy="sea-full")])
    assert "2,100" in report._alerts(cheaper, wl, {}, state, TODAY, _decide(cheaper, wl))  # a new low still alerts


def test_a_few_dollars_lower_is_not_a_new_alert(tmp_path):
    wl = _watchlist()
    state = tmp_path / "alerted.csv"
    for price, expected in ((2271.0, True), (2270.0, False), (2210.0, False), (2150.0, True)):
        obs = _obs([_back("2027-06-05", price)])
        assert bool(report._alerts(obs, wl, {}, state, TODAY, _decide(obs, wl))) == expected, price


def test_past_fares_filter_japan():
    past = report.past_fares(ROOT / "reference" / "past_fares_japan.csv")
    assert len(past) > 40
    assert (past["trip"] == "round-trip").all()
    assert past["month"].str.fullmatch(r"\d{4}-\d{2}").all() and past["month"].is_monotonic_increasing
    for marker in ("[aggregate statistic", "[market level", "not a single fare", "Honolulu", "all origins"):
        assert not past["origin"].str.contains(marker, regex=False).any(), marker
    # a posting month that is only a page update or fetch, or a fare its source doubts is one business ticket
    assert not past["month_posted"].str.contains("not stated").any()
    assert not past["airline"].str.contains("unverified|mixed cabin|may not be one ticket").any()
    assert not ((past["price_usd"] == "2088") | (past["price_usd"] == "3585")).any()
    assert len(past) == 62  # README: 62 rows, 46 at or under $4,500
    assert past["destination"].str.contains(r"Tokyo|Osaka|Japan|TYO|OSA|NRT|HND|KIX|ITM").all()
    assert not past["destination"].str.contains("stopover only").any()
    assert past["origin"].str.contains(r"\((?:SEA|SFO|LAX)\)").sum() > 20
    # the Cathay fares via Hong Kong are real fares to Japan (the China file's filter dropped them)
    assert past["destination"].str.contains("via Hong Kong").any()
    assert report.past_fares(ROOT / "reference" / "missing.csv").empty

    wl = _watchlist()
    wl.past_fares = ROOT / "reference" / "past_fares_japan.csv"
    line = report._past_line(wl)
    assert "past_fares_japan.csv" in line and "≤ 目标 $4,500" in line and "从 SEA/SFO/LAX 出发" in line
    wl.past_fares = None
    assert report._past_line(wl) == ""
    wl.past_fares = ROOT / "reference" / "missing.csv"  # e.g. the file was never committed: say so
    assert "missing.csv" in report._past_line(wl) and "不存在" in report._past_line(wl)


def test_report_on_an_empty_data_dir_says_there_is_no_data_yet(tmp_path):
    wl = _watchlist()
    info = report.build(wl, tmp_path / "data", tmp_path / "reports")
    md = (tmp_path / "reports" / "latest.md").read_text()
    assert info["run_date"] is None and "还没有数据" in info["metrics"]["status"]
    assert md.startswith("# SEA/SFO/LAX ⇄ 东京/大阪 商务舱价格监控") and "还没有数据" in md
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "observations.csv").write_text("")
    assert report.build(wl, tmp_path / "data", tmp_path / "reports")["run_date"] is None


def test_no_china_wording_for_the_japan_trip(tmp_path):
    wl = _small(_watchlist())
    data, reports = tmp_path / "data", tmp_path / "reports"
    collect.collect(wl, data, today=TODAY, fetch=_fetch(4300), log=lambda *_: None)
    report.build(wl, data, reports)
    md = (reports / "latest.md").read_text()
    assert not re.search(r"回国|中国|上海|北京|亚特兰大|ATL", md)
    assert "停留 14/21/28 天" in md and "去程 \\ 停留" in md and "SEA ⇄ 东京" in md
