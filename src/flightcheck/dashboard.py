"""Write the data files behind the fare dashboard (`flightcheck dashboard --out DIR`).

One JSON file of row objects per dataset:

- ``daily``        one row per run: the playbook's call and option, and the day's lows (the two
                   one-ways are the cheapest pair from one airport within the stays; `pair_bare`
                   is their all-in total without the separate-ticket allowance, so a pair into one
                   city and home from another includes the transfer)
- ``leg_history``  Google's ~60-day history of the any-airline one-ways to each [destinations]
                   city, the cheapest over the origins
- ``out_today``    the latest run's cheapest outbound per date and strategy
- ``back_today``   the same for returns
- ``rt_today``     the latest run's cheapest round trip per departure x return date
- ``outlook``      the forecast's split and chance of reaching it by each checkpoint
- ``past_fares``   published US-origin business round trips to Japan from past years
                   (the [reference] past_fares file, filtered by report.past_fares)

Every row keeps the columns the dashboard page reads; `origin` (and `stay` on round trips)
are extra columns.
"""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Watchlist
from .playbook import TRANSFER_COST
from .report import CITY_NAMES
from .report import past_fares as load_past_fares

CALLS = {"buy": "买", "wait": "等几天", "pass": "不买", "ask": "问你", "hold": "本来会出手"}  # hold: not committed yet
DATASETS = ("daily", "leg_history", "out_today", "back_today", "rt_today", "outlook", "past_fares")


def build(watchlist: Watchlist, data_dir: Path, reports_dir: Path, past_fares: Path | None, out_dir: Path) -> dict[str, int]:
    """Write one JSON file per dataset into `out_dir`; returns the row count of each.

    `past_fares` overrides the watchlist's [reference] past_fares file."""
    out_win, back_win = _windows(watchlist)
    order = [s.key for s in watchlist.strategies]
    names = {s.key: s.short or s.name for s in watchlist.strategies}

    files: dict[str, list] = {name: [] for name in DATASETS}
    files["past_fares"] = _past_fares(past_fares or watchlist.past_fares)
    obs = _observations(Path(data_dir) / "observations.csv", watchlist, out_win, back_win)
    if not obs.empty:
        latest = obs["run_date"].max()
        today = obs[obs["run_date"] == latest]
        files |= {
            "daily": _daily(obs, Path(data_dir) / "decisions.csv", watchlist),
            "leg_history": _leg_history(Path(data_dir) / "history.csv", latest, out_win, back_win, watchlist),
            "out_today": _by_date(today, "out", order, names),
            "back_today": _by_date(today, "back", order, names),
            "rt_today": _round_trips(today, order, names),
            "outlook": _outlook(Path(reports_dir) / "forecast.json", order),
        }
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in files.items():
        (out_dir / f"{name}.json").write_text(json.dumps(rows, ensure_ascii=False))
    return {name: len(rows) for name, rows in files.items()}


def _windows(watchlist: Watchlist) -> tuple[tuple[str, str], tuple[str, str]]:
    """Outbound and return date windows (ISO strings). Without a return window the returns
    span the outbound window shifted by the shortest and the longest stay."""
    w = watchlist.outbound
    if w is None:
        raise ValueError("the dashboard needs a fixed [dates] outbound window")
    if watchlist.inbound is not None:
        back = (watchlist.inbound.start, watchlist.inbound.end)
    elif watchlist.stays:
        lo, hi = watchlist.stay_range
        back = (w.start + timedelta(days=lo), w.end + timedelta(days=hi))
    else:
        raise ValueError("the dashboard needs [dates] return or [dates] stays")
    return (w.start.isoformat(), w.end.isoformat()), (back[0].isoformat(), back[1].isoformat())


def _observations(path: Path, watchlist: Watchlist, out_win: tuple, back_win: tuple) -> pd.DataFrame:
    """Priced rows of the watched strategies, cities and windows, each with its `origin` airport."""
    if not path.exists() or not path.stat().st_size:
        return pd.DataFrame()
    obs = pd.read_csv(path, dtype={"ret": str, "depart": str, "route": str})
    if obs.empty:
        return obs
    obs = obs[obs["leg"].isin(["out", "back", "rt"]) & obs["total_price"].notna()
              & obs["strategy"].isin([s.key for s in watchlist.strategies]) & obs["city"].isin(list(watchlist.destinations))]
    back = obs["leg"] == "back"
    obs = obs[(~back & obs["depart"].between(*out_win)) | (back & obs["depart"].between(*back_win))]
    if obs.empty:
        return obs
    return obs.assign(origin=[watchlist.home_of(s, r if isinstance(r, str) else "", leg)
                              for s, r, leg in zip(obs["strategy"], obs["route"], obs["leg"])])


def _cheapest(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    return df.loc[df.groupby(keys)["total_price"].idxmin()] if len(df) else df


def _strategy(key: str, order: list[str], names: dict[str, str]) -> tuple[str, int]:
    return names.get(key, key), order.index(key) if key in order else len(order)


def _best_pairs(obs: pd.DataFrame, watchlist: Watchlist) -> pd.DataFrame:
    """Per run day, the cheapest outbound + return one-way pair from one airport whose gap fits the stays.

    `pair` is all-in like the playbook's pair legs (without the separate-ticket allowance): a return from
    another city than the outbound flies to adds TRANSFER_COST, so `pair` can exceed `out` + `back`."""
    cols = ["run_date", "pair", "out", "back"]
    legs = {}
    for leg in ("out", "back"):
        rows = obs[obs["leg"] == leg]
        legs[leg] = rows.groupby(["run_date", "origin", "depart", "city"], as_index=False)["total_price"].min()
    if legs["out"].empty or legs["back"].empty:
        return pd.DataFrame(columns=cols)
    both = legs["out"].merge(legs["back"], on=["run_date", "origin"], suffixes=("_out", "_back"))
    gap = (pd.to_datetime(both["depart_back"]) - pd.to_datetime(both["depart_out"])).dt.days
    lo, hi = watchlist.stay_range
    both = both[(gap >= lo) & (gap <= hi)]
    if both.empty:
        return pd.DataFrame(columns=cols)
    transfer = np.where(both["city_out"] != both["city_back"], TRANSFER_COST, 0)
    both = both.assign(pair=both["total_price_out"] + both["total_price_back"] + transfer).sort_values(["pair", "depart_out"])
    best = both.groupby("run_date", as_index=False).head(1)
    return best.rename(columns={"total_price_out": "out", "total_price_back": "back"})[cols].set_index("run_date")


def _daily(obs: pd.DataFrame, decisions: Path, watchlist: Watchlist) -> list[dict]:
    if not decisions.exists() or obs.empty:
        return []
    pairs = _best_pairs(obs, watchlist)
    rts = obs[obs["leg"] == "rt"].groupby("run_date")["total_price"].min()
    days = set(obs["run_date"])
    rows = []
    for d in pd.read_csv(decisions, dtype=str, keep_default_na=False).itertuples():
        if d.date not in days or not d.total:
            continue
        paired = d.date in pairs.index
        out = int(pairs.loc[d.date, "out"]) if paired else None
        ret = int(pairs.loc[d.date, "back"]) if paired else None
        rows.append({
            "day": d.date, "call": CALLS.get(d.action, d.action), "kind": d.kind, "tier": d.tier,
            "playbook_total": int(float(d.total)), "pair_bare": int(pairs.loc[d.date, "pair"]) if paired else None,
            "best_out": out, "best_back": ret, "best_rt": int(rts[d.date]) if d.date in rts.index else None,
            "option": d.desc, "depart": d.depart, "ret": d.ret,
        })
    return rows


def _leg_history(history: Path, latest: str, out_win: tuple, back_win: tuple, watchlist: Watchlist) -> list[dict]:
    """Each day's cheapest date in the window, as Google's embedded history saw it: the any-airline
    one-ways to each destination city, the cheapest over the origins."""
    if not history.exists() or not history.stat().st_size or pd.isna(latest):
        return []
    hist = pd.read_csv(history, dtype={"ret": str, "depart": str})
    hist = hist[hist["ret"].isna() & (hist["obs_date"] <= latest)]
    open_ = [s for s in watchlist.strategies if s.any_airline]
    rows = []
    for idx, city in enumerate(watchlist.destinations):
        for leg, suffix, win in (("out", "", out_win), ("back", ":back", back_win)):
            keys = {f"{s.key}:{city}{suffix}": s.home for s in open_}
            h = hist[hist["series_key"].isin(keys) & hist["depart"].between(*win)]
            if h.empty:
                continue
            for _, r in h.loc[h.groupby("obs_date")["price"].idxmin()].iterrows():
                rows.append({"day": r["obs_date"], "leg": leg, "city": CITY_NAMES.get(city, city), "city_idx": idx,
                             "price": int(r["price"]), "origin": keys[r["series_key"]]})
    return sorted(rows, key=lambda r: (r["leg"], r["city_idx"], r["day"]))


def _by_date(today: pd.DataFrame, leg: str, order: list[str], names: dict[str, str]) -> list[dict]:
    rows = []
    for r in _cheapest(today[today["leg"] == leg], ["depart", "strategy"]).sort_values(["depart", "strategy"]).itertuples():
        name, idx = _strategy(r.strategy, order, names)
        rows.append({"depart": r.depart, "strategy": name, "strategy_idx": idx, "price": int(r.total_price),
                     "city": CITY_NAMES.get(r.city, r.city), "route": r.route, "airlines": r.airlines, "origin": r.origin})
    return rows


def _round_trips(today: pd.DataFrame, order: list[str], names: dict[str, str]) -> list[dict]:
    rows = []
    for r in _cheapest(today[today["leg"] == "rt"], ["depart", "ret"]).sort_values(["depart", "ret"]).itertuples():
        stay = (pd.Timestamp(r.ret) - pd.Timestamp(r.depart)).days
        rows.append({"depart": r.depart, "ret": r.ret, "price": int(r.total_price), "strategy": _strategy(r.strategy, order, names)[0],
                     "city": CITY_NAMES.get(r.city, r.city), "route": r.route, "airlines": r.airlines,
                     "origin": r.origin, "stay": int(stay)})
    return rows


def _outlook(path: Path, order: list[str]) -> list[dict]:
    """The forecast's split, if the forecast was made for this watchlist's strategies."""
    if not path.exists():
        return []
    fc = json.loads(path.read_text())
    if fc.get("status") != "ok" or not fc.get("split"):
        return []
    if not fc.get("legs") or any(leg.get("strategy") not in order for leg in fc["legs"]):
        return []  # an older setup's forecast, until the next report replaces it
    return [{"checkpoint": c, "pair_chance": round(p, 4), "out_target": int(fc["split"][0]), "back_target": int(fc["split"][1]),
             "origin": fc.get("origin") or ""}
            for c, p in zip(fc["checkpoints"], fc["pair_hit"])]


def _past_fares(path: Path | None) -> list[dict]:
    """US-origin business round trips to Japan with a known posting month (report.past_fares)."""
    past = load_past_fares(path)
    return [{"month": r.month, "price": int(float(r.price_usd)), "origin": r.origin, "destination": r.destination,
             "airline": r.airline, "travel": r.travel_window, "source": r.source_url}
            for r in past.itertuples()]
