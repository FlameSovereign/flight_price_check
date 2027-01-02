"""Load the watchlist and expand it into concrete searches."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

from .tfs import Search, Slice

# Departure dates are multiples of `step_days` from this fixed day, so the
# same dates come back on every run and each one builds a continuous series.
DATE_ANCHOR = date(2024, 1, 1)
# one-way:      outbound only
# round-trip:   one round-trip ticket. Rolling grid: return = departure + return_after_days;
#               fixed windows: each outbound date with each [dates] return date, or with
#               departure + each of [dates] stays when stays are set
# two-one-ways: an outbound one-way plus a separate return one-way. Two one-ways can
#               beat a round trip; they are only paired when the return lands at the
#               airport the outbound left from (Strategy.home), and with [dates] stays
#               only when the gap lies between the shortest and the longest stay
TRIP_MODES = ("one-way", "round-trip", "two-one-ways")
# round_trip: a round-trip ticket, or two one-ways together, at or below this
# one_way: a single one-way leg at or below this
ALERT_KINDS = {"round_trip", "one_way"}
DEFAULT_PAST_FARES = "reference/past_fares_japan.csv"


@dataclass(frozen=True)
class Strategy:
    key: str
    name: str
    origin: tuple[str, ...]
    airlines: tuple[str, ...] = ()
    connecting: tuple[str, ...] = ()
    via: tuple[str, ...] = ()
    position_from: tuple[str, ...] = ()
    position_days_before: int = 1  # fly the separate positioning ticket this many days early
    short: str = ""  # short name for the dashboard legend, e.g. 西雅图·任意航司

    @property
    def home(self) -> str:
        """Where the trip starts and ends: the positioning airport, else the origin.
        Two one-ways are only paired when both legs have the same home."""
        return "/".join(self.position_from or self.origin)

    @property
    def any_airline(self) -> bool:
        """An unfiltered search: Google returns its price history and it sees every carrier."""
        return not (self.airlines or self.connecting or self.via)


@dataclass(frozen=True)
class ModelSettings:
    horizon_days: int = 14
    drop_threshold: float = 0.03
    wait_above: float = 0.55
    min_days_out: int = 21
    rule_margin: float = 0.05


@dataclass(frozen=True)
class TripSettings:
    """Your commitment to the trip; the playbook will not tell you to buy before you decide to go."""

    committed: bool = False  # the trip is happening (until then the report only says what it *would* buy)
    decide_by: date | None = None  # deadline for that decision
    cap: float | None = None  # walk-away price for the whole trip, positioning included
    purchased: bool = False  # bought: stop recommending and alerting


@dataclass(frozen=True)
class PlaybookSettings:
    good: float = 5500  # [round_trip target, good]: buy at the recent floor, else wait a few days
    ok: float = 6000  # (good, ok]: acceptable once the cheap fares stop coming back
    carrier_lines: dict[str, float] = field(default_factory=dict)  # buy same day at or below, e.g. {"JL": 4900}
    allow: tuple[str, ...] = ("TK", "NH", "JL", "CX", "QR", "EY", "KE", "OZ", "CI", "BR", "SQ", "DL", "UA", "AA", "AC")
    checks_from: date | None = None  # start of the twice-weekly hand checks on airline sites


@dataclass(frozen=True)
class DateRange:
    start: date
    end: date
    step: int = 1

    def dates(self, today: date, every: int = 1) -> list[date]:
        """Dates after `today`; with every=k only each k-th date of the whole window,
        counted from its start, so the selection stays fixed as dates pass."""
        out, day, i = [], self.start, 0
        while day <= self.end:
            if day > today and i % every == 0:
                out.append(day)
            day += timedelta(days=self.step)
            i += 1
        return out


@dataclass(frozen=True)
class Job:
    """One search to run: a strategy, a destination and a departure date."""

    strategy: Strategy
    city: str
    depart: date  # the date this search flies (the return date for a return leg)
    ret: date | None  # round-trip tickets only
    search: Search
    positioning: Search | None
    leg: str = "out"  # "out" (one-way there), "back" (one-way home) or "rt" (round-trip ticket)
    trip_depart: date | None = None  # outbound date of the trip this leg belongs to

    @property
    def series_key(self) -> str:
        key = f"{self.strategy.key}:{self.city}"
        return key + ":back" if self.leg == "back" else key

    @property
    def origin(self) -> str:
        return self.strategy.home


@dataclass
class Watchlist:
    cabin: str
    trips: tuple[str, ...]
    return_after_days: int
    adults: int
    currency: str
    request_delay: float
    start_days: int
    end_days: int
    step_days: int
    windows: list[tuple[date, date]]
    destinations: dict[str, tuple[str, ...]]
    strategies: list[Strategy]
    model: ModelSettings
    alerts: dict[str, float] = field(default_factory=dict)  # "round_trip" / "one_way" -> price
    outbound: DateRange | None = None  # fixed travel windows; None = rolling grid
    inbound: DateRange | None = None
    round_trip_every: int = 1  # pair only every n-th window date for round trips (fewer searches)
    trip: TripSettings = field(default_factory=TripSettings)
    playbook: PlaybookSettings = field(default_factory=PlaybookSettings)
    stays: tuple[int, ...] = ()  # fixed windows: round trips (and, without a return window, return one-ways)
    #                              come back this many days after each round-trip outbound date
    past_fares: Path | None = None  # [reference] past_fares: published fares from past years

    @property
    def stay_range(self) -> tuple[int, int]:
        """Shortest and longest gap (days) between an outbound and its return."""
        return (min(self.stays), max(self.stays)) if self.stays else (1, 10**6)

    def stay_ok(self, depart, ret) -> bool:
        """Can a return on `ret` belong to a trip leaving on `depart`? With stays: a gap between
        the shortest and the longest stay (a range, so one-way lattices that step past the exact
        stays still pair); without: any later return."""
        lo, hi = self.stay_range
        return lo <= (_day(ret) - _day(depart)).days <= hi

    def home_of(self, strategy: str, route: str = "", kind: str = "out") -> str:
        """The airport a leg leaves from ("out", "rt") or comes back to ("back").

        The strategy's home, except that a strategy with several origins and no positioning
        leg is pinned down by the route's own end, so its legs never mix airports."""
        s = next((s for s in self.strategies if s.key == strategy), None)
        if s is None:
            return ""
        ends = str(route).split("-") if route else []
        if s.position_from or len(s.origin) == 1 or len(ends) < 2:
            return s.home
        return ends[-1] if kind == "back" else ends[0]

    def city_of(self, airport: str) -> str:
        """The [destinations] city an airport belongs to (the smallest destination that lists it,
        so a "japan" catch-all never hides tokyo/osaka); an unknown airport is its own city."""
        cities = [(len(codes), city) for city, codes in self.destinations.items() if airport in codes]
        return min(cities)[1] if cities else airport

    def return_dates(self, today: date) -> list[date]:
        """Fixed windows: the dates of the return one-ways. Every [dates] return date when that window
        is set; otherwise each round-trip outbound date plus each stay (the round trips' own returns),
        so two one-ways line up with a round trip for every stay."""
        if self.inbound is not None:
            return self.inbound.dates(today)
        if self.outbound is None or not self.stays:
            return []
        starts = self.outbound.dates(today, self.round_trip_every)
        return sorted({d + timedelta(days=n) for d in starts for n in self.stays})

    def departure_dates(self, today: date) -> list[date]:
        first = today + timedelta(days=self.start_days)
        last = today + timedelta(days=self.end_days)
        dates = set()
        offset = (first - DATE_ANCHOR).days % self.step_days
        day = first + timedelta(days=(self.step_days - offset) % self.step_days)
        while day <= last:
            dates.add(day)
            day += timedelta(days=self.step_days)
        for start, end in self.windows:
            day = max(start, today + timedelta(days=1))
            while day <= end:
                dates.add(day)
                day += timedelta(days=1)
        return sorted(dates)

    def jobs(self, today: date) -> list[Job]:
        """Every search for `today`, deduplicated, in the order they should run.

        With fixed windows ([dates] outbound, plus [dates] return or stays) outbound
        one-ways run on every outbound date and return one-ways on return_dates(), and
        round trips pair every `round_trip_every`-th outbound date with departure + each
        of `stays` (or, without stays, with every `round_trip_every`-th return date). The
        every-k dates count from the window start, so the same pairs come back each day
        as dates pass. Otherwise the rolling grid is used and the return is
        `return_after_days` after each departure.
        """
        legs = "one-way" in self.trips or "two-one-ways" in self.trips
        jobs: dict[tuple, Job] = {}

        def add(job: Job) -> None:
            jobs.setdefault((job.series_key, job.depart, job.ret), job)

        places = [(s, c, a) for s in self.strategies for c, a in self.destinations.items()]
        if self.outbound is None:
            stay = timedelta(days=self.return_after_days)
            for depart in self.departure_dates(today):
                for strategy, city, airports in places:
                    if legs:
                        add(self._job(strategy, city, airports, depart, None))
                    if "round-trip" in self.trips:
                        add(self._job(strategy, city, airports, depart, depart + stay))
                    if "two-one-ways" in self.trips:
                        add(self._return_job(strategy, city, airports, depart + stay, depart))
            return list(jobs.values())

        # Fixed windows: single legs first (always on sale), round-trip pairs last,
        # so a time budget that runs out drops pairs rather than whole directions.
        out_dates = self.outbound.dates(today)
        in_dates = self.return_dates(today)
        if legs:
            for depart in out_dates:
                for strategy, city, airports in places:
                    add(self._job(strategy, city, airports, depart, None))
        if "two-one-ways" in self.trips:
            for day in in_dates:
                for strategy, city, airports in places:
                    add(self._return_job(strategy, city, airports, day, None))
        if "round-trip" in self.trips:
            k = self.round_trip_every
            if self.stays:
                pairs = [(d, d + timedelta(days=n)) for d in self.outbound.dates(today, k) for n in self.stays]
            else:
                pairs = [(d, r) for d in self.outbound.dates(today, k) for r in self.inbound.dates(today, k) if r > d]
            if pairs:
                # Start at a different pair each day, so if a time budget cuts the
                # run short it is not always the same pairs that go unsearched.
                start = today.toordinal() % len(pairs)
                for depart, ret in pairs[start:] + pairs[:start]:
                    for strategy, city, airports in places:
                        add(self._job(strategy, city, airports, depart, ret))
        return list(jobs.values())

    def _job(self, strategy: Strategy, city: str, airports, depart: date, ret: date | None) -> Job:
        slices = [
            Slice(depart, strategy.origin, airports, strategy.airlines, strategy.connecting),
        ]
        if ret is not None:
            slices.append(Slice(ret, airports, strategy.origin, strategy.airlines, strategy.connecting))
        common = dict(trip="round-trip" if ret else "one-way", adults=self.adults, currency=self.currency)
        search = Search(tuple(slices), cabin=self.cabin, **common)
        positioning = None
        if strategy.position_from:
            pos = [Slice(depart - timedelta(days=strategy.position_days_before), strategy.position_from, strategy.origin)]
            if ret is not None:
                pos.append(Slice(ret, strategy.origin, strategy.position_from))
            positioning = Search(tuple(pos), cabin="economy", **common)
        return Job(strategy, city, depart, ret, search, positioning, leg="rt" if ret else "out", trip_depart=depart)

    def _return_job(self, strategy: Strategy, city: str, airports, day: date, trip_depart: date | None) -> Job:
        common = dict(trip="one-way", adults=self.adults, currency=self.currency)
        search = Search((Slice(day, airports, strategy.origin, strategy.airlines, strategy.connecting),), cabin=self.cabin, **common)
        positioning = None
        if strategy.position_from:
            # Home from the gateway on the day you land there.
            positioning = Search((Slice(day, strategy.origin, strategy.position_from),), cabin="economy", **common)
        return Job(strategy, city, day, None, search, positioning, leg="back", trip_depart=trip_depart)


def _day(value) -> date:
    return value if isinstance(value, date) else date.fromisoformat(str(value)[:10])


def _codes(value) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        value = [value]
    return tuple(str(v).strip().upper() for v in value)


def load(path: str | Path) -> Watchlist:
    with open(path, "rb") as fh:
        raw = tomllib.load(fh)
    search = raw.get("search", {})
    dates = raw.get("dates", {})
    windows = [
        (date.fromisoformat(str(w["from"])), date.fromisoformat(str(w["to"])))
        for w in dates.get("windows", [])
    ]
    destinations = {city: _codes(codes) for city, codes in raw.get("destinations", {}).items()}
    if not destinations:
        raise ValueError("watchlist needs at least one [destinations] entry")
    strategies = []
    for s in raw.get("strategy", []):
        strategies.append(
            Strategy(
                key=s["key"],
                name=s.get("name", s["key"]),
                origin=_codes(s["origin"]),
                airlines=_codes(s.get("airlines")),
                connecting=_codes(s.get("connecting")),
                via=_codes(s.get("via")),
                position_from=_codes(s.get("position_from")),
                position_days_before=int(s.get("position_days_before", 1)),
                short=str(s.get("short", "")),
            )
        )
    if not strategies:
        raise ValueError("watchlist needs at least one [[strategy]]")
    keys = [s.key for s in strategies]
    if len(set(keys)) != len(keys):
        raise ValueError(f"duplicate strategy keys in {keys}")
    if any(":" in k for k in keys):
        raise ValueError(f"strategy keys must not contain ':' (it separates strategy and city), got {keys}")
    trips = search.get("trip", "one-way")
    trips = tuple([trips] if isinstance(trips, str) else trips)
    for trip in trips:
        if trip not in TRIP_MODES:
            raise ValueError(f"trip must be one of {TRIP_MODES}, got {trip!r}")
    outbound, inbound = _range(dates.get("outbound")), _range(dates.get("return"))
    stays = _stays(dates.get("stays"))
    if stays and not outbound:
        raise ValueError("[dates] stays needs [dates] outbound")
    # With stays, round trips return after each stay and return one-ways fly on those same dates.
    needs_return = not stays and ("two-one-ways" in trips or "round-trip" in trips)
    if outbound and needs_return and not inbound:
        raise ValueError("[dates] outbound is set, so round trips and two one-ways need [dates] return (or [dates] stays)")
    if inbound and not outbound:
        raise ValueError("[dates] return only works together with [dates] outbound")
    alerts = {k: float(v) for k, v in raw.get("alerts", {}).items()}
    unknown = set(alerts) - ALERT_KINDS
    if unknown:
        raise ValueError(f"unknown [alerts] keys {sorted(unknown)}; use {sorted(ALERT_KINDS)}")
    step = int(dates.get("step_days", 7))
    if step < 1:
        raise ValueError("step_days must be >= 1")
    return Watchlist(
        cabin=search.get("cabin", "business"),
        trips=trips,
        return_after_days=int(search.get("return_after_days", 30)),
        adults=int(search.get("adults", 1)),
        currency=search.get("currency", "USD"),
        request_delay=float(search.get("request_delay_seconds", 1.0)),
        start_days=int(dates.get("start_days", 7)),
        end_days=int(dates.get("end_days", 240)),
        step_days=step,
        windows=windows,
        destinations=destinations,
        strategies=strategies,
        model=ModelSettings(**{k: v for k, v in raw.get("model", {}).items() if k in ModelSettings.__dataclass_fields__}),
        alerts=alerts,
        outbound=outbound,
        inbound=inbound,
        round_trip_every=max(1, int(dates.get("round_trip_every", 1))),
        trip=_trip(raw.get("trip", {})),
        playbook=_playbook(raw.get("playbook", {}), alerts.get("round_trip")),
        stays=stays,
        past_fares=_past_fares(raw.get("reference", {})),
    )


def _stays(value) -> tuple[int, ...]:
    if value is None:
        return ()
    values = value if isinstance(value, list) else [value]
    if not values or any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in values):
        raise ValueError(f"[dates] stays must be a list of whole days >= 1, got {value!r}")
    return tuple(sorted(set(values)))


def _past_fares(raw: dict) -> Path | None:
    unknown = set(raw) - {"past_fares"}
    if unknown:
        raise ValueError(f"unknown [reference] keys {sorted(unknown)}")
    # Relative to the working directory, like --data and --reports; "" turns the reference off.
    value = raw.get("past_fares", DEFAULT_PAST_FARES)
    return Path(str(value)) if value else None


def _date_or_none(value) -> date | None:
    return date.fromisoformat(str(value)) if value else None


def _trip(raw: dict) -> TripSettings:
    unknown = set(raw) - set(TripSettings.__dataclass_fields__)
    if unknown:
        raise ValueError(f"unknown [trip] keys {sorted(unknown)}")
    cap = float(raw.get("cap") or 0)
    return TripSettings(
        committed=_flag(raw, "committed"),
        decide_by=_date_or_none(raw.get("decide_by")),
        cap=cap or None,
        purchased=_flag(raw, "purchased"),
    )


def _flag(raw: dict, key: str) -> bool:
    value = raw.get(key, False)
    if not isinstance(value, bool):
        raise ValueError(f"[trip] {key} must be true or false (without quotes), got {value!r}")
    return value


def _playbook(raw: dict, target: float | None) -> PlaybookSettings:
    unknown = set(raw) - set(PlaybookSettings.__dataclass_fields__)
    if unknown:
        raise ValueError(f"unknown [playbook] keys {sorted(unknown)}")
    defaults = PlaybookSettings()
    # Unset lines follow a higher target instead of failing the whole watchlist.
    good = float(raw["good"]) if "good" in raw else max(defaults.good, target or 0)
    ok = float(raw["ok"]) if "ok" in raw else max(defaults.ok, good)
    if good > ok:
        raise ValueError(f"[playbook] needs good <= ok, got {good}, {ok}")
    if target is not None and target > good:
        raise ValueError(f"[playbook] needs [alerts] round_trip <= good, got {target}, {good}")
    return PlaybookSettings(
        good=good,
        ok=ok,
        carrier_lines={str(k).upper(): float(v) for k, v in raw.get("carrier_lines", defaults.carrier_lines).items()},
        allow=_codes(raw["allow"]) if "allow" in raw else defaults.allow,
        checks_from=_date_or_none(raw.get("checks_from")),
    )


def _range(raw) -> DateRange | None:
    if not raw:
        return None
    start, end = date.fromisoformat(str(raw["from"])), date.fromisoformat(str(raw["to"]))
    if end < start:
        raise ValueError(f"date range ends before it starts: {raw}")
    step = int(raw.get("step_days", 1))
    if step < 1:
        raise ValueError(f"step_days must be >= 1 in {raw}")
    return DateRange(start, end, step)
