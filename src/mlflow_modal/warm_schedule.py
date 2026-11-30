"""Cron parsing, validation and window matching for the ``warm_schedule`` config.

The supported cron subset is the one both ``modal.Cron`` and the matcher below agree on:
five fields with ``*``, numbers, lists, ranges and steps. Names, macros and a day of month
restricted together with a day of week (which cron combines with OR) are rejected.
"""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

_FIELDS = (
    ("minute", 0, 59),
    ("hour", 0, 23),
    ("day of month", 1, 31),
    ("month", 1, 12),
    ("day of week", 0, 6),
)
_ITEM_PATTERN = re.compile(r"^(?:\*|(\d+)(?:-(\d+))?)(?:/(\d+))?$")
_SCHEDULE_KEYS = {"start", "end", "timezone"}
# A Feb 29 expression can go eight years without firing (e.g. 2096 -> 2104)
_LOOKBACK_DAYS = 366 * 8


@dataclass(frozen=True)
class CronSpec:
    """A parsed five-field cron expression, one set of allowed values per field."""

    minutes: frozenset[int]
    hours: frozenset[int]
    days: frozenset[int]
    months: frozenset[int]
    weekdays: frozenset[int]

    def matches_date(self, day: date) -> bool:
        # cron counts Sunday as 0, Python's isoweekday counts it as 7
        return day.month in self.months and day.day in self.days and day.isoweekday() % 7 in self.weekdays


def _parse_field(text: str, name: str, low: int, high: int) -> frozenset[int]:
    values: set[int] = set()
    for item in text.split(","):
        match = _ITEM_PATTERN.match(item)
        if not match:
            raise ValueError(f"invalid {name} field '{text}': use only numbers, '*', '-', ',' and '/'")
        first, last, step = match.groups()
        if item.startswith("*"):
            start, end = low, high
        elif last is None:
            if step is not None:
                raise ValueError(f"invalid {name} field '{text}': a step needs '*' or a range, like '*/{step}'")
            start = end = int(first)
        else:
            start, end = int(first), int(last)
        if not (low <= start <= high and low <= end <= high):
            raise ValueError(f"invalid {name} field '{text}': values must be between {low} and {high}")
        if start > end:
            raise ValueError(f"invalid {name} field '{text}': range start is after range end")
        if step is not None and int(step) == 0:
            raise ValueError(f"invalid {name} field '{text}': step must be greater than 0")
        values.update(range(start, end + 1, int(step) if step else 1))
    return frozenset(values)


def parse_cron(expr: str) -> CronSpec:
    """Parse a five-field cron expression, raising ValueError for anything outside the supported subset."""
    if not isinstance(expr, str):
        raise ValueError(f"cron expression must be a string, got {type(expr).__name__}")
    fields = expr.split()
    if len(fields) != 5:
        raise ValueError(f"cron expression '{expr}' must have 5 fields (minute hour day month weekday)")
    if fields[2] != "*" and fields[4] != "*":
        raise ValueError(
            f"cron expression '{expr}' restricts both day of month and day of week; restrict only one of them"
        )
    minutes, hours, days, months, weekdays = (
        _parse_field(text, name, low, high) for text, (name, low, high) in zip(fields, _FIELDS, strict=True)
    )
    if not any(day <= calendar.monthrange(2000, month)[1] for month in months for day in days):
        raise ValueError(f"cron expression '{expr}' never fires: no month has the requested day")
    return CronSpec(minutes, hours, days, months, weekdays)


def validate_warm_schedule(schedule: Any, min_containers: int | None) -> dict[str, str]:
    """Validate a ``warm_schedule`` config value and return it normalized, raising ValueError on errors."""
    if not isinstance(schedule, dict):
        raise ValueError(f"must be a dict with 'start', 'end' and optional 'timezone', got {type(schedule).__name__}")
    unknown = set(schedule) - _SCHEDULE_KEYS
    if unknown:
        raise ValueError(f"unknown keys {sorted(unknown)}; allowed keys are {sorted(_SCHEDULE_KEYS)}")
    missing = {"start", "end"} - set(schedule)
    if missing:
        raise ValueError(f"missing required keys {sorted(missing)}")

    start, end = parse_cron(schedule["start"]), parse_cron(schedule["end"])
    if start == end:
        raise ValueError("'start' and 'end' fire at the same times, so the window would always be empty")

    timezone = schedule.get("timezone", "UTC")
    if not isinstance(timezone, str):
        raise ValueError(f"'timezone' must be a string, got {type(timezone).__name__}")
    try:
        ZoneInfo(timezone)
    except (ZoneInfoNotFoundError, ValueError):
        raise ValueError(f"unknown timezone '{timezone}'; use an IANA name like 'America/Sao_Paulo'") from None

    if min_containers is None or min_containers < 1:
        raise ValueError("'min_containers' must be at least 1 when 'warm_schedule' is set")

    return {
        "start": " ".join(schedule["start"].split()),
        "end": " ".join(schedule["end"].split()),
        "timezone": timezone,
    }


def last_fire(spec: CronSpec, now: datetime) -> datetime | None:
    """Return the latest wall-clock minute at or before ``now`` that ``spec`` fires on, or None if none is found.

    Days that fail the date fields are skipped whole, so the search costs one step per day plus one per matching
    hour and minute on the first matching day.
    """
    current = now.replace(second=0, microsecond=0)
    hours = sorted(spec.hours, reverse=True)
    minutes = sorted(spec.minutes, reverse=True)
    day = current.date()
    for offset in range(_LOOKBACK_DAYS):
        if spec.matches_date(day):
            for hour in hours:
                if offset == 0 and hour > current.hour:
                    continue
                for minute in minutes:
                    if offset == 0 and hour == current.hour and minute > current.minute:
                        continue
                    return current.replace(year=day.year, month=day.month, day=day.day, hour=hour, minute=minute)
        day -= timedelta(days=1)
    return None


def in_warm_window(schedule: dict[str, str], now: datetime | None = None) -> bool:
    """Return whether ``start`` fired more recently than ``end`` at ``now`` (default: the current time)."""
    zone = ZoneInfo(schedule.get("timezone", "UTC"))
    local_now = now.astimezone(zone) if now is not None else datetime.now(zone)
    last_start = last_fire(parse_cron(schedule["start"]), local_now)
    last_end = last_fire(parse_cron(schedule["end"]), local_now)
    return last_start is not None and (last_end is None or last_start > last_end)
