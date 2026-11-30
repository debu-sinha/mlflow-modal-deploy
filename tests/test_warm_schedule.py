"""Unit tests for warm_schedule cron parsing, validation and window matching."""

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from mlflow_modal.warm_schedule import in_warm_window, last_fire, parse_cron, validate_warm_schedule

SAO_PAULO = ZoneInfo("America/Sao_Paulo")
NIGHT_WINDOW = {"start": "0 17 * * *", "end": "0 0 * * *", "timezone": "America/Sao_Paulo"}
WEEKDAY_WINDOW = {"start": "0 9 * * 1-5", "end": "0 18 * * 1-5", "timezone": "UTC"}


class TestParseCron:
    def test_numbers_and_wildcards(self) -> None:
        spec = parse_cron("30 17 * * *")
        assert spec.minutes == {30}
        assert spec.hours == {17}
        assert spec.days == set(range(1, 32))
        assert spec.months == set(range(1, 13))
        assert spec.weekdays == set(range(7))

    @pytest.mark.parametrize(
        ("field", "expected"),
        [
            ("*/15", {0, 15, 30, 45}),
            ("10-12", {10, 11, 12}),
            ("1,5,7", {1, 5, 7}),
            ("0-30/10", {0, 10, 20, 30}),
            ("5,10-12,*/30", {0, 5, 10, 11, 12, 30}),
        ],
    )
    def test_minute_field_forms(self, field: str, expected: set[int]) -> None:
        assert parse_cron(f"{field} * * * *").minutes == expected

    def test_sunday_is_zero(self) -> None:
        assert parse_cron("0 0 * * 0").weekdays == {0}

    def test_extra_whitespace_is_accepted(self) -> None:
        assert parse_cron("  0   17 * *  * ") == parse_cron("0 17 * * *")

    @pytest.mark.parametrize(
        ("expr", "message"),
        [
            ("0 17 * *", "must have 5 fields"),
            ("0 17 * * * *", "must have 5 fields"),
            ("@daily", "must have 5 fields"),
            ("0 17 * * MON", "invalid day of week field"),
            ("0 17 * JAN *", "invalid month field"),
            ("0 17 * * 7", "between 0 and 6"),
            ("60 17 * * *", "between 0 and 59"),
            ("0 24 * * *", "between 0 and 23"),
            ("0 0 0 * *", "between 1 and 31"),
            ("0 0 * 13 *", "between 1 and 12"),
            ("0 18-9 * * *", "range start is after range end"),
            ("*/0 * * * *", "step must be greater than 0"),
            ("5/10 * * * *", "a step needs"),
            ("0 0 1 * 1", "restricts both day of month and day of week"),
            ("0 0 31 2 *", "never fires"),
            ("? 0 * * *", "invalid minute field"),
            ("0 0 L * *", "invalid day of month field"),
        ],
    )
    def test_rejects_unsupported_syntax(self, expr: str, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            parse_cron(expr)

    def test_rejects_non_string(self) -> None:
        with pytest.raises(ValueError, match="must be a string"):
            parse_cron(17)  # type: ignore[arg-type]


class TestValidateWarmSchedule:
    def test_defaults_timezone_to_utc_and_normalizes_spacing(self) -> None:
        result = validate_warm_schedule({"start": "0  17 * * *", "end": "0 0 * * *"}, min_containers=1)
        assert result == {"start": "0 17 * * *", "end": "0 0 * * *", "timezone": "UTC"}

    def test_keeps_timezone(self) -> None:
        assert validate_warm_schedule(NIGHT_WINDOW, min_containers=2) == NIGHT_WINDOW

    @pytest.mark.parametrize(
        ("schedule", "min_containers", "message"),
        [
            ("0 17 * * *", 1, "must be a dict"),
            ({"start": "0 17 * * *"}, 1, r"missing required keys \['end'\]"),
            ({"start": "0 17 * * *", "end": "0 0 * * *", "tz": "UTC"}, 1, r"unknown keys \['tz'\]"),
            ({"start": "0 17 * * *", "end": "0 17 * * *"}, 1, "fire at the same times"),
            ({"start": "0 17 * * *", "end": "0 17 * * 0-6"}, 1, "fire at the same times"),
            ({"start": "0 17 * * *", "end": "0 0 * * *", "timezone": "Mars/Olympus"}, 1, "unknown timezone"),
            ({"start": "0 17 * * *", "end": "0 0 * * *", "timezone": "../etc"}, 1, "unknown timezone"),
            ({"start": "0 17 * * *", "end": "0 0 * * *", "timezone": 3}, 1, "'timezone' must be a string"),
            ({"start": "0 17 * * *", "end": "0 0 * * *"}, 0, "'min_containers' must be at least 1"),
            ({"start": "0 17 * * *", "end": "0 0 * * *"}, None, "'min_containers' must be at least 1"),
            ({"start": "0 17 * * MON", "end": "0 0 * * *"}, 1, "invalid day of week field"),
        ],
    )
    def test_rejects_invalid_schedule(self, schedule: object, min_containers: int | None, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            validate_warm_schedule(schedule, min_containers)


class TestLastFire:
    def test_same_minute_counts_as_fired(self) -> None:
        now = datetime(2026, 11, 30, 17, 0, 42, tzinfo=SAO_PAULO)
        assert last_fire(parse_cron("0 17 * * *"), now) == datetime(2026, 11, 30, 17, 0, tzinfo=SAO_PAULO)

    def test_earlier_today(self) -> None:
        now = datetime(2026, 11, 30, 19, 30, tzinfo=SAO_PAULO)
        assert last_fire(parse_cron("*/20 9-17 * * *"), now) == datetime(2026, 11, 30, 17, 40, tzinfo=SAO_PAULO)

    def test_previous_day_when_not_reached_yet(self) -> None:
        now = datetime(2026, 11, 30, 16, 59, tzinfo=SAO_PAULO)
        assert last_fire(parse_cron("0 17 * * *"), now) == datetime(2026, 11, 29, 17, 0, tzinfo=SAO_PAULO)

    def test_skips_days_failing_weekday(self) -> None:
        # 2026-11-30 is a Monday, so the last Friday is 2026-11-27
        now = datetime(2026, 11, 30, 8, 0, tzinfo=SAO_PAULO)
        assert last_fire(parse_cron("0 18 * * 5"), now) == datetime(2026, 11, 27, 18, 0, tzinfo=SAO_PAULO)

    def test_leap_day_years_back(self) -> None:
        now = datetime(2026, 11, 30, 8, 0, tzinfo=SAO_PAULO)
        assert last_fire(parse_cron("0 0 29 2 *"), now) == datetime(2024, 2, 29, 0, 0, tzinfo=SAO_PAULO)

    def test_leap_day_across_skipped_century_leap_year(self) -> None:
        now = datetime(2103, 12, 31, 23, 59, tzinfo=SAO_PAULO)
        assert last_fire(parse_cron("0 0 29 2 *"), now) == datetime(2096, 2, 29, 0, 0, tzinfo=SAO_PAULO)


class TestInWarmWindow:
    @pytest.mark.parametrize(
        ("hour", "minute", "expected"),
        [
            (16, 59, False),
            (17, 0, True),
            (19, 30, True),
            (23, 59, True),
            (0, 0, False),
            (8, 0, False),
        ],
    )
    def test_window_crossing_midnight(self, hour: int, minute: int, expected: bool) -> None:
        now = datetime(2026, 11, 30, hour, minute, tzinfo=SAO_PAULO)
        assert in_warm_window(NIGHT_WINDOW, now) is expected

    @pytest.mark.parametrize(
        ("now", "expected"),
        [
            (datetime(2026, 11, 30, 10, 0, tzinfo=ZoneInfo("UTC")), True),  # Monday inside
            (datetime(2026, 11, 30, 18, 30, tzinfo=ZoneInfo("UTC")), False),  # Monday after end
            (datetime(2026, 12, 5, 10, 0, tzinfo=ZoneInfo("UTC")), False),  # Saturday
            (datetime(2026, 12, 7, 8, 59, tzinfo=ZoneInfo("UTC")), False),  # Monday before start
        ],
    )
    def test_weekday_window(self, now: datetime, expected: bool) -> None:
        assert in_warm_window(WEEKDAY_WINDOW, now) is expected

    def test_converts_now_to_schedule_timezone(self) -> None:
        # 21:00 UTC is 18:00 in Sao Paulo (UTC-3), inside the 17:00-00:00 window
        assert in_warm_window(NIGHT_WINDOW, datetime(2026, 11, 30, 21, 0, tzinfo=ZoneInfo("UTC"))) is True
        # 04:00 UTC is 01:00 in Sao Paulo, after the window ended at midnight
        assert in_warm_window(NIGHT_WINDOW, datetime(2026, 11, 30, 4, 0, tzinfo=ZoneInfo("UTC"))) is False

    def test_uses_wall_clock_across_dst_change(self) -> None:
        # New York moves clocks forward on 2026-03-08; the window still follows local times
        schedule = {"start": "0 9 * * *", "end": "0 17 * * *", "timezone": "America/New_York"}
        assert in_warm_window(schedule, datetime(2026, 3, 8, 14, 0, tzinfo=ZoneInfo("UTC"))) is True
        assert in_warm_window(schedule, datetime(2026, 3, 8, 12, 30, tzinfo=ZoneInfo("UTC"))) is False

    def test_defaults_to_current_time(self) -> None:
        always = {"start": "* * * * *", "end": "0 0 1 1 *", "timezone": "UTC"}
        never = {"start": "0 0 1 1 *", "end": "* * * * *", "timezone": "UTC"}
        assert in_warm_window(never) is False
        # Only false at 00:00 on January 1, when both fire in the same minute
        now = datetime.now(ZoneInfo("UTC"))
        assert in_warm_window(always) is not (now.month == 1 and now.day == 1 and now.hour == 0 and now.minute == 0)
