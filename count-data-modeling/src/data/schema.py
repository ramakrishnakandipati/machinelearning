"""Column contracts for the three hospitality count use cases."""
from __future__ import annotations

from dataclasses import dataclass

LEAD_BUCKETS: dict[str, int] = {"0-7": 7, "8-30": 30, "31-90": 90, "90+": 180}
DAYS_TO_ARRIVAL: tuple[int, ...] = (0, 1, 3, 7, 14, 30)
SEGMENTS: tuple[str, ...] = ("transient", "corporate", "group")
MEAL_PERIODS: tuple[str, ...] = ("breakfast", "lunch", "dinner")


@dataclass(frozen=True)
class UseCase:
    """Names of the key columns of one use case."""

    name: str
    label: str
    date_col: str
    entity_col: str
    segment_col: str
    series_cols: tuple[str, ...]
    exposure_col: str
    target_col: str

    @property
    def categorical_cols(self) -> tuple[str, str]:
        """Categorical model inputs."""
        return (self.entity_col, self.segment_col)


USE_CASES: dict[str, UseCase] = {
    "room_bookings": UseCase(
        "room_bookings", "Daily Room Bookings (Pickup)", "stay_date", "property_id", "market_segment",
        ("property_id", "market_segment", "days_to_arrival"), "available_rooms", "bookings",
    ),
    "walkin_covers": UseCase(
        "walkin_covers", "Walk-In Restaurant Covers", "service_date", "outlet_id", "meal_period",
        ("outlet_id", "meal_period"), "seat_turn_capacity", "covers",
    ),
    "group_cancellations": UseCase(
        "group_cancellations", "Group Cancellations", "stay_date", "property_id", "lead_time_bucket",
        ("property_id", "lead_time_bucket"), "rooms_on_books", "cancellations",
    ),
}
