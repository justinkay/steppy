import math
from dataclasses import dataclass


@dataclass(frozen=True)
class MovementStepSpec:
    step_time_s: int
    output_hw: tuple[int, int] = (101, 101)
    step_multiplier: float = 2.0
    step_q: float = 0.95
    max_step_q: float = 0.99
    gap_q: float = 0.999


MOVEMENT_TIMESCALES = ("1h", "12h", "1d", "7d")
UNIT_SECONDS = {"h": 3_600, "d": 86_400}
CONTINUOUS_HORIZON_MIN_HOURS = 1.0 / 3.0
CONTINUOUS_HORIZON_MAX_HOURS = 168.0
CONTINUOUS_HORIZON_POWER = 1.0405
CONTINUOUS_SUPPORT_ANCHOR_COUNT = 17


def parse_movement_timescale(key):
    key = str(key)
    if (
        len(key) < 2
        or key[-1] not in UNIT_SECONDS
        or not key[:-1].isdigit()
        or int(key[:-1]) <= 0
    ):
        raise ValueError(
            f"Invalid timescale: {key!r}; expected a positive <N>h or <N>d"
        )
    return key


def resolve_movement_timescale(key):
    try:
        key = parse_movement_timescale(key)
    except ValueError as exc:
        raise KeyError(f"Unknown timescale: {key!r}") from exc
    return MovementStepSpec(int(key[:-1]) * UNIT_SECONDS[key[-1]])


def timescale_hours(key):
    return resolve_movement_timescale(key).step_time_s / UNIT_SECONDS["h"]


def continuous_sequence_length(horizon_hours):
    return math.floor(104 * float(horizon_hours) ** -0.575 + 0.5)


def power_law_horizon(
    unit_sample,
    minimum=CONTINUOUS_HORIZON_MIN_HOURS,
    maximum=CONTINUOUS_HORIZON_MAX_HOURS,
    power=CONTINUOUS_HORIZON_POWER,
):
    minimum = float(minimum)
    maximum = float(maximum)
    exponent = 1.0 - float(power)
    if exponent == 0.0:
        return minimum * (maximum / minimum) ** float(unit_sample)
    return (
        minimum**exponent
        + float(unit_sample) * (maximum**exponent - minimum**exponent)
    ) ** (1.0 / exponent)


def continuous_support_horizons(
    minimum=CONTINUOUS_HORIZON_MIN_HOURS,
    maximum=CONTINUOUS_HORIZON_MAX_HOURS,
    count=CONTINUOUS_SUPPORT_ANCHOR_COUNT,
):
    minimum = float(minimum)
    maximum = float(maximum)
    count = int(count)
    if minimum <= 0.0 or maximum <= minimum:
        raise ValueError("continuous horizons require 0 < minimum < maximum")
    if count < 2:
        raise ValueError("continuous support requires at least two anchors")

    ratio = (maximum / minimum) ** (1.0 / (count - 1))
    anchors = [minimum * ratio**index for index in range(count)]
    anchors[0] = minimum
    anchors[-1] = maximum
    return tuple(sorted(set(anchors + [1.0, 12.0, 24.0, 168.0])))
