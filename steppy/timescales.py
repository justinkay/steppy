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
