from dataclasses import dataclass


@dataclass(frozen=True)
class MovementStepSpec:
    step_time_s: int
    output_hw: tuple[int, int] = (101, 101)
    step_multiplier: float = 2.0
    step_q: float = 0.95
    max_step_q: float = 0.99
    gap_q: float = 0.999


MOVEMENT_TIMESCALES = {
    "1h": MovementStepSpec(3_600),
    "12h": MovementStepSpec(43_200),
    "1d": MovementStepSpec(86_400),
    "7d": MovementStepSpec(604_800),
}


def resolve_movement_timescale(key):
    try:
        return MOVEMENT_TIMESCALES[str(key)]
    except KeyError as exc:
        raise KeyError(f"Unknown timescale: {key!r}") from exc
