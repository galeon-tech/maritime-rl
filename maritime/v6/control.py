"""Joint categorical commands, including exact per-contact holding duties."""
from math import radians
import numpy as np
from ..core import wrap, bearing

OFFSETS = (-180, -90, -60, -45, -30, -15, -5, -2, 0, 2, 5, 15, 30, 45, 60, 90)
SPEEDS = (0., .75, 1.5, 2.25, 3.)
GRID_SIZE = len(OFFSETS) * (len(SPEEDS) + 1)
HOLD_START = GRID_SIZE
GOAL_ACTION = HOLD_START + 8
ACTION_COUNT = GOAL_ACTION + 1


def command(action, own, encounters, goal):
    value = np.asarray(action)
    if value.shape != () or not np.isfinite(value) or value != np.floor(value):
        raise ValueError('Expected one integer V6 action')
    index = int(value)
    if not 0 <= index < ACTION_COUNT:
        raise ValueError('V6 action out of range')
    if index < GRID_SIZE:
        heading, speed = divmod(index, len(SPEEDS) + 1)
        return (wrap(own.heading + radians(OFFSETS[heading])),
                own.speed if speed == len(SPEEDS) else SPEEDS[speed])
    if index == GOAL_ACTION:
        return bearing(own, goal), 3.
    duty = encounters.states.get(index - HOLD_START)
    # An absent slot means hold current motion, never an invented encounter.
    return (duty.heading, duty.speed) if duty else (own.heading, own.speed)
