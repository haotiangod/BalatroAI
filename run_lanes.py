"""Isolated lane scheduling prototype for fixed, greedy evaluation panels.

Only lane positions enter the plan. It does not implement the model, step an
environment, change action masks or route real traffic. No PPO batches.
"""
from dataclasses import dataclass


def padded_width(active, capacity, minimum=32):
    """Smallest power-of-two bucket that fits, capped by the original batch."""
    if not 0 <= active <= capacity or capacity < 1 or minimum < 1 or minimum & (minimum-1):
        raise ValueError("Invalid occupancy, capacity or minimum")
    if not active:
        return 0
    return min(capacity, max(minimum, 1 << (active-1).bit_length()))


@dataclass(frozen=True)
class LanePlan:
    capacity: int
    lanes: tuple[int, ...]
    width: int

    @classmethod
    def from_active(cls, active, minimum=32):
        """Plan a stable gather from this tick's active mask only."""
        lanes = tuple(i for i, live in enumerate(active) if live)
        return cls(len(active), lanes, padded_width(len(lanes), len(active), minimum))

    @property
    def indices(self):
        """Repeat a legal live input for padding. Never step its copy."""
        if not self.lanes:
            return ()
        return self.lanes + (self.lanes[-1],) * (self.width-len(self.lanes))

    def scatter(self, outputs):
        """Return positional results. None means that the host must skip this lane."""
        if len(outputs) != self.width:
            raise ValueError("Unexpected output batch length")
        result = [None] * self.capacity
        for i, lane in enumerate(self.lanes):
            result[lane] = outputs[i]
        return result
