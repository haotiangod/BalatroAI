"""Offline root-only branching. No policy or environment mutation, no action overrides."""
from collections import Counter
import math
import random

import numpy as np


def roots(uncertainties, rng: random.Random, cap=16):
    """Rank public decision IDs by policy uncertainty, reserving 1/4 for audit.
    Provide one score per eligible decision, independent of future outcomes.
    """
    if not 1 <= cap <= 16 or not all(math.isfinite(x) for x in uncertainties.values()):
        raise ValueError("bad root budget or uncertainty")
    pool = list(uncertainties)
    rng.shuffle(pool)
    pool.sort(key=uncertainties.get, reverse=True)
    if len(pool) <= cap:
        return pool
    n = cap - math.ceil(cap/4)
    # Keep the audit tranche even if the time window closes early.
    return rng.sample(pool[n:], cap - n) + pool[:n]


def proposals(actions, logp, rng: random.Random, k=3):
    """Indices into a public, legal proposal pool. Slot 0 is always the sampled action.
    A swap is unordered. Joker moves and Death targets are directed.
    """
    if k not in (2, 3) or not len(actions) or len(actions) != len(logp):
        raise ValueError("need an anchor, scores and a cap of two or three")
    groups = {}
    for i, raw in enumerate(actions):
        a = tuple(raw)
        if not a or a[0] < 0 or not math.isfinite(logp[i]):
            raise ValueError("invalid proposal")
        key = (16, *sorted(a[1:])) if a[0] == 16 else a
        groups.setdefault(key, []).append(i)
    rest = list(groups.values())[1:]
    if not rest:
        return (0,)
    rng.shuffle(rest)
    # Sum probability mass of equivalent directed swaps.
    top = max(rest, key=lambda ids: np.logaddexp.reduce([logp[i] for i in ids]))
    out = [0, top[0]]
    rest.remove(top)
    if rest and k == 3:
        out.append(rng.choice(rest)[0])
    return tuple(out)


def reserve_exit(action_types, top):
    """Offline third slot. Keep the policy action and its top challenger.

    Return a list of equally likely triples for exact integration. If leaving
    is unavailable or already present, use the ordinary exploration slot.
    """
    if len(top) != 2 or top[0] != 0 or not 0 < top[1] < len(action_types):
        raise ValueError("expected the anchor and one distinct legal challenger")
    rest = [i for i in range(len(action_types)) if i not in top]
    if 15 not in (action_types[0],action_types[top[1]]):
        rest = [i for i in rest if action_types[i] == 15] or rest
    return [(*top,i) for i in rest] or [tuple(top)]


class SearchBudget:
    """Account for a separate comparison job. Call end_episode on lane reuse.
    2 steps * 4 shared worlds * 2 or 3 actions. No recursive calls.
    """
    def __init__(self):
        self.episodes = Counter()
        self.pending = None
        self.begin_update(0.)

    def begin_update(self, base_seconds):
        if self.pending is not None or not math.isfinite(base_seconds) or base_seconds < 0:
            raise ValueError("invalid time window")
        self.limit = .05 * base_seconds
        self.seconds = 0.
        self.max_steps = self.overruns = self.skips = self.triggers = self.candidates = 0

    def end_episode(self, lane):
        self.episodes.pop(lane, None)

    def reserve(self, lane, k, estimate):
        if self.pending is not None or k not in (2,3) or not math.isfinite(estimate) or estimate <= 0:
            raise ValueError("invalid or concurrent job")
        if self.episodes[lane] >= 16 or self.seconds + estimate > self.limit or self.triggers >= 16:
            self.skips += 1
            return False
        self.max_steps = k * 4 * 2
        self.pending = lane
        self.episodes[lane] += 1
        self.triggers += 1
        self.candidates += k
        return True

    def finish(self, elapsed):
        if self.pending is None or not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("invalid job time")
        self.pending = None
        self.seconds += elapsed
        self.overruns += int(self.seconds > self.limit)
        return self.seconds <= self.limit


def race_weights(screen, combined):
    """Offline expectation over tie breaks, without access to held-out outcomes.

    Column zero always advances. Only one challenger gets the second round.
    combined contains archived scores for all possible finalists; each comparison
    uses only the anchor and the particular finalist under consideration.
    """
    a, b = np.asarray(screen), np.asarray(combined)
    if (a.ndim != 2 or a.shape != b.shape or not 2 <= a.shape[1] <= 3
            or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("need aligned rounds for the anchor and 1-2 challengers")
    finalist = a[:, 1:] == a[:, 1:].max(axis=1, keepdims=True)
    weights = np.zeros_like(b, dtype=float)
    weights[:, 1:] = (finalist & (b[:, 1:] > b[:, :1])) / finalist.sum(1, keepdims=True)
    weights[:, 0] = 1 - weights[:, 1:].sum(1)
    return weights


def paired_gain(scores, selected):
    """Pick on the first half only, report held-out gain over action zero and switch rate.
    Keep the anchor on ties. Average over tied challengers, avoiding slot-order effects.
    """
    x = np.asarray(scores)[list(selected)]
    if selected[0] != 0 or x.ndim != 2 or x.shape[1] < 4 or x.shape[1] % 2 or not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("incomplete paired outcomes")
    early, late = np.split(x, 2, axis=1)
    quality = early.mean(1)
    best = quality == quality.max()
    if best[0]:
        return 0., 0.
    return float(late[best].mean() - late[0].mean()), 1.
