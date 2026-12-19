"""CPU features for the public unordered deck inventory emitted by walter_draw.rs.

Every card row is [rank, suit, enhancement, edition, seal, perma_bonus, count].
Rank 0 denotes a Stone with no visible rank. Suits are printed suits, not game
effects (a Wild is counted once). Nothing here chooses an action or target.
The uniform without-replacement estimate describes possible unseen deck orders.
"""

from functools import lru_cache
from math import comb

import numpy as np
import torch

SUITS = ("hearts", "diamonds", "clubs", "spades")
ENHANCEMENTS = ("base", "bonus", "mult", "wild", "glass", "steel", "stone", "gold", "lucky")
EDITIONS = ("base", "foil", "holo", "polychrome", "negative")
SEALS = ("none", "gold", "red", "blue", "purple")
GROUPS = tuple(range(2, 15)) + SUITS + ENHANCEMENTS[1:] + EDITIONS[1:4] + SEALS[1:]
DIM = 8 + 3 * len(GROUPS)
JOINT_DIM = 46


@lru_cache(maxsize=512)
def _hit(total, n):
    """Table indexed by the number of matching cards. Computed once per pile size and draw size."""
    counts = np.arange(total + 1, dtype=np.float64)
    miss = np.ones_like(counts)
    for i in range(n):
        miss *= np.maximum(total - counts - i, 0) / (total - i)
    return 1 - miss


def query(info, k, *, rank=None, suit=None, enhancement=None, edition=None, seal=None, perma_bonus=None):
    """Query an intersection of public attributes. Names use the lowercase constants above.

    Returns the full hypergeometric distribution with pmf[x] = P(exactly x).
    Unknown information and unavailable discard counts are distinct from zero hits.
    """
    if type(k) is not int or not 1 <= k <= 5:
        raise ValueError("discard count must be an integer from 1 to 5")
    if info["why"] is not None:
        return {"why": info["why"]}
    n = info["n"][k - 1]
    if n is None:
        return {"why": "unavailable"}
    criteria = (rank, *(None if v is None else names.index(v) for names, v in (
        (SUITS, suit), (ENHANCEMENTS, enhancement), (EDITIONS, edition), (SEALS, seal))), perma_bonus)
    if rank is not None and rank not in (0, *range(2, 15)):
        raise ValueError("rank is 2..14, or 0 for an unranked Stone")
    total = info["total"]
    matches = sum(row[-1] for row in info["cards"]
                  if all(a is None or a == b for a, b in zip(criteria, row)))
    den = comb(total, n)
    pmf = [comb(matches, x) * comb(total - matches, n - x) / den for x in range(n + 1)]
    return dict(why=None, total=total, matches=matches, n=n, hit=sum(pmf[1:]),
                expected=n * matches / total if total else 0., pmf=pmf)


def encode(infos):
    """Return (marginals [N,5,104], joint [N,M,46]) as float32 CPU tensors.

    Marginal prefix: inventory known, k legal, k/5, n/8, total/52, Serpent,
    fraction Negative, mean perma_bonus. Then GROUPS shares, hit probabilities,
    expected counts. All-zero inventory signals unavailable, including hidden cards.
    Joint row: present, 13 ranks, 4 suits, 8 enhancements, 4 editions, 4 seals,
    perma_bonus, multiplicity, hit probabilities k=1..5, expected counts k=1..5.
    """
    size = len(infos)
    rows = [i for i, item in enumerate(infos) if item["why"] is None]
    width = max(1, max((len(infos[i]["cards"]) for i in rows), default=0))
    marginal = np.zeros((size, 5, DIM), np.float32)
    joint = np.zeros((size, width, JOINT_DIM), np.float32)
    if not rows:
        return torch.from_numpy(marginal), torch.from_numpy(joint)
    known = [infos[i] for i in rows]
    if any(type(r["total"]) is not int or type(r["serpent"]) is not bool
           or any(v is not None and (type(v) is not int or v < 0) for v in r["n"])
           for r in known):
        raise ValueError("invalid public counts")
    totals = np.array([r["total"] for r in known], dtype=np.int64)
    draws = np.array([[v if v is not None else -1 for v in r["n"]] for r in known], dtype=np.int64)
    if draws.shape != (len(rows), 5) or (draws > totals[:, None]).any() or (totals < 0).any():
        raise ValueError("invalid refill counts")
    lengths = np.array([len(r["cards"]) for r in known])
    cards = np.asarray([c for r in known for c in r["cards"]], dtype=np.float64).reshape(-1, 7)
    lane = np.repeat(np.arange(len(rows)), lengths)
    slot = np.arange(len(lane)) - np.repeat(lengths.cumsum() - lengths, lengths)
    categories = cards[:, (0, 1, 2, 3, 4, 6)]
    if not np.isfinite(cards).all() or (categories != np.floor(categories)).any():
        raise ValueError("invalid public card fields")
    rank, suit, enh, ed, seal, count = categories.astype(np.int64).T
    if (count <= 0).any() or not np.array_equal(np.bincount(lane, count, minlength=len(rows)), totals):
        raise ValueError("inconsistent public multiplicities")
    if ((rank < 0) | (rank > 14) | (rank == 1) | ((rank == 0) != (enh == 6))
            | (suit < 0) | (suit > 3) | (enh < 0) | (enh > 8)
            | (ed < 0) | (ed > 4) | (seal < 0) | (seal > 4)).any():
        raise ValueError("invalid public card")
    # Use disjoint columns 1..33 for the five one-hot families. Column 0 is
    # overwritten by the presence bit after scattering absent categories there.
    hot = np.stack((np.maximum(rank - 1, 0), 14 + suit, (17 + enh) * (enh > 0),
                    (25 + ed) * (ed > 0), (29 + seal) * (seal > 0)), axis=1)
    batch = np.asarray(rows)[lane]
    joint[batch[:, None], slot[:, None], hot] = 1.
    joint[batch, slot, 0] = 1.
    joint[batch, slot, 34:36] = cards[:, 5:7]
    # Count printed attributes once per physical copy, not once per card row.
    sums = np.bincount((lane[:, None] * 34 + hot).ravel(), np.repeat(count, 5),
                       minlength=34 * len(rows)).reshape(-1, 34)
    groups = np.concatenate((sums[:, 1:29], sums[:, 30:34]), axis=1).astype(np.int64)
    divisor = np.maximum(totals, 1)
    shares = groups / divisor[:, None]
    marginal[rows, :, 0] = 1.
    marginal[rows, :, 1] = draws >= 0
    marginal[rows, :, 2] = np.arange(1, 6) / 5
    draws = np.maximum(draws, 0)
    marginal[rows, :, 3] = draws / 8
    marginal[rows, :, 4] = totals[:, None] / 52
    marginal[rows, :, 5] = np.asarray([r["serpent"] for r in known])[:, None]
    marginal[rows, :, 6] = (sums[:, 29] / divisor)[:, None]
    bonus = np.bincount(lane, cards[:, 5] * count, minlength=len(rows))
    marginal[rows, :, 7] = (bonus / divisor)[:, None]
    marginal[rows, :, 8:40] = shares[:, None, :]
    marginal[rows, :, 72:104] = shares[:, None, :] * draws[:, :, None]
    joint[batch, slot, 41:46] = (count / divisor[lane])[:, None] * draws[lane]
    offset = 0
    for i, row in enumerate(rows):
        stop = offset + lengths[i]
        hits = np.stack([_hit(int(totals[i]), int(n)) for n in draws[i]])
        marginal[row, :, 40:72] = hits[:, groups[i]]
        joint[row, :lengths[i], 36:41] = hits[:, count[offset:stop]].T
        offset = stop
    return torch.from_numpy(marginal), torch.from_numpy(joint)


def features(infos):
    return encode(infos)[0]


def joint_features(infos):
    return encode(infos)[1]
