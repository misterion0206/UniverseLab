"""Second version of directed influence. lab/transfer.py stays as it was scored, and its tracking is unchanged.

Two things were wrong. Time shifts were drawn with repeats from a short list, so p = 0.01 was not a
one percent test. And a density that changes for all cells at once passed for influence. Here every
distinct shift is used once, and the value must also exceed surrogates that keep the density of
every cell and of every step.
"""
import numpy as np

from .descriptors import raw
from .descriptors2 import surrogates
from .transfer import information

STEPS = 208       # Enough for 99 distinct shifts of at least a quarter of the record.
DRAWS = 99


def influence(states, offset, lag=1, given=None, seed=0):
    """Influence on every cell of the cell `offset` away, `lag` steps earlier, pooled over the grid.

    given: (offset, lag) of a suspected common driver. An unseen driver still looks like influence.
    """
    a = raw(states)
    deep = max([1, lag] + ([given[1]] if given else []))
    if len(a) - deep < STEPS - 8 or min(lag, deep) < 1:
        raise ValueError(f"At least {STEPS} states are needed")

    def value(x, turn=0):
        def past(where, back):
            return np.roll(x, where, (1, 2))[deep - back:len(x) - back]
        return information(x[deep:], np.roll(past(offset, lag), turn, 0), past((0, 0), 1),
                           past(*given) if given else None)
    n = len(a) - deep
    turns = np.random.default_rng(seed).permutation(np.arange(n // 4, n - n // 4))[:DRAWS]
    mine = value(a)
    nulls = dict(moved_in_time=[value(a, int(k)) for k in turns],
                 same_densities=[value(s) for s in surrogates(a, np.random.default_rng(seed), DRAWS)])
    return dict(bits=mine, excess=mine - max(float(np.mean(v)) for v in nulls.values()),
                p=max(float((1 + np.sum(np.array(v) >= mine)) / (len(v) + 1)) for v in nulls.values()),
                nulls={k: float(np.mean(v)) for k, v in nulls.items()})
