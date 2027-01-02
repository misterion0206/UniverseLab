"""Persistent pieces and directed influence in raw binary states.

Influence is the information one cell's state adds about another cell's next state, beyond what that
cell already holds. It is not a cause by itself: a hidden common driver produces it too. Passing the
suspected driver as `given` removes that part. Every value is compared with the same source moved in
time, which keeps how the source behaves and destroys only its timing.
"""
import numpy as np

from .descriptors import raw

MOVES = 99          # Smallest reachable p is 0.01.
SHORT = 20          # Fewer frames than this cannot be moved in time far enough to mean anything.


def pieces(state):
    """Connected on-cells (eight neighbours, wrapping edges), as an array of labels from 1."""
    h, w = state.shape
    label, count = np.zeros(state.shape, np.int32), 0
    for y, x in zip(*np.nonzero(state)):
        if label[y, x]:
            continue
        count += 1
        label[y, x], stack = count, [(y, x)]
        while stack:
            a, b = stack.pop()
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    p = (a + dy) % h, (b + dx) % w
                    if state[p] and not label[p]:
                        label[p] = count
                        stack.append(p)
    return label, count


def centre(cells, shape):
    """Middle of a piece on a torus. None when it is spread so evenly that it has no middle."""
    out = []
    for values, size in zip(cells, shape):
        turn = np.exp(2j * np.pi * values / size).mean()
        if abs(turn) < 1e-6:
            return None
        out.append(float(np.angle(turn) * size / (2 * np.pi) % size))
    return tuple(out)


def track(states):
    """Follow each piece through time by overlap with its surroundings one step later.

    A link counts only when it is one to one. Splits and merges end the old pieces and are counted,
    so that a piece is never given a longer life than the record supports.
    """
    a = raw(states)
    done, live, events = [], {}, dict(split=0, merged=0)
    shape = np.array(a.shape[1:])
    before = None
    for t, state in enumerate(a):
        label, count = pieces(state)
        now = {k: np.nonzero(label == k) for k in range(1, count + 1)}
        after, back = {}, {}
        if before is not None:
            for k, cells in before.items():
                near = {int(v) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                        for v in np.unique(label[(cells[0] + dy) % shape[0], (cells[1] + dx) % shape[1]]) if v}
                after[k] = near
                for v in near:
                    back.setdefault(v, set()).add(k)
            events["split"] += sum(len(v) > 1 for v in after.values())
            events["merged"] += sum(len(v) > 1 for v in back.values())
        fresh = {}
        for k, cells in now.items():
            old = back.get(k, set())
            parent = next(iter(old)) if len(old) == 1 and len(after[next(iter(old))]) == 1 else None
            path = live.pop(parent) if parent is not None else dict(start=t, moved=np.zeros(2), sizes=[], at=None)
            at = centre(cells, shape)
            if path["at"] and at:
                step = (np.array(at) - path["at"] + shape / 2) % shape - shape / 2
                path["moved"] = path["moved"] + step
            path["at"] = at
            path["sizes"].append(len(cells[0]))
            fresh[k] = path
        done += [dict(p, end=t - 1) for p in live.values()]
        live, before = fresh, now
    done += [dict(p, end=len(a) - 1) for p in live.values()]
    lives = [dict(start=p["start"], end=p["end"], steps=p["end"] - p["start"], sizes=(min(p["sizes"]), max(p["sizes"])),
                  moved=tuple(round(float(v), 6) for v in p["moved"])) for p in done]
    return dict(pieces=sorted(lives, key=lambda p: (-p["steps"], p["start"], p["moved"])), **events)


def information(target, source, own, given=None):
    """Bits the source adds about the target beyond its own past and, if named, a third signal.

    All are 0/1 arrays of one shape. Corrected for the bias of small counts (Miller and Madow).
    """
    past = own.astype(np.int64) * 2 + (0 if given is None else given)
    code = (past * 2 + source) * 2 + target
    count = np.bincount(code.ravel(), minlength=16).reshape(4, 2, 2).astype(float)

    def bits(table):
        p = table[table > 0] / count.sum()
        return float(-(p * np.log2(p)).sum() + (len(p) - 1) / (2 * count.sum() * np.log(2)))
    return bits(count.sum(2)) + bits(count.sum(1)) - bits(count) - bits(count.sum((1, 2)))


def influence(states, offset, lag=1, given=None, seed=0):
    """Influence on every cell of the cell `offset` away, `lag` steps earlier, pooled over the grid.

    given: (offset, lag) of a suspected common driver.
    """
    a = raw(states)
    lags = [1, lag] + ([given[1]] if given else [])
    if len(a) < SHORT or min(lags) < 1 or max(lags) >= len(a) // 2:
        raise ValueError("Too few states for this lag")
    deep = max(lags)

    def past(where, back):
        return np.roll(a, where, (1, 2))[deep - back:len(a) - back]
    target, own, source = a[deep:], past((0, 0), 1), past(offset, lag)
    third = past(*given) if given else None
    mine = information(target, source, own, third)
    rng = np.random.default_rng(seed)
    n = len(source)
    null = np.array([information(target, np.roll(source, int(k), 0), own, third)
                     for k in rng.integers(n // 4, n - n // 4 + 1, MOVES)])
    return dict(bits=mine, moved_in_time=float(null.mean()), excess=mine - float(null.mean()),
                p=float((1 + np.sum(null >= mine)) / (MOVES + 1)))
