"""Second version of the state descriptors. lab/descriptors.py stays as it was scored.

An independent review showed that the first version took density that differs by place or by time
for structure. Here a state is compared with surrogates that keep the long-run density of every
cell and the density of every step, and break only who was on together with whom.
"""
import numpy as np

from .descriptors import autocorrelation, bits, moved, raw, seam, SEAM, EDGE

SIDE, STEPS = 64, 40     # Smaller or shorter records are refused: scores there were not reliable.
DRAWS, BURN, APART = 99, 10, 2   # Swaps before the first and between two surrogates, per step of the record.
ALPHA = 0.01             # Each of the two findings must beat all surrogates.
GAIN = 0.02              # Uncertainty the neighbourhood must remove beyond the surrogates.
ORDER = (0.005, 0.1)     # Smallest agreement and clumping beyond the surrogates that count. Tiny is not structure.
CONFIRM = 12             # Later steps that must agree before a return counts in a record that may be random.
NUMBERS = ("density", "activity", "agreement", "clumping", "gain")   # Exact under any shift of the torus.


def checked(states):
    a = raw(states)
    if min(a.shape[1:]) < SIDE or len(a) < STEPS:
        raise ValueError(f"At least {STEPS} states of {SIDE} x {SIDE} cells are needed")
    return a


def returned(a, certain):
    """First whole state seen before, as (entry, period, shift), or None.

    In a deterministic world one return settles all later steps. Otherwise every later step of the
    record must follow the same cycle, and at least CONFIRM of them.
    """
    seen = {}
    for t, state in enumerate(a):
        key = autocorrelation(state).tobytes()
        for s in seen.get(key, ()):
            shift = moved(a[s], state)
            if shift is None:
                continue
            period = t - s
            later = range(t + 1, len(a))
            if certain or len(later) >= CONFIRM and all(
                    np.array_equal(np.roll(a[k - period], shift, (0, 1)), a[k]) for k in later):
                return s, period, shift
        seen.setdefault(key, []).append(t)
    return None


def drawn(a):
    """True when no feature is ever one cell wide along some axis, as when cells are painted as tiles."""
    for axis in (1, 2):
        change = (a != np.roll(a, 1, axis)).any(axis=(0, 3 - axis))
        if change.sum() >= 4 and not (change & np.roll(change, 1)).any():
            return True
    return False


def agreement(a):
    """Neighbour agreement beyond what the density of each step gives by itself. Mean over steps."""
    p = a.mean((1, 2))
    same = np.mean([(a == np.roll(a, d, (1, 2))).mean((1, 2)) for d in ((0, 1), (1, 0), (1, 1), (1, -1))], 0)
    return float((same - p * p - (1 - p) ** 2).mean())


def clumping(a):
    """Variance of counts in 4x4 windows over its value for independent cells. 1 means no clumps."""
    s = a.astype(np.int16)
    for axis in (1, 2):
        s = sum(np.roll(s, k, axis) for k in range(4))
    p = a.mean((1, 2))
    free = 16 * p * (1 - p)
    use = free > 0
    return float((s.var((1, 2))[use] / free[use]).mean()) if use.any() else 1.0


def pasts(a):
    """The 3x3 past of every cell as a number below 512."""
    wide = a[:-1].astype(np.int16)
    return sum(np.roll(wide, (dy, dx), (1, 2)) << i for i, (dy, dx) in
               enumerate((dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)))


def gain(a):
    """Share of uncertainty about the next step removed by the past. Learned on the first half only."""
    code, half = pasts(a), (len(a) - 1) // 2
    x, y = code[:half].ravel(), a[1:half + 1].ravel()
    base = float(np.clip(y.mean(), 1e-3, 1 - 1e-3))
    seen, ones = np.bincount(x, minlength=512), np.bincount(x, weights=y, minlength=512)
    guess = np.clip((ones + base) / (seen + 1), 1e-3, 1 - 1e-3)
    later, truth = code[half:].ravel(), a[half + 1:].ravel()
    total, on = np.bincount(later, minlength=512), np.bincount(later, weights=truth, minlength=512)
    loss = -(on * np.log2(guess) + (total - on) * np.log2(1 - guess)).sum() / len(truth)
    share = truth.mean()
    plain = -(share * np.log2(base) + (1 - share) * np.log2(1 - base))
    return float(1 - loss / plain)


def surrogates(a, rng, count=DRAWS):
    """States with the same on-count in every step and the same on-count in every cell.

    Two steps swap cells that are on in only one of them (Curveball algorithm). Both sets of totals
    are untouched by every swap.
    """
    flat = a.reshape(len(a), -1).astype(bool).copy()
    for n in range(count):
        for _ in range((APART if n else BURN) * len(flat)):
            i, j = rng.choice(len(flat), 2, replace=False)
            cells = np.flatnonzero(flat[i] ^ flat[j])
            mine = int(flat[i, cells].sum())
            mixed = rng.permutation(len(cells)) < mine
            flat[i, cells], flat[j, cells] = mixed, ~mixed
        yield flat.reshape(a.shape).astype(np.uint8)


def describe(states, seed=0, certain=False):
    """All numbers and one label. certain: the states come from a deterministic world in full."""
    a = checked(states)
    p = float(a[-1].mean())
    out = dict(steps=len(a) - 1, density=p, activity=float((a[1:] != a[:-1]).mean()), entropy=float(bits(p)),
               agreement=agreement(a), clumping=clumping(a), gain=gain(a), seam=seam(a), drawn=drawn(a),
               returned=returned(a, certain), null=None)
    if out["returned"]:
        _, period, shift = out["returned"]
        out["label"] = "moving" if shift != (0, 0) else "static" if period == 1 else "periodic"
        return out
    if out["drawn"] or out["seam"][0] >= SEAM or out["seam"][1] >= EDGE:
        out["label"] = "artefact"     # Explain the drawing or the border first. Not a finding.
        return out
    free = np.array([(agreement(s), clumping(s), gain(s)) for s in surrogates(a, np.random.default_rng(seed))])
    mine = np.array([out["agreement"], out["clumping"], out["gain"]])
    high = (1 + (free >= mine).sum(0)) / (DRAWS + 1)
    low = (1 + (free <= mine).sum(0)) / (DRAWS + 1)
    beyond = mine - free.mean(0)
    extra = float(beyond[2])
    out["null"] = dict(mean=[float(v) for v in free.mean(0)], high=[float(v) for v in high],
                       low=[float(v) for v in low], extra_gain=extra)
    ordered = any(min(high[i], low[i]) <= ALPHA and abs(beyond[i]) >= ORDER[i] for i in (0, 1))
    linked = high[2] <= ALPHA and extra >= GAIN
    out["label"] = "structured" if ordered and linked else "unknown" if ordered or linked else "noise"
    return out


def distance(one, other, scale):
    """How unlike two descriptions are. Exactly zero for a moved copy."""
    return float(np.sqrt(np.mean([((one[n] - other[n]) / scale[n]) ** 2 for n in NUMBERS])))
