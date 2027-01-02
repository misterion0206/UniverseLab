"""Describe a stretch of raw binary states, and say when no description fits.

Every spatial statistic is compared with the same state after its cells are shuffled, so density
alone can never look like structure. A state that returns shifted counts as movement of a known
state, not as a new one. Only raw 0/1 states are accepted: a picture is not evidence.
"""
import zlib

import numpy as np

SHUFFLES = 199       # Smallest reachable two-sided p is 0.01.
SPATIAL = 0.02       # Share of pure shuffles that may look ordered, both measures together.
GAIN = 0.02          # Share of uncertainty about the next state that the past must remove.
SEAM, EDGE = 7.0, 3.0  # Excess of any line, and of two opposite outer lines, in standard deviations.
NUMBERS = ("density", "activity", "entropy", "arrangement", "clumping", "compression", "gain")


def raw(states):
    a = np.asarray(states)
    if a.ndim != 3 or a.dtype != np.uint8 or a.max(initial=0) > 1 or len(a) < 2:
        raise ValueError("Expected at least two raw 0/1 states, not a picture or a field")
    return a


def first_return(a):
    """First tick whose whole state was seen before: (entry, period), or None."""
    seen = {}
    for t, state in enumerate(a):
        key = np.packbits(state).tobytes()
        if key in seen:
            return seen[key], t - seen[key]
        seen[key] = t
    return None


def autocorrelation(state):
    """Whole numbers that do not change when the torus is shifted."""
    f = np.fft.rfft2(state)
    return np.rint(np.fft.irfft2(f * f.conj(), s=state.shape)).astype(np.int64)


def moved(earlier, later):
    """The shift that turns one state into the other exactly, or None."""
    overlap = np.fft.irfft2(np.fft.rfft2(later) * np.fft.rfft2(earlier).conj(), s=later.shape)
    dy, dx = np.unravel_index(int(overlap.argmax()), later.shape)
    if np.array_equal(np.roll(earlier, (dy, dx), (0, 1)), later):
        h, w = later.shape
        return int((dy + h // 2) % h - h // 2), int((dx + w // 2) % w - w // 2)
    return None


def first_moved_return(a):
    """First tick that equals an earlier state after a shift: (entry, period, shift), or None."""
    seen = {}
    for t, state in enumerate(a):
        key = autocorrelation(state).tobytes()
        for s in seen.get(key, ()):
            shift = moved(a[s], state)
            if shift and shift != (0, 0):
                return s, t - s, shift
        seen.setdefault(key, []).append(t)
    return None


def agreement(state):
    """How often a cell equals its neighbours, in the four directions that are not each other's mirror."""
    return float(np.mean([np.mean(state == np.roll(state, d, (0, 1)))
                          for d in ((0, 1), (1, 0), (1, 1), (1, -1))]))


def clumps(state):
    """Spread of counts in every 4x4 window. Sees clumps that neighbour agreement may miss."""
    s = state.astype(np.int16)
    for axis in (0, 1):
        s = sum(np.roll(s, k, axis) for k in range(4))
    return float(s.std())


def spatial(state, rng):
    """Each measure against shuffles of the same state: two-sided p, and how far off in deviations."""
    if state.min() == state.max():
        return None
    out, flat = {}, state.ravel()
    shuffled = [rng.permutation(flat).reshape(state.shape) for _ in range(SHUFFLES)]
    for name, measure in (("arrangement", agreement), ("clumping", clumps)):
        mine, null = measure(state), np.array([measure(s) for s in shuffled])
        high, low = (1 + np.sum(null >= mine)) / (SHUFFLES + 1), (1 + np.sum(null <= mine)) / (SHUFFLES + 1)
        out[name] = dict(p=float(min(1.0, 2 * min(high, low))),
                         off=float((mine - null.mean()) / (null.std() or 1)))
    return out


def bits(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -p * np.log2(p) - (1 - p) * np.log2(1 - p)


def compression(state, rng):
    """Packed size against a shuffle of the same state. Below 1 means shorter than chance order."""
    size = [len(zlib.compress(np.packbits(s).tobytes(), 9))
            for s in (state, rng.permutation(state.ravel()).reshape(state.shape))]
    return size[0] / size[1]


def gain(a):
    """Share of uncertainty removed by the 3x3 past of a cell. Learned on the first half only."""
    code = sum(np.roll(a[:-1].astype(np.int16), (dy, dx), (1, 2)) << i for i, (dy, dx) in
               enumerate((dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)))
    half = len(code) // 2
    if not half:
        return None
    learn, test = (code[:half].ravel(), a[1:half + 1].ravel()), (code[half:].ravel(), a[half + 1:].ravel())
    seen = np.bincount(learn[0], minlength=512)
    ones = np.bincount(learn[0], weights=learn[1], minlength=512)
    base, truth = learn[1].mean(), test[1].astype(bool)
    guess = ((ones + base + 1e-3) / (seen + 1 + 2e-3))[test[0]]   # Unseen pasts fall back to the density.
    plain = np.full(len(truth), np.clip(base, 1e-3, 1 - 1e-3))
    loss = [float(-np.log2(np.where(truth, q, 1 - q)).mean()) for q in (guess, plain)]
    return 1 - loss[0] / loss[1]


def seam(a):
    """Largest excess of a whole row or column in mean state or activity: (any line, both outer lines).

    The middle one of eight pieces speaks for a line, so a clump that covers part of it does not count.
    A cut border marks the first and the last line alike, which chance seldom does, so the weaker of
    the two needs less excess than a single line chosen after looking.
    """
    worst = np.zeros(2)
    for field in ((a[1:] != a[:-1]).mean(0), a.mean(0)):
        for axis in (0, 1):
            f = field if axis == 0 else field.T
            line = np.median([p.mean(0) for p in np.array_split(f, 8)], 0)
            if line.std():
                off = line - np.median(line)
                off /= max(1.4826 * np.median(np.abs(off)), line.std() / 4)
                pair = min(abs(off[0]), abs(off[-1])) if off[0] * off[-1] > 0 else 0
                worst = np.maximum(worst, (np.abs(off).max(), pair))
    return tuple(map(float, worst))


def enlarged(a):
    """Cells drawn as squares: the largest k whose aligned k x k tiles are all uniform, else 1."""
    h, w = a.shape[1:]
    for k in range(8, 1, -1):
        if h % k == 0 and w % k == 0 and a.any() and not a.all():
            small = a[:, ::k, ::k]
            if np.array_equal(small.repeat(k, 1).repeat(k, 2), a):
                return k
    return 1


def distance(one, other, scale):
    """How unlike two descriptions are. Novelty is the smallest distance to what is already known."""
    return float(np.sqrt(np.mean([((one[n] - other[n]) / scale[n]) ** 2 for n in NUMBERS])))


def describe(states, seed=0):
    """All numbers and one label. Labels are about the window only, never about what comes later."""
    a = raw(states)
    rng = np.random.default_rng(seed)
    back, shifted = first_return(a), first_moved_return(a)
    last, order = a[-1], spatial(a[-1], rng)
    out = dict(steps=len(a) - 1, density=float(last.mean()), activity=float(np.mean(last != a[-2])),
               entropy=float(bits(last.mean())), compression=compression(last, rng), gain=gain(a),
               arrangement=order["arrangement"]["off"] if order else 0.0,
               clumping=order["clumping"]["off"] if order else 0.0,
               order=order, repeat=back, moved=shifted, seam=seam(a), enlarged=enlarged(a))
    ordered = order is not None and min(v["p"] for v in order.values()) * len(order) <= SPATIAL
    linked = out["gain"] is not None and out["gain"] >= GAIN
    if back and (not shifted or sum(back) <= sum(shifted[:2])):
        out["label"] = "static" if back[1] == 1 else "periodic"
    elif shifted:
        out["label"] = "moving"
    elif out["enlarged"] > 1 or out["seam"][0] >= SEAM or out["seam"][1] >= EDGE:
        out["label"] = "artefact"   # Explain the drawing or the border first. Not a finding.
    else:
        out["label"] = ("structured" if ordered and linked else "unknown" if ordered or linked else "noise")
    return out
