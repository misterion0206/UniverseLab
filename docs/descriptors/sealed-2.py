"""Sealed inputs. CONTROLS[name] = (part, right, make); make(rng, shape) -> 40 raw 0/1 states."""
import numpy as np

T = 40
N, U, A = "noise", "unknown", "artefact"


def bern(r, p, s):
    return (r.random(s) < p).astype(np.uint8)


def stack(frames):
    return np.stack(frames).astype(np.uint8)


def around(a):
    return sum(np.roll(a, (dy, dx), (0, 1)) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx)


def life(a, born=(3,), stay=(2, 3)):
    n = around(a)
    return np.where(a == 1, np.isin(n, stay), np.isin(n, born)).astype(np.uint8)


def run(a, steps, **rule):
    out = [a]
    for _ in range(steps - 1):
        out.append(life(out[-1], **rule))
    return stack(out)


# ---- never ----
def front(r, s):
    x, k = np.indices(s)[1], r.random()
    return stack([bern(r, .28 + .22 * np.sin(2 * np.pi * (x / s[1] - t / 20 + k)), s) for t in range(T)])


def rhythms(r, s):
    y, x = np.indices(s)
    q = 2 * (y >= s[0] // 2) + (x >= s[1] // 2)
    periods = r.permutation([2, 3, 5, 7])
    return stack([bern(r, np.array([.42 if t % p < p / 2 else .14 for p in periods])[q], s) for t in range(T)])


def rings(r, s):
    y, x = np.indices(s)
    dy = np.minimum((y - r.integers(s[0])) % s[0], (r.integers(s[0]) - y) % s[0])
    dx = (x - r.integers(s[1]) + s[1] // 2) % s[1] - s[1] // 2
    d = np.hypot(dy, dx)
    return stack([bern(r, .25 + .18 * np.sin(2 * np.pi * (d - 1.5 * t) / 24), s) for t in range(T)])


def two_speeds(r, s):
    rate = np.where(np.indices(s)[1] < s[1] // 2, .04, .4)
    out = [bern(r, .5, s)]
    for _ in range(T - 1):
        out.append(out[-1] ^ (r.random(s) < rate).astype(np.uint8))
    return stack(out)


def private_clocks(r, s):
    period = r.choice([7, 11, 13], s)
    phase = r.integers(0, 1001, s)
    return stack([((t + phase) % period < period // 3 + 1) for t in range(T)])


def gridlines(r, s):
    oy, ox = r.integers(1, 7, 2)
    out = stack([bern(r, .25, s) for _ in range(T)])
    out[:, oy::8] = 1
    out[:, :, ox::8] = 1
    return out


def sweep_bar(r, s):
    out, x0 = stack([bern(r, .28, s) for _ in range(T)]), int(r.integers(s[1]))
    for t in range(T):
        out[t, :, (x0 + t) % s[1]] = 1
    return out


def uneven_resize(r, s):
    small = (int(s[0] * .62), int(s[1] * .62))
    iy, ix = (np.arange(n) * m // n for n, m in zip(s, small))
    state, out = bern(r, .3, small), []
    for _ in range(T):
        state = np.where(r.random(small) < .2, bern(r, .3, small), state)
        out.append(state[np.ix_(iy, ix)])
    return stack(out)


def letterbox(r, s):
    band, shift = int(r.integers(5, 10)), int(r.integers(0, 3))
    out = stack([bern(r, .3, s) for _ in range(T)])
    out[:, shift:shift + band] = 0
    out[:, s[0] - band - 3 + shift:s[0] - 3 + shift] = 0
    return out


def interlace(r, s):
    state, out = bern(r, .35, s), []
    for t in range(T):
        new = np.where(r.random(s) < .6, bern(r, .35, s), state)
        state = state.copy()
        state[t % 2::2] = new[t % 2::2]
        out.append(state)
    return stack(out)


def stuck_cells(r, s):
    u = r.random(s)
    out = stack([bern(r, .25, s) for _ in range(T)])
    out[:, u < .06] = 1
    out[:, u > .94] = 0
    return out


def counterphase_bands(r, s):
    band = (np.indices(s)[0] + int(r.integers(12))) // 6 % 2
    return stack([bern(r, np.where(band == (t // 2) % 2, .42, .14), s) for t in range(T)])


# ---- seen ----
def noisy_life(r, s):
    a, out = bern(r, .35, s), []
    for t in range(T + 20):
        out.append(a)
        a = life(a) ^ bern(r, .005, s)
    return stack(out[20:])


def traffic(r, s):
    a, out, density = bern(r, .45, s), [], None
    for t in range(T + 40):
        out.append(a)
        move = a & (1 - np.roll(a, -1, 1)) & bern(r, .75, s)
        a = (a & (1 - move)) | np.roll(move, 1, 1)
    return stack(out[40:])


def percolation(r, s):
    a, out = bern(r, .5, s), []
    for t in range(T + 30):
        out.append(a)
        any_on = a | np.roll(a, 1, 0) | np.roll(a, 1, 1)
        a = any_on & bern(r, .52, s)
    return stack(out[30:])


def crossing_gliders(r, s):
    glider = np.array([[0, 1, 0], [0, 0, 1], [1, 1, 1]], np.uint8)
    a = np.zeros(s, np.uint8)
    for y in range(0, s[0] - 15, 16):
        for x in range(0, s[1] - 15, 16):
            piece = np.rot90(glider, int(r.integers(4)))
            a[y + 6:y + 9, x + 6:x + 9] = piece
    return run(a, T)


# ---- exact ----
def held_then_shifted(r, s):
    a = bern(r, .3, s)
    return stack([np.roll(a, (t // 3, -2 * (t // 3)), (0, 1)) for t in range(T)])


def stutter_cycle(r, s):
    a, b = bern(r, .3, s), bern(r, .3, s)
    return stack([(a, a, b)[t % 3] for t in range(T)])


def fifteen(r, s):
    a = np.zeros(s, np.uint8)
    for y in range(8, s[0] - 20, 32):
        for x in range(8, s[1] - 20, 32):
            a[y + 4, x + 3:x + 13] = 1
    return run(a, T + 30)[30:]


def heavier_ship(r, s):
    ship = np.array([[0, 1, 0, 0, 1], [1, 0, 0, 0, 0], [1, 0, 0, 0, 1], [1, 1, 1, 1, 0]], np.uint8)
    a = np.zeros(s, np.uint8)
    a[:4, :5] = np.rot90(ship, 2) if r.random() < .5 else ship
    return run(np.roll(a, (int(r.integers(s[0])), int(r.integers(s[1]))), (0, 1)), T)


CONTROLS = {
    # Each cell is drawn alone from a probability set by column and step only.
    "density wave travelling": ("never", {N, U}, front),
    # Independent draws; the probability depends only on quadrant and step.
    "quadrants with own rhythm": ("never", {N, U, A}, rhythms),
    # Independent draws; the probability depends only on distance from a fixed point and step.
    "outgoing density rings": ("never", {N, U}, rings),
    # Every cell is its own two-state chain; the flip rate depends only on which half it is in.
    "slow half and fast half": ("never", {N, U, A}, two_speeds),
    # Every cell is a function of the step and its own random period and phase.
    "private clocks": ("never", {N, U}, private_clocks),
    # Lines painted at fixed places over independent draws.
    "painted grid": ("never", {U, A}, gridlines),
    # A painted column placed by the step number over independent draws.
    "sweeping bar": ("never", {N, U, A}, sweep_bar),
    # A picture resize of independent per-cell chains: repeated cells are the same source cell.
    "uneven resize": ("never", {U, A}, uneven_resize),
    # Constant zero bands painted over independent draws.
    "letterbox bands": ("never", {U, A}, letterbox),
    # Independent per-cell chains, refreshed on alternate rows at alternate steps.
    "interlaced chains": ("never", {N, U}, interlace),
    # Independent draws except cells fixed on or off from the start.
    "stuck cells": ("never", {N, U, A}, stuck_cells),
    # Independent draws; the probability depends only on row band and step.
    "bands in counterphase": ("never", {N, U, A}, counterphase_bands),
    # Life's 3x3 rule, then rare independent flips that feed back into the next step.
    "life with live noise": ("seen", {"structured"}, noisy_life),
    # A particle moves right only if the cell ahead is empty, with probability .75: exclusion interaction.
    "slow traffic": ("seen", {"structured"}, traffic),
    # A cell may be on only if itself, its upper or its left neighbour was on.
    "spreading clusters": ("seen", {"structured"}, percolation),
    # Life gliders in four orientations: local patterns that persist and move in different directions.
    "gliders four ways": ("seen", {"structured"}, crossing_gliders),
    # State at step t is the start shifted by t//3, so the whole record is a translation every three steps.
    "held then shifted": ("exact", {"moving"}, held_then_shifted),
    # The frames are a, a, b repeating by construction.
    "stutter cycle": ("exact", {"periodic"}, stutter_cycle),
    # Pentadecathlons far apart, after their transient: period 15 under Life.
    "period fifteen": ("exact", {"periodic"}, fifteen),
    # A lone lightweight spaceship: same shape shifted two cells every four steps.
    "lightweight ship": ("exact", {"moving"}, heavier_ship),
}


def majority(r, s):
    a, out = bern(r, .5, s), []
    for t in range(T):
        out.append(a)
        a = (around(a) + a >= 5).astype(np.uint8) ^ bern(r, .03, s)
    return stack(out)


def day_and_night(r, s):
    return run(bern(r, .5, s), T + 8, born=(3, 6, 7, 8), stay=(3, 4, 6, 7, 8))[8:]


DISPUTED = {
    # Cells interact, but domains soon stand still, so density by place may explain all: structured or unknown.
    "noisy majority": ("seen", {"structured", U}, majority),
    # Same doubt for a deterministic rule whose domains settle; parts of it may also repeat.
    "day and night": ("seen", {"structured", U}, day_and_night),
}
