"""Independent field reference. Imports nothing from lab.

It writes the equations cell by cell and integrates them with a different method
(Dormand-Prince fifth order, fixed step), so agreement needs both solutions to approach
the same equation. wrap=False builds a deliberately wrong border for negative controls.
"""
import numpy as np

# Fifth-order weights of Dormand and Prince.
STAGES = (
    (),
    (1 / 5,),
    (3 / 40, 9 / 40),
    (44 / 45, -56 / 15, 32 / 9),
    (19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729),
    (9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656),
)
WEIGHTS = (35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84)


def initial(seed, shape, grain=1):
    """Cell by cell lookup of the block value."""
    height, width = shape
    rows, columns = height // grain, width // grain
    drawn = []
    for _ in range(2 * rows * columns):
        seed ^= (seed << 13) & 0xffffffff
        seed ^= seed >> 17
        seed ^= (seed << 5) & 0xffffffff
        drawn.append(seed / 4294967296)
    return np.array([[drawn[(s * rows + y // grain) * columns + x // grain]
                      for y in range(height) for x in range(width)] for s in (0, 1)])


def neighbours(shape, wrap=True):
    """Column i holds the flat positions of the four cells beside cell i."""
    height, width = shape
    rows = []
    for y in range(height):
        for x in range(width):
            row = []
            for j, i in ((y - 1, x), (y, x - 1), (y, x + 1), (y + 1, x)):
                inside = 0 <= j < height and 0 <= i < width
                # Outside a closed border the cell sees itself, so nothing flows.
                row.append((j % height) * width + i % width if wrap or inside else y * width + x)
            rows.append(row)
    return np.array(rows).T


def rates(flat, around, du, dv, feed, kill):
    u, v = flat
    flow = [part[around].sum(axis=0) - 4 * part for part in (u, v)]
    made = u * v**2
    return np.array([du * flow[0] - made + feed * (1 - u),
                     dv * flow[1] + made - (feed + kill) * v])


def scalar_rates(flat, shape, du, dv, feed, kill):
    """Literal loop over cells in plain Python floats."""
    height, width = shape
    u, v = (list(map(float, part)) for part in flat)
    out = [[], []]
    for y in range(height):
        for x in range(width):
            here = y * width + x
            sides = [((y + j) % height) * width + (x + i) % width
                     for j, i in ((1, 0), (-1, 0), (0, 1), (0, -1))]
            made = u[here] * v[here] * v[here]
            out[0].append(du * (sum(u[s] for s in sides) - 4 * u[here]) - made + feed * (1 - u[here]))
            out[1].append(dv * (sum(v[s] for s in sides) - 4 * v[here]) + made
                          - (feed + kill) * v[here])
    return np.array(out)


def advance(flat, around, parameters, substeps):
    """One time unit."""
    h = 1 / substeps
    for _ in range(substeps):
        slopes = []
        for stage in STAGES:
            here = flat + h * sum((w * k for w, k in zip(stage, slopes)), np.zeros_like(flat))
            slopes.append(rates(here, around, *parameters))
        flat = flat + h * sum(w * k for w, k in zip(WEIGHTS, slopes))
    return flat
