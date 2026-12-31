"""Independent network reference. Imports nothing from lab.

Neighbours are sets and the step is a literal loop over nodes. The engine gathers a table.
"""


def stream(seed):
    while True:
        seed ^= (seed << 13) & 0xffffffff
        seed ^= seed >> 17
        seed ^= (seed << 5) & 0xffffffff
        yield seed


def initial(seed, cutoff, nodes, layers):
    numbers = stream(seed)
    return [[int(next(numbers) < cutoff) for _ in range(nodes)] for _ in range(layers)]


def below(numbers, size):
    """Highest bits of the next number that lands inside the range."""
    bits = 0
    while 2**bits < size:
        bits += 1
    while (value := next(numbers) // 2**(32 - bits)) >= size:
        pass
    return value


def network(kind, sizes, seed=None, trials=10):
    """Return one set of neighbours per node."""
    if kind == "random":
        numbers, around = stream(seed), [set() for _ in range(sizes[0])]
        while sum(map(len, around)) < 8 * sizes[0]:
            a = below(numbers, sizes[0])
            b = below(numbers, sizes[0])
            if a != b:
                around[a].add(b)
                around[b].add(a)
        return around
    rows, columns = sizes
    first, second = [], []
    for node in range(rows * columns):
        y, x = divmod(node, columns)
        for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):
            first.append(node)
            second.append((y + dy) % rows * columns + (x + dx) % columns)
    around = [set() for _ in range(rows * columns)]
    for a, b in zip(first, second):
        around[a].add(b)
        around[b].add(a)
    if kind == "rewired":
        numbers = stream(seed)
        for _ in range(trials * len(first)):
            i, j = below(numbers, len(first)), below(numbers, len(first))
            turn = below(numbers, 2)
            a, b, c, d = first[i], second[i], first[j], second[j]
            if turn:
                c, d = d, c
            if i == j or a == d or b == c or d in around[a] or b in around[c]:
                continue
            for p, q in ((a, b), (c, d)):
                around[p].remove(q)
                around[q].remove(p)
            for p, q in ((a, d), (c, b)):
                around[p].add(q)
                around[q].add(p)
            first[i], second[i], first[j], second[j] = a, d, c, b
    return around


def advance(state, around, born, survive, memory):
    """memory=0 on a two-layer state deliberately forgets the hidden layer."""
    now, out = state[0], []
    for node, neighbours in enumerate(around):
        n = sum(now[other] for other in neighbours)
        value = int(n in (survive if now[node] else born))
        out.append(value ^ state[1][node] if memory else value)
    return [out, now] if len(state) == 2 else [out]
