"""The first model trained here from random weights: one hidden layer, NumPy only, no downloaded weights."""
from hashlib import sha256

import numpy as np

from .early import scale


def begin(inputs, hidden, seed):
    rng = np.random.default_rng([seed, inputs, hidden])
    return [rng.normal(0, 1 / np.sqrt(inputs), (inputs, hidden)), np.zeros(hidden),
            rng.normal(0, 1 / np.sqrt(hidden), hidden), np.zeros(1)]


def forward(w, x):
    h = np.tanh(x @ w[0] + w[1])
    return h, h @ w[2] + w[3][0]


def objective(w, x, y, decay):
    _, z = forward(w, x)
    return float(np.mean(np.logaddexp(0, z) - y * z) + decay / 2 * sum((v ** 2).sum() for v in (w[0], w[2])))


def gradient(w, x, y, decay):
    h, z = forward(w, x)
    error = (1 / (1 + np.exp(-z)) - y) / len(y)
    back = error[:, None] * w[2] * (1 - h * h)
    return [x.T @ back + decay * w[0], back.sum(0), h.T @ error + decay * w[2], np.array([error.sum()])]


def train(x, y, hidden=64, decay=.003, seed=0, epochs=100, size=256, rate=.003):
    """Adam on small shuffled batches, step length falling to zero. Returns a guesser with its digest."""
    fix = scale(x)
    a, w, order = fix(x), begin(x.shape[1], hidden, seed), np.random.default_rng([seed, 1])
    size = min(size, len(y))
    each, t = len(y) // size, 0
    first, second, history = [np.zeros_like(v) for v in w], [np.zeros_like(v) for v in w], []
    for epoch in range(epochs):
        if epoch % 10 == 0:
            history.append(objective(w, a, y, decay))
        mixed = order.permutation(len(y))
        for b in range(each):
            rows, t = mixed[b * size:(b + 1) * size], t + 1
            length = rate / 2 * (1 + np.cos(np.pi * t / (each * epochs)))
            for i, g in enumerate(gradient(w, a[rows], y[rows], decay)):
                first[i] = .9 * first[i] + .1 * g
                second[i] = .999 * second[i] + .001 * g * g
                w[i] = w[i] - length * (first[i] / (1 - .9 ** t)) / (np.sqrt(second[i] / (1 - .999 ** t)) + 1e-8)
    history.append(objective(w, a, y, decay))

    def guess(z):
        return 1 / (1 + np.exp(-forward(w, fix(z))[1]))
    guess.history, guess.parameters = history, sum(v.size for v in w)
    guess.sha256 = sha256(b"".join(v.astype("<f8").tobytes() for v in w)).hexdigest()
    return guess
