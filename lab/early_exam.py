"""Fixed examination of the first self-trained model. Conditions are in docs/early/PROTOCOL.md.

python -m lab.early_exam settings          choose every setting on development rows only
python -m lab.early_exam test PANEL        use the written settings once on an opened panel
"""
import json
from pathlib import Path
import sys
import time

import numpy as np

from . import batch, early, network

SETTINGS = Path(__file__).resolve().parents[1] / "docs/early/settings.json"
GRID = [(hidden, decay) for hidden in (8, 16, 32) for decay in (.003, .01, .03, .1)]
TUNING_SEEDS, SEEDS, DRAWS = (101, 102, 103), (1, 2, 3, 4, 5), 2000
OPPONENTS = ("base rate", "fixed rule", "logistic", "nearest", "trees")
WITHOUT = {"without path": ("rule", "shape"), "without rule": ("shape", "path")}


def choose(train, develop):
    """Lowest development loss wins. Networks are judged by their mean over the tuning seeds."""
    (x, y), (X, Y), out = train, develop, {}
    for name in OPPONENTS:
        fit, choices = early.OPPONENTS[name]
        tried = [(early.loss(fit(x, y, c)(X), Y), c) for c in choices]
        out[name] = dict(zip(("develop_loss", "choice"), min(tried, key=lambda t: t[0])))
    tried = [(float(np.mean([early.loss(network.train(x, y, *g, seed=s)(X), Y) for s in TUNING_SEEDS])), g) for g in GRID]
    out["network"] = dict(zip(("develop_loss", "choice"), min(tried, key=lambda t: t[0])))
    return out


def losses(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def interval(gap, groups, seed=7):
    """95 % interval of the mean gap when whole rule families are drawn again."""
    names, place = np.unique(groups, return_inverse=True)
    total, count = np.bincount(place, gap), np.bincount(place)
    drawn = np.random.default_rng(seed).integers(0, len(names), (DRAWS, len(names)))
    return [float(v) for v in np.quantile(total[drawn].sum(1) / count[drawn].sum(1), (.025, .975))]


def only(names, z):
    return np.concatenate([z[:, early.GROUPS[n]] for n in names], 1)


def examine(train, test, groups, settings):
    """All numbers of the report. No setting is changed here."""
    (x, y), (X, Y), out, guesses = train, test, {}, {}
    for name in OPPONENTS:
        clock = time.process_time()
        guesses[name] = early.OPPONENTS[name][0](x, y, settings[name]["choice"])(X)
        out[name] = dict(early.score(guesses[name], Y), cpu_s=time.process_time() - clock)
    hidden, decay = settings["network"]["choice"]

    def nets(a, b, answers, seeds=SEEDS):
        made = [network.train(a, answers, hidden, decay, s) for s in seeds]
        return made, [m(b) for m in made]
    clock = time.process_time()
    made, each = nets(x, X, y)
    spent = time.process_time() - clock
    rival = min(OPPONENTS, key=lambda n: settings[n]["develop_loss"])       # Named before the test is seen.
    gap = np.mean([losses(p, Y) for p in each], 0) - losses(guesses[rival], Y)
    mixed = np.random.default_rng(11).permutation(y)
    false = [early.loss(p, Y) for p in nets(x, X, mixed)[1]]
    out["network"] = dict(
        each=[dict(early.score(p, Y), sha256=m.sha256) for p, m in zip(each, made)], parameters=made[0].parameters,
        cpu_s=spent, calibration=early.calibration(np.mean(each, 0), Y), **early.score(np.mean(each, 0), Y))
    out["ablation"] = {name: [early.loss(p, Y) for p in nets(only(keep, x), only(keep, X), y)[1]]
                       for name, keep in WITHOUT.items()}
    out["shuffled_answers"] = false
    bounds, single = interval(gap, groups), [early.loss(p, Y) for p in each]
    out["verdict"] = dict(
        rival=rival, gap=float(gap.mean()), interval=bounds,
        better=bounds[1] < 0 and all(v < out[rival]["log_loss"] for v in single),
        leak=min(false) < out["base rate"]["log_loss"] - .01)
    out["rows"] = dict(train=len(y), train_repeated=int(y.sum()), test=len(Y), test_repeated=int(Y.sum()),
                       test_families=len(set(groups)))
    return out


if __name__ == "__main__":
    batch.lower_priority()
    x, y, g, _ = early.examples("train")
    if sys.argv[1] == "settings":
        X, Y, G, _ = early.examples("develop")
        found = dict(choose((x, y), (X, Y)), rows=dict(
            train=[len(y), int(y.sum()), len(set(g))], develop=[len(Y), int(Y.sum()), len(set(G))]))
        SETTINGS.write_text(json.dumps(found, indent=1) + "\n", encoding="ascii", newline="\n")
        print(json.dumps(found, indent=1))
    else:
        X, Y, G, _ = early.examples(sys.argv[2])
        print(json.dumps(examine((x, y), (X, Y), G, json.loads(SETTINGS.read_text())), indent=1))
