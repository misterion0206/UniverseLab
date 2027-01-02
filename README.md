# UniverseLab

[![Verification](https://github.com/misterion0206/UniverseLab/actions/workflows/ci.yml/badge.svg)](https://github.com/misterion0206/UniverseLab/actions/workflows/ci.yml)
[![GPL-3.0-only](https://img.shields.io/badge/license-GPL--3.0--only-417a78)](LICENSE)

[繁體中文](docs/README.zh-Hant.md) · [Pilot study](docs/RESEARCH.md) · [Contributing](CONTRIBUTING.md)

**Research direction** · [Long-term plan (繁中)](docs/PLAN.md) · [Architecture](docs/ARCHITECTURE.md) · [Decisions](docs/DECISIONS.md) · [Current handoff](docs/PROGRESS.md)

[Planning checklist](docs/COVERAGE.md) · [AI scientist](docs/SCIENTIST.md) · [Training from scratch](docs/FROM_SCRATCH.md) · [Operations](docs/OPERATIONS.md)

Two long-term questions guide this project. What can emerge in worlds with minimal
laws and no outside intervention? Can an independently trained AI scientist,
including a general-purpose language model designed and trained from scratch,
learn to investigate those worlds? These are research goals. Autonomous code
deployment, publication and paid services are not active in this prototype.

Run `python tools/resume.py` to see the latest evidence, current milestone, next test
and changes since the handoff. On Windows you can also open **Resume.cmd**.

An offline, observer-only laboratory for studying patterns that emerge from simple
mathematical rules. A world's laws are frozen at creation. You can replay its history,
compare states and inspect its geometry without intervening in the simulation.

**Try this first.** Select the period-30 example and jump to step 46. Every one of
the 9,216 sites matches step 16. In the control, 2,373 sites differ. Use the
timeline to examine what happens between the two steps.

![The Traditional Chinese observer compares two states on a toroidal grid](docs/observer.png)

## Run locally

On Windows, install [uv](https://docs.astral.sh/uv/) and [Node.js](https://nodejs.org/)
22.12+ with npm. Double-click **Start.cmd**. The first run installs project-local
dependencies and builds the observer. Open [127.0.0.1:8765](http://127.0.0.1:8765).
Use **Stop.cmd** or Ctrl+C to stop the worker and server. Closing a browser tab only
closes the viewer. Nothing is registered to start at login.

On Linux or macOS, from the repository root with Python 3.11 and Node 22.12+:

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
npm --prefix web ci
npm --prefix web run build
python -m lab --open
```

Use `python -m lab --observer-only` for playback without a background worker.
First-time installation needs network access. The default experiment loop runs offline
on CPU. The UI is currently in Traditional Chinese. Keep the service on loopback.
Run only one worker per data directory.

## What runs today

- A React + TypeScript canvas viewer with pan, zoom, 3D rotation and slicing,
  step controls, playback speed, a difference overlay and short research notes.
- Replay of all 640 binary-grid cases, plus a 20³ 26-neighbour grid, a continuous
  scalar field and a fixed random graph. Positions on the graph are for display only.
  Continuous views use 8-bit samples, while recurrence checks use float64 bytes.
- A separate low-priority worker samples new 2D rules, selects independent seeds,
  checkpoints every 32 steps and verifies its result via replay at step 256.
  The observer lists the last 30 jobs and can replay completed jobs. Playback is
  isolated from live computation. Playback controls never change worker state.
- SQLite stores the queue, parameters, progress, observations and retention level.
  B denotes a fixed point, C a detected nontrivial cycle, D no repeat yet.
  All three keep a summary, and D keeps the terminal binary snapshot.
  This simple policy does not measure intelligence or scientific significance.
- Run data stays in `data/`, or the folder specified by `UNIVERSELAB_DATA`.
  Create a file named `pause` there to suspend the worker between chunks.
  Remove it to continue. Work defers above 80% system CPU, below 2 GiB available
  RAM or below 30 GiB free disk. New jobs stop at a 20 GiB soft data cap.

The optional `UNIVERSELAB_MODEL` variable selects an already installed **local**
Ollama model on port 11434 for candidate rule proposals. Leave it unset for random
sampling. The model receives a fixed request and can propose one validated rule.
It cannot submit a seed, executable code or a change to an existing world. Invalid
output or an unavailable endpoint falls back to sampling. The supplied automated
tests use a simulated endpoint. No remote inference key is required.

## Verify

From the root with the virtual environment active:

```sh
python -m lab.verify
python -m pytest -q
python tests/smoke.py
python tools/tasks.py --check
python tools/data_check.py
python tools/origin.py --check
cd web
npx playwright install chromium
npm test
```

Build the viewer before running the browser test. The smoke test uses an isolated
temporary directory and requires the resource thresholds above. To rerun the original
generator separately, run `python reference/universe_pilot.py --csv fresh.csv`.
The generator refuses to overwrite a file. The regression suite checks every recorded
field, including 1,280 frame digests. See [experiment design and limits](docs/RESEARCH.md).

## Scope and next experiments

This is an early research prototype. Evidence of recurrence says nothing by itself
about consciousness. Planned experiments include held-out rule families, independent
novelty measures, random audits of discarded worlds and a learned search policy.
GPU scheduling, long-term unattended validation and automated scientific discovery
remain research and engineering work.

## License

Copyright 2026 UniverseLab contributors. Licensed under the GNU General Public
License, version 3 only (SPDX: GPL-3.0-only). See [LICENSE](LICENSE).
