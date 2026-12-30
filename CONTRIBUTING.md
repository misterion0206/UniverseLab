# Contributing to UniverseLab

Start with the setup and verification commands in the [README](README.md). Small pull
requests with a reproducible example are welcome. Include the rule, seed, time window,
engine revision and a falsifiable expected result for a scientific claim.

- Keep the source of a proposed law separate from the immutable simulation step.
  No executing model output. Observation and replay must leave live state untouched.
- Keep reference inputs intact. Add new panels separately and document every selection
  criterion. Store experimental outputs outside Git unless explicitly curated for release.
- Run the Python regression suite and the viewer test. When changing computation,
  include a slow reference or an independent invariant. Document numerical tolerances.
- Do not commit credentials, local paths, data directories or private research notes.
- Submit only contributions that can be distributed under GPL-3.0-only.

## Keeping context across sessions

Run `python tools/resume.py` before starting. See [AGENTS.md](AGENTS.md) and
the [research plan](docs/PLAN.md). For substantive research or behaviour changes,
append a short entry to [the handoff](docs/PROGRESS.md). Keep earlier observations
including failed attempts. Copy the last heading format and its five labels for
completed work, evidence, lessons, one next action and its acceptance criteria.
Run `python tools/resume.py --check` to validate the structure and local links.
The check cannot judge scientific merit. A concise correction with evidence is welcome.

## Research plan changes

Trace affected requirements in the [planning checklist](docs/COVERAGE.md). State which evidence would disprove a new claim, how to roll back a failed change, and what remains untested. Keep operational evidence separate from design targets. Use the [publication and privacy checklist](docs/OPERATIONS.md) before sharing results.
