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
