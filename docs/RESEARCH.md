# Experiment 001 · Activity and recurrence

The observational unit is a trajectory under one frozen rule and seed. A world contains no
agents, built-in copying operations, incentives or injected patterns. The design of the
rule family and the initial distribution still imposes a strong prior.

## Design

A 128 × 72 torus starts from row-major xorshift32 draws. Shift by 13 left, 17 right and 5
left, with unsigned 32-bit wrap. Turn a site on when the draw is below 1202590843
(about 28%). Synchronously update each site using its eight neighbours. For B3/S23 an
off site switches on with three neighbours, and an on site stays on with two or three.
We use a deterministic fixed-step system with no hidden state.

The pilot uses four preselected rules and seeds 1–32. The exploratory follow-up samples
64 further rules with seeds 33–40. The reference script contains the exact sampling
procedure. A seed may be reused across rules, so the 640 records do not represent 640
independently sampled laws. The viewer's non-binary and higher-dimensional examples
are separate demonstrations.

Activity counts flips over transitions 49–64 or 241–256 divided by 147,456. Every
case ran through step 256 before applying the early 5% threshold. The period analysis
was an exploratory follow-up after inspecting activity.

## Observations

| Panel | Runs | Early activity below 5% | Of those, late activity at least 5% |
| --- | ---: | ---: | ---: |
| Pilot | 128 | 32 | 0 |
| Follow-up | 512 | 96 | 0 |

Of the 128 quiet cases, 67 ended stationary. Another 56 exhibited cycles of length
2–16. The remaining five were checked for repeated whole states from the beginning.
All five used B258/S01234567. Seed 33 entered a period-30 cycle at step 16.
Seeds 35, 36, 39 and 40 entered period-60 cycles at steps 18, 23, 18 and 16 respectively.
A blank extra-check field means that the additional search was not performed.

Exact repetition implies future repetition given fixed deterministic rules and complete
state. For an infinite lattice, systems with hidden state or stochastic forcing, this
argument may fail. The observations establish neither a general pruning rule nor evidence
of life or consciousness. A finite deterministic binary grid must eventually revisit a
state. How the recurrence time scales with grid size is a separate question.

## Proposed search comparison (scheduled for M4)

This original follow-up is retained for provenance. [EXP-002](experiments/002.md) tests the observation horizon first. See the [current sequence](PLAN.md) and [handoff](PROGRESS.md).

Freeze a fresh panel of rules and seeds. Under matched compute budgets compare
uniform search, activity-based selection, and multi-scale selection with a random audit
of discarded cases. Reserve entire rule families for validation. Log all rejected runs.
Report replayable distinct behaviour classes per CPU hour, missed classes and uncertainty.
Treat measurement and model inference as part of the budget. Investigate translations,
boundary effects and shuffled controls before drawing conclusions about novelty.

## Reading

- [Lenia, Chan](https://arxiv.org/abs/1812.05433)
- [Automating the Search for Artificial Life with Foundation Models, Kumar et al.](https://arxiv.org/abs/2412.17799)
- [Exploring Flow-Lenia Universes, Michel et al.](https://arxiv.org/abs/2505.15998)

These are research references. The continuous demo uses a simple local field equation,
not a reproduction of Lenia, ASAL or Flow-Lenia.
