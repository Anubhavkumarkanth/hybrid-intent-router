# Phase 9: README, final report

## What we did
- `README.md`: a one-line hook, the problem, how it works (a code-drawn diagram `results/charts/architecture.png`
  plus a Mermaid version), "what the numbers say", result tables and charts, how to run, design decisions,
  limitations, project layout, dataset credit and references.
- `FINAL_REPORT.md`: what was built, final results, time per phase, every decision and its reason, problems and
  fixes, and what is left for the owner (GitHub push commands).

## Why
- Every table in the docs is generated from `results/` and checked by `make verify`.
- Simple English, short sentences, each technical word explained once.

## Result
- `make tables` then `make verify`: ruff clean, all tests pass, `check_numbers: OK` for the result sections in
  README and FINAL_REPORT (`logs/08_verify.log` has the final run).

## Errors and fixes
- The prose said "1,345 ms" while the rendered tables said "1344 ms" for the same value (1,344.5 ms; Python
  rounds halves to the even number). Fixed the prose to match the tables.
