# Benchmarks

Phase 7. Planned harnesses (see docs/DESIGN.md §8):

- `throughput.py`: events per second over full runs (median ± IQR, hardware stated).
- `latency.py`: decision latency p50/p90/p99/p99.9 (wall clock, excluded from the determinism hash).
- `montecarlo.py`: N seeds × {naive, avellaneda_stoikov, adaptive} × scenarios, using common random numbers and paired bootstrap confidence intervals.

Results go to `benchmarks/results/` (git-ignored). Only measured numbers are copied into SUBMISSION.md.
