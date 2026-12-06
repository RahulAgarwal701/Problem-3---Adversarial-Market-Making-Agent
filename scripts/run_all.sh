#!/bin/sh
# End-to-end demo used by `make run` and the default `docker run <image>`:
#   1. fast test gate (unit + property + invariant; 300 risk episodes) -> summary
#   2. simulate the sample-data scenario, check its tape digest against data/sample/manifest.json,
#      print PnL decomposition, risk, markouts, latency p50/p99 and throughput
#   3. quote the committed benchmark headlines (in-sample and out-of-sample)
# Exit code is non-zero if any test failed or the sample did not reproduce.
# The full suite (incl. stress/adversarial, 2000 episodes) is `make test`.
set -u
CONFIG="${MM_CONFIG:-config/default.toml}"
SAMPLE="${MM_SAMPLE_SCENARIO:-config/scenarios/sample_data.toml}"
START=$(date +%s)

echo "== [1/2] tests: fast gate (pytest -m 'not stress and not adversarial') =="
LOG=$(mktemp)
MM_RISK_EPISODES="${MM_RISK_EPISODES:-300}" python -m pytest -q -p no:cacheprovider \
    -m "not stress and not adversarial" --no-header -r fE >"$LOG" 2>&1
TESTS=$?
grep -E "^(FAILED|ERROR) " "$LOG" | head -n 20
tail -n 1 "$LOG"
rm -f "$LOG"
echo

echo "== [2/2] simulation on sample data =="
python -m mm report --config "$CONFIG" --scenario "$SAMPLE" \
    --expect-manifest data/sample/manifest.json \
    --headline benchmarks/results/summary.csv \
    --headline benchmarks/oos/summary.csv \
    --headline-arm as_defended
SIM=$?

echo
echo "== done in $(( $(date +%s) - START )) s (tests exit $TESTS, simulation exit $SIM) =="
[ "$TESTS" -eq 0 ] && [ "$SIM" -eq 0 ]
