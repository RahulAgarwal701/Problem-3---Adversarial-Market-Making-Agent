"""Book and accounting invariants hold at every exchange operation of full simulations."""

from __future__ import annotations

from pathlib import Path

import pytest

from mm.composition_root import assemble, build_market
from mm.config import load_config
from mm.sim.venue import SimulatedExchange
from tests.support.checked_exchange import CheckedExchange
from tests.support.fakes import RecordingObserver
from tests.support.paths import DEFAULT_CONFIG, SCENARIOS_DIR

pytestmark = pytest.mark.invariant


@pytest.mark.parametrize("scenario", ["default", "calm", "toxic", "sniper", "stress"])
@pytest.mark.parametrize("policy", ["cancel_resting", "cancel_aggressor"])
def test_every_operation_keeps_invariants(tmp_path: Path, scenario: str, policy: str) -> None:
    overlay = tmp_path / "o.toml"
    overlay.write_text(
        f'[run]\nduration_s = 20.0\n[book]\nself_trade_prevention = "{policy}"\n',
        encoding="utf-8",
    )
    layers = [] if scenario == "default" else [SCENARIOS_DIR / f"{scenario}.toml"]
    config = load_config(DEFAULT_CONFIG, [*layers, overlay])
    parts = build_market(config)
    exchange = SimulatedExchange(parts.engine, depth_levels=config.book.market_data_depth)
    checked = CheckedExchange(exchange, parts.book)
    observer = RecordingObserver()
    result = assemble(config, parts, checked, [observer]).run()

    assert checked.operations == result.counts["OrderArrival"]
    assert checked.operations > 100, "scenario too quiet to test anything"
    assert checked.fills > 0
    ledger = checked.ledger
    resting_in_book = sum(
        o.leaves for p in parts.participants for o in parts.book.orders_of(p.agent_id)
    )
    assert ledger.inflow - ledger.outflow == ledger.resting_total == resting_in_book
    timestamps = [ts for ts, _ in observer.book_events]
    assert timestamps == sorted(timestamps)  # exchange time never runs backwards
