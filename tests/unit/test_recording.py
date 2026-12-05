"""mm.sim.recording.TapeRecorder"""

from __future__ import annotations

import csv
import io
from pathlib import Path

from mm.domain.book_events import Execution
from mm.domain.events import BookTop, PriceLevel, Trade
from mm.domain.orders import Fill
from mm.domain.types import AgentId, FlowLabel, Liquidity, Money, Nanos, OrderId, Qty, Side, Tick
from mm.sim.base import MarketUpdate
from mm.sim.recording import (
    LABELED_FILE,
    LATENT_FILE,
    TAPE_FILE,
    TAPE_HEADER,
    TapeRecorder,
)


def lv(px: int, qty: int) -> PriceLevel:
    return PriceLevel(Tick(px), Qty(qty))


def execution() -> Execution:
    maker = Fill(
        Nanos(7),
        OrderId(1),
        AgentId("liquidity"),
        Side.ASK,
        Tick(101),
        Qty(2),
        Money(0),
        Liquidity.MAKER,
        FlowLabel.INFORMED,
    )
    taker = Fill(
        Nanos(7),
        OrderId(2),
        AgentId("informed"),
        Side.BID,
        Tick(101),
        Qty(2),
        Money(0),
        Liquidity.TAKER,
        FlowLabel.EXOGENOUS,
    )
    return Execution(maker, taker)


def recorded() -> TapeRecorder:
    rec = TapeRecorder()
    rec.on_latent(Nanos(0), 100.1234567, "calm")
    rec.on_market_update(MarketUpdate(Nanos(5), BookTop(Nanos(5), lv(99, 3), lv(101, 4)), ()))
    rec.on_market_update(MarketUpdate(Nanos(6), BookTop(Nanos(6), lv(99, 3), lv(101, 4)), ()))
    rec.on_book_events(Nanos(7), [execution()])
    rec.on_market_update(
        MarketUpdate(
            Nanos(7),
            BookTop(Nanos(7), None, lv(101, 2)),
            (Trade(Nanos(7), Tick(101), Qty(2), Side.BID),),
        )
    )
    return rec


def test_tape_is_canonical_csv_with_dedup_and_one_sided_rows() -> None:
    rows = list(csv.DictReader(io.StringIO(recorded().contents()[TAPE_FILE])))
    assert ",".join(rows[0].keys()) == TAPE_HEADER
    assert [(r["ts_ns"], r["kind"]) for r in rows] == [("5", "book"), ("7", "trade"), ("7", "book")]
    assert rows[1]["trade_px"] == "101"
    assert rows[1]["aggressor"] == "B"
    assert rows[2]["bid_px"] == ""  # one-sided book
    assert rows[2]["ask_qty"] == "2"


def test_latent_and_labeled_outputs() -> None:
    contents = recorded().contents()
    assert contents[LATENT_FILE].splitlines()[1] == "0,100.123457,calm"
    labeled = list(csv.DictReader(io.StringIO(contents[LABELED_FILE])))
    assert labeled == [
        {
            "ts_ns": "7",
            "px": "101",
            "qty": "2",
            "aggressor": "B",
            "taker": "informed",
            "taker_label": "informed",
            "maker": "liquidity",
            "maker_label": "exogenous",
        }
    ]


def test_counts_digest_and_write(tmp_path: Path) -> None:
    rec = recorded()
    assert rec.row_counts() == {TAPE_FILE: 3, LATENT_FILE: 1, LABELED_FILE: 1}
    assert rec.digest() == recorded().digest()
    other = recorded()
    other.on_latent(Nanos(10), 100.0, "calm")
    assert other.digest() != rec.digest()
    written = rec.write(tmp_path / "out")
    assert written == rec.file_digests()
    assert (tmp_path / "out" / TAPE_FILE).read_text(encoding="utf-8") == rec.contents()[TAPE_FILE]
