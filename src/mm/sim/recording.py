"""Records a simulation as CSV text and a SHA-256 digest. Implements ``SimulationObserver``.

Three outputs (format documented in data/sample/README.md):

* ``market_tape.csv``: the public tape in the canonical replay format (trades, then the book
  top they produced; a book row only when the top changes);
* ``latent_path.csv``: the true price (6 decimals) and regime at every step (ground truth);
* ``trades_labeled.csv``: every execution with both owners and ground-truth flow labels.

The digest covers all three in a fixed order, so two runs are identical iff digests match.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from mm.domain.book_events import BookEvent, Execution
from mm.domain.events import PriceLevel
from mm.domain.types import Nanos, Side
from mm.sim.base import MarketUpdate

TAPE_FILE: Final = "market_tape.csv"
LATENT_FILE: Final = "latent_path.csv"
LABELED_FILE: Final = "trades_labeled.csv"
TAPE_HEADER: Final = "ts_ns,kind,bid_px,bid_qty,ask_px,ask_qty,trade_px,trade_qty,aggressor"
LATENT_HEADER: Final = "ts_ns,latent_ticks,regime"
LABELED_HEADER: Final = "ts_ns,px,qty,aggressor,taker,taker_label,maker,maker_label"
_AGGRESSOR: Final = {Side.BID: "B", Side.ASK: "S"}


def _level(level: PriceLevel | None) -> str:
    return "," if level is None else f"{level.px},{level.qty}"


class TapeRecorder:
    def __init__(self) -> None:
        self._tape: list[str] = [TAPE_HEADER]
        self._latent: list[str] = [LATENT_HEADER]
        self._labeled: list[str] = [LABELED_HEADER]
        self._last_top: tuple[PriceLevel | None, PriceLevel | None] | None = None

    def on_latent(self, ts: Nanos, price: float, regime: str) -> None:
        self._latent.append(f"{ts},{price:.6f},{regime}")

    def on_book_events(self, ts: Nanos, events: Sequence[BookEvent]) -> None:
        for event in events:
            if isinstance(event, Execution):
                maker, taker = event.maker_fill, event.taker_fill
                self._labeled.append(
                    f"{ts},{event.px},{event.qty},{_AGGRESSOR[event.aggressor]},"
                    f"{taker.owner},{maker.counterparty_label.value},"
                    f"{maker.owner},{taker.counterparty_label.value}"
                )

    def on_market_update(self, update: MarketUpdate) -> None:
        for trade in update.trades:
            self._tape.append(
                f"{update.ts},trade,,,,,{trade.px},{trade.qty},{_AGGRESSOR[trade.aggressor]}"
            )
        top = (update.book.bid, update.book.ask)
        if top != self._last_top:
            self._last_top = top
            self._tape.append(f"{update.ts},book,{_level(top[0])},{_level(top[1])}")

    def contents(self) -> dict[str, str]:
        return {
            TAPE_FILE: "\n".join(self._tape) + "\n",
            LATENT_FILE: "\n".join(self._latent) + "\n",
            LABELED_FILE: "\n".join(self._labeled) + "\n",
        }

    def row_counts(self) -> dict[str, int]:
        return {name: text.count("\n") - 1 for name, text in self.contents().items()}

    def file_digests(self) -> dict[str, str]:
        return {
            name: hashlib.sha256(text.encode("utf-8")).hexdigest()
            for name, text in self.contents().items()
        }

    def digest(self) -> str:
        combined = hashlib.sha256()
        for name, file_digest in self.file_digests().items():
            combined.update(f"{name}:{file_digest}\n".encode())
        return combined.hexdigest()

    def write(self, out_dir: Path) -> dict[str, str]:
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, text in self.contents().items():
            (out_dir / name).write_text(text, encoding="utf-8", newline="\n")
        return self.file_digests()
