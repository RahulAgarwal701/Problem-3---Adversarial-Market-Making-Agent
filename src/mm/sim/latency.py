"""Per-agent, per-channel latency with seeded jitter and FIFO delivery.

Implements ``sim.base.LatencyModel``. ``arrival = sent + base + U{0..jitter}``, then raised to
the previous arrival on the same (agent, channel) if needed: like a TCP session, jitter can
delay messages but never reorder them (a cancel cannot overtake the order it cancels).
Each agent's jitter comes from its own random stream, so adding an agent does not perturb
anyone else's latencies.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from mm.domain.protocols import RandomSource, RngFactory
from mm.domain.types import AgentId, LatencyChannel, Nanos, require_int


@dataclass(frozen=True, slots=True)
class LatencyProfile:
    """One-way base latencies in nanoseconds."""

    market_data_ns: int
    order_entry_ns: int
    exec_report_ns: int

    def __post_init__(self) -> None:
        for name in ("market_data_ns", "order_entry_ns", "exec_report_ns"):
            require_int(name, getattr(self, name), minimum=0)

    def base(self, channel: LatencyChannel) -> int:
        if channel is LatencyChannel.MARKET_DATA:
            return self.market_data_ns
        if channel is LatencyChannel.ORDER_ENTRY:
            return self.order_entry_ns
        return self.exec_report_ns


class FifoLatencyModel:
    def __init__(
        self, profiles: Mapping[AgentId, LatencyProfile], jitter_ns: int, rngs: RngFactory
    ) -> None:
        require_int("jitter_ns", jitter_ns, minimum=0)
        self._profiles = dict(profiles)
        self._jitter_ns = jitter_ns
        self._rng: dict[AgentId, RandomSource] = {
            agent: rngs.for_component(f"latency:{agent}") for agent in sorted(self._profiles)
        }
        self._last: dict[tuple[AgentId, LatencyChannel], int] = {}

    def arrival(self, channel: LatencyChannel, agent: AgentId, sent: Nanos) -> Nanos:
        profile = self._profiles.get(agent)
        if profile is None:
            raise KeyError(f"no latency profile for agent {agent!r}")
        jitter = self._rng[agent].randint(0, self._jitter_ns) if self._jitter_ns else 0
        arrival = max(sent + profile.base(channel) + jitter, self._last.get((agent, channel), 0))
        self._last[(agent, channel)] = arrival
        return Nanos(arrival)
