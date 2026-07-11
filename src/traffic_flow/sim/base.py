from __future__ import annotations

from typing import Any, Protocol


class SimulatorProtocol(Protocol):
    def reset(self) -> dict[str, Any]:
        ...

    def step(self, actions: dict[str, int] | None = None) -> int:
        ...

    def observe(self) -> dict[str, Any]:
        ...

    def metrics(self) -> dict[str, Any]:
        ...
