"""Abstract ModelAdapter interface guaranteeing strict JSON output contract & abstention."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Tuple


class ModelAdapter(ABC):
    name: str = "base"

    @abstractmethod
    def predict(
        self,
        source: str,
        n_param: str,
        *,
        budget: str = "1s",
        knee_resource: str = "time",
        ops_per_sec: float = 5e6,
        probe_summary: Dict[str, Any] | None = None,
        has_m: bool = False,
        abstain_threshold: float = 0.0,
    ) -> Tuple[str, Dict[str, Any]]:
        """Returns (raw_json_str, validated_dict) matching config/output_schema.json."""

    def param_count(self) -> int:
        return 0

    def artifact_bytes(self) -> int:
        return 0
