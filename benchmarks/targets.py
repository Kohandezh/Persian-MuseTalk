"""Optional study thresholds. Set these before evaluating a model."""

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class KpiTarget:
    name: str
    comparator: str
    threshold: Optional[float] = None

    def passes(self, value: Optional[float]) -> Optional[bool]:
        """Return None for missing observations or unspecified thresholds."""
        if value is None or self.threshold is None:
            return None
        if self.comparator == "<":
            return value < self.threshold
        if self.comparator == ">":
            return value > self.threshold
        if self.comparator == ">=":
            return value >= self.threshold
        raise ValueError(f"Unknown comparator: {self.comparator}")


KPI_TARGETS = {
    "KPI-01": KpiTarget("Latency (ms)", "<"),
    "KPI-02": KpiTarget("LSE-D", "<"),
    "KPI-03": KpiTarget("LSE-C", ">"),
    "KPI-04": KpiTarget("FID", "<"),
    "KPI-05": KpiTarget("SSIM", ">"),
    "KPI-06": KpiTarget("MOS", ">", 4.0),  # Example for the included study
    "KPI-07": KpiTarget("Inference frames per second", ">="),
}
