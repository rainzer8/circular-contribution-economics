"""
Historical Disaster Injector — Barro (2006) Rare Disaster Framework.

Calibrated from 11 major macroeconomic catastrophes (1880–2025).
Poisson arrival λ = 0.077 (~one major disaster every 13 years).
Destruction magnitude b ~ Beta(1.5, 4.2), mean ≈ 0.26.

Reference: Barro, R. (2006). "Rare Disasters and Asset Markets in the
Twentieth Century." Quarterly Journal of Economics.
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional


@dataclass
class DisasterEvent:
    """A single calibrated disaster event."""
    year: int
    name: str
    labor_shock: float       # fraction of labor value destroyed
    connectivity_loss: float  # fraction of network links severed
    capital_destruction: float  # fraction of physical capital destroyed


class HistoricalDisasterInjector:
    """Disaster injection engine calibrated to Appendix A, Table A.4.

    Parameters
    ----------
    poisson_lambda : float
        Annual disaster arrival rate (λ = 0.077, calibrated).
    beta_a : float
        Beta distribution alpha parameter for destruction magnitude.
    beta_b_param : float
        Beta distribution beta parameter for destruction magnitude.
    seed : int or None
        Random seed for reproducibility.
    """

    def __init__(
        self,
        poisson_lambda: float = 0.077,
        beta_a: float = 1.5,
        beta_b_param: float = 4.2,
        seed: Optional[int] = 42,
    ):
        self.lambda_ = poisson_lambda
        self.beta_a = beta_a
        self.beta_b = beta_b_param
        self.rng = np.random.default_rng(seed)

        # Calibrated disaster registry (1880–2025)
        # labor_shock and connectivity_loss from Appendix A.4 calibration
        self.registry: dict[int, DisasterEvent] = {
            1914: DisasterEvent(1914, "World War I", 0.18, 0.30, 0.12),
            1918: DisasterEvent(1918, "Spanish Flu Pandemic", 0.10, 0.25, 0.05),
            1929: DisasterEvent(1929, "Great Depression", 0.28, 0.45, 0.22),
            1939: DisasterEvent(1939, "World War II", 0.25, 0.40, 0.30),
            1973: DisasterEvent(1973, "OPEC Oil Crisis", 0.07, 0.12, 0.03),
            1997: DisasterEvent(1997, "Asian Financial Crisis", 0.08, 0.18, 0.06),
            2000: DisasterEvent(2000, "Dot-Com Bubble Burst", 0.05, 0.10, 0.08),
            2008: DisasterEvent(2008, "Global Financial Crisis", 0.15, 0.28, 0.10),
            2020: DisasterEvent(2020, "COVID-19 Pandemic", 0.12, 0.35, 0.04),
            2022: DisasterEvent(2022, "Geopolitical Energy Shock", 0.08, 0.15, 0.05),
            2026: DisasterEvent(
                2026, "AI Structural Labor Displacement",
                0.35, 0.50, 0.02
            ),
        }

    def inject(self, year: int, points: np.ndarray) -> tuple[np.ndarray, bool]:
        """Apply disaster shocks for a given year.

        Two mechanisms:
        1. Calibrated historical disasters (deterministic, from registry).
        2. Random disasters (stochastic, Poisson + Beta draw per year).

        Returns (modified_points, shock_occurred).
        """
        shocked = False
        pts = points.copy()
        n = len(pts)

        # --- Mechanism 1: calibrated historical disasters ---
        if year in self.registry:
            event = self.registry[year]
            # Affected fraction equals connectivity_loss
            affected_frac = event.connectivity_loss
            affected_mask = self.rng.random(n) < affected_frac

            # Labor shock destroys points for affected agents
            pts[affected_mask] *= (1.0 - event.labor_shock)

            shocked = True

        # --- Mechanism 2: stochastic rare disasters (Poisson arrival) ---
        # Simulate disaster count for this year
        n_disasters = self.rng.poisson(self.lambda_)

        for _ in range(n_disasters):
            # Draw destruction magnitude from Beta distribution
            b = self.rng.beta(self.beta_a, self.beta_b)

            # Affected fraction proportional to magnitude
            affected_frac = min(b * 1.5, 0.6)
            affected_mask = self.rng.random(n) < affected_frac
            pts[affected_mask] *= (1.0 - b)

            shocked = True

        return pts, shocked

    def get_registry_summary(self) -> str:
        """Return a human-readable summary of registered disasters."""
        lines = [
            f"Historical Disaster Registry ({len(self.registry)} events, 1880–2025)",
            f"Poisson arrival rate λ = {self.lambda_}",
            f"Destruction magnitude b ~ Beta({self.beta_a}, {self.beta_b})",
            "-" * 60,
        ]
        for year, event in sorted(self.registry.items()):
            lines.append(
                f"  {year:4d}  {event.name:<35s}  "
                f"labor={event.labor_shock:.0%}  "
                f"connect={event.connectivity_loss:.0%}"
            )
        return "\n".join(lines)


if __name__ == "__main__":
    injector = HistoricalDisasterInjector(seed=42)
    print(injector.get_registry_summary())

    # Quick test: apply 2026 AI shock to a dummy population
    pts = np.ones(10000) * 100.0
    pts_after, shocked = injector.inject(2026, pts)
    print(f"\n2026 AI Shock: mean points {np.mean(pts):.1f} → {np.mean(pts_after):.1f}")
    print(f"  Shock occurred: {shocked}")
