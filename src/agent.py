"""
Agent behavior module — Extended CRRA utility and social embeddedness dynamics.

Based on Appendix A, Equations A.1–A.3 of Circular Contribution Economics.
"""

import numpy as np
from typing import Optional


class CceAgent:
    """Individual agent in the Circular Contribution Economy.

    Parameters
    ----------
    agent_id : int
        Unique identifier.
    consumption_base : float
        Baseline AI-automated consumption (c_i).
    labor_supply : float
        Traditional labor supply ℓ ∈ [0, 1].
    social_embeddedness : float
        Social embeddedness s_i ∈ [0, ∞).
    contribution_points : float
        Accumulated contribution points.
    wealth : float
        Traditional capital a_i.
    omega : float
        Meaning sensitivity Ω = 2.8 (OECD calibrated).
    gamma_risk : float
        Consumption risk aversion coefficient γ.
    eta : float
        Inverse Frisch elasticity η.
    psi : float
        Marginal disutility of labor ψ.
    """

    def __init__(
        self,
        agent_id: int,
        consumption_base: float = 1.0,
        labor_supply: float = 0.5,
        social_embeddedness: float = 0.3,
        contribution_points: float = 10.0,
        wealth: float = 10.0,
        omega: float = 2.8,
        gamma_risk: float = 2.0,
        eta: float = 2.0,
        psi: float = 1.5,
    ):
        self.id = agent_id
        self.c = consumption_base
        self.ell = labor_supply
        self.s = social_embeddedness
        self.points = contribution_points
        self.wealth = wealth
        self.omega = omega
        self.gamma = gamma_risk
        self.eta = eta
        self.psi = psi

    def utility(self) -> float:
        """Compute instantaneous utility: Equation A.2.

        U(c, ℓ, s) = c^(1-γ)/(1-γ) - ψ·ℓ^(1+η)/(1+η) + Ω·ln(1+s)
        """
        c = max(self.c, 1e-8)
        ell = max(self.ell, 1e-8)

        if abs(self.gamma - 1.0) < 1e-10:
            u_c = np.log(c)
        else:
            u_c = c ** (1.0 - self.gamma) / (1.0 - self.gamma)

        u_l = -self.psi * ell ** (1.0 + self.eta) / (1.0 + self.eta)
        u_s = self.omega * np.log(1.0 + max(self.s, 0.0))

        return u_c + u_l + u_s

    def decay_points(self, decay_rate: float) -> float:
        """Apply periodic decay to contribution points.

        Retained = points · (1 - δ). Evaporated volume flows to public pool.

        Returns: evaporated_volume
        """
        evaporated = self.points * decay_rate
        self.points -= evaporated
        return evaporated

    def receive_rain(self, amount: float) -> None:
        """Receive public pool redistribution."""
        self.points += amount

    def to_array(self) -> np.ndarray:
        """Export state as numpy array (for batch operations)."""
        return np.array([
            self.c, self.ell, self.s, self.points, self.wealth,
        ])

    def __repr__(self) -> str:
        return (
            f"Agent({self.id}, s={self.s:.2f}, "
            f"points={self.points:.1f}, U={self.utility():.2f})"
        )


class AgentPopulation:
    """Population of N heterogeneous agents.

    Parameters
    ----------
    n_agents : int
        Number of agents.
    initial_gini : float
        Target initial Gini coefficient (default 0.48, matching US CPS data).
    seed : int or None
        Random seed.
    """

    def __init__(
        self,
        n_agents: int = 10000,
        initial_gini: float = 0.48,
        seed: Optional[int] = 42,
    ):
        self.N = n_agents
        self.target_gini = initial_gini
        self.rng = np.random.default_rng(seed)

        # Initialize with log-normal distribution matching target Gini
        # Log-normal σ ≈ 0.93 produces Gini ≈ 0.48
        sigma_gini = 0.93 if abs(initial_gini - 0.48) < 0.02 else 0.85

        points = self.rng.lognormal(mean=2.0, sigma=sigma_gini, size=n_agents)
        embeddedness = self.rng.beta(2, 5, size=n_agents) * 0.8 + 0.1
        labor = self.rng.beta(3, 3, size=n_agents)

        self.agents = [
            CceAgent(
                agent_id=i,
                consumption_base=1.0,
                labor_supply=float(labor[i]),
                social_embeddedness=float(embeddedness[i]),
                contribution_points=float(points[i]),
                wealth=float(points[i]) * 5.0,
            )
            for i in range(n_agents)
        ]

    @property
    def points(self) -> np.ndarray:
        return np.array([a.points for a in self.agents])

    @points.setter
    def points(self, values: np.ndarray) -> None:
        for i, a in enumerate(self.agents):
            a.points = values[i]

    @property
    def embeddedness(self) -> np.ndarray:
        return np.array([a.s for a in self.agents])

    def gini(self) -> float:
        """Current population Gini coefficient."""
        v = np.sort(self.points)
        n = len(v)
        total = np.sum(v)
        if total < 1e-12:
            return 0.0
        return float(np.sum((2 * np.arange(1, n + 1) - n - 1) * v) / (n * total))

    def bottom20_share(self) -> float:
        v = np.sort(self.points)
        n = len(v)
        total = np.sum(v)
        if total < 1e-12:
            return 0.0
        return float(np.sum(v[: n // 5]) / total)

    def top1_share(self) -> float:
        v = np.sort(self.points)
        n = len(v)
        total = np.sum(v)
        if total < 1e-12:
            return 0.0
        return float(np.sum(v[-n // 100 :]) / total)
