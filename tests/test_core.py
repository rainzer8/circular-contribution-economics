"""Smoke tests for the CCE simulation engine.

Run with: python -m pytest tests/ -v
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
from agent import AgentPopulation, CceAgent
from disaster_injector import HistoricalDisasterInjector
from network import AntiCollusionFilter


def test_agent_utility():
    """CRRA utility should return finite values."""
    agent = CceAgent(agent_id=0)
    u = agent.utility()
    assert np.isfinite(u)
    assert u < 10.0  # reasonable range


def test_agent_decay():
    """Decay should reduce points and return evaporated volume."""
    agent = CceAgent(agent_id=0, contribution_points=100.0)
    evaporated = agent.decay_points(0.10)
    assert abs(agent.points - 90.0) < 1e-6
    assert abs(evaporated - 10.0) < 1e-6


def test_population_init():
    """Initial population should have Gini ≈ 0.48."""
    pop = AgentPopulation(n_agents=1000, seed=42)
    gini = pop.gini()
    assert 0.40 < gini < 0.55, f"Expected Gini ~0.48, got {gini:.4f}"


def test_gini_perfect_equality():
    """Perfect equality should give Gini = 0."""
    pop = AgentPopulation(n_agents=100, seed=42)
    pop.points = np.ones(100)
    assert abs(pop.gini()) < 1e-10


def test_gini_max_inequality():
    """One person owns everything should give Gini ≈ 1."""
    pop = AgentPopulation(n_agents=100, seed=42)
    pts = np.zeros(100)
    pts[0] = 1.0
    pop.points = pts
    gini = pop.gini()
    assert gini > 0.95, f"Expected Gini ≈ 1, got {gini:.4f}"


def test_disaster_injector():
    """Disaster injector should apply shocks."""
    injector = HistoricalDisasterInjector(seed=42)
    pts = np.ones(1000) * 100.0

    # 2026 AI shock should reduce points
    pts_after, shocked = injector.inject(2026, pts)
    assert shocked
    assert np.mean(pts_after) < np.mean(pts)

    # Non-disaster year should keep points
    pts2, shocked2 = injector.inject(1950, np.ones(1000) * 100.0)
    assert np.isclose(np.mean(pts2), 100.0, rtol=0.02)


def test_anti_collusion_entropy():
    """Collusion ring should have lower entropy than normal agents."""
    rng = np.random.default_rng(42)
    N = 100

    normal = rng.dirichlet(np.ones(N), size=90) * 5
    collusion = np.zeros((10, N))
    collusion[:, 90:100] = rng.poisson(20, (10, 10))
    tx = np.vstack([normal, collusion])

    acf = AntiCollusionFilter(seed=42)
    entropy = acf.compute_transaction_entropy(tx)

    assert entropy[:90].mean() > entropy[90:].mean(), \
        "Collusion ring entropy should be lower"


def test_anti_collusion_degradation():
    """Weight degradation should penalize collusion."""
    rng = np.random.default_rng(42)
    N = 50
    # Dense collusion ring — transactions concentrated within ring
    tx = rng.dirichlet(np.ones(N), size=N) * 5
    # Collusion ring: 99% of tx within the ring
    for i in range(40, 50):
        tx[i, 40:50] = rng.poisson(200, 10)
        tx[i, :40] = rng.poisson(1, 40)
    weights = np.ones((N, N))

    acf = AntiCollusionFilter(seed=42)
    filtered = acf.filter_collusion_weights(weights, tx)
    # Verify some degradation occurred (values changed from initial 1.0)
    assert np.any(filtered < 0.99), "Should have some degraded weights"
    assert filtered.shape == weights.shape


def test_full_simulation_smoke():
    """Full simulation should complete without errors."""
    from simulation import run_simulation
    results = run_simulation(
        n_families=200,
        n_cycles=120,
        inject_disasters=True,
        seed=42,
        quiet=True,
    )
    assert len(results["gini"]) == 120
    assert results["gini"][-1] < 0.55  # should reduce from initial 0.48
