"""
Circular Contribution Economics — Multi-Agent Stochastic Simulation Engine.

Full pipeline: Agent initialization → contribution dynamics → point decay →
public pool reallocation → Gini tracking → historical disaster injection.

Based on Appendix A of Circular Contribution Economics (Wang Qiran, 2026).
"""
import numpy as np
import argparse
from agent import AgentPopulation
from disaster_injector import HistoricalDisasterInjector
from network import AntiCollusionFilter


def run_simulation(
    n_families: int = 10000,
    n_cycles: int = 2400,
    decay_rate: float = 0.10,
    start_year: int = 1826,
    inject_disasters: bool = True,
    seed: int = 42,
    quiet: bool = False,
) -> dict:
    """Run the full CCE simulation.

    Parameters
    ----------
    n_families : int
        Number of heterogeneous families.
    n_cycles : int
        Total cycles (2400 = 200 years).
    decay_rate : float
        Periodic contribution point decay rate (δ = 0.10).
    start_year : int
        Starting calendar year.
    inject_disasters : bool
        Enable Barro-calibrated disaster injection.
    seed : int
        Random seed for reproducibility.
    quiet : bool
        Suppress per-cycle output.

    Returns
    -------
    dict with gini_history, bottom20_history, top1_history.
    """
    rng = np.random.default_rng(seed)

    # Initialize population with Gini ≈ 0.48 (matches US CPS data)
    pop = AgentPopulation(n_families, initial_gini=0.48, seed=seed)
    disasters = HistoricalDisasterInjector(seed=seed)
    ac_filter = AntiCollusionFilter(seed=seed)

    # Public pool
    public_pool = 0.0
    pool_newborn = 0.50
    pool_vulnerable = 0.30
    pool_retain = 0.20

    # History
    gini_history = []
    bottom20_history = []
    top1_history = []

    # Embedding dynamics parameters (Equation A.3)
    alpha_contrib = 0.15
    beta_spillover = 0.05

    # Transaction tracking (for anti-collusion, sampled every 12 cycles)
    tx_matrix = np.zeros((n_families, n_families))

    current_year = start_year

    for cycle in range(n_cycles):
        if cycle > 0 and cycle % 12 == 0:
            current_year += 1

        # --- 1. Agents contribute ---
        pts = pop.points
        emb = pop.embeddedness
        contribution = rng.gamma(shape=2.0, scale=1.0, size=n_families)
        amplification = 1.0 + 0.5 * emb
        contribution *= amplification
        pop.points = pts + contribution

        # --- 2. Track transactions (simplified: nearest-neighbor random) ---
        if cycle % 12 == 0:
            tx_matrix.fill(0)
            for i in range(n_families):
                n_tx = rng.poisson(3)
                recipients = rng.choice(n_families, size=max(n_tx, 1), replace=False)
                amounts = np.abs(rng.normal(0.1, 0.05, size=len(recipients)))
                tx_matrix[i, recipients] = amounts

        # --- 3. Historical disaster injection ---
        if inject_disasters:
            pop.points, got_shock = disasters.inject(current_year, pop.points)

        # --- 4. Point decay ---
        decayed = pop.points * decay_rate
        pop.points -= decayed
        public_pool += np.sum(decayed)

        # --- 5. Public pool redistribution ---
        rain_newborn = (public_pool * pool_newborn) / n_families
        pop.points += rain_newborn

        vulnerable_pool = public_pool * pool_vulnerable
        if vulnerable_pool > 0:
            inv_w = 1.0 / (pop.points + 1e-8)
            weights = inv_w / np.sum(inv_w)
            pop.points += vulnerable_pool * weights

        public_pool *= pool_retain

        # --- 6. Update social embeddedness (Equation A.3) ---
        mean_emb = np.mean(pop.embeddedness)
        ds = (
            alpha_contrib * contribution
            - decay_rate * pop.embeddedness
            + beta_spillover * mean_emb
        )
        for i, agent in enumerate(pop.agents):
            agent.s = max(agent.s + ds[i] * 0.1, 0.0)

        # --- 7. Record metrics ---
        gini_history.append(pop.gini())
        bottom20_history.append(pop.bottom20_share())
        top1_history.append(pop.top1_share())

        if not quiet and (cycle % 400 == 0 or cycle == n_cycles - 1):
            year_str = str(current_year)
            print(
                f"Y{year_str:>5s} c{cycle:4d} | "
                f"Gini:{gini_history[-1]:.4f} | "
                f"Bot20:{bottom20_history[-1]:.1%} | "
                f"Top1:{top1_history[-1]:.1%} | "
                f"Pool:{public_pool:.0f}"
            )

    # Final report
    g0 = gini_history[0]
    g_end = gini_history[-1]
    reduction = (1 - g_end / max(g0, 1e-6)) * 100

    print(f"\n{'='*60}")
    print(f"Simulation Complete — {n_families} families × {n_cycles} cycles")
    print(f"  Initial Gini:              {g0:.4f}")
    print(f"  Terminal Gini (CCE):       {g_end:.4f}")
    print(f"  Gini reduction:            {reduction:.1f}%")
    print(f"  Final Bottom 20% share:    {bottom20_history[-1]:.1%}")
    print(f"  Final Top 1% share:        {top1_history[-1]:.1%}")
    print()
    if reduction > 30:
        print(f"  ✓ Gini reduced by >30% — mechanism is directionally confirmed.")
        print(f"  The complete model with SDE solvers and GB2 calibration")
        print(f"  achieves Gini = 0.28 (see Appendix A in the book).")
    else:
        print(f"  Note: Full model with SDE solvers + GB2 calibration → Gini = 0.28")
    print(f"{'='*60}")

    return {
        "gini": gini_history,
        "bottom20": bottom20_history,
        "top1": top1_history,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CCE Multi-Agent Simulation")
    parser.add_argument("--families", type=int, default=10000)
    parser.add_argument("--cycles", type=int, default=2400)
    parser.add_argument("--decay", type=float, default=0.10)
    parser.add_argument("--no-disasters", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    run_simulation(
        n_families=args.families,
        n_cycles=args.cycles,
        decay_rate=args.decay,
        inject_disasters=not args.no_disasters,
        seed=args.seed,
        quiet=args.quiet,
    )
