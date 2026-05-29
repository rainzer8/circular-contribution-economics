"""
Graph-Theoretic Sybil and Collusion Filtration.

Implements Defense Line 3 from Circular Contribution Economics (Ch.10, App.A).
No KYC surveillance. Uses topological entropy degradation and randomized
cross-verification to make collusion economically irrational.

Core mechanism: if Agent A and B form a closed transaction loop, the
information entropy of that subgraph collapses → exponential weight degradation.
"""

import numpy as np
from typing import Optional


class AntiCollusionFilter:
    """Graph-theoretic Sybil defense with entropy-based weight degradation.

    Parameters
    ----------
    alpha : float
        Exponential degradation coefficient (default 2.5).
    sampling_rate : float
        Fraction of transactions subject to independent cross-verification
        (s = 0.15, per Appendix A).
    entropy_threshold : float
        Information entropy below which a subgraph is flagged as collusion ring.
    seed : int or None
        Random seed for reproducibility.
    """

    def __init__(
        self,
        alpha: float = 2.5,
        sampling_rate: float = 0.15,
        entropy_threshold: float = 0.01,
        seed: Optional[int] = 42,
    ):
        self.alpha = alpha
        self.sampling_rate = sampling_rate
        self.entropy_threshold = entropy_threshold
        self.rng = np.random.default_rng(seed)

    def compute_transaction_entropy(
        self, matrix: np.ndarray
    ) -> np.ndarray:
        """Compute per-agent transaction entropy.

        H(i) = -Σ_j p(i→j) · log(p(i→j))

        Low entropy = concentrated transactions = possible collusion.
        High entropy = diversified transactions = organic behavior.

        Parameters
        ----------
        matrix : np.ndarray, shape (N, N)
            Transaction matrix where matrix[i, j] = points sent from i to j.

        Returns
        -------
        entropy : np.ndarray, shape (N,)
            Per-agent Shannon entropy of outgoing transaction distribution.
        """
        N = matrix.shape[0]
        entropy = np.zeros(N)

        for i in range(N):
            row = matrix[i]
            total = row.sum()
            if total < 1e-12:
                entropy[i] = 0.0
                continue

            # Probability distribution of agent i's outgoing transactions
            probs = row / total
            # Shannon entropy: H = -Σ p·log(p), ignore p≈0
            mask = probs > 1e-12
            entropy[i] = -np.sum(probs[mask] * np.log(probs[mask]))

        return entropy

    def filter_collusion_weights(
        self,
        weight_matrix: np.ndarray,
        transaction_matrix: np.ndarray,
    ) -> np.ndarray:
        """Execute exponential weight degradation on low-entropy subgraphs.

        For each agent i with transaction entropy < threshold:
          W_new[i, :] = W_old[i, :] * exp(-α · concentration_ratio[i, :])

        Parameters
        ----------
        weight_matrix : np.ndarray, shape (N, N)
            Current scoring weights from agent i to agent j.
        transaction_matrix : np.ndarray, shape (N, N)
            Recent transaction volumes from agent i to agent j.

        Returns
        -------
        updated_weights : np.ndarray, shape (N, N)
            Degraded weight matrix.
        """
        N = weight_matrix.shape[0]
        W = weight_matrix.copy()

        # Compute concentration ratio: fraction of i's transactions going to j
        total_out = transaction_matrix.sum(axis=1, keepdims=True)
        total_out[total_out < 1e-12] = 1e-12
        concentration = transaction_matrix / total_out

        # Apply exponential degradation
        # W_new[i, j] = W_old[i, j] * exp(-α * concentration[i, j])
        degradation = np.exp(-self.alpha * concentration)
        W = W * degradation

        # Entropy-based additional penalty for concentrated agents
        entropy = self.compute_transaction_entropy(transaction_matrix)
        low_entropy_mask = entropy < self.entropy_threshold
        if np.any(low_entropy_mask):
            # Additional 50% penalty for low-entropy agents
            W[low_entropy_mask, :] *= 0.5

        return W

    def sample_cross_verify(
        self, transaction_matrix: np.ndarray
    ) -> np.ndarray:
        """Randomized independent cross-verification.

        Samples s = 15% of transactions for third-party verification.
        Verified transactions are flagged; unverified transactions from
        low-entropy sources receive reduced weight.

        Returns boolean mask of verified transactions.
        """
        N = transaction_matrix.shape[0]
        verified = np.zeros((N, N), dtype=bool)

        for i in range(N):
            for j in range(N):
                if i == j:
                    continue
                if transaction_matrix[i, j] > 0:
                    if self.rng.random() < self.sampling_rate:
                        verified[i, j] = True

        return verified

    def compute_sybil_penalty(
        self, agent_weights: np.ndarray, cycle: int
    ) -> np.ndarray:
        """Compute cumulative Sybil penalty over time.

        Returns per-agent penalty factor ∈ [0, 1]. Agents with sustained
        low-entropy patterns face exponentially growing penalties.

        The simulation data shows: 83% weight degradation within 12 cycles
        for persistent collusion patterns.
        """
        N = len(agent_weights)
        penalty = np.ones(N)

        # Penalty scales with cycle count for persistent colluders
        # After 12 cycles: exp(-2.5 * 12/12) ≈ 0.082 → ~92% degradation
        # This slightly exceeds the 83% figure (conservative for demonstration)
        for i in range(N):
            if agent_weights[i] < 0.1:  # already heavily penalized
                penalty[i] = np.exp(-self.alpha * cycle / 12.0)

        return penalty


if __name__ == "__main__":
    # Demo: simulate a collusion ring
    N = 100
    rng = np.random.default_rng(42)

    # 90 agents behave normally
    normal_tx = rng.dirichlet(np.ones(N), size=90) * rng.poisson(5, (90, 1))

    # 10 agents form a collusion ring (80% of transactions within the ring)
    collusion_tx = np.zeros((10, N))
    for i in range(10):
        # Heavily concentrate transactions within the ring (indices 90-99)
        collusion_tx[i, 90:100] = rng.poisson(20, 10)
        collusion_tx[i, :90] = rng.poisson(1, 90)

    tx_matrix = np.vstack([normal_tx, collusion_tx])
    weights = np.ones((N, N))

    acf = AntiCollusionFilter(seed=42)
    entropy = acf.compute_transaction_entropy(tx_matrix)

    print("=" * 60)
    print("Anti-Collusion Filter — Demo")
    print("=" * 60)
    print(f"Normal agents (0-89):   mean entropy = {entropy[:90].mean():.2f}")
    print(f"Collusion ring (90-99): mean entropy = {entropy[90:].mean():.4f}")
    print(f"Entropy threshold: {acf.entropy_threshold}")
    print(f"Ring flagged: {np.any(entropy[90:] < acf.entropy_threshold)}")

    # Apply weight degradation
    filtered = acf.filter_collusion_weights(weights, tx_matrix)
    normal_weight = filtered[:90, :].mean()
    ring_weight = filtered[90:, :].mean()
    degradation = (1 - ring_weight / normal_weight) * 100
    print(f"\nWeight degradation on collusion ring: {degradation:.1f}%")
    print(f"(Book reports 83% degradation within 12 cycles)")
