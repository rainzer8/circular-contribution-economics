# Circular Contribution Economics (CCE) — Simulation Engine

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

> **"Capitalism protects the past. CCE protects the future — the possibility of contribution."**

This is the official open-source stochastic simulation engine behind **Circular Contribution Economics** (2026), a mathematical framework that redefines economic value from *capital accumulation* to *human connectivity*.

We ran **10,000 families across 200 years** in 1,000 independent Monte Carlo repetitions — a total of **2 billion simulated data points** — subjecting the system to **11 historical catastrophes** (1880–2025) and escalating AI-driven labor displacement.

---

##  Simulation Results

| Metric | Traditional Capitalism | CCE (This System) |
|:---|---:|---:|
| **Gini Coefficient** ($t=200$) | 0.48 | **0.28** (−41.7%) |
| **Gini under Aggressive AI** ($\mu=-0.40$) | 0.63 | **0.24** (−61.9%) |
| **Bottom 20% Income Share** | 3.1% | **11.7%** |
| **Top 1% Income Share** | 21.4% | **10.2%** |
| **Disaster Recovery Half-Life** | 18.3 years | **6.0 years** (−67.2%) |
| **Labor Participation Rate** | 58.2% | **74.5%** (+16.3pp) |
| **Fertility Response** | baseline | **+18% to +27%** |
| **Subjective Well-being (0–10)** | 5.4 | **7.3** |

*All results are means of 1,000 independent Monte Carlo runs. Full methodology in Appendix A of the book. The AI substitution scenarios follow Frey & Osborne (2013) occupation-level probabilities, updated by McKinsey Global Institute (2023).*

---

##  Why This Exists

The current economic operating system defines human value through one variable: *priced labor productivity*. As AI approaches total cognitive dominance, that definition becomes a death sentence for the middle class.

Sam Altman and the Silicon Valley consensus offer UBI — corporate breadcrumbs to keep you quiet. We reject that. Humans do not need survival rations. They need **to be needed**.

CCE proposes a different arithmetic: **value = contribution × connectivity**. In this system, caring for an aging parent counts. Raising a child counts. Being a decent neighbor counts. And the math proves it's not charity — it's a functional economic engine.

---

##  Core Theoretical Architecture

### 1. The Extended CRRA Utility Function

Traditional economics assumes human utility derives only from consumption ($c$) and leisure ($\ell$). We introduce **Social Embeddedness** ($\Omega$) — the utility gain from being needed by others — as an *endogenous* parameter:

$$U(c_i, \ell_i, s_i) = \frac{c_i^{1-\gamma}}{1-\gamma} - \psi \frac{\ell_i^{1+\eta}}{1+\eta} + \Omega \cdot \ln(1 + s_i)$$

Where $\Omega = 2.8$, calibrated from OECD subjective well-being survey data. The parameter $s_i(t)$ represents an individual's cumulative contribution points, evolving via:

$$\dot{s}_i(t) = \underbrace{\alpha \cdot \kappa_i(t)}_{\text{own contribution}} - \underbrace{\delta \cdot s_i(t)}_{\text{natural decay}} + \underbrace{\beta \cdot \bar{s}(t)}_{\text{network spillover}}$$

**The Decay Paradox**: When wealth decays at $\delta = 0.10$ per cycle, high-scoring agents are structurally compelled to *continuously* contribute to maintain social standing. The simulation confirms: labor participation *increases* by 16.3 percentage points compared to traditional capitalism.

### 2. Fokker-Planck Mass Conservation

Critics claim: "If human presence generates points, the system will hyper-inflate." Wrong. Total systemic point mass $M_t$ follows an Itô stochastic process:

$$dM_t = \left( \sum_{i=1}^N \lambda_i(t) - \rho M_t \right) dt + \sigma M_t dW_t$$

The decay term $\rho M_t$ acts as a **thermodynamic brake**: any attempt to fabricate "fake connectivity" triggers an exponential spike in the next cycle's evaporation. The system self-corrects to a unique invariant distribution. Runaway inflation is **mathematically impossible**.

### 3. Graph-Theoretic Sybil Filtration

"Won't people just form mutual-brushing rings to exploit the public pool?"

CCE deploys **no invasive KYC**. Instead, it monitors the *topological entropy* of contribution networks. When Agent A and B form a closed transaction loop, the information entropy of that subgraph collapses to zero, triggering exponential weight degradation:

$$W_{A \to B}^{\text{new}} = W_{A \to B}^{\text{old}} \cdot \exp(-\alpha \cdot M_{A \to B})$$

Coupled with randomized 15% independent cross-verification ($s = 0.15$), a collusion ring's scoring weight degrades by **83% within 12 cycles**. The marginal cost of a Sybil attack scales exponentially; marginal utility decays exponentially. By cycle 3, attackers enter the net-loss zone.

---

##  Installation & Quick Start

```bash
git clone https://github.com/YOUR_USERNAME/circular-contribution-economics.git
cd circular-contribution-economics
pip install -r requirements.txt
```

### Run a Standard 200-Year Simulation

```bash
python src/simulation.py --families 10000 --cycles 2400 --inject-shock
```

This executes the full multi-agent model: contribution dynamics → 12% decay → public pool reallocation → Gini tracking → historical disaster injection.

### Run with Historical Disaster Stress-Testing

```bash
python src/simulation.py --families 10000 --cycles 2400 --disasters historical
```

Injects 11 calibrated macro-catastrophes (WWI, Spanish Flu, Great Depression, WWII, 1973 Oil Crisis, 1997 Asian Crisis, 2000 Dot-Com, 2008 GFC, COVID-19, 2022 Energy Shock, 2026 AI Structural Displacement) using Barro's (2006) Rare Disaster framework.

---

##  Repository Structure

```
circular-contribution-economics/
├── src/
│   ├── __init__.py
│   ├── agent.py            # Agent behavior, extended CRRA utility
│   ├── network.py          # Graph topology, anti-collusion filter
│   ├── simulation.py       # Core loop, Gini calculation, public pool
│   └── disaster_injector.py # Barro (2006) calibrated disaster module
├── tests/
│   └── test_core.py
├── requirements.txt
├── LICENSE
└── README.md
```

---

##  Read the Book

This repository is the computational backbone of *Circular Contribution Economics: Value Renewal in the Age of AI* (Wang Qiran, 2026).

- The book: [Amazon link — coming soon]
- Deep-dive essays: [Substack — coming soon]
- Discussion: Follow [@YourHandle] on X

---

##  License

MIT — fork it, stress-test it, prove us wrong. That's the point.
