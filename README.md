# Non-Isometric Holographic Encodings, BMV Dephasing Thresholds, and DFT Crossed-Product Benchmarks

Standalone, reproducible Python/SymPy/SciPy verification suite and accompanying technical note (`note/main.pdf`) proving three finite-dimensional quantitative bounds across holographic quantum information, gravitational entanglement witnesses, and crossed-product observer algebras.

## Quickstart

```bash
pip install -r requirements.txt
make verify     # runs all 3 standalone symbolic + numerical checks (~3.3 s, zero warnings)
make figures    # regenerates the 3 PDF+PNG figure pairs in figures/
make pdf        # compiles note/main.pdf (requires pdflatex)
```

Every verification script runs deterministically under `python3 -W error -B`, asserts published literature benchmarks before testing new bounds, supports `--no-write`, and hashes its entire JSON payload into `report_sha256_16` (excluding wall-clock timing).

---

## Claims, Literature Benchmarks, and Explicit Scope

| Category | Statement / Result | Verification Source | Audited `report_sha256_16` |
| :--- | :--- | :--- | :---: |
| **Literature Benchmark** | Akers et al. (2022) $\mathrm{U}(D)$ 2-design Weingarten moments & Haar MC (`D=64`, `N_mc=1500`); ADH (2015) `[[3,1,2]]_3` qutrit code; Feshbach–Schur resolvent & Choi PSD | `scripts/verify_non_isometric_ir_protection.py` | `4086f52b39f5fc16` |
| **Theorem 1 (Exact Finite-Dim)** | Deterministic Davis–Kahan / Feshbach–Schur IR protection: $\Vert I_{d_O} - U_{\mathrm{IR}}^\dagger P_0 U_{\mathrm{IR}}\Vert_2 \le (\lvert g\rvert \Vert Q_0 H_{\mathrm{int}}\Vert_2 / \gamma)^2$ for gapped Hermitian $H = H_O \otimes I_E + \Delta_{\mathrm{UV}} I_O \otimes H_E + g H_{\mathrm{int}}$ ($\gamma = \Delta_{\mathrm{UV}} - \delta_O - \lvert g\rvert \Vert H_{\mathrm{int}}\Vert_2 > 0$) | `scripts/verify_non_isometric_ir_protection.py` | `4086f52b39f5fc16` |
| **Numerical Scaling** | Crossover coupling $r_*(d_B)$ where deterministic IR distortion meets Haar scrambling $\sigma_{\mathrm{Haar}}(d_B, 8)$ scales as $d_B^{-1/4}$ (reaches $r_* d_B^{1/4} = 1.355$ at $d_B = 2048$) | `scripts/verify_non_isometric_ir_protection.py` | `4086f52b39f5fc16` |
| **Theorem 2 (Exact Closed-Form)** | Symbolic factorization $256\det(\rho^{T_B}) = -(1+2Vs-V^2)(V^2+2Vs-1)((1-V^2)^2+4V^2 s^2)$ proves exact dephased BMV PPT threshold $V_{\mathrm{crit}}^{\mathrm{PPT}}(\Delta\phi) = \sqrt{1+\sin^2(\Delta\phi/2)}-\sin(\Delta\phi/2)$ and $\sqrt{2}$ noise-tolerance gap over $W_2 = I - X\otimes X - Y\otimes Z$ as $\Delta\phi \to 0^+$ | `scripts/verify_bmv_ppt_threshold_and_petz.py` | `c9e2dba9825827a3` |
| **Literature Benchmark** | Unital dephasing Petz fidelity $\sqrt{(1+e^{-\sigma_\phi^2})/2}$ & non-unital $d=4$ Gibbs amplitude-damping ($\gamma \in [0.05, 0.90]$): exact fixed point $\mathcal{R}(\mathcal{E}(\sigma))=\sigma$ and universal JRSWW (2018) bound $F_{\mathrm{rot}} \ge e^{-\Delta D/2}$ | `scripts/verify_bmv_ppt_threshold_and_petz.py` | `c9e2dba9825827a3` |
| **Literature Benchmark** | Gibbons–Hawking (1977) $S_{\mathrm{GH}} \approx 3.31 \times 10^{122}\;\mathrm{nats}$; CLPW (2023) $[H+\hat{q}, a_{\mathrm{dressed}}(t)]=0$ & Gamma $D_{\mathrm{KL}}$; SdS cubic series & Nariai bound $\mu_N = 1/(3\sqrt{3})$ | `scripts/verify_clpw_finite_crossed_product.py` | `a260bcace3c2fa6b` |
| **Theorem 3 (Exact Finite-Dim)** | Single-seam identity on finite-$N_C$ DFT clock registers: commutator error isolates to $k = N_C - 1 \mapsto 0$, vanishes for commensurable spectra ($8.50 \times 10^{-15}$), matches full matrices to $8.67 \times 10^{-19}$, and decays to $1.32 \times 10^{-22}$ at $N_C = 64$ | `scripts/verify_clpw_finite_crossed_product.py` | `a260bcace3c2fa6b` |

### Explicit Non-Claims
1. **Finite Type I vs. Continuum Type II\_1:** All matrix constructions in `verify_clpw_finite_crossed_product.py` act on finite-dimensional Type I Hilbert spaces; they regularize crossed-product dressing numerically and do **not** derive the continuum hyperfinite Type $\mathrm{II}_1$ factor of CLPW (2023).
2. **No AdS/CFT or $\Lambda$ Derivation:** No AdS/CFT boundary duality, infinite-volume continuum quantum field theory limit, derivation of the cosmological constant $\Lambda$, or microstate counting of $S_{\mathrm{GH}}$ is claimed.
3. **Weak-Field vs. Strong-Field Regimes:** Theorem 1 establishes deterministic stability of gapped IR subspaces when $g/\Delta_{\mathrm{UV}} \ll 1$; it does not negate Haar-like scrambling in strongly coupled black-hole interiors.

---

## Repository Layout

- `note/main.tex`, `note/main.pdf` — Self-contained 8-page technical note with complete proofs of Theorems 1–3.
- `scripts/` — Three standalone verification scripts + `generate_figures.py`.
- `data/` — Audited JSON reports (`results_*.json`) containing all SymPy expressions, Monte Carlo cross-checks, sweep tables, and deterministic hashes.
- `figures/` — 300-dpi PDF and PNG figures generated exclusively from `data/*.json`.
- `.github/workflows/verify.yml` — Continuous integration workflow running `make verify && make figures` on Python 3.11 and 3.12.

## License

- Source code (`scripts/*.py`, `Makefile`): **MIT License** ([`LICENSE`](LICENSE))
- Manuscripts, figures, and JSON datasets (`note/*`, `figures/*`, `data/*`): **CC BY 4.0** ([`LICENSE-DOCS`](LICENSE-DOCS))
