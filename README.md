# Finite-Dimensional Non-Isometric, BMV-PPT, and Discrete-Clock Benchmarks

Compact, reproducible Python/SymPy/SciPy verification suite and accompanying 8-page technical note (`note/main.pdf`) assembling published literature benchmarks alongside three elementary finite-dimensional observations (**Lemmas 1–2** and **Proposition 1**).

## Quickstart

```bash
pip install -r requirements.txt
make verify     # runs all 3 standalone verification scripts (~4.3 s, zero warnings)
make figures    # regenerates deterministic 300-dpi PDF+PNG figures in figures/
make pdf        # compiles note/main.pdf (requires pdflatex)
```

Every verification script runs deterministically under `python3 -W error -B`, checks published benchmarks first, supports `--no-write`, and hashes its entire JSON report into `report_sha256_16` (excluding wall-clock timing). Exact algebraic/matrix checks (`< 1e-12`) are kept strictly separate from Monte Carlo (`1.6%–3.1%` at `N_mc = 1500`) and 100-state random-ensemble checks.

---

## Claims, Literature Benchmarks, and Explicit Scope

| Category | Statement / Result | Verification Source | Audited `report_sha256_16` |
| :--- | :--- | :--- | :---: |
| **Literature Benchmark** | ADH (2015) `[[3,1,2]]_3` qutrit code & Knill–Laflamme checks (`< 4.5e-16`), Feshbach–Schur resolvent (`5.03e-16`), `Tr_E` SVD (`rank=16`, `nullity=240`) | `scripts/verify_non_isometric_ir_protection.py` | `ee604b79e06fac76` |
| **Symbolic 2-Design** | Exact SymPy $\mathrm{U}(D)$ Weingarten moments motivated by Akers et al. (2022) & Haar MC (`D=64`, `N_mc=1500`, rel. err. `1.6%–3.1%`) | `scripts/verify_non_isometric_ir_protection.py` | `ee604b79e06fac76` |
| **Lemma 1 (Davis–Kahan)** | One-sided Sylvester bound $\Vert I_{d_O} - U_{\mathrm{IR}}^\dagger P_0 U_{\mathrm{IR}}\Vert_2 \le (\lvert g\rvert \Vert Q_0 H_{\mathrm{int}}\Vert_2 / \gamma)^2$ for $\gamma = \Delta_{\mathrm{UV}} - \delta_O - \lvert g\rvert \Vert H_{\mathrm{int}}\Vert_2 > 0$; `0/500` fuzz violations (`max dist/bound = 0.999646`) | `scripts/verify_non_isometric_ir_protection.py` | `ee604b79e06fac76` |
| **Illustrative Scaling** | Single-vector $16\mathrm{D}$ defect equated to Haar single-vector std $\sigma_{\mathrm{Haar}}(d_B, 8)$ gives $r_*(d_B) \propto d_B^{-1/4}$ by definition ($r_* d_B^{1/4} = 1.355$ for this $4\times 4$ model at $d_B=2048$); full Haar operator norm remains $O(1)$ | `scripts/verify_non_isometric_ir_protection.py` | `ee604b79e06fac76` |
| **Proposition 1 (BMV PPT)** | Symbolic factorization $256\det(\rho^{T_B}) = -(1+2Vs-V^2)(V^2+2Vs-1)((1-V^2)^2+4V^2 s^2)$ gives closed-form $V_{\mathrm{crit}}^{\mathrm{PPT}}(\Delta\phi) = \sqrt{1+\sin^2(\Delta\phi/2)}-\sin(\Delta\phi/2)$; 3-correlator witness $W_3 = I - X\otimes X - Y\otimes Z - Z\otimes Y$ ($\Vert T\Vert_* = V^2+2Vs > 1$) saturates exact PPT, while omitting $Z\otimes Y$ ($W_2$) causes a $\sqrt{2}$ small-phase penalty | `scripts/verify_bmv_ppt_threshold_and_petz.py` | `053354177cc6822f` |
| **Ensemble Benchmark** | Unital dephasing Petz fidelity $\sqrt{(1+e^{-\sigma_\phi^2})/2}$ & non-unital $d=4$ Gibbs ensemble (`100` states $\times$ `8` $\gamma$ = `800` pairs): `0/800` JRSWW bound violations; standard Petz beats raw channel on `43/100` ($\gamma=0.05$) to `70/100` ($\gamma=0.90$) states | `scripts/verify_bmv_ppt_threshold_and_petz.py` | `053354177cc6822f` |
| **Literature Benchmark** | Gibbons–Hawking (1977) $S_{\mathrm{GH}} \approx 3.31 \times 10^{122}\;\mathrm{nats}$; CLPW (2023) $[H+\hat{q}, a_{\mathrm{dressed}}(t)]=0$ & Gamma $D_{\mathrm{KL}}$; SdS cubic series & Nariai bound $\mu_N = 1/(3\sqrt{3})$ | `scripts/verify_clpw_finite_crossed_product.py` | `a28a88db9807e82d` |
| **Lemma 2 (Clock Seam)** | Elementary telescoping cyclic-shift identity on $\mathbb{C}^{N_C}$: commutator error isolates to $k = N_C - 1 \mapsto 0$, vanishes for commensurable spectra (`8.50e-15`), matches full matrices (`8.67e-19`), and decays with Gaussian tail ($1.32 \times 10^{-22}$ at $N_C=64$) | `scripts/verify_clpw_finite_crossed_product.py` | `a28a88db9807e82d` |

### Explicit Non-Claims
1. **Discrete Clock vs. Continuum CLPW Crossed Products:** No finite-dimensional Weyl pair satisfies $[\hat{q}, \hat{t}] = i$ on $\mathbb{C}^{N_C}$ and no constraint algebra is constructed in Lemma 2; all matrix constructions act on finite Type I spaces and do **not** realize continuum hyperfinite Type $\mathrm{II}_1$ factors.
2. **Modest Mathematical Scope:** Lemmas 1 and 2 are standard one-sided Sylvester Davis--Kahan and telescoping commutator identities, and Proposition 1 is a closed-form parameterization of the two-qubit PPT criterion.
3. **No AdS/CFT or $\Lambda$ Derivation:** No AdS/CFT boundary duality, infinite-volume continuum limit, derivation of $\Lambda$, or microstate count of $S_{\mathrm{GH}}$ is claimed.

---

## Repository Layout

- `note/main.tex`, `note/main.pdf` — Self-contained 8-page technical note (`Lemmas 1–2`, `Proposition 1`, full proofs and literature context).
- `scripts/` — Three standalone verification scripts + deterministic `generate_figures.py`.
- `data/` — Audited JSON reports (`results_*.json`) with `report_sha256_16` hashes.
- `figures/` — Deterministic 300-dpi PDF and PNG figures generated exclusively from `data/*.json`.
- `.github/workflows/verify.yml` — GitHub Actions CI running `make verify && make figures` on Python 3.11 and 3.12.

## License

- Source code (`scripts/*.py`, `Makefile`): **MIT License** ([`LICENSE`](LICENSE))
- Manuscripts, figures, and JSON datasets (`note/*`, `figures/*`, `data/*`): **CC BY 4.0** ([`LICENSE-DOCS`](LICENSE-DOCS))
