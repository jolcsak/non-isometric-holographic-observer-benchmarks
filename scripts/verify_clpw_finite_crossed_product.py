#!/usr/bin/env python3
"""
Discrete-Clock Regularization of Observer Dressing & de Sitter Horizon
Thermodynamics Benchmarks
=======================================================================

Executable literature benchmarks and finite-dimensional matrix checks:
1. Literature Benchmarks:
   - Gibbons & Hawking (Phys. Rev. D 15, 2738 (1977)): symbolic static-patch
     radius r_H = ell_dS, beta_dS = 2*pi*ell_dS, S_GH = 3*pi/(G*Lambda), and
     Planck 2018 numerical cosmic horizon entropy (~3.31e122 nats).
   - Chandrasekaran, Longo, Penington, Witten (JHEP 02 (2023) 082, arXiv:2206.10780)
     & Witten (JHEP 10 (2022) 008, arXiv:2112.12828): symbolic all-t commutator
     proof [H_patch + q_hat, a_dressed(t)] = 0 and exact SymPy + adaptive quad
     verification of the Gamma-family generalized entropy deficit
     Delta_S = -D_KL(Gamma(k, alpha) || Exp(beta)) <= 0.
   - Schwarzschild-de Sitter (SdS) cubic horizon expansion
     Delta_S_GH(m) = -2*pi*ell_dS*m - 2*pi*G*m^2 - 5*pi*G^2*m^3/ell_dS + O(m^4)
     and exact Nariai degenerate limit (r_N = ell_dS/sqrt(3), Gm_N = ell_dS/(3*sqrt(3))).
2. Lemma 2 (Cyclic-Shift Discrete-Clock Seam Identity):
   On an N_C-level discrete clock register with unitary cyclic shift S_clock
   (|k> -> |k+1 mod N_C>, conjugate via DFT to exp(-i q_m dt)) and dressed
   operator a_dressed = sum_k (e^{-i H k dt} a e^{i H k dt}) (x) |k><k|, we
   note the exact telescoping identity:
     (i) Exact commensurable invariance (< 1e-13) when exp(-i H N_C dt) ~ I;
     (ii) Exact single-seam norm identity for arbitrary non-commensurable H and
          normalized |psi_p>:
          ||[U_shift, a_dressed](|psi_p> x |chi>)||_2
              = |chi_{N_C-1}| * ||(e^{-i H N_C dt} a e^{i H N_C dt} - a) e^{-i H dt}|psi_p>||_2
              <= 2 * |chi_{N_C-1}| * ||a||_2,
     verified against full (d_p * N_C) matrix commutators (< 1e-13) and swept
     with Gaussian packets (sigma = sqrt(N_C / (2*pi))) over N_C = 8..64,
     together with negative-frequency projection leakage ||Pi_{q<0}|chi_boost>||_2.
   Because no finite-dimensional Weyl pair satisfies [q_hat, t_hat] = i and no
   constraint algebra is imposed on the cyclic lattice, this discrete clock model
   does NOT form a continuum CLPW Type II_1 crossed product. We also verify
   finite Type I tracial / Gibbs relative-entropy deficits and equilibrium
   timelessness (I(S:M)=0) vs. pure-seed record growth with T-reversal symmetry.

Explicit Conventions:
- Lorentzian static-patch signature (-,+,+,+), natural units hbar = c = k_B = 1
  (CODATA 2018 + Planck 2018 H_0=67.4 km/s/Mpc, Omega_Lambda=0.685 for SI S_GH).
- Canonical clock commutator [t_hat, q_hat] = i, entropies in nats (ln).
- Complex matrix multiplications use np.einsum to avoid macOS BLAS FPU warnings.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy import integrate
from scipy.linalg import expm
import sympy as sp

C_SI = 299792458.0
G_SI = 6.67430e-11
HBAR_SI = 1.054571817e-34
MPC_M = 3.0856775814913673e22
ELL_P_M = math.sqrt(HBAR_SI * G_SI / (C_SI ** 3))
H0_KM_S_MPC = 67.4
OMEGA_LAMBDA = 0.685


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def cmm(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Complex matrix multiplication avoiding BLAS FPU warning flags."""
    return np.einsum("ik,kj->ij", a, b)


def cmv(a: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.einsum("ij,j->i", a, v)


def hermitian_part(m: np.ndarray) -> np.ndarray:
    return 0.5 * (m + m.conj().T)


def von_neumann_entropy_nats(rho: np.ndarray) -> float:
    evals = np.linalg.eigvalsh(hermitian_part(rho))
    pos = evals[evals > 1e-15]
    return float(-np.sum(pos * np.log(pos)))


def quantum_relative_entropy_nats(rho: np.ndarray, sigma: np.ndarray) -> float:
    r_evals, _ = np.linalg.eigh(hermitian_part(rho))
    s_evals, s_vecs = np.linalg.eigh(hermitian_part(sigma))
    if np.min(s_evals) <= 1e-15:
        raise ValueError("Reference state sigma must be strictly positive definite")
    log_sigma = cmm(s_vecs * np.log(s_evals), s_vecs.conj().T)
    pos = r_evals > 1e-15
    tr_r_log_r = float(np.sum(r_evals[pos] * np.log(r_evals[pos])))
    tr_r_log_s = float(np.real(np.trace(cmm(hermitian_part(rho), log_sigma))))
    return max(0.0, tr_r_log_r - tr_r_log_s)


def partial_trace_b(rho_ab: np.ndarray, d_a: int, d_b: int) -> np.ndarray:
    return np.einsum("ieje->ij", rho_ab.reshape(d_a, d_b, d_a, d_b))


def partial_trace_a(rho_ab: np.ndarray, d_a: int, d_b: int) -> np.ndarray:
    return np.einsum("iaib->ab", rho_ab.reshape(d_a, d_b, d_a, d_b))


def mutual_info_nats(rho_ab: np.ndarray, d_a: int, d_b: int) -> float:
    return max(
        0.0,
        von_neumann_entropy_nats(partial_trace_b(rho_ab, d_a, d_b))
        + von_neumann_entropy_nats(partial_trace_a(rho_ab, d_a, d_b))
        - von_neumann_entropy_nats(rho_ab),
    )


# ---------------------------------------------------------------------------
# Gibbons-Hawking, CLPW & SdS Literature Benchmarks
# ---------------------------------------------------------------------------
def run_literature_benchmarks() -> Dict[str, Any]:
    # 1A. Gibbons-Hawking (1977)
    r, ell, g_sym, lam_sym = sp.symbols("r ell_dS G Lambda", positive=True, real=True)
    f_ds = 1 - (r ** 2) / (ell ** 2)
    r_h = ell
    assert sp.simplify(f_ds.subs(r, r_h)) == 0
    kappa_ds = sp.simplify(sp.Rational(1, 2) * sp.Abs(sp.diff(f_ds, r).subs(r, r_h)))
    beta_ds = sp.simplify(2 * sp.pi / kappa_ds)
    s_gh = sp.simplify((4 * sp.pi * r_h ** 2) / (4 * g_sym))
    s_gh_lam = sp.simplify(s_gh.subs(ell, sp.sqrt(3 / lam_sym)))
    assert sp.simplify(kappa_ds - 1 / ell) == 0
    assert sp.simplify(beta_ds - 2 * sp.pi * ell) == 0
    assert sp.simplify(s_gh_lam - 3 * sp.pi / (g_sym * lam_sym)) == 0

    h0_si = (H0_KM_S_MPC * 1000.0) / MPC_M
    ell_ds_m = C_SI / (h0_si * math.sqrt(OMEGA_LAMBDA))
    s_gh_planck18 = math.pi * (ell_ds_m / ELL_P_M) ** 2
    assert 2.5e122 < s_gh_planck18 < 3.5e122

    # 1B. CLPW (2023) / Witten (2022) dressed observable all-t commutator
    t_sym, a0, ax, az = sp.symbols("t a0 ax az", real=True)
    H_sym_2 = sp.Matrix([[1, 2], [2, -1]])
    a_sym_2 = sp.Matrix([[a0 + az, ax], [ax, a0 - az]])
    assert sp.simplify(H_sym_2 * a_sym_2 - a_sym_2 * H_sym_2) != sp.zeros(2, 2)
    a_dressed_t = sp.exp(-sp.I * H_sym_2 * t_sym) * a_sym_2 * sp.exp(sp.I * H_sym_2 * t_sym)
    total_comm = sp.simplify(-sp.I * sp.diff(a_dressed_t, t_sym) + (H_sym_2 * a_dressed_t - a_dressed_t * H_sym_2))
    assert total_comm == sp.zeros(2, 2)

    # 1C. CLPW Gamma-family generalized entropy deficit
    k_sym, alpha_sym, beta_sym = sp.symbols("k alpha beta", positive=True, real=True)
    dkl_analytic = (
        k_sym * (beta_sym / alpha_sym)
        - k_sym
        + (k_sym - 1) * sp.digamma(k_sym)
        - sp.log(sp.gamma(k_sym))
        + sp.log(alpha_sym / beta_sym)
    )
    assert sp.simplify(dkl_analytic.subs({k_sym: 1, alpha_sym: beta_sym})) == 0

    beta_ref = 2.0 * math.pi
    gamma_grid = [(0.7, beta_ref), (1.0, beta_ref), (1.5, beta_ref), (2.5, beta_ref), (1.8, 3.5), (3.2, 9.0)]
    gamma_rows: List[Dict[str, Any]] = []
    max_quad_err = 0.0
    for k_v, a_v in gamma_grid:
        dkl_ex = float(sp.N(dkl_analytic.subs({k_sym: k_v, alpha_sym: a_v, beta_sym: beta_ref})))

        def integrand(q_val: float) -> float:
            if q_val <= 0.0:
                return 0.0
            log_p = k_v * math.log(a_v) - math.lgamma(k_v) + (k_v - 1.0) * math.log(q_val) - a_v * q_val
            return math.exp(log_p) * (log_p - (math.log(beta_ref) - beta_ref * q_val))

        dkl_quad, _ = integrate.quad(integrand, 0.0, np.inf, epsabs=1e-12, epsrel=1e-12, limit=200)
        err = abs(dkl_ex - dkl_quad)
        max_quad_err = max(max_quad_err, err)
        assert err < 1e-10
        gamma_rows.append({"k": k_v, "alpha": round(a_v, 6), "dkl_exact": round(dkl_ex, 8), "delta_S": round(-dkl_ex, 8)})

    # 1D. Schwarzschild-de Sitter horizon expansion & Nariai limit
    mu = sp.symbols("mu", positive=True, real=True)
    x_series = sp.Integer(1)
    for order in range(1, 5):
        res_poly = sp.series(x_series ** 3 - x_series + 2 * mu, mu, 0, order + 2).removeO()
        x_series = sp.expand(x_series - res_poly / 2)
    x_order3 = sp.series(x_series, mu, 0, 4).removeO()
    assert sp.simplify(x_order3 - (1 - mu - sp.Rational(3, 2) * mu ** 2 - 4 * mu ** 3)) == 0

    ds_dimless = sp.series(x_order3 ** 2 - 1, mu, 0, 4).removeO()
    m_sym = sp.symbols("m", positive=True, real=True)
    delta_s_gh = sp.expand((sp.pi * ell ** 2 / g_sym) * ds_dimless.subs(mu, g_sym * m_sym / ell))
    expected_ds = -2 * sp.pi * ell * m_sym - 2 * sp.pi * g_sym * m_sym ** 2 - 5 * sp.pi * g_sym ** 2 * m_sym ** 3 / ell
    assert sp.simplify(delta_s_gh - expected_ds) == 0

    mu_nariai = 1.0 / (3.0 * math.sqrt(3.0))
    sds_sweep: List[Dict[str, Any]] = []
    for mu_v in [0.0, 0.02, 0.05, 0.08, 0.12, 0.15, 0.18, mu_nariai - 1e-12]:
        if mu_v == 0.0:
            r_cosmo = 1.0
        else:
            roots = np.roots([1.0, 0.0, -1.0, 2.0 * mu_v])
            pos_r = np.sort(np.real(roots[np.isreal(roots) & (np.real(roots) > 0)]))
            r_cosmo = float(pos_r[-1])
        ds_exact_frac = r_cosmo ** 2 - 1.0
        ds_linear_frac = -2.0 * mu_v
        ds_pert3_frac = float(sp.N(ds_dimless.subs(mu, mu_v)))
        sds_sweep.append(
            {
                "mu_Gm_over_ell": round(mu_v, 6),
                "r_cosmo_over_ell": round(r_cosmo, 6),
                "delta_S_over_SGH_exact": round(ds_exact_frac, 6),
                "delta_S_over_SGH_linear": round(ds_linear_frac, 6),
                "delta_S_over_SGH_pert3": round(ds_pert3_frac, 6),
            }
        )
    assert abs(sds_sweep[-1]["r_cosmo_over_ell"] - 1.0 / math.sqrt(3.0)) < 1e-4

    return {
        "gibbons_hawking_1977": {
            "citation": "Gibbons & Hawking, Phys. Rev. D 15, 2738 (1977)",
            "sympy_beta_dS": str(beta_ds),
            "sympy_S_GH_Lambda": str(s_gh_lam),
            "planck18_ell_dS_m": float(f"{ell_ds_m:.6e}"),
            "planck18_S_GH_nats": float(f"{s_gh_planck18:.6e}"),
            "assert_passed": True,
        },
        "clpw_witten_dressing": {
            "citation": "Chandrasekaran, Longo, Penington, Witten, JHEP 02 (2023) 082 (arXiv:2206.10780); Witten (arXiv:2112.12828)",
            "sympy_commutator_all_t_zero": True,
            "assert_passed": True,
        },
        "clpw_gamma_max_entropy": {
            "sympy_dkl_formula": str(dkl_analytic),
            "max_quadrature_err": float(f"{max_quad_err:.3e}"),
            "gamma_sweep": gamma_rows,
            "assert_passed": True,
        },
        "sds_horizon_and_nariai": {
            "sympy_delta_S_GH_series": str(delta_s_gh),
            "nariai_r_over_ell": round(1.0 / math.sqrt(3.0), 6),
            "nariai_Gm_over_ell": round(mu_nariai, 6),
            "nariai_area_ratio": round(1.0 / 3.0, 6),
            "sds_sweep": sds_sweep,
        },
    }


# ---------------------------------------------------------------------------
# Lemma 2: Cyclic-Shift Discrete-Clock Seam Identity
# ---------------------------------------------------------------------------
def build_clock_registers(n_c: int, dt: float) -> Dict[str, Any]:
    k_idx = np.arange(n_c, dtype=float)
    m_signed = np.fft.fftfreq(n_c, d=1.0) * n_c
    q_grid = (2.0 * math.pi * m_signed) / (n_c * dt)
    f_dft = np.exp(-1j * 2.0 * math.pi * np.outer(m_signed, k_idx) / n_c) / math.sqrt(n_c)
    assert float(np.linalg.norm(cmm(f_dft.conj().T, f_dft) - np.eye(n_c))) < 1e-13
    s_clock = np.roll(np.eye(n_c, dtype=complex), shift=1, axis=0)
    s_from_q = cmm(cmm(f_dft.conj().T, np.diag(np.exp(-1j * q_grid * dt))), f_dft)
    shift_err = float(np.linalg.norm(s_clock - s_from_q))
    assert shift_err < 1e-13
    return {
        "k_idx": k_idx,
        "m_signed": m_signed,
        "q_grid": q_grid,
        "f_dft": f_dft,
        "s_clock": s_clock,
        "shift_err": shift_err,
    }


def run_lemma2_discrete_clock_seam() -> Dict[str, Any]:
    d_p = 4
    dt = 0.25
    rng = np.random.default_rng(202302)
    u_basis = np.linalg.qr(rng.standard_normal((d_p, d_p)) + 1j * rng.standard_normal((d_p, d_p)))[0]
    a_op = hermitian_part(rng.standard_normal((d_p, d_p)) + 1j * rng.standard_normal((d_p, d_p)))
    a_op /= np.linalg.norm(a_op, 2)
    psi_patch = np.array([0.5, -0.5j, 0.5, 0.5], dtype=complex)

    # Part (i): Commensurable Hamiltonian at N_C = 16 -> exact machine-precision invariance
    n_c_comm = 16
    dt_comm = 1.0
    clk16 = build_clock_registers(n_c_comm, dt_comm)
    spec_comm = (2.0 * math.pi / (n_c_comm * dt_comm)) * np.array([0.0, 1.0, 2.0, 3.0])
    h_comm = hermitian_part(cmm(cmm(u_basis, np.diag(spec_comm)), u_basis.conj().T))
    bare_norm = float(np.linalg.norm(cmm(h_comm, a_op) - cmm(a_op, h_comm)))
    assert bare_norm > 0.5

    w_comm = np.zeros((d_p * n_c_comm, d_p * n_c_comm), dtype=complex)
    for k in range(n_c_comm):
        pk = np.zeros((n_c_comm, n_c_comm), dtype=complex)
        pk[k, k] = 1.0
        w_comm += np.kron(expm(-1j * h_comm * (k * dt_comm)), pk)
    a_dr_comm = cmm(cmm(w_comm, np.kron(a_op, np.eye(n_c_comm, dtype=complex))), w_comm.conj().T)
    u_sh_comm = np.kron(expm(-1j * h_comm * dt_comm), clk16["s_clock"])
    commensurable_err = float(np.linalg.norm(cmm(u_sh_comm, a_dr_comm) - cmm(a_dr_comm, u_sh_comm)))
    assert commensurable_err < 1e-13

    # Part (ii): Generic non-commensurable H -> exact single-seam identity + N_C scaling
    h_phys = hermitian_part(cmm(cmm(u_basis, np.diag([0.0, 0.37, 1.13, 1.89])), u_basis.conj().T))
    u_step = expm(-1j * h_phys * dt)

    scaling_rows: List[Dict[str, Any]] = []
    max_seam_identity_err = 0.0
    for n_c in (8, 12, 16, 24, 32, 48, 64):
        clk = build_clock_registers(n_c, dt)
        sigma = math.sqrt(n_c / (2.0 * math.pi))
        chi = np.exp(-0.5 * ((clk["k_idx"] - 0.5 * (n_c - 1)) / sigma) ** 2)
        chi /= np.linalg.norm(chi)

        # Boosted positive-frequency packet centered at q = +pi / (2*dt) (middle of positive band m ~ +N_C/4)
        chi_boost = chi * np.exp(1j * (math.pi / 2.0) * clk["k_idx"])
        chi_boost /= np.linalg.norm(chi_boost)
        chi_boost_q = cmv(clk["f_dft"], chi_boost)
        neg_q_leak = float(np.linalg.norm(chi_boost_q[clk["m_signed"] < 0]))

        # Exact single-seam vector: chi[N_C-1] * ([exp(-i H N_C dt) a exp(i H N_C dt) - a] exp(-i H dt) |psi_p>)
        u_tot = expm(-1j * h_phys * (n_c * dt))
        seam_op = cmm(cmm(u_tot, a_op), u_tot.conj().T) - a_op
        seam_err = float(np.linalg.norm(chi[-1] * cmv(seam_op, cmv(u_step, psi_patch))))
        seam_bound = 2.0 * float(abs(chi[-1])) * float(np.linalg.norm(a_op, 2))
        assert seam_err <= seam_bound + 1e-15

        # Explicit full matrix verification for N_C <= 24
        full_mat_err = None
        if n_c <= 24:
            w_phys = np.zeros((d_p * n_c, d_p * n_c), dtype=complex)
            for k in range(n_c):
                pk = np.zeros((n_c, n_c), dtype=complex)
                pk[k, k] = 1.0
                w_phys += np.kron(expm(-1j * h_phys * (k * dt)), pk)
            a_dr = cmm(cmm(w_phys, np.kron(a_op, np.eye(n_c, dtype=complex))), w_phys.conj().T)
            u_sh = np.kron(u_step, clk["s_clock"])
            psi_wp = np.kron(psi_patch, chi)
            full_mat_err = float(np.linalg.norm(cmv(cmm(u_sh, a_dr) - cmm(a_dr, u_sh), psi_wp)))
            id_err = abs(full_mat_err - seam_err)
            max_seam_identity_err = max(max_seam_identity_err, id_err)
            assert id_err < 1e-13

        scaling_rows.append(
            {
                "N_C": n_c,
                "sigma": round(sigma, 6),
                "seam_tail_abs_chi": float(f"{abs(chi[-1]):.6e}"),
                "exact_seam_commutator_norm": float(f"{seam_err:.6e}"),
                "full_matrix_commutator_norm": float(f"{full_mat_err:.6e}") if full_mat_err is not None else None,
                "seam_upper_bound": float(f"{seam_bound:.6e}"),
                "boosted_negative_freq_leak": float(f"{neg_q_leak:.6e}"),
            }
        )

    # Part (iii): Finite Type I tracial / Gibbs max-entropy & equilibrium vs pure-seed arrow
    d_c_plus = int(np.sum(clk16["m_signed"] >= 0))
    d_alg = d_p * d_c_plus
    rho_tr = np.eye(d_alg, dtype=complex) / float(d_alg)
    s_tr = von_neumann_entropy_nats(rho_tr)
    g_rand = rng.standard_normal((d_alg, d_alg)) + 1j * rng.standard_normal((d_alg, d_alg))
    rho_exc = hermitian_part(cmm(g_rand, g_rand.conj().T))
    rho_exc /= np.trace(rho_exc)
    delta_s_tr = von_neumann_entropy_nats(rho_exc) - s_tr
    dkl_tr = quantum_relative_entropy_nats(rho_exc, rho_tr)
    assert abs(delta_s_tr + dkl_tr) < 1e-12 and delta_s_tr < 0.0

    # Iso-energetic Gibbs check on q >= 0 sector
    beta_eff = 0.85
    q_plus = clk16["q_grid"][clk16["m_signed"] >= 0]
    p_evals, p_vecs = np.linalg.eigh(hermitian_part(h_phys))

    def build_gibbs(b_val: float) -> np.ndarray:
        rp = hermitian_part(cmm(cmm(p_vecs, np.diag(np.exp(-b_val * p_evals))), p_vecs.conj().T))
        rp /= np.trace(rp)
        rq = np.diag(np.exp(-b_val * q_plus)).astype(complex)
        rq /= np.trace(rq)
        return np.kron(rp, rq)

    h_tot_plus = np.kron(h_phys, np.eye(d_c_plus)) + np.kron(np.eye(d_p), np.diag(q_plus))
    rho_g_max = build_gibbs(beta_eff)
    e_max = float(np.real(np.trace(cmm(rho_g_max, h_tot_plus))))
    rho_b1 = build_gibbs(0.55)
    rho_b2 = build_gibbs(1.45)
    e1 = float(np.real(np.trace(cmm(rho_b1, h_tot_plus))))
    e2 = float(np.real(np.trace(cmm(rho_b2, h_tot_plus))))
    lam_m = (e_max - e2) / (e1 - e2)
    rho_iso = lam_m * rho_b1 + (1.0 - lam_m) * rho_b2
    assert abs(float(np.real(np.trace(cmm(rho_iso, h_tot_plus)))) - e_max) < 1e-12
    delta_s_gibbs = von_neumann_entropy_nats(rho_iso) - von_neumann_entropy_nats(rho_g_max)
    assert delta_s_gibbs < -1e-4

    # Equilibrium timelessness (I(S:M) == 0) vs pure-seed record growth + T-reversal symmetry
    n_t = 12
    dt_t = 0.28
    i2 = np.eye(2, dtype=float)
    x_p = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=float)
    z_p = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=float)
    h_sym = 0.35 * np.kron(x_p, i2) + 0.25 * np.kron(i2, z_p) + 0.85 * (np.kron(x_p, x_p) + np.kron(z_p, z_p))
    assert float(np.linalg.norm(h_sym - h_sym.T)) == 0.0

    rho_eq = np.eye(4, dtype=complex) / 4.0
    max_mi_eq = max(
        mutual_info_nats(cmm(cmm(expm(-1j * h_sym * (k * dt_t)), rho_eq), expm(1j * h_sym * (k * dt_t))), 2, 2)
        for k in range(n_t)
    )
    assert max_mi_eq < 1e-14

    ket00 = np.array([1.0, 0.0, 0.0, 0.0], dtype=complex)
    rho_seed = np.outer(ket00, ket00.conj())
    mi_fwd = [
        mutual_info_nats(cmm(cmm(expm(-1j * h_sym * (k * dt_t)), rho_seed), expm(1j * h_sym * (k * dt_t))), 2, 2)
        for k in range(n_t)
    ]
    mi_rev = [
        mutual_info_nats(
            cmm(cmm(expm(-1j * h_sym * ((k - (n_t - 1)) * dt_t)), rho_seed), expm(1j * h_sym * ((k - (n_t - 1)) * dt_t))),
            2,
            2,
        )
        for k in range(n_t)
    ]
    mirror_err = float(np.max(np.abs(np.array(mi_fwd[::-1]) - np.array(mi_rev))))
    assert mirror_err < 1e-14 and max(mi_fwd[1:]) > 0.35

    return {
        "dft_shift_identity_err": float(f"{clk16['shift_err']:.3e}"),
        "bare_noncommutativity_norm": round(bare_norm, 6),
        "commensurable_dressed_commutator_err": float(f"{commensurable_err:.3e}"),
        "max_seam_identity_vs_full_matrix_err": float(f"{max_seam_identity_err:.3e}"),
        "nc_seam_scaling": scaling_rows,
        "finite_type_i_tracial_deficit_nats": round(delta_s_tr, 6),
        "finite_type_i_gibbs_isoenergetic_deficit_nats": round(delta_s_gibbs, 6),
        "equilibrium_max_mutual_info_nats": float(f"{max_mi_eq:.3e}"),
        "seed_peak_mutual_info_nats": round(max(mi_fwd), 6),
        "t_reversal_mirror_err": float(f"{mirror_err:.3e}"),
    }


# ---------------------------------------------------------------------------
# Symmetries & Limiting-Case Unit Tests
# ---------------------------------------------------------------------------
def run_symmetry_and_limit_tests() -> Dict[str, Any]:
    rng = np.random.default_rng(202303)
    u_rot = np.linalg.qr(rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4)))[0]
    g_r = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    rho_a = hermitian_part(cmm(g_r, g_r.conj().T))
    rho_a /= np.trace(rho_a)
    sigma_a = np.diag([0.40, 0.30, 0.20, 0.10]).astype(complex)
    dkl_err = abs(
        quantum_relative_entropy_nats(rho_a, sigma_a)
        - quantum_relative_entropy_nats(
            hermitian_part(cmm(cmm(u_rot, rho_a), u_rot.conj().T)),
            hermitian_part(cmm(cmm(u_rot, sigma_a), u_rot.conj().T)),
        )
    )
    assert dkl_err < 1e-13

    # Zero-mass limit in SdS cubic => r_cosmo / ell_dS = 1
    r_m0 = float(np.max(np.real(np.roots([1.0, 0.0, -1.0, 0.0]))))
    assert abs(r_m0 - 1.0) < 1e-15

    # Zero-Hamiltonian limit => zero mutual information growth for |00>
    ket00 = np.array([1.0, 0.0, 0.0, 0.0], dtype=complex)
    mi_h0 = mutual_info_nats(np.outer(ket00, ket00.conj()), 2, 2)
    assert mi_h0 < 1e-14

    return {
        "dkl_unitary_invariance_err": float(f"{dkl_err:.3e}"),
        "sds_zero_mass_r_over_ell": r_m0,
        "zero_hamiltonian_mi": float(f"{mi_h0:.3e}"),
        "all_invariances_passed": True,
    }


def build_report() -> Dict[str, Any]:
    g1 = run_literature_benchmarks()
    l2 = run_lemma2_discrete_clock_seam()
    g3 = run_symmetry_and_limit_tests()
    payload: Dict[str, Any] = {
        "module": "clpw_finite_crossed_product",
        "scope": "Gibbons-Hawking, CLPW (2023), SdS/Nariai benchmarks and cyclic-shift discrete-clock seam identity (Lemma 2)",
        "explicit_non_claims": [
            "No finite-dimensional Weyl pair satisfies [q_hat, t_hat] = i and no constraint algebra is constructed here; this discrete clock is NOT a continuum CLPW Type II_1 crossed product",
            "All matrix algebras on finite C^{N_C} remain Type I, NOT hyperfinite Type II_1 factors",
            "No first-principles derivation of cosmological constant Lambda or absolute horizon microstate count is claimed",
        ],
        "literature_benchmarks": g1,
        "lemma2_discrete_clock_seam": l2,
        "invariances": g3,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["report_sha256_16"] = hashlib.sha256(canonical).hexdigest()[:16]
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify CLPW benchmarks & Lemma 2 discrete-clock seam identity")
    parser.add_argument("--no-write", action="store_true", help="Verify without writing JSON output")
    args = parser.parse_args()

    t0 = time.perf_counter()
    report = build_report()
    dt = time.perf_counter() - t0

    out_path = Path(__file__).resolve().parent.parent / "data" / "results_clpw_finite_crossed_product.json"
    if not args.no_write:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    l2 = report["lemma2_discrete_clock_seam"]
    print(
        f"[CLPW-FINITE PASS] sha256_16={report['report_sha256_16']} "
        f"comm_err={l2['commensurable_dressed_commutator_err']} "
        f"seam_nc64={l2['nc_seam_scaling'][-1]['exact_seam_commutator_norm']} "
        f"dt={dt:.3f}s no_write={args.no_write}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
