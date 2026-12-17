#!/usr/bin/env python3
"""
Exact BMV Dephasing PPT Entanglement Threshold & Petz / JRSWW Recovery
=======================================================================

Executable benchmarks and exact finite-dimensional theorems:
1. Theorem 2 (Exact Closed-Form PPT Entanglement Threshold for Dephased BMV States):
   For the controlled-phase BMV state (Bose et al., PRL 119, 240401 (2017))
       |psi(Delta_phi)> = (|00> + e^{i Delta_phi}|01> + |10> + |11>) / 2
   subject to independent Gaussian phase jitter on each qubit (visibility
   V = exp(-sigma_phi^2 / 2), dephasing probability p = (1 - V)/2), exact
   symbolic Chebyshev factorization of det(rho^{T_B}) proves:
       256 det(rho^{T_B}) = -(1 + 2*V*s - V^2)(V^2 + 2*V*s - 1)((1 - V^2)^2 + 4*V^2*s^2),
   with s = sin(Delta_phi / 2). By Peres-Horodecki and Sanpera-Tarrach-Vidal
   (at most one negative eigenvalue of rho^{T_B} for two qubits), the state is
   entangled if and only if:
       V > V_crit^PPT(Delta_phi) = sqrt(1 + s^2) - s
       <=> sigma_phi < sigma_crit^PPT(Delta_phi) = sqrt(2 * arcsinh(s)).
   We also prove the exact closed-form threshold of the 2-correlator separable
   Pauli witness W_2 = I - X x X - Y x Z (in the symmetric phase gauge):
       V > V_crit^Pauli2(Delta_phi) = (sqrt(4 + s^2) - s) / 2,
   revealing an exact sqrt(2) noise-tolerance gap as Delta_phi -> 0.
2. Unital & Non-Unital Petz / JRSWW Rotated-Petz Recovery Benchmarks:
   - Exact SymPy fidelity F_Petz(|+>, R_{I/2, E}(E(|+>))) = sqrt((1 + e^{-sigma^2})/2)
     for single-qubit dephasing, evaluated along the BMV PPT boundary.
   - Non-unital amplitude-relaxation channel on d = 4 with Gibbs reference state
     sigma_beta proportional to exp(-beta * diag(0, 1, 2, 3)) across
     gamma in [0.05, 0.90], verifying Kraus completeness, Choi PSD, exact Petz
     fixed-point preservation, data-processing monotonicity Delta_D >= 0, and
     the Junge-Renner-Sutter-Wilde-Winter (2018) rotated-Petz fidelity bound
     F(rho, R_rot(E(rho))) >= exp(-Delta_D / 2).

Explicit Conventions:
- Bra-ket inner products, entropies in nats (ln), Uhlmann fidelity F = Tr sqrt(sqrt(rho) sigma sqrt(rho)).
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
import sympy as sp


# ---------------------------------------------------------------------------
# Matrix Analysis & Quantum Information Helpers
# ---------------------------------------------------------------------------
def cmm(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Complex matrix multiplication avoiding BLAS FPU warning flags."""
    return np.einsum("ik,kj->ij", a, b)


def hermitian_part(m: np.ndarray) -> np.ndarray:
    return 0.5 * (m + m.conj().T)


def matrix_power_hermitian(rho: np.ndarray, power: float, tol: float = 1e-13) -> np.ndarray:
    evals, evecs = np.linalg.eigh(hermitian_part(rho))
    out_vals = np.zeros_like(evals, dtype=float)
    if power < 0.0:
        mask = evals > tol
        if not np.all(mask):
            raise ValueError(f"Non-positive eigenvalue: {float(np.min(evals))}")
        out_vals[mask] = evals[mask] ** power
    else:
        out_vals = np.clip(evals, 0.0, None) ** power
    return hermitian_part(cmm(evecs * out_vals, evecs.conj().T))


def uhlmann_fidelity(rho: np.ndarray, sigma: np.ndarray) -> float:
    sr = matrix_power_hermitian(rho, 0.5)
    inner = hermitian_part(cmm(cmm(sr, hermitian_part(sigma)), sr))
    evals = np.clip(np.linalg.eigvalsh(inner), 0.0, None)
    return min(1.0, max(0.0, float(np.sum(np.sqrt(evals)))))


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


def apply_kraus(kraus_ops: List[np.ndarray], rho: np.ndarray) -> np.ndarray:
    out = np.zeros_like(rho, dtype=complex)
    for k in kraus_ops:
        out += cmm(cmm(k, rho), k.conj().T)
    return hermitian_part(out)


def apply_kraus_adjoint(kraus_ops: List[np.ndarray], x: np.ndarray) -> np.ndarray:
    out = np.zeros_like(x, dtype=complex)
    for k in kraus_ops:
        out += cmm(cmm(k.conj().T, x), k)
    return out


def petz_recovery(kraus_ops: List[np.ndarray], sigma: np.ndarray, y: np.ndarray) -> np.ndarray:
    e_sigma = apply_kraus(kraus_ops, sigma)
    e_sigma_inv_half = matrix_power_hermitian(e_sigma, -0.5)
    sigma_half = matrix_power_hermitian(sigma, 0.5)
    sandwiched = cmm(cmm(e_sigma_inv_half, y), e_sigma_inv_half)
    adj = apply_kraus_adjoint(kraus_ops, sandwiched)
    return hermitian_part(cmm(cmm(sigma_half, adj), sigma_half))


def choi_matrix_of_kraus(kraus_ops: List[np.ndarray]) -> np.ndarray:
    d_in = kraus_ops[0].shape[1]
    d_out = kraus_ops[0].shape[0]
    choi = np.zeros((d_in * d_out, d_in * d_out), dtype=complex)
    for k in kraus_ops:
        vec_k = k.T.reshape(-1, 1)
        choi += cmm(vec_k, vec_k.conj().T)
    return hermitian_part(choi)


def build_dephased_bmv_state(delta_phi: float, visibility: float, symmetric_gauge: bool = False) -> np.ndarray:
    if symmetric_gauge:
        psi = np.array([1.0, np.exp(0.5j * delta_phi), np.exp(0.5j * delta_phi), 1.0], dtype=complex) / 2.0
    else:
        psi = np.array([1.0, np.exp(1.0j * delta_phi), 1.0, 1.0], dtype=complex) / 2.0
    rho0 = np.outer(psi, psi.conj())
    bits = [(0, 0), (0, 1), (1, 0), (1, 1)]
    rho = np.zeros((4, 4), dtype=complex)
    for i, (a, b) in enumerate(bits):
        for j, (c, d) in enumerate(bits):
            rho[i, j] = rho0[i, j] * (visibility ** ((a != c) + (b != d)))
    return hermitian_part(rho)


def partial_transpose_b(rho: np.ndarray) -> np.ndarray:
    return hermitian_part(rho.reshape(2, 2, 2, 2).transpose(0, 3, 2, 1).reshape(4, 4))


# ---------------------------------------------------------------------------
# Theorem 2: Exact Symbolic PPT Threshold & Witness Gap
# ---------------------------------------------------------------------------
def run_theorem2_bmv_ppt() -> Dict[str, Any]:
    u, V, s, c = sp.symbols("u V s c", positive=True, real=True)
    psi = sp.Matrix([1, u, 1, 1]) / 2
    psi_dag = sp.Matrix([[1, 1 / u, 1, 1]]) / 2
    rho0 = psi * psi_dag
    bits = [(0, 0), (0, 1), (1, 0), (1, 1)]
    rho_tb = sp.zeros(4, 4)
    for i, (a, b) in enumerate(bits):
        for j, (c_b, d_b) in enumerate(bits):
            deg = (a != c_b) + (b != d_b)
            rho_tb[2 * a + d_b, 2 * c_b + b] = rho0[i, j] * (V ** deg)

    # Polynomial Chebyshev reduction: u^k + u^{-k} = 2 * T_k(cos(Delta_phi)), cos = 1 - 2*s^2
    det_expr = sp.expand(rho_tb.det())
    det_poly = sp.Poly(sp.expand(det_expr * (u ** 4)), u)
    res_c = sp.Integer(0)
    for (pwr,), coeff in det_poly.terms():
        k = pwr - 4
        if k == 0:
            res_c += coeff
        elif k > 0:
            res_c += 2 * coeff * sp.chebyshevt(k, c)
    det_factored = sp.factor(256 * sp.expand(res_c.subs(c, 1 - 2 * (s ** 2))))
    expected_factored = -(-V ** 2 + 2 * V * s + 1) * (V ** 2 + 2 * V * s - 1) * (V ** 4 + 4 * V ** 2 * s ** 2 - 2 * V ** 2 + 1)
    assert sp.expand(det_factored - expected_factored) == 0, f"Unexpected det(rho^TB): {det_factored}"

    # Verify exact 2-correlator witness expectation <X x X + Y x Z> = V^2 + V*s in symmetric gauge
    phi_sym = sp.symbols("Delta_phi", positive=True, real=True)
    psi_s = sp.Matrix([1, sp.exp(sp.I * phi_sym / 2), sp.exp(sp.I * phi_sym / 2), 1]) / 2
    rho0_s = psi_s * psi_s.H
    rho_s = sp.zeros(4, 4)
    for i, (a, b) in enumerate(bits):
        for j, (c_b, d_b) in enumerate(bits):
            rho_s[i, j] = rho0_s[i, j] * (V ** ((a != c_b) + (b != d_b)))
    X = sp.Matrix([[0, 1], [1, 0]])
    Y = sp.Matrix([[0, -sp.I], [sp.I, 0]])
    Z = sp.Matrix([[1, 0], [0, -1]])
    w_exp = sp.simplify(sp.trace((sp.kronecker_product(X, X) + sp.kronecker_product(Y, Z)) * rho_s).rewrite(sp.sin))
    assert sp.simplify(w_exp - (V ** 2 + V * sp.sin(phi_sym / 2))) == 0

    # Sweep across gravitational phase Delta_phi in (0, pi]
    phases = [
        ("pi/12", math.pi / 12.0),
        ("pi/6", math.pi / 6.0),
        ("pi/4", math.pi / 4.0),
        ("pi/3", math.pi / 3.0),
        ("pi/2", math.pi / 2.0),
        ("2*pi/3", 2.0 * math.pi / 3.0),
        ("pi", math.pi),
    ]
    rows: List[Dict[str, Any]] = []
    max_eig_mismatch = 0.0
    for label, dphi in phases:
        sin_h = math.sin(0.5 * dphi)
        v_ppt = math.sqrt(1.0 + sin_h ** 2) - sin_h
        sig_ppt = math.sqrt(2.0 * math.asinh(sin_h))
        assert abs(math.exp(-0.5 * sig_ppt ** 2) - v_ppt) < 1e-14

        v_pauli2 = 0.5 * (math.sqrt(4.0 + sin_h ** 2) - sin_h)
        sig_pauli2 = math.sqrt(-2.0 * math.log(v_pauli2))

        # Check exact boundary lambda_min(rho^{T_B}) == 0, plus strictly < 0 above and > 0 below
        lam_at_crit = float(np.min(np.linalg.eigvalsh(partial_transpose_b(build_dephased_bmv_state(dphi, v_ppt)))))
        lam_ent = float(np.min(np.linalg.eigvalsh(partial_transpose_b(build_dephased_bmv_state(dphi, min(1.0, v_ppt + 1e-3))))))
        lam_sep = float(np.min(np.linalg.eigvalsh(partial_transpose_b(build_dephased_bmv_state(dphi, max(0.0, v_ppt - 1e-3))))))
        max_eig_mismatch = max(max_eig_mismatch, abs(lam_at_crit))
        assert abs(lam_at_crit) < 1e-14
        assert lam_ent < -1e-5
        assert lam_sep > 1e-5

        # Also verify local Z-gauge invariance of PPT spectrum and check Petz fidelity at PPT threshold
        lam_sym = float(np.min(np.linalg.eigvalsh(partial_transpose_b(build_dephased_bmv_state(dphi, v_ppt, symmetric_gauge=True)))))
        assert abs(lam_sym) < 1e-14
        f_petz_ppt = math.sqrt(0.5 * (1.0 + v_ppt ** 2))

        rows.append(
            {
                "label": label,
                "Delta_phi_rad": round(dphi, 6),
                "V_crit_PPT": round(v_ppt, 8),
                "eps_iso_max_PPT": round(1.0 - v_ppt, 8),
                "sigma_crit_PPT_rad": round(sig_ppt, 8),
                "V_crit_Pauli2": round(v_pauli2, 8),
                "sigma_crit_Pauli2_rad": round(sig_pauli2, 8),
                "sigma_PPT_over_Pauli2_ratio": round(sig_ppt / sig_pauli2, 6),
                "F_Petz_plus_at_PPT_threshold": round(f_petz_ppt, 8),
            }
        )

    # Known exact special values: pi -> sqrt(2)-1, pi/2 -> (sqrt(6)-sqrt(2))/2
    assert abs(rows[-1]["V_crit_PPT"] - (math.sqrt(2.0) - 1.0)) < 1e-7
    assert abs(rows[4]["V_crit_PPT"] - 0.5 * (math.sqrt(6.0) - math.sqrt(2.0))) < 1e-7

    # Small-phase asymptotic: Delta_phi = 1e-4 => sigma_PPT / sqrt(Delta_phi) -> 1, sigma_PPT / sigma_Pauli2 -> sqrt(2)
    phi_small = 1e-4
    s_sm = math.sin(0.5 * phi_small)
    sig_ppt_sm = math.sqrt(2.0 * math.asinh(s_sm))
    v_p2_sm = 0.5 * (math.sqrt(4.0 + s_sm ** 2) - s_sm)
    sig_p2_sm = math.sqrt(-2.0 * math.log(v_p2_sm))
    asymp_ratio = sig_ppt_sm / sig_p2_sm
    assert abs(sig_ppt_sm / math.sqrt(phi_small) - 1.0) < 1e-6
    assert abs(asymp_ratio - math.sqrt(2.0)) < 1e-4

    return {
        "sympy_256_det_rho_TB_factored": str(det_factored),
        "sympy_witness_2corr_expectation": str(w_exp),
        "max_boundary_lambda_min_err": float(f"{max_eig_mismatch:.3e}"),
        "small_phase_sigma_PPT_over_sqrt_phi": round(sig_ppt_sm / math.sqrt(phi_small), 8),
        "small_phase_PPT_over_Pauli2_ratio": round(asymp_ratio, 6),
        "phase_sweep": rows,
    }


# ---------------------------------------------------------------------------
# Unital & Non-Unital Petz / JRSWW Rotated-Petz Recovery Benchmarks
# ---------------------------------------------------------------------------
def run_petz_and_jrsww_benchmarks() -> Dict[str, Any]:
    # 1. SymPy unital dephasing Petz recovery
    sigma_sym = sp.symbols("sigma_phi", nonnegative=True, real=True)
    v_sym = sp.exp(-(sigma_sym ** 2) / 2)
    p_sym = (1 - v_sym) / 2
    rho_plus = sp.Matrix([[sp.Rational(1, 2), sp.Rational(1, 2)], [sp.Rational(1, 2), sp.Rational(1, 2)]])
    z_mat = sp.Matrix([[1, 0], [0, -1]])
    e_plus = (1 - p_sym) * rho_plus + p_sym * z_mat * rho_plus * z_mat
    re_plus = sp.simplify((1 - p_sym) * e_plus + p_sym * z_mat * e_plus * z_mat)
    plus_vec = sp.Matrix([[1], [1]]) / sp.sqrt(2)
    fid_sq_sym = sp.simplify((plus_vec.T * re_plus * plus_vec)[0, 0])
    assert sp.simplify(fid_sq_sym - (1 + sp.exp(-(sigma_sym ** 2))) / 2) == 0

    # Numerical unital parity check at sigma_phi = 0.5
    sig_val = 0.5
    p_val = 0.5 * (1.0 - math.exp(-(sig_val ** 2) / 2.0))
    k_deph = [math.sqrt(1.0 - p_val) * np.eye(2, dtype=complex), math.sqrt(p_val) * np.array([[1, 0], [0, -1]], dtype=complex)]
    rho_p_np = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
    rec_deph = petz_recovery(k_deph, 0.5 * np.eye(2, dtype=complex), apply_kraus(k_deph, rho_p_np))
    fid_unital_num = uhlmann_fidelity(rec_deph, rho_p_np)
    fid_unital_exact = math.sqrt(0.5 * (1.0 + math.exp(-(sig_val ** 2))))
    assert abs(fid_unital_num - fid_unital_exact) < 1e-13

    # 2. Non-unital d = 4 amplitude-damping channel with clean Gibbs reference exp(-beta * diag(0,1,2,3))
    beta_ref = 1.0
    h_diag = np.array([0.0, 1.0, 2.0, 3.0], dtype=float)
    w_gibbs = np.exp(-beta_ref * h_diag)
    sigma_gibbs = np.diag(w_gibbs / np.sum(w_gibbs)).astype(complex)

    rng = np.random.default_rng(202209)
    g_rand = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    rho_test = hermitian_part(cmm(g_rand, g_rand.conj().T))
    rho_test /= np.trace(rho_test)

    ts = np.linspace(-6.0, 6.0, 241)
    weights = np.pi / (2.0 * (np.cosh(np.pi * ts) + 1.0))
    weights /= np.sum(weights)
    s_vals, s_vecs = np.linalg.eigh(hermitian_part(sigma_gibbs))

    gammas = [0.05, 0.15, 0.25, 0.35, 0.50, 0.65, 0.80, 0.90]
    gamma_rows: List[Dict[str, Any]] = []
    for gamma in gammas:
        k0 = np.diag([1.0, math.sqrt(1.0 - gamma), math.sqrt(1.0 - gamma), math.sqrt(1.0 - gamma)]).astype(complex)
        k_nu = [k0]
        for m in range(1, 4):
            km = np.zeros((4, 4), dtype=complex)
            km[0, m] = math.sqrt(gamma)
            k_nu.append(km)

        assert float(np.linalg.norm(sum(cmm(k.conj().T, k) for k in k_nu) - np.eye(4))) < 1e-14
        assert float(np.min(np.linalg.eigvalsh(choi_matrix_of_kraus(k_nu)))) >= -1e-14

        e_sigma = apply_kraus(k_nu, sigma_gibbs)
        rec_sigma = petz_recovery(k_nu, sigma_gibbs, e_sigma)
        fixed_pt_err = float(np.linalg.norm(rec_sigma - sigma_gibbs))
        assert fixed_pt_err < 1e-14

        e_rho = apply_kraus(k_nu, rho_test)
        rec_rho = petz_recovery(k_nu, sigma_gibbs, e_rho)
        assert abs(float(np.real(np.trace(rec_rho))) - 1.0) < 1e-13

        d_before = quantum_relative_entropy_nats(rho_test, sigma_gibbs)
        d_after = quantum_relative_entropy_nats(e_rho, e_sigma)
        delta_d = d_before - d_after
        assert delta_d >= -1e-14

        # JRSWW (2018) twirled/rotated Petz map fidelity bound
        es_vals, es_vecs = np.linalg.eigh(hermitian_part(e_sigma))
        rec_rot = np.zeros_like(sigma_gibbs, dtype=complex)
        for w_t, t_val in zip(weights, ts):
            s_p = cmm(s_vecs * (s_vals ** (0.5 + 0.5j * t_val)), s_vecs.conj().T)
            es_m = cmm(es_vecs * (es_vals ** (-0.5 - 0.5j * t_val)), es_vecs.conj().T)
            mid = cmm(cmm(es_m, e_rho), es_m.conj().T)
            rec_rot += float(w_t) * cmm(cmm(s_p, apply_kraus_adjoint(k_nu, mid)), s_p.conj().T)
        rec_rot = hermitian_part(rec_rot)

        f_raw = uhlmann_fidelity(e_rho, rho_test)
        f_petz = uhlmann_fidelity(rec_rho, rho_test)
        f_jrsww = uhlmann_fidelity(rec_rot, rho_test)
        jrsww_bound = math.exp(-0.5 * delta_d)
        if gamma >= 0.15:
            assert f_petz > f_raw, f"Expected Petz > raw for gamma={gamma}: {f_petz} <= {f_raw}"
        assert f_jrsww >= jrsww_bound - 1e-6

        gamma_rows.append(
            {
                "gamma": gamma,
                "fixed_pt_err": float(f"{fixed_pt_err:.3e}"),
                "D_before_nats": round(d_before, 6),
                "D_after_nats": round(d_after, 6),
                "delta_D_nats": round(delta_d, 6),
                "fidelity_raw": round(f_raw, 6),
                "fidelity_petz": round(f_petz, 6),
                "fidelity_jrsww_rotated": round(f_jrsww, 6),
                "jrsww_bound_exp_minus_half_dD": round(jrsww_bound, 6),
            }
        )

    return {
        "unital_dephasing_sympy_fid_sq": str(fid_sq_sym),
        "unital_check_sigma_0p5_err": float(f"{abs(fid_unital_num - fid_unital_exact):.3e}"),
        "non_unital_gibbs_beta": beta_ref,
        "non_unital_sweep": gamma_rows,
    }


# ---------------------------------------------------------------------------
# Symmetries & Limiting-Case Unit Tests
# ---------------------------------------------------------------------------
def run_symmetry_and_limit_tests() -> Dict[str, Any]:
    # 1. Zero-noise limit sigma_phi = 0 => V = 1, F_Petz = 1
    assert abs(math.sqrt(0.5 * (1.0 + math.exp(0.0))) - 1.0) < 1e-15

    # 2. Zero-phase limit Delta_phi = 0 => V_crit = 1, rho^{T_B} == rho (product |++>)
    rho_zero = build_dephased_bmv_state(0.0, 1.0)
    lam_zero = float(np.min(np.linalg.eigvalsh(partial_transpose_b(rho_zero))))
    assert abs(lam_zero) < 1e-15

    # 3. Partial-transpose qubit symmetry (swap A <-> B preserves PPT spectrum for symmetric state)
    rho_sym = build_dephased_bmv_state(1.23, 0.72, symmetric_gauge=True)
    pt_b = partial_transpose_b(rho_sym)
    pt_a = hermitian_part(rho_sym.reshape(2, 2, 2, 2).transpose(2, 1, 0, 3).reshape(4, 4))
    swap_ppt_err = float(np.max(np.abs(np.linalg.eigvalsh(pt_b) - np.linalg.eigvalsh(pt_a))))
    assert swap_ppt_err < 1e-14

    # 4. Unitary invariance of quantum relative entropy D(U rho U^dag || U sigma U^dag)
    rng = np.random.default_rng(202210)
    u_rot = np.linalg.qr(rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4)))[0]
    g_r = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    rho_a = hermitian_part(cmm(g_r, g_r.conj().T))
    rho_a /= np.trace(rho_a)
    sigma_a = np.diag([0.4, 0.3, 0.2, 0.1]).astype(complex)
    dkl_0 = quantum_relative_entropy_nats(rho_a, sigma_a)
    dkl_u = quantum_relative_entropy_nats(
        hermitian_part(cmm(cmm(u_rot, rho_a), u_rot.conj().T)),
        hermitian_part(cmm(cmm(u_rot, sigma_a), u_rot.conj().T)),
    )
    dkl_inv_err = abs(dkl_0 - dkl_u)
    assert dkl_inv_err < 1e-13

    return {
        "zero_phase_lambda_min_err": float(f"{abs(lam_zero):.3e}"),
        "ppt_qubit_swap_err": float(f"{swap_ppt_err:.3e}"),
        "relative_entropy_unitary_invariance_err": float(f"{dkl_inv_err:.3e}"),
        "all_invariances_passed": True,
    }


def build_report() -> Dict[str, Any]:
    t2 = run_theorem2_bmv_ppt()
    petz = run_petz_and_jrsww_benchmarks()
    g3 = run_symmetry_and_limit_tests()
    payload: Dict[str, Any] = {
        "module": "bmv_ppt_threshold_and_petz",
        "scope": "Exact two-qubit BMV dephasing PPT entanglement threshold and Petz/JRSWW channel recovery benchmarks",
        "theorem2_bmv_ppt": t2,
        "petz_and_jrsww_benchmarks": petz,
        "invariances": g3,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["report_sha256_16"] = hashlib.sha256(canonical).hexdigest()[:16]
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Theorem 2 BMV PPT threshold & Petz/JRSWW benchmarks")
    parser.add_argument("--no-write", action="store_true", help="Verify without writing JSON output")
    args = parser.parse_args()

    t0 = time.perf_counter()
    report = build_report()
    dt = time.perf_counter() - t0

    out_path = Path(__file__).resolve().parent.parent / "data" / "results_bmv_ppt_threshold_and_petz.json"
    if not args.no_write:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    t2 = report["theorem2_bmv_ppt"]
    print(
        f"[BMV-PPT-PETZ PASS] sha256_16={report['report_sha256_16']} "
        f"V_PPT(pi)={t2['phase_sweep'][-1]['V_crit_PPT']} "
        f"asymp_ratio={t2['small_phase_PPT_over_Pauli2_ratio']} "
        f"dt={dt:.3f}s no_write={args.no_write}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
