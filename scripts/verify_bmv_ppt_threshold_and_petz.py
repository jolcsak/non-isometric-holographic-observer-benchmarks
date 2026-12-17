#!/usr/bin/env python3
"""
Exact BMV Dephasing PPT Entanglement Threshold & Petz / JRSWW Recovery
=======================================================================

Executable benchmarks and finite-dimensional matrix checks:
1. Proposition 1 (Closed-Form PPT Entanglement Threshold & Witness Equivalence):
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
   We also compute the exact 3x3 Pauli correlation tensor T in symmetric gauge
   and prove that the 3-correlator witness W_3 = I - X x X - Y x Z - Z x Y
   (nuclear norm ||T||_* = V^2 + 2*V*s > 1) saturates the full PPT ceiling
   identically across Delta_phi in (0, pi], whereas the incomplete 2-correlator
   witness W_2 = I - X x X - Y x Z suffers an asymptotic sqrt(2) noise penalty
   simply from omitting Z x Y.
2. Unital & Non-Unital Petz / JRSWW Rotated-Petz Recovery Ensemble Benchmarks:
   - Exact SymPy fidelity F_Petz(|+>, R_{I/2, E}(E(|+>))) = sqrt((1 + e^{-sigma^2})/2)
     for single-qubit dephasing.
   - Non-unital amplitude-relaxation channel on d = 4 with Gibbs reference state
     sigma_beta proportional to exp(-beta * diag(0, 1, 2, 3)) evaluated across a
     100-state random ensemble (50 full-rank Wishart + 50 pure/rank-2 states)
     and 8 relaxation rates gamma in [0.05, 0.90] (800 pairs), verifying 0
     violations of the universal JRSWW (2018) bound F(rho, R_rot(E(rho))) >=
     exp(-Delta_D / 2) and reporting ensemble medians, IQRs, and win fractions.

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
# Proposition 1: Exact Symbolic PPT Threshold & Witness Equivalence
# ---------------------------------------------------------------------------
def run_proposition1_bmv_ppt() -> Dict[str, Any]:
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
    paulis = [X, Y, Z]
    # Exact symbolic 3x3 spin correlation tensor T_ij = Tr((sigma_i x sigma_j) rho_s)
    t_mat_sym = sp.zeros(3, 3)
    for idx_i in range(3):
        for idx_j in range(3):
            t_mat_sym[idx_i, idx_j] = sp.simplify(
                sp.trace(sp.kronecker_product(paulis[idx_i], paulis[idx_j]) * rho_s).rewrite(sp.sin)
            )
    expected_t = sp.Matrix([[V ** 2, 0, 0], [0, 0, V * sp.sin(phi_sym / 2)], [0, V * sp.sin(phi_sym / 2), 0]])
    assert sp.simplify(t_mat_sym - expected_t) == sp.zeros(3, 3)

    w2_exp = sp.simplify(sp.trace((sp.kronecker_product(X, X) + sp.kronecker_product(Y, Z)) * rho_s).rewrite(sp.sin))
    w3_exp = sp.simplify(
        sp.trace((sp.kronecker_product(X, X) + sp.kronecker_product(Y, Z) + sp.kronecker_product(Z, Y)) * rho_s).rewrite(sp.sin)
    )
    assert sp.simplify(w2_exp - (V ** 2 + V * sp.sin(phi_sym / 2))) == 0
    assert sp.simplify(w3_exp - (V ** 2 + 2 * V * sp.sin(phi_sym / 2))) == 0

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

        # Also verify local Z-gauge invariance, nuclear norm ||T||_* == 1 at PPT threshold, and Petz fidelity
        rho_sym_crit = build_dephased_bmv_state(dphi, v_ppt, symmetric_gauge=True)
        lam_sym = float(np.min(np.linalg.eigvalsh(partial_transpose_b(rho_sym_crit))))
        assert abs(lam_sym) < 1e-14
        pauli_np = [
            np.array([[0, 1], [1, 0]], dtype=complex),
            np.array([[0, -1j], [1j, 0]], dtype=complex),
            np.array([[1, 0], [0, -1]], dtype=complex),
        ]
        t_num = np.array(
            [[float(np.real(np.trace(cmm(np.kron(pauli_np[pi], pauli_np[pj]), rho_sym_crit)))) for pj in range(3)] for pi in range(3)]
        )
        t_nuc = float(np.sum(np.linalg.svd(t_num, compute_uv=False)))
        assert abs(t_nuc - 1.0) < 1e-14, f"Correlation nuclear norm != 1 at PPT threshold: {t_nuc}"

        f_petz_ppt = math.sqrt(0.5 * (1.0 + v_ppt ** 2))

        rows.append(
            {
                "label": label,
                "Delta_phi_rad": round(dphi, 6),
                "V_crit_PPT": round(v_ppt, 8),
                "V_crit_W3_and_T_nuc": round(v_ppt, 8),
                "T_nuclear_norm_at_PPT": round(t_nuc, 12),
                "eps_iso_max_PPT": round(1.0 - v_ppt, 8),
                "sigma_crit_PPT_rad": round(sig_ppt, 8),
                "V_crit_W2_suboptimal": round(v_pauli2, 8),
                "sigma_crit_W2_suboptimal_rad": round(sig_pauli2, 8),
                "W2_suboptimality_ratio_sigma_PPT_over_W2": round(sig_ppt / sig_pauli2, 6),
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
        "sympy_correlation_tensor_T": str(t_mat_sym),
        "sympy_W2_expectation": str(w2_exp),
        "sympy_W3_expectation_equals_nuclear_norm": str(w3_exp),
        "max_boundary_lambda_min_err": float(f"{max_eig_mismatch:.3e}"),
        "small_phase_sigma_PPT_over_sqrt_phi": round(sig_ppt_sm / math.sqrt(phi_small), 8),
        "small_phase_W2_suboptimality_ratio": round(asymp_ratio, 6),
        "phase_sweep": rows,
    }


# ---------------------------------------------------------------------------
# Unital & Non-Unital 100-State Ensemble Petz / JRSWW Recovery Benchmarks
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

    sig_val = 0.5
    p_val = 0.5 * (1.0 - math.exp(-(sig_val ** 2) / 2.0))
    k_deph = [math.sqrt(1.0 - p_val) * np.eye(2, dtype=complex), math.sqrt(p_val) * np.array([[1, 0], [0, -1]], dtype=complex)]
    rho_p_np = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
    rec_deph = petz_recovery(k_deph, 0.5 * np.eye(2, dtype=complex), apply_kraus(k_deph, rho_p_np))
    fid_unital_num = uhlmann_fidelity(rec_deph, rho_p_np)
    fid_unital_exact = math.sqrt(0.5 * (1.0 + math.exp(-(sig_val ** 2))))
    assert abs(fid_unital_num - fid_unital_exact) < 1e-13

    # 2. Non-unital d = 4 amplitude-damping ensemble (50 full-rank + 50 low-rank/pure = 100 states x 8 gammas = 800 pairs)
    beta_ref = 1.0
    h_diag = np.array([0.0, 1.0, 2.0, 3.0], dtype=float)
    w_gibbs = np.exp(-beta_ref * h_diag)
    sigma_gibbs = np.diag(w_gibbs / np.sum(w_gibbs)).astype(complex)

    rng = np.random.default_rng(202209)
    n_full, n_low = 50, 50
    ensemble: List[np.ndarray] = []
    for k in range(n_full):
        g_m = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
        r_m = hermitian_part(cmm(g_m, g_m.conj().T))
        r_m /= np.trace(r_m)
        ensemble.append(r_m)
    for k in range(n_low):
        r_cols = 1 if k < 25 else 2
        g_m = rng.standard_normal((4, r_cols)) + 1j * rng.standard_normal((4, r_cols))
        r_m = hermitian_part(cmm(g_m, g_m.conj().T))
        r_m /= np.trace(r_m)
        ensemble.append(r_m)
    n_states = len(ensemble)

    ts = np.linspace(-6.0, 6.0, 161)
    weights = np.pi / (2.0 * (np.cosh(np.pi * ts) + 1.0))
    weights /= np.sum(weights)
    s_vals, s_vecs = np.linalg.eigh(hermitian_part(sigma_gibbs))
    s_p_all = np.einsum("ij,tj,kj->tik", s_vecs, s_vals[None, :] ** (0.5 + 0.5j * ts[:, None]), s_vecs.conj())

    gammas = [0.05, 0.15, 0.25, 0.35, 0.50, 0.65, 0.80, 0.90]
    gamma_rows: List[Dict[str, Any]] = []
    total_pairs = 0
    total_jrsww_violations = 0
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
        # Implementation sanity check: Petz map recovers its own reference image sigma -> sigma
        assert float(np.linalg.norm(petz_recovery(k_nu, sigma_gibbs, e_sigma) - sigma_gibbs)) < 1e-14

        es_vals, es_vecs = np.linalg.eigh(hermitian_part(e_sigma))
        es_m_all = np.einsum("ij,tj,kj->tik", es_vecs, es_vals[None, :] ** (-0.5 - 0.5j * ts[:, None]), es_vecs.conj())

        raw_arr = np.empty(n_states, dtype=float)
        petz_arr = np.empty(n_states, dtype=float)
        rot_arr = np.empty(n_states, dtype=float)
        bnd_arr = np.empty(n_states, dtype=float)
        dd_arr = np.empty(n_states, dtype=float)

        for idx, rho_test in enumerate(ensemble):
            e_rho = apply_kraus(k_nu, rho_test)
            rec_rho = petz_recovery(k_nu, sigma_gibbs, e_rho)
            assert abs(float(np.real(np.trace(rec_rho))) - 1.0) < 1e-13

            d_before = quantum_relative_entropy_nats(rho_test, sigma_gibbs)
            d_after = quantum_relative_entropy_nats(e_rho, e_sigma)
            delta_d = d_before - d_after
            assert delta_d >= -1e-14

            # Vectorized JRSWW (2018) twirled/rotated Petz map
            mid = np.einsum("tij,jk,tlk->til", es_m_all, e_rho, es_m_all.conj())
            adj = np.zeros_like(mid)
            for k_op in k_nu:
                adj += np.einsum("ji,tjk,kl->til", k_op.conj(), mid, k_op)
            rec_rot = hermitian_part(np.einsum("t,tij,tjk,tlk->il", weights, s_p_all, adj, s_p_all.conj()))

            f_raw = uhlmann_fidelity(e_rho, rho_test)
            f_petz = uhlmann_fidelity(rec_rho, rho_test)
            f_jrsww = uhlmann_fidelity(rec_rot, rho_test)
            jrsww_bound = math.exp(-0.5 * delta_d)

            total_pairs += 1
            if f_jrsww < jrsww_bound - 1e-5:
                total_jrsww_violations += 1
            assert f_jrsww >= jrsww_bound - 1e-5, f"JRSWW violated at gamma={gamma}, idx={idx}: {f_jrsww} < {jrsww_bound}"

            raw_arr[idx] = f_raw
            petz_arr[idx] = f_petz
            rot_arr[idx] = f_jrsww
            bnd_arr[idx] = jrsww_bound
            dd_arr[idx] = delta_d

        petz_wins = int(np.sum(petz_arr > raw_arr))
        gamma_rows.append(
            {
                "gamma": gamma,
                "n_states": n_states,
                "petz_beats_raw_count": petz_wins,
                "petz_beats_raw_fraction": round(petz_wins / float(n_states), 4),
                "median_delta_D_nats": round(float(np.median(dd_arr)), 6),
                "fidelity_raw_median": round(float(np.median(raw_arr)), 6),
                "fidelity_raw_q25": round(float(np.quantile(raw_arr, 0.25)), 6),
                "fidelity_raw_q75": round(float(np.quantile(raw_arr, 0.75)), 6),
                "fidelity_petz_median": round(float(np.median(petz_arr)), 6),
                "fidelity_petz_q25": round(float(np.quantile(petz_arr, 0.25)), 6),
                "fidelity_petz_q75": round(float(np.quantile(petz_arr, 0.75)), 6),
                "fidelity_jrsww_median": round(float(np.median(rot_arr)), 6),
                "fidelity_jrsww_q25": round(float(np.quantile(rot_arr, 0.25)), 6),
                "fidelity_jrsww_q75": round(float(np.quantile(rot_arr, 0.75)), 6),
                "jrsww_bound_median": round(float(np.median(bnd_arr)), 6),
                "min_jrsww_margin": round(float(np.min(rot_arr - bnd_arr)), 6),
            }
        )

    assert total_jrsww_violations == 0
    return {
        "unital_dephasing_sympy_fid_sq": str(fid_sq_sym),
        "unital_check_sigma_0p5_err": float(f"{abs(fid_unital_num - fid_unital_exact):.3e}"),
        "non_unital_gibbs_beta": beta_ref,
        "ensemble_composition": {"full_rank_wishart": n_full, "low_rank_and_pure": n_low, "total_states": n_states, "total_pairs": total_pairs},
        "total_jrsww_bound_violations": total_jrsww_violations,
        "non_unital_ensemble_sweep": gamma_rows,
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
    p1 = run_proposition1_bmv_ppt()
    petz = run_petz_and_jrsww_benchmarks()
    g3 = run_symmetry_and_limit_tests()
    payload: Dict[str, Any] = {
        "module": "bmv_ppt_threshold_and_petz",
        "scope": "Closed-form two-qubit BMV dephasing PPT entanglement threshold (Proposition 1) and 100-state Petz/JRSWW channel recovery benchmarks",
        "proposition1_bmv_ppt": p1,
        "petz_and_jrsww_benchmarks": petz,
        "invariances": g3,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["report_sha256_16"] = hashlib.sha256(canonical).hexdigest()[:16]
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Proposition 1 BMV PPT threshold & 100-state Petz/JRSWW benchmarks")
    parser.add_argument("--no-write", action="store_true", help="Verify without writing JSON output")
    args = parser.parse_args()

    t0 = time.perf_counter()
    report = build_report()
    dt = time.perf_counter() - t0

    out_path = Path(__file__).resolve().parent.parent / "data" / "results_bmv_ppt_threshold_and_petz.json"
    if not args.no_write:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    p1 = report["proposition1_bmv_ppt"]
    sw = report["petz_and_jrsww_benchmarks"]["non_unital_ensemble_sweep"]
    print(
        f"[BMV-PPT-PETZ PASS] sha256_16={report['report_sha256_16']} "
        f"V_PPT(pi)={p1['phase_sweep'][-1]['V_crit_PPT']} "
        f"petz_wins(g=0.05->0.90)={sw[0]['petz_beats_raw_count']}->{sw[-1]['petz_beats_raw_count']}/100 "
        f"dt={dt:.3f}s no_write={args.no_write}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
