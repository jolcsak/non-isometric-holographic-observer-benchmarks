#!/usr/bin/env python3
"""
Non-Isometric Holographic Encodings: Haar Scrambling vs. Deterministic
Feshbach-Schur / Davis-Kahan IR Protection
=======================================================================

Executable benchmarks and finite-dimensional matrix checks:
1. Published Literature Benchmarks:
   - Almheiri, Dong, Harlow (JHEP 04 (2015) 163, arXiv:1411.7041) &
     Knill-Laflamme (Phys. Rev. A 55, 900 (1997)): exact [[3,1,2]]_3 qutrit
     isometry, 1-qutrit erasure blindness, 2-erasure zero mutual information,
     and 2-qutrit wedge unitary recovery.
   - Exact Feshbach-Schur resolvent identity, partial-trace CPTP Choi PSD check,
     and superoperator/state rank-nullity identities.
2. Symbolic U(D) 2-Design Weingarten Derivation & Haar Monte Carlo Check:
   - Motivated by Akers, Engelhardt, Harlow, Penington, Vardhan (arXiv:2207.06536 (2022)):
     exact SymPy U(D) 2-design Weingarten moments for post-selected maps
     V = sqrt(d_P) <0|_P U |0>_f and Monte Carlo cross-check (N_mc = 1500).
3. Lemma 1 (One-Sided Sylvester Davis-Kahan IR-Protection Bound):
   For Hermitian H = H_O x I_E + Delta_UV I_O x H_E + g H_int (g in R) with
   H_E |0>_E = 0 and excited spectrum >= 1, whenever gamma = Delta_UV - delta_O - |g| ||H_int||_2 > 0,
       ||I_{d_O} - U_IR^dag P_0 U_IR||_2 = ||sin Theta(P_0, P_IR)||_2^2
           <= (|g| ||Q_0 H_int||_2 / gamma)^2,
   verified on 16D/32D sweeps and a 500-case random fuzz ensemble (degenerate H_O,
   negative g, and pure P_0-Q_0 couplings) showing tightness near 1.0, plus an
   illustrative single-vector defect comparison with Haar single-vector variance.

Explicit Conventions:
- Bra-ket inner product convention (linear in ket, conjugate-linear in bra).
- Operator spectral norm ||M||_2 = max singular value of M.
- Complex matrix products use np.einsum ("cmm"/"cmv") to avoid spurious FPU
  warnings from BLAS matmul on macOS under `python3 -W error`.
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
# Matrix Analysis Helpers
# ---------------------------------------------------------------------------
def cmm(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Complex matrix multiplication avoiding BLAS FPU warning flags."""
    return np.einsum("ik,kj->ij", a, b)


def cmv(a: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.einsum("ij,j->i", a, v)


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


def von_neumann_entropy_nats(rho: np.ndarray) -> float:
    evals = np.linalg.eigvalsh(hermitian_part(rho))
    pos = evals[evals > 1e-15]
    return float(-np.sum(pos * np.log(pos)))


def partial_trace_e(rho_oe: np.ndarray, d_o: int, d_e: int) -> np.ndarray:
    return np.einsum("ieje->ij", rho_oe.reshape(d_o, d_e, d_o, d_e))


def choi_matrix_of_kraus(kraus_ops: List[np.ndarray]) -> np.ndarray:
    d_in = kraus_ops[0].shape[1]
    d_out = kraus_ops[0].shape[0]
    choi = np.zeros((d_in * d_out, d_in * d_out), dtype=complex)
    for k in kraus_ops:
        vec_k = k.T.reshape(-1, 1)
        choi += cmm(vec_k, vec_k.conj().T)
    return hermitian_part(choi)


def random_haar_unitary(d: int, rng: np.random.Generator) -> np.ndarray:
    z = (rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))) / math.sqrt(2.0)
    q, r = np.linalg.qr(z)
    diag = np.diag(r)
    phases = np.where(np.abs(diag) > 0, diag / np.abs(diag), 1.0 + 0.0j)
    return q * phases[None, :]


# ---------------------------------------------------------------------------
# Literature Benchmarks
# ---------------------------------------------------------------------------
def run_literature_benchmarks() -> Dict[str, Any]:
    # 1A. Akers et al. (2022) exact U(D) 2-design Weingarten moments
    d_B, d_P = sp.symbols("d_B d_P", positive=True, integer=True)
    D = d_B * d_P

    def weingarten_2design(trA, trB, trAB, trR1, trR2, trR1R2):
        num = (trA * trB * trR1 * trR2 + trAB * trR1R2) - (
            trA * trB * trR1R2 + trAB * trR1 * trR2
        ) / D
        return sp.simplify(num / (D ** 2 - 1))

    second_mom_diag = sp.simplify(d_P ** 2 * weingarten_2design(d_B, d_B, d_B, 1, 1, 1))
    var_diag_sym = sp.factor(second_mom_diag - 1)
    expected_var_diag = (d_P - 1) / (d_B * d_P + 1)
    assert sp.simplify(var_diag_sym - expected_var_diag) == 0

    second_mom_orth = sp.factor(d_P ** 2 * weingarten_2design(d_B, d_B, d_B, 0, 0, 1))
    expected_orth = d_B * d_P * (d_P - 1) / (d_B ** 2 * d_P ** 2 - 1)
    assert sp.simplify(second_mom_orth - expected_orth) == 0
    assert sp.simplify(var_diag_sym.subs(d_P, 1)) == 0
    assert sp.simplify(second_mom_orth.subs(d_P, 1)) == 0

    db_num, dp_num, deff_num, df_num = 8, 8, 16, 4
    d_tot = db_num * dp_num
    assert d_tot == deff_num * df_num
    rng = np.random.default_rng(202207)
    n_mc = 1500
    diag_vals = np.empty(n_mc, dtype=float)
    orth_vals = np.empty(n_mc, dtype=complex)
    scale = math.sqrt(dp_num)
    for m in range(n_mc):
        u = random_haar_unitary(d_tot, rng)
        v = scale * u[:db_num, :deff_num]
        c0 = v[:, 0]
        c1 = v[:, 1]
        diag_vals[m] = float(np.real(np.vdot(c0, c0)))
        orth_vals[m] = np.vdot(c0, c1)

    mean_diag_mc = float(np.mean(diag_vals))
    var_diag_mc = float(np.var(diag_vals, ddof=1))
    var_diag_th = (dp_num - 1.0) / (db_num * dp_num + 1.0)
    orth_sq_mc = float(np.mean(np.abs(orth_vals) ** 2))
    orth_sq_th = (db_num * dp_num * (dp_num - 1.0)) / (db_num ** 2 * dp_num ** 2 - 1.0)

    mean_diag_se = float(np.std(diag_vals, ddof=1) / math.sqrt(n_mc))
    var_diag_rel_err = abs(var_diag_mc - var_diag_th) / var_diag_th
    orth_sq_se = float(np.std(np.abs(orth_vals) ** 2, ddof=1) / math.sqrt(n_mc))
    orth_sq_rel_err = abs(orth_sq_mc - orth_sq_th) / orth_sq_th

    assert abs(mean_diag_mc - 1.0) < 3.5 * mean_diag_se
    assert var_diag_rel_err < 0.06
    assert abs(orth_sq_mc - orth_sq_th) < 3.5 * orth_sq_se and orth_sq_rel_err < 0.06

    # 1B. Almheiri-Dong-Harlow (2015) & Knill-Laflamme (1997) [[3,1,2]]_3 qutrit code
    basis3 = np.eye(3, dtype=complex)

    def ket3(a: int, b: int, c: int) -> np.ndarray:
        return np.kron(np.kron(basis3[a], basis3[b]), basis3[c])

    w_adh = np.zeros((27, 3), dtype=complex)
    w_adh[:, 0] = (ket3(0, 0, 0) + ket3(1, 1, 1) + ket3(2, 2, 2)) / math.sqrt(3.0)
    w_adh[:, 1] = (ket3(0, 1, 2) + ket3(1, 2, 0) + ket3(2, 0, 1)) / math.sqrt(3.0)
    w_adh[:, 2] = (ket3(0, 2, 1) + ket3(1, 0, 2) + ket3(2, 1, 0)) / math.sqrt(3.0)

    isometry_err = float(np.linalg.norm(cmm(w_adh.conj().T, w_adh) - np.eye(3)))
    assert isometry_err < 1e-14

    max_kl_err = 0.0
    for site in (0, 1, 2):
        for i in range(3):
            for j in range(3):
                op = np.outer(w_adh[:, i], w_adh[:, j].conj()).reshape(3, 3, 3, 3, 3, 3)
                if site == 0:
                    red = np.einsum("abcdbc->ad", op)
                elif site == 1:
                    red = np.einsum("abcaec->be", op)
                else:
                    red = np.einsum("abcabf->cf", op)
                target = (1.0 / 3.0) * (1.0 if i == j else 0.0) * np.eye(3)
                max_kl_err = max(max_kl_err, float(np.linalg.norm(red - target)))
    assert max_kl_err < 1e-14

    max_single_site_mi = 0.0
    phi_ref_code = sum(np.kron(basis3[i], w_adh[:, i]) for i in range(3)) / math.sqrt(3.0)
    rho_rc = np.outer(phi_ref_code, phi_ref_code.conj()).reshape(3, 3, 3, 3, 3, 3, 3, 3)
    for site in (0, 1, 2):
        if site == 0:
            rho_rq = np.einsum("rabcsebc->rase", rho_rc).reshape(9, 9)
        elif site == 1:
            rho_rq = np.einsum("rabcsaec->rbse", rho_rc).reshape(9, 9)
        else:
            rho_rq = np.einsum("rabcsabf->rcsf", rho_rc).reshape(9, 9)
        mi = 2.0 * math.log(3.0) - von_neumann_entropy_nats(rho_rq)
        max_single_site_mi = max(max_single_site_mi, abs(mi))
    assert max_single_site_mi < 1e-13

    u12 = np.zeros((9, 9), dtype=complex)
    for a in range(3):
        for b in range(3):
            u12[3 * ((b - a) % 3) + ((2 * a - b) % 3), 3 * a + b] = 1.0
    assert float(np.linalg.norm(cmm(u12.conj().T, u12) - np.eye(9))) < 1e-14

    u12_id3 = np.kron(u12, np.eye(3, dtype=complex))
    psi_logical = np.array([0.4 + 0.2j, -0.5 + 0.1j, 0.3 - 0.65j], dtype=complex)
    psi_logical /= np.linalg.norm(psi_logical)
    decoded = cmv(u12_id3, cmv(w_adh, psi_logical))
    rho_rec = partial_trace_e(np.outer(decoded, decoded.conj()), 3, 9)
    adh_fid = uhlmann_fidelity(rho_rec, np.outer(psi_logical, psi_logical.conj()))
    assert abs(adh_fid - 1.0) < 1e-14

    # 1C. Feshbach-Schur resolvent identity, CPTP Choi PSD, and rank-nullity checks
    h_pp = np.array([[1.1, 0.2 - 0.1j], [0.2 + 0.1j, 1.8]], dtype=complex)
    h_ee = np.array([[5.0, 0.4, -0.2], [0.4, 6.2, 0.3], [-0.2, 0.3, 7.5]], dtype=complex)
    h_pe = np.array([[0.3, -0.15j, 0.25], [-0.2, 0.4, 0.1j]], dtype=complex)
    h_full = np.block([[h_pp, h_pe], [h_pe.conj().T, h_ee]])
    z_spec = 1.35 + 0.45j
    g_full_pp = np.linalg.inv(z_spec * np.eye(5) - h_full)[:2, :2]
    sigma_z = cmm(cmm(h_pe, np.linalg.inv(z_spec * np.eye(3) - h_ee)), h_pe.conj().T)
    g_schur_pp = np.linalg.inv(z_spec * np.eye(2) - h_pp - sigma_z)
    schur_err = float(np.linalg.norm(g_full_pp - g_schur_pp))
    assert schur_err < 1e-14

    d_o, d_e = 4, 4
    d_in = d_o * d_e
    k_trace = [np.kron(np.eye(d_o, dtype=complex), np.eye(d_e, dtype=complex)[a : a + 1, :]) for a in range(d_e)]
    assert float(np.linalg.norm(sum(cmm(k.conj().T, k) for k in k_trace) - np.eye(d_in))) < 1e-14
    choi_min_eig = float(np.min(np.linalg.eigvalsh(choi_matrix_of_kraus(k_trace))))
    assert choi_min_eig >= -1e-14

    sup = np.zeros((d_o * d_o, d_in * d_in), dtype=float)
    for j in range(d_o):
        for k in range(d_o):
            row = j * d_o + k
            for i in range(d_e):
                sup[row, (j * d_e + i) * d_in + (k * d_e + i)] = 1.0
    svals = np.linalg.svd(sup, compute_uv=False)
    rank_tr_e = int(np.sum(svals > 1e-12))
    nullity_tr_e = sup.shape[1] - rank_tr_e
    assert rank_tr_e == 16 and nullity_tr_e == 240
    assert float(np.max(np.abs(svals[:rank_tr_e] - math.sqrt(d_e)))) < 1e-14

    d_st_in, d_st_out = 64, 8
    u64 = random_haar_unitary(d_st_in, rng)
    v_state = math.sqrt(d_st_in / d_st_out) * u64[:d_st_out, :]
    _, s_state, vh_state = np.linalg.svd(v_state, full_matrices=True)
    rank_v = int(np.sum(s_state > 1e-12))
    nullity_v = d_st_in - rank_v
    assert rank_v == d_st_out and nullity_v == d_st_in - d_st_out
    null_norm = float(np.linalg.norm(cmv(v_state, vh_state[-1, :].conj())))
    assert null_norm < 1e-14

    return {
        "symbolic_2design_weingarten_moments": {
            "context_citation": "Akers, Engelhardt, Harlow, Penington, Vardhan, arXiv:2207.06536 (2022)",
            "sympy_var_diag": str(var_diag_sym),
            "sympy_second_moment_orth": str(second_mom_orth),
            "parameters": {"d_B": db_num, "d_P": dp_num, "d_eff": deff_num, "d_f": df_num, "D": d_tot, "N_mc": n_mc},
            "haar_diag_mean": round(mean_diag_mc, 6),
            "haar_diag_var_mc": round(var_diag_mc, 6),
            "haar_diag_var_exact": round(var_diag_th, 6),
            "haar_diag_var_rel_err": round(var_diag_rel_err, 6),
            "haar_orth_sq_mc": round(orth_sq_mc, 6),
            "haar_orth_sq_exact": round(orth_sq_th, 6),
            "haar_orth_sq_rel_err": round(orth_sq_rel_err, 6),
            "assert_passed": True,
        },
        "literature_benchmarks": {
            "adh2015_knill_laflamme_qutrit": {
                "citation": "Almheiri, Dong, Harlow, JHEP 04 (2015) 163 (arXiv:1411.7041); Knill & Laflamme, Phys. Rev. A 55, 900 (1997)",
                "isometry_err": float(f"{isometry_err:.3e}"),
                "max_single_qutrit_kl_err": float(f"{max_kl_err:.3e}"),
                "two_erasure_max_mutual_info": float(f"{max_single_site_mi:.3e}"),
                "two_qutrit_recovery_fidelity": round(adh_fid, 14),
                "assert_passed": True,
            },
            "feshbach_schur_and_cptp_rank_nullity": {
                "schur_resolvent_err": float(f"{schur_err:.3e}"),
                "partial_trace_choi_min_eig": float(f"{choi_min_eig:.3e}"),
                "superoperator_4x4_rank": rank_tr_e,
                "superoperator_4x4_nullity": nullity_tr_e,
                "state_map_64_to_8_rank": rank_v,
                "state_map_64_to_8_nullity": nullity_v,
                "explicit_null_state_output_norm": float(f"{null_norm:.3e}"),
                "assert_passed": True,
            },
        },
    }


# ---------------------------------------------------------------------------
# Theorem 1: Deterministic Feshbach-Schur / Davis-Kahan IR-Protection Bound
# ---------------------------------------------------------------------------
def build_generic_bipartite_model(d_o: int, d_e: int, seed: int) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    h_o = np.diag(np.linspace(0.0, 1.0, d_o)).astype(complex)
    delta_o = float(np.max(np.real(np.diag(h_o))) - np.min(np.real(np.diag(h_o))))

    # UV sector H_E with |0>_E at energy 0 and excited spectrum in [1.0, 2.3]
    exc_eigs = np.linspace(1.0, 2.3, d_e - 1)
    v_rot = random_haar_unitary(d_e - 1, rng)
    h_e = np.zeros((d_e, d_e), dtype=complex)
    h_e[1:, 1:] = hermitian_part(cmm(cmm(v_rot, np.diag(exc_eigs)), v_rot.conj().T))

    a_o = hermitian_part(rng.standard_normal((d_o, d_o)) + 1j * rng.standard_normal((d_o, d_o)))
    a_o /= np.linalg.norm(a_o, 2)
    b_e = np.zeros((d_e, d_e), dtype=complex)
    off = rng.standard_normal(d_e - 1) + 1j * rng.standard_normal(d_e - 1)
    b_e[0, 1:] = off
    b_e[1:, 0] = off.conj()
    b_e /= np.linalg.norm(b_e, 2)
    h_int = np.kron(a_o, b_e)

    e0 = np.zeros((1, d_e), dtype=complex)
    e0[0, 0] = 1.0
    v_ir = np.kron(np.eye(d_o, dtype=complex), e0)
    p0 = cmm(v_ir.conj().T, v_ir)
    q0 = np.eye(d_o * d_e, dtype=complex) - p0
    return {
        "d_o": d_o,
        "d_e": d_e,
        "h_o": h_o,
        "delta_o": delta_o,
        "h_e": h_e,
        "h_int": h_int,
        "v_ir": v_ir,
        "p0": p0,
        "q0": q0,
        "norm_hint": float(np.linalg.norm(h_int, 2)),
        "norm_q0_hint": float(np.linalg.norm(cmm(q0, h_int), 2)),
    }


def eval_ir_sweep(model: Dict[str, Any], delta_uv: float, ratios: List[float]) -> List[Dict[str, Any]]:
    d_o = model["d_o"]
    d_e = model["d_e"]
    h0 = np.kron(model["h_o"], np.eye(d_e)) + delta_uv * np.kron(np.eye(d_o), model["h_e"])
    rows: List[Dict[str, Any]] = []
    for r in ratios:
        g_val = r * delta_uv
        h_tot = hermitian_part(h0 + g_val * model["h_int"])
        _, evecs = np.linalg.eigh(h_tot)
        u_ir = evecs[:, :d_o]
        u_uv = evecs[:, d_o:]
        gram_ir = cmm(cmm(u_ir.conj().T, model["p0"]), u_ir)
        ir_distortion = float(np.linalg.norm(np.eye(d_o) - gram_ir, 2))
        max_norm_defect = float(1.0 - np.min(np.real(np.diag(gram_ir))))
        uv_leak = float(np.linalg.norm(cmm(model["v_ir"], u_uv), 2))
        gamma = delta_uv - model["delta_o"] - abs(g_val) * model["norm_hint"]
        dk_bound = float((abs(g_val) * model["norm_q0_hint"] / gamma) ** 2) if gamma > 0.0 else None
        if dk_bound is not None:
            assert ir_distortion <= dk_bound + 1e-14, (
                f"Davis-Kahan IR bound violated at r={r}: {ir_distortion} > {dk_bound}"
            )
        rows.append(
            {
                "r_g_over_Delta_UV": r,
                "ir_gram_spectral_distortion": round(ir_distortion, 10),
                "max_ir_norm_defect": round(max_norm_defect, 10),
                "uv_subspace_readout_leak": round(uv_leak, 10),
                "spectral_gap_gamma": round(gamma, 6),
                "davis_kahan_bound": round(dk_bound, 10) if dk_bound is not None else None,
            }
        )
    return rows


def run_lemma1_ir_protection() -> Dict[str, Any]:
    # SymPy exact 2-level Feshbach-Schur IR-UV hybridization defect
    g_sym, delta_sym = sp.symbols("g Delta_UV", positive=True, real=True)
    lam_minus = (delta_sym - sp.sqrt(delta_sym ** 2 + 4 * g_sym ** 2)) / 2
    p_ir_weight = sp.simplify(g_sym ** 2 / (g_sym ** 2 + lam_minus ** 2))
    delta_ir_sym = sp.simplify(1 - p_ir_weight)
    expected_closed = sp.Rational(1, 2) * (1 - delta_sym / sp.sqrt(delta_sym ** 2 + 4 * g_sym ** 2))
    assert sp.simplify(delta_ir_sym - expected_closed) == 0
    series_r = sp.series(delta_ir_sym.subs(delta_sym, 1), g_sym, 0, 6).removeO()
    assert sp.simplify(series_r - (g_sym ** 2 - 3 * g_sym ** 4)) == 0

    delta_uv = 10.0
    ratios = [0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0]

    model_4x4 = build_generic_bipartite_model(4, 4, seed=10404)
    sweep_4x4 = eval_ir_sweep(model_4x4, delta_uv, ratios)
    assert sweep_4x4[0]["ir_gram_spectral_distortion"] < 1e-14
    assert sweep_4x4[0]["uv_subspace_readout_leak"] < 1e-14

    model_8x4 = build_generic_bipartite_model(8, 4, seed=10804)
    sweep_8x4 = eval_ir_sweep(model_8x4, delta_uv, ratios)
    assert sweep_8x4[0]["ir_gram_spectral_distortion"] < 1e-14

    # Verify O(r^2) scaling in weak-coupling regime (r=0.01 -> r=0.05 => factor ~25)
    dist_01 = [row for row in sweep_4x4 if row["r_g_over_Delta_UV"] == 0.01][0]["ir_gram_spectral_distortion"]
    dist_05 = [row for row in sweep_4x4 if row["r_g_over_Delta_UV"] == 0.05][0]["ir_gram_spectral_distortion"]
    scaling_ratio = dist_05 / dist_01
    assert 22.0 < scaling_ratio < 26.0, f"Expected quadratic scaling ~25, got {scaling_ratio}"

    # Crossover scale r_*(d_B) where Akers Haar std sqrt((d_P-1)/(d_B*d_P+1)) equals:
    # (a) 2-level exact defect delta_IR(r_*) = sigma_Haar, and
    # (b) 16D (4x4) Davis-Kahan upper bound = sigma_Haar
    dp_fixed = 8
    c_dk_16d = (delta_uv * model_4x4["norm_q0_hint"]) / (delta_uv - model_4x4["delta_o"])
    crossover_rows = []
    for db in (8, 16, 32, 64, 128, 256, 512, 1024, 2048):
        sigma_haar = math.sqrt((dp_fixed - 1.0) / (db * dp_fixed + 1.0))
        # Exact 2-level inversion: 1/2 (1 - 1/sqrt(1+4r^2)) = sigma => 1/sqrt(1+4r^2) = 1 - 2*sigma
        # valid for sigma < 0.5
        if sigma_haar < 0.5:
            inv_sq = 1.0 / ((1.0 - 2.0 * sigma_haar) ** 2)
            r_star_2lvl = 0.5 * math.sqrt(inv_sq - 1.0)
        else:
            r_star_2lvl = None
        # Exact root of DK bound: r * ||Q_0 H_int||_2 / (1 - delta_O/Delta - r ||H_int||_2) = sqrt(sigma_haar)
        s_target = math.sqrt(sigma_haar)
        r_star_dk = (s_target * (1.0 - model_4x4["delta_o"] / delta_uv)) / (
            model_4x4["norm_q0_hint"] + s_target * model_4x4["norm_hint"]
        )
        # Actual numerical 16D matrix crossover via bisection on r in [0, 5.0]
        h0_4 = np.kron(model_4x4["h_o"], np.eye(4)) + delta_uv * np.kron(np.eye(4), model_4x4["h_e"])
        lo, hi = 0.0, 5.0
        _, ev_hi = np.linalg.eigh(hermitian_part(h0_4 + (hi * delta_uv) * model_4x4["h_int"]))
        d_hi = float(np.linalg.norm(np.eye(4) - cmm(cmm(ev_hi[:, :4].conj().T, model_4x4["p0"]), ev_hi[:, :4]), 2))
        assert d_hi >= sigma_haar, f"Bisection upper bound too small at d_B={db}: {d_hi} < {sigma_haar}"
        for _ in range(55):
            mid = 0.5 * (lo + hi)
            _, ev = np.linalg.eigh(hermitian_part(h0_4 + (mid * delta_uv) * model_4x4["h_int"]))
            u_ir_m = ev[:, :4]
            d_m = float(np.linalg.norm(np.eye(4) - cmm(cmm(u_ir_m.conj().T, model_4x4["p0"]), u_ir_m), 2))
            if d_m < sigma_haar:
                lo = mid
            else:
                hi = mid
        r_star_num = 0.5 * (lo + hi)
        assert r_star_dk <= r_star_num + 1e-12
        crossover_rows.append(
            {
                "d_B": db,
                "d_P": dp_fixed,
                "sigma_Haar": round(sigma_haar, 6),
                "r_star_2level_exact": round(r_star_2lvl, 6) if r_star_2lvl is not None else None,
                "r_star_dk_guaranteed": round(r_star_dk, 6),
                "r_star_16d_numerical": round(r_star_num, 6),
                "r_star_num_times_dB_quarter": round(r_star_num * (db ** 0.25), 6),
            }
        )

    return {
        "sympy_2level_defect_closed": str(delta_ir_sym),
        "sympy_series_in_r": str(series_r),
        "Delta_UV": delta_uv,
        "model_4x4_delta_O": round(model_4x4["delta_o"], 6),
        "model_4x4_norm_Hint": round(model_4x4["norm_hint"], 6),
        "model_4x4_norm_Q0_Hint": round(model_4x4["norm_q0_hint"], 6),
        "quadratic_scaling_ratio_0p05_vs_0p01": round(scaling_ratio, 4),
        "sweep_4x4": sweep_4x4,
        "sweep_8x4": sweep_8x4,
        "illustrative_single_vector_comparison": {
            "note": "Model-specific 16D single-vector distortion equated to Haar single-vector norm std; full operator norm ||V^dag V - I||_2 is O(1) whenever ker(V) != {0}.",
            "rows": crossover_rows,
        },
        "dk_small_r_prefactor": round(c_dk_16d, 6),
    }


# ---------------------------------------------------------------------------
# Symmetries, Fuzz Ensemble & Limiting-Case Unit Tests
# ---------------------------------------------------------------------------
def run_symmetry_and_limit_tests() -> Dict[str, Any]:
    rng = np.random.default_rng(202208)
    v0 = rng.standard_normal((8, 16)) + 1j * rng.standard_normal((8, 16))
    u_b = random_haar_unitary(8, rng)
    u_eff = random_haar_unitary(16, rng)
    v1 = cmm(cmm(u_b, v0), u_eff.conj().T)
    sv_err = float(np.max(np.abs(np.linalg.svd(v0, compute_uv=False) - np.linalg.svd(v1, compute_uv=False))))
    assert sv_err < 1e-13

    # 500-case random fuzz test of Lemma 1 (degenerate H_O, negative g, and pure P_0-Q_0 coupling)
    n_fuzz = 500
    max_ratio = 0.0
    for idx in range(n_fuzz):
        d_o = int(rng.choice([2, 3, 4]))
        d_e = int(rng.choice([2, 3]))
        if idx % 2 == 0:
            # Degenerate H_O (including trivial H_O = 0 for extreme sharpness test)
            eigs_o = np.zeros(d_o) if idx < 50 else np.sort(rng.choice([0.0, 0.4, 0.9], size=d_o))
        else:
            eigs_o = np.sort(rng.uniform(0.0, 1.0, size=d_o))
        u_o = random_haar_unitary(d_o, rng)
        h_o = hermitian_part(cmm(cmm(u_o, np.diag(eigs_o)), u_o.conj().T))
        delta_o = float(np.max(eigs_o) - np.min(eigs_o))

        if idx < 30:
            # Degenerate UV gap = 1.0 with pure P_0-Q_0 coupling to probe extremal sharpness
            eigs_e = np.ones(d_e)
            eigs_e[0] = 0.0
        else:
            eigs_e = np.concatenate(([0.0], rng.uniform(1.0, 2.5, size=d_e - 1)))
        v_e = random_haar_unitary(d_e - 1, rng)
        h_e = np.zeros((d_e, d_e), dtype=complex)
        h_e[1:, 1:] = hermitian_part(cmm(cmm(v_e, np.diag(eigs_e[1:])), v_e.conj().T))

        e0 = np.zeros((1, d_e), dtype=complex)
        e0[0, 0] = 1.0
        p0 = cmm(np.kron(np.eye(d_o, dtype=complex), e0).conj().T, np.kron(np.eye(d_o, dtype=complex), e0))
        q0 = np.eye(d_o * d_e, dtype=complex) - p0

        h_raw = rng.standard_normal((d_o * d_e, d_o * d_e)) + 1j * rng.standard_normal((d_o * d_e, d_o * d_e))
        h_int = hermitian_part(h_raw)
        if idx < 100 or idx % 3 == 0:
            # Pure P_0-Q_0 off-diagonal coupling (demonstrating sharpness near 1.0 at small |g|)
            h_int = hermitian_part(cmm(cmm(p0, h_int), q0) + cmm(cmm(q0, h_int), p0))
        norm_int = float(np.linalg.norm(h_int, 2))
        if norm_int > 1e-12:
            h_int /= norm_int
        norm_int = float(np.linalg.norm(h_int, 2))
        norm_q0_int = float(np.linalg.norm(cmm(q0, h_int), 2))

        delta_uv = float(rng.uniform(2.5, 12.0))
        max_g = 0.85 * max(0.05, (delta_uv - delta_o) / max(norm_int, 1e-12))
        g_val = float(rng.uniform(1e-4, 0.05)) if idx < 50 else float(rng.choice([-1.0, 1.0]) * rng.uniform(0.0, max_g))
        gamma = delta_uv - delta_o - abs(g_val) * norm_int
        if gamma <= 1e-6:
            continue

        h_tot = hermitian_part(np.kron(h_o, np.eye(d_e)) + delta_uv * np.kron(np.eye(d_o), h_e) + g_val * h_int)
        _, ev = np.linalg.eigh(h_tot)
        u_ir = ev[:, :d_o]
        dist = float(np.linalg.norm(np.eye(d_o) - cmm(cmm(u_ir.conj().T, p0), u_ir), 2))
        bound = (abs(g_val) * norm_q0_int / gamma) ** 2
        assert dist <= bound + 1e-13, f"Lemma 1 fuzz failed at {idx}: {dist} > {bound}"
        if bound > 1e-14:
            max_ratio = max(max_ratio, dist / bound)

    assert max_ratio > 0.95, f"Expected near-sharp fuzz ratio > 0.95, got {max_ratio}"

    # Pure bipartite state vs mixed reduced state entropy bound
    psi_parent = rng.standard_normal(16) + 1j * rng.standard_normal(16)
    psi_parent /= np.linalg.norm(psi_parent)
    rho_parent = np.outer(psi_parent, psi_parent.conj())
    s_parent = von_neumann_entropy_nats(rho_parent)
    s_o = von_neumann_entropy_nats(partial_trace_e(rho_parent, 4, 4))
    assert s_parent < 1e-13
    assert -1e-13 <= s_o <= math.log(4.0) + 1e-12

    return {
        "unitary_basis_singular_value_err": float(f"{sv_err:.3e}"),
        "lemma1_fuzz_cases": n_fuzz,
        "lemma1_fuzz_max_dist_over_bound": round(max_ratio, 6),
        "pure_parent_entropy_nats": float(f"{s_parent:.3e}"),
        "reduced_subsystem_entropy_nats": round(s_o, 6),
        "entropy_upper_bound_nats": round(math.log(4.0), 6),
        "all_invariances_passed": True,
    }


def build_report() -> Dict[str, Any]:
    bench_and_weingarten = run_literature_benchmarks()
    l1 = run_lemma1_ir_protection()
    tests = run_symmetry_and_limit_tests()
    payload: Dict[str, Any] = {
        "module": "non_isometric_ir_protection",
        "scope": "Finite-dimensional non-isometric encodings, literature benchmarks, and one-sided Sylvester Davis-Kahan IR protection (Lemma 1)",
        "explicit_non_claims": [
            "No AdS/CFT duality or continuum CFT boundary equivalence claimed",
            "No claim that weak-field IR stability prevents strong-field black-hole interior scrambling",
            "Full Haar non-isometric operator norm ||V^dag V - I||_2 is O(1) due to ker(V); crossover compares single-vector defect scales only",
            "Finite-dimensional matrix spaces only; infinite-dimensional continuum limit is out of scope",
        ],
        "literature_benchmarks": bench_and_weingarten["literature_benchmarks"],
        "symbolic_2design_weingarten_moments": bench_and_weingarten["symbolic_2design_weingarten_moments"],
        "lemma1_ir_protection": l1,
        "symmetry_and_fuzz_tests": tests,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["report_sha256_16"] = hashlib.sha256(canonical).hexdigest()[:16]
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify non-isometric benchmarks & Lemma 1 IR bound")
    parser.add_argument("--no-write", action="store_true", help="Verify without writing JSON output")
    args = parser.parse_args()

    t0 = time.perf_counter()
    report = build_report()
    dt = time.perf_counter() - t0

    out_path = Path(__file__).resolve().parent.parent / "data" / "results_non_isometric_ir_protection.json"
    if not args.no_write:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    l1 = report["lemma1_ir_protection"]
    fz = report["symmetry_and_fuzz_tests"]
    print(
        f"[IR-PROTECTION PASS] sha256_16={report['report_sha256_16']} "
        f"dim_ker_TrE={report['literature_benchmarks']['feshbach_schur_and_cptp_rank_nullity']['superoperator_4x4_nullity']} "
        f"quad_ratio={l1['quadratic_scaling_ratio_0p05_vs_0p01']} "
        f"fuzz={fz['lemma1_fuzz_cases']}(max={fz['lemma1_fuzz_max_dist_over_bound']}) "
        f"dt={dt:.3f}s no_write={args.no_write}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
