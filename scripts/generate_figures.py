#!/usr/bin/env python3
"""
Generate deterministic 300-dpi PDF + PNG figures for the finite-dimensional
holographic, BMV-PPT, and discrete-clock benchmark suite.

Reads exclusively from the audited JSON reports in `data/`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _save_pair(fig: plt.Figure, out_stem: Path) -> None:
    fig.savefig(out_stem.with_suffix(".png"), dpi=300)
    fig.savefig(out_stem.with_suffix(".pdf"), metadata={"CreationDate": None})
    plt.close(fig)


def main() -> int:
    root_dir = Path(__file__).resolve().parent.parent
    data_dir = root_dir / "data"
    fig_dir = root_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    r_ir = json.loads((data_dir / "results_non_isometric_ir_protection.json").read_text(encoding="utf-8"))
    r_bmv = json.loads((data_dir / "results_bmv_ppt_threshold_and_petz.json").read_text(encoding="utf-8"))
    r_clpw = json.loads((data_dir / "results_clpw_finite_crossed_product.json").read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.2,
        "axes.labelsize": 8.5,
        "legend.fontsize": 6.8,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
    })

    # ------------------------------------------------------------------
    # Figure 1: Lemma 1 IR Protection vs. Illustrative Single-Vector Haar Comparison
    # ------------------------------------------------------------------
    l1 = r_ir["lemma1_ir_protection"]
    w2 = r_ir["symbolic_2design_weingarten_moments"]
    s4 = [row for row in l1["sweep_4x4"] if row["r_g_over_Delta_UV"] > 0.0]
    s8 = [row for row in l1["sweep_8x4"] if row["r_g_over_Delta_UV"] > 0.0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), constrained_layout=True)

    r4 = np.array([row["r_g_over_Delta_UV"] for row in s4], dtype=float)
    d4 = np.array([row["ir_gram_spectral_distortion"] for row in s4], dtype=float)
    r8 = np.array([row["r_g_over_Delta_UV"] for row in s8], dtype=float)
    d8 = np.array([row["ir_gram_spectral_distortion"] for row in s8], dtype=float)

    dk_rows = [row for row in s4 if row["davis_kahan_bound"] is not None]
    r_dk = np.array([row["r_g_over_Delta_UV"] for row in dk_rows], dtype=float)
    b_dk = np.array([row["davis_kahan_bound"] for row in dk_rows], dtype=float)

    r_dense = np.logspace(-2.35, -0.05, 120)
    delta_2lvl = 0.5 * (1.0 - 1.0 / np.sqrt(1.0 + 4.0 * r_dense ** 2))

    ax1.loglog(r_dk, b_dk, "k--", lw=1.6, label=r"Lemma 1 Davis-Kahan bound $(|g|\|Q_0 H_{\mathrm{int}}\|_2/\gamma)^2$")
    ax1.loglog(r4, d4, "o-", color="#0B5394", lw=1.8, ms=4.8, label=r"$4\times 4$ ($16$D) IR distortion $\|I_4 - U_{\mathrm{IR}}^\dagger P_0 U_{\mathrm{IR}}\|_2$")
    ax1.loglog(r8, d8, "s-", color="#3D85C6", lw=1.5, ms=4.2, label=r"$8\times 4$ ($32$D) IR distortion $\|I_8 - U_{\mathrm{IR}}^\dagger P_0 U_{\mathrm{IR}}\|_2$")
    ax1.loglog(r_dense, delta_2lvl, ":", color="#38761D", lw=1.5, label=r"2-level exact $\delta_{\mathrm{IR}}(r)=\frac{1}{2}(1-(1+4r^2)^{-1/2})$")

    haar_sig = math.sqrt(w2["haar_diag_var_exact"])
    haar_mc = math.sqrt(w2["haar_diag_var_mc"])
    ax1.axhline(haar_sig, color="#CC0000", lw=1.5, ls="-.",
                label=rf"Weingarten Haar $\sigma$ ($d_B=8, d_P=8$): {haar_sig:.3f} (MC {haar_mc:.3f})")

    ax1.set_xlim(0.004, 1.15)
    ax1.set_ylim(2e-6, 1.5)
    ax1.set_xlabel(r"UV-hybridization ratio $r = g / \Delta_{\mathrm{UV}}$")
    ax1.set_ylabel(r"IR inner-product distortion $\|\sin\Theta\|_2^2$")
    ax1.set_title("(a) Lemma 1 IR Protection vs. Single-Vector Haar Fluctuation")
    ax1.grid(True, which="both", ls=":", alpha=0.45)
    ax1.legend(loc="lower right", frameon=True)

    cross = l1["illustrative_single_vector_comparison"]["rows"]
    db_vals = np.array([row["d_B"] for row in cross], dtype=float)
    r_num = np.array([row["r_star_16d_numerical"] for row in cross], dtype=float)
    r_dk_c = np.array([row["r_star_dk_guaranteed"] for row in cross], dtype=float)
    two_lvl = [row for row in cross if row["r_star_2level_exact"] is not None]
    db_2 = np.array([row["d_B"] for row in two_lvl], dtype=float)
    r_2 = np.array([row["r_star_2level_exact"] for row in two_lvl], dtype=float)

    db_ref = np.logspace(np.log10(8.0), np.log10(2048.0), 80)
    ax2.loglog(db_vals, r_num, "o-", color="#0B5394", lw=1.8, ms=5.0, label=r"16D single-vector threshold $r_*(d_B)$")
    ax2.loglog(db_2, r_2, "^--", color="#38761D", lw=1.5, ms=4.5, label=r"2-level $\delta_{\mathrm{IR}}(r_*)=\sigma_{\mathrm{Haar}}$")
    ax2.loglog(db_vals, r_dk_c, "s-", color="#B45309", lw=1.5, ms=4.5, label=r"Lemma 1 guaranteed scale $r_*^{\mathrm{DK}}(d_B)$")
    ax2.loglog(db_ref, 1.32 * (db_ref ** (-0.25)), "k:", lw=1.3, label=r"Reference slope $\propto d_B^{-1/4}$")

    ax2.set_xlim(6.5, 2500.0)
    ax2.set_ylim(0.09, 3.0)
    ax2.set_xlabel(r"Output Hilbert-space dimension $d_B$ ($d_P=8$)")
    ax2.set_ylabel(r"Illustrative single-vector scale $r_*(d_B)$")
    ax2.set_title("(b) Illustrative Single-Vector Comparison (16D Model vs. Haar $\\sigma$)")
    ax2.grid(True, which="both", ls=":", alpha=0.45)
    ax2.legend(loc="lower left", frameon=True)

    _save_pair(fig, fig_dir / "fig1_ir_protection_vs_haar_crossover")

    # ------------------------------------------------------------------
    # Figure 2: Proposition 1 BMV-PPT (= W_3) vs W_2 & 100-State Petz Ensemble
    # ------------------------------------------------------------------
    p1 = r_bmv["proposition1_bmv_ppt"]
    ps = p1["phase_sweep"]
    petz_sw = r_bmv["petz_and_jrsww_benchmarks"]["non_unital_ensemble_sweep"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), constrained_layout=True)

    phi_dense = np.linspace(0.03, math.pi, 200)
    s_dense = np.sin(0.5 * phi_dense)
    sig_ppt_dense = np.sqrt(2.0 * np.arcsinh(s_dense))
    v_p2_dense = 0.5 * (np.sqrt(4.0 + s_dense ** 2) - s_dense)
    sig_p2_dense = np.sqrt(-2.0 * np.log(v_p2_dense))
    v_ppt_dense = np.sqrt(1.0 + s_dense ** 2) - s_dense
    f_petz_dense = np.sqrt(0.5 * (1.0 + v_ppt_dense ** 2))

    phi_pts = np.array([row["Delta_phi_rad"] for row in ps], dtype=float)
    sig_ppt_pts = np.array([row["sigma_crit_PPT_rad"] for row in ps], dtype=float)
    sig_p2_pts = np.array([row["sigma_crit_W2_suboptimal_rad"] for row in ps], dtype=float)
    f_petz_pts = np.array([row["F_Petz_plus_at_PPT_threshold"] for row in ps], dtype=float)

    ax1.fill_between(phi_dense, 0.0, sig_ppt_dense, color="#D9EAD3", alpha=0.45, label="Entangled (NPT) regime")
    ax1.plot(phi_dense, sig_ppt_dense, color="#0B5394", lw=2.0,
             label=r"PPT = $W_3$ ($\|T\|_* > 1$): $\sqrt{2\,\mathrm{arcsinh}(\sin(\Delta\phi/2))}$")
    ax1.scatter(phi_pts, sig_ppt_pts, color="#0B5394", s=28, zorder=5)
    ax1.plot(phi_dense, sig_p2_dense, color="#CC0000", lw=1.7, ls="--",
             label=r"Incomplete 2-correlator $W_2$ (omits $Z\otimes Y$, $\sqrt{2}$ penalty)")
    ax1.scatter(phi_pts, sig_p2_pts, color="#CC0000", marker="s", s=22, zorder=5)

    ax1_r = ax1.twinx()
    ax1_r.plot(phi_dense, f_petz_dense, color="#274E13", lw=1.6, ls=":",
               label=r"Boundary unital Petz $F_{\mathrm{Petz}}(|+\rangle)$ (right axis)")
    ax1_r.scatter(phi_pts, f_petz_pts, color="#274E13", marker="^", s=24, zorder=5)
    ax1_r.set_ylabel(r"Petz recovery fidelity $F_{\mathrm{Petz}}(|+\rangle)$", color="#274E13")
    ax1_r.set_ylim(0.70, 1.02)
    ax1_r.tick_params(axis="y", colors="#274E13")

    ax1.set_xlim(0.0, math.pi * 1.02)
    ax1.set_ylim(0.0, 1.48)
    ax1.set_xlabel(r"Gravitational controlled phase $\Delta\phi$ [rad]")
    ax1.set_ylabel(r"Critical per-qubit phase jitter $\sigma_{\phi,\mathrm{crit}}$ [rad]")
    ax1.set_title(r"(a) Exact BMV PPT = $W_3$ Ceiling vs. Incomplete $W_2$")
    ax1.grid(True, ls=":", alpha=0.45)
    h1, l1_lbl = ax1.get_legend_handles_labels()
    h2, l2_lbl = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1_lbl + l2_lbl, loc="lower right", frameon=True, fontsize=6.2)

    gam = np.array([row["gamma"] for row in petz_sw], dtype=float)
    f_raw_med = np.array([row["fidelity_raw_median"] for row in petz_sw], dtype=float)
    f_raw_q25 = np.array([row["fidelity_raw_q25"] for row in petz_sw], dtype=float)
    f_raw_q75 = np.array([row["fidelity_raw_q75"] for row in petz_sw], dtype=float)

    f_petz_med = np.array([row["fidelity_petz_median"] for row in petz_sw], dtype=float)
    f_petz_q25 = np.array([row["fidelity_petz_q25"] for row in petz_sw], dtype=float)
    f_petz_q75 = np.array([row["fidelity_petz_q75"] for row in petz_sw], dtype=float)

    f_jrsww_med = np.array([row["fidelity_jrsww_median"] for row in petz_sw], dtype=float)
    b_jrsww_med = np.array([row["jrsww_bound_median"] for row in petz_sw], dtype=float)

    ax2.fill_between(gam, f_petz_q25, f_petz_q75, color="#CFE2F3", alpha=0.55, label="Petz IQR (25–75%)")
    ax2.fill_between(gam, f_raw_q25, f_raw_q75, color="#F4CCCC", alpha=0.40, label="Raw channel IQR (25–75%)")
    ax2.plot(gam, f_petz_med, "o-", color="#0B5394", lw=1.9, ms=4.8, label=r"Standard Petz median $F(\rho, \mathcal{R}_\sigma(\mathcal{E}(\rho)))$")
    ax2.plot(gam, f_jrsww_med, "s--", color="#38761D", lw=1.7, ms=4.5, label=r"JRSWW rotated Petz median $F_{\mathrm{rot}}$")
    ax2.plot(gam, f_raw_med, "^:", color="#CC0000", lw=1.7, ms=4.5, label=r"Unrecovered raw median $F(\rho, \mathcal{E}(\rho))$")
    ax2.plot(gam, b_jrsww_med, "k-.", lw=1.5, label=r"JRSWW bound median $e^{-\Delta D/2}$ (0/800 violations)")

    win_box = (
        f"100-state ensemble (50 full + 50 low-rank):\n"
        f"Petz > raw: {petz_sw[0]['petz_beats_raw_count']}% ($\\gamma={petz_sw[0]['gamma']}$)"
        f" $\\to$ {petz_sw[4]['petz_beats_raw_count']}% ($0.5$)"
        f" $\\to$ {petz_sw[-1]['petz_beats_raw_count']}% ($0.9$)"
    )
    ax2.text(0.97, 0.96, win_box, transform=ax2.transAxes, ha="right", va="top", fontsize=6.4,
             bbox=dict(boxstyle="round,pad=0.3", fc="#FFF8E7", ec="#B45309", lw=0.8))

    ax2.set_xlim(0.02, 0.93)
    ax2.set_ylim(0.54, 1.03)
    ax2.set_xlabel(r"Amplitude-relaxation rate $\gamma$")
    ax2.set_ylabel(r"Uhlmann fidelity $F$")
    ax2.set_title(r"(b) Non-Unital $d=4$ Gibbs Petz & JRSWW (100-State Ensemble)")
    ax2.grid(True, ls=":", alpha=0.45)
    ax2.legend(loc="lower left", frameon=True, fontsize=6.3)

    _save_pair(fig, fig_dir / "fig2_bmv_ppt_and_jrsww_petz")

    # ------------------------------------------------------------------
    # Figure 3: Lemma 2 Cyclic-Shift Discrete-Clock Seam & SdS / Nariai
    # ------------------------------------------------------------------
    l2 = r_clpw["lemma2_discrete_clock_seam"]
    sc = l2["nc_seam_scaling"]
    sds = r_clpw["literature_benchmarks"]["sds_horizon_and_nariai"]
    gam_kl = r_clpw["literature_benchmarks"]["clpw_gamma_max_entropy"]["gamma_sweep"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), constrained_layout=True)

    nc_vals = np.array([row["N_C"] for row in sc], dtype=float)
    seam_exact = np.array([row["exact_seam_commutator_norm"] for row in sc], dtype=float)
    seam_bound = np.array([row["seam_upper_bound"] for row in sc], dtype=float)
    neg_leak = np.array([row["boosted_negative_freq_leak"] for row in sc], dtype=float)
    mat_rows = [row for row in sc if row["full_matrix_commutator_norm"] is not None]
    nc_mat = np.array([row["N_C"] for row in mat_rows], dtype=float)
    mat_vals = np.array([row["full_matrix_commutator_norm"] for row in mat_rows], dtype=float)

    ax1.semilogy(nc_vals, seam_bound, "k--", lw=1.5, label=r"Lemma 2 bound $2|\chi_{N_C-1}|\,\|a\|_2$")
    ax1.semilogy(nc_vals, seam_exact, "o-", color="#0B5394", lw=1.8, ms=4.8,
                 label=r"Single-seam norm $\|[U_{\mathrm{shift}}, a_{\mathrm{dressed}}]|\psi_{\mathrm{wp}}\rangle\|_2$")
    ax1.scatter(nc_mat, mat_vals, marker="x", s=58, color="#CC0000", linewidths=1.8, zorder=6,
                label=r"Full $(d_p N_C)$ matrix check ($N_C \leq 24$, err $<10^{-18}$)")
    ax1.semilogy(nc_vals, neg_leak, "^:", color="#741B47", lw=1.6, ms=4.8,
                 label=r"Boosted positive-clock leakage $\|\Pi_{q<0}|\chi_{\mathrm{boost}}\rangle\|_2$")

    ax1.axhline(l2["commensurable_dressed_commutator_err"], color="#38761D", lw=1.3, ls="-.",
                label=rf"Commensurable limit ($N_C=16$): ${l2['commensurable_dressed_commutator_err']:.1e}$")

    ax1.set_xlim(6, 66)
    ax1.set_ylim(1e-23, 1.0)
    ax1.set_xlabel(r"Clock register dimension $N_C$ ($\sigma = \sqrt{N_C / 2\pi}$)")
    ax1.set_ylabel("Dimensionless commutator / leakage norm")
    ax1.set_title("(a) Cyclic-Shift Discrete-Clock Seam Error & Positive-Clock Leak")
    ax1.grid(True, which="both", ls=":", alpha=0.45)
    ax1.legend(loc="lower left", frameon=True, fontsize=6.4)

    sds_sw = sds["sds_sweep"]
    mu_vals = np.array([row["mu_Gm_over_ell"] for row in sds_sw], dtype=float)
    ds_ex = np.array([row["delta_S_over_SGH_exact"] for row in sds_sw], dtype=float)
    ds_lin = np.array([row["delta_S_over_SGH_linear"] for row in sds_sw], dtype=float)
    ds_p3 = np.array([row["delta_S_over_SGH_pert3"] for row in sds_sw], dtype=float)

    ax2.plot(mu_vals, ds_ex, "o-", color="#0B5394", lw=2.0, ms=4.8, label=r"Exact SdS cubic root $(r_{\mathrm{cosmo}}/\ell_{\mathrm{dS}})^2 - 1$")
    ax2.plot(mu_vals, ds_p3, "--", color="#38761D", lw=1.7, label=r"3rd-order series $-2\mu - 2\mu^2 - 5\mu^3$")
    ax2.plot(mu_vals, ds_lin, ":", color="#CC0000", lw=1.6, label=r"CLPW linear first law $-2\mu = -\beta_{\mathrm{dS}} m / S_{\mathrm{GH}}$")
    ax2.axvline(sds["nariai_Gm_over_ell"], color="#444444", lw=1.2, ls="-.")
    ax2.scatter([sds["nariai_Gm_over_ell"]], [-2.0 / 3.0], color="#B45309", s=45, zorder=6)
    ax2.annotate(
        rf"Nariai bound $\mu_N=1/(3\sqrt{{3}})\approx {sds['nariai_Gm_over_ell']:.4f}$" + "\n" + r"$\Delta S/S_{\mathrm{GH}} = -2/3$",
        xy=(sds["nariai_Gm_over_ell"], -2.0 / 3.0),
        xytext=(0.105, -0.54),
        fontsize=6.8,
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFF8E7", ec="#B45309", lw=0.8),
        arrowprops=dict(arrowstyle="->", lw=0.9, color="#B45309"),
    )

    inset = ax2.inset_axes([0.09, 0.27, 0.39, 0.32])
    same_beta = [row for row in gam_kl if abs(row["alpha"] - 2.0 * math.pi) < 1e-4]
    k_in = np.array([row["k"] for row in same_beta], dtype=float)
    ds_in = np.array([row["delta_S"] for row in same_beta], dtype=float)
    inset.plot(k_in, ds_in, "o-", color="#741B47", lw=1.4, ms=3.8)
    inset.axhline(0.0, color="#666666", lw=0.8, ls=":")
    inset.set_title(r"CLPW $\Delta S=-D_{\mathrm{KL}}(\Gamma(k,\beta_{\mathrm{dS}})\|\mathrm{Exp})$", fontsize=6.4, pad=2)
    inset.set_xlabel(r"$k$", fontsize=6.5, labelpad=1)
    inset.set_ylabel(r"$\Delta S$ [nat]", fontsize=6.5, labelpad=1)
    inset.tick_params(labelsize=6.0)
    inset.set_ylim(-0.82, 0.08)
    inset.grid(True, ls=":", alpha=0.4)

    ax2.set_xlim(0.0, 0.205)
    ax2.set_ylim(-0.74, 0.05)
    ax2.set_xlabel(r"Dimensionless patch mass $\mu = G m / \ell_{\mathrm{dS}}$")
    ax2.set_ylabel(r"Relative horizon entropy deficit $\Delta S_{\mathrm{GH}} / S_{\mathrm{GH}}$")
    ax2.set_title("(b) Schwarzschild-de Sitter Entropy Deficit & Nariai Limit")
    ax2.grid(True, ls=":", alpha=0.45)
    ax2.legend(loc="lower left", frameon=True, fontsize=6.4)

    _save_pair(fig, fig_dir / "fig3_clpw_finite_clock_seam_and_sds")

    print("Generated 3 deterministic PDF+PNG figure pairs in figures/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
