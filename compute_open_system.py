#!/usr/bin/env python3
"""Numerical simulation suite for PC-1958:
Coherence transfer and double-superradiant cathodoluminescence from shaped free electrons.

Computes:
1. Symmetric Dicke master equation reproduction (arXiv:2209.05876 Fig. 1 & Fig. 3c)
   and exact Rabi-oscillation saturation scaling across (N_a, N_e, |g|, sigma).
2. Full 2^{N_a} Hilbert-space open-system Lindblad dynamics (N_a = 3, 4, 5) breaking
   permutation symmetry via coherent dipole-dipole coupling J_ij, finite-k0*r_ij
   collective decay Gamma_ij, inhomogeneous broadening, pure dephasing, nonradiative
   decay, finite pulse duration tau_p, and impact-parameter spread g_i.
3. Multi-harmonic and two-stage cascaded PINEM bunching optimization.
4. Platform feasibility and shot-noise-limited SNR budgets for Pathways I & II.

Deterministic: fixed RNG seeds, single-threaded BLAS.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize
from scipy.special import jv, k0, k1

# Exact 2019 SI constants
E_CHG = 1.602176634e-19
HBAR = 1.0545718176461565e-34
C_LIGHT = 299792458.0
M_E = 9.1093837015e-31
EPS0 = 1.0 / (4.0 * math.pi * 1e-7 * C_LIGHT**2)
ALPHA_FS = E_CHG**2 / (4.0 * math.pi * EPS0 * HBAR * C_LIGHT)
DEBYE = 1.0 / (C_LIGHT * 1e21)  # 3.3356409519815205e-30 C*m


def dicke_ops(N: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = N + 1
    Jp = np.zeros((d, d), dtype=np.complex128)
    Jm = np.zeros((d, d), dtype=np.complex128)
    Jz = np.zeros((d, d), dtype=np.complex128)
    for m in range(d):
        Jz[m, m] = m - 0.5 * N
        if m < N:
            Jp[m + 1, m] = math.sqrt((m + 1) * (N - m))
        if m > 0:
            Jm[m - 1, m] = math.sqrt(m * (N - m + 1))
    return Jp, Jm, Jz


def U_dicke_matrix(N: int, g: complex) -> np.ndarray:
    """Exact U_{mn} for U = exp[-i (g b J_+ + g* b^dag J_-)] with b factored as b^{m-n}."""
    Jp, Jm, _ = dicke_ops(N)
    return expm(-1j * (g * Jp + np.conj(g) * Jm))


def gaussian_comb_moments(sigma: float, phi: float, max_r: int, cutoff: int = 80) -> np.ndarray:
    """Compute B_r = <psi_e | b^r | psi_e> for r=0..max_r, where b|E_n> = |E_{n-1}>."""
    if sigma <= 0.0:
        B = np.zeros(max_r + 1, dtype=np.complex128)
        B[0] = 1.0
        return B
    ns = np.arange(-cutoff, cutoff + 1, dtype=np.float64)
    c = np.exp(1j * phi * ns - ns**2 / (2.0 * sigma**2))
    c /= np.linalg.norm(c)
    B = np.zeros(max_r + 1, dtype=np.complex128)
    B[0] = 1.0
    for r in range(1, max_r + 1):
        # <E_{n-r}| b^r |E_n> = 1 => <psi| b^r |psi> = sum_n c_{n-r}^* c_n
        B[r] = np.vdot(c[:-r], c[r:])
    return B


def B_lookup(B_pos: np.ndarray, r: int) -> complex:
    if r >= 0:
        return B_pos[r]
    return np.conj(B_pos[-r])


def apply_dicke_channel(rho: np.ndarray, U: np.ndarray, B_pos: np.ndarray) -> np.ndarray:
    """Exact Kraus channel rho_f^{kl} = sum_{m,n} B_{(k-l)-(m-n)} U_{km} rho_{mn} U^dag_{nl}."""
    d = rho.shape[0]
    N = d - 1
    Uh = U.conj().T
    # Fast grouping by shift s = (k-l) - (m-n), or equivalently by q = k - m, p = l - n:
    # rho_f^{kl} = sum_{q, p} B_{q - p} (U_{k, k-q} rho_{k-q, l-p} U^dag_{l-p, l})
    # Better: group by delta = k - m and delta' = l - n -> matrix products!
    rho_f = np.zeros_like(rho)
    # Build banded K_q with (K_q)_{km} = U_{km} * delta_{k-m, q}
    # Then rho_f = sum_{q, p} B_{q-p} K_q rho K_p^dag
    # Since K_q only depends on q in [-N, N], compute via Toeplitz expansion:
    # Group by r = q - p: sum_q K_q rho K_{q-r}^dag
    # Even simpler & exact: vectorized indexing for N <= 30 (takes ms).
    idx = np.arange(d)
    Ks = {}
    for q in range(-N, N + 1):
        mask_k = idx[(idx - q >= 0) & (idx - q <= N)]
        if mask_k.size == 0:
            continue
        K = np.zeros((d, d), dtype=np.complex128)
        K[mask_k, mask_k - q] = U[mask_k, mask_k - q]
        Ks[q] = K
    # For each q, p: accumulate
    # Precompute K_q @ rho once per q
    Krho = {q: K @ rho for q, K in Ks.items()}
    # Note: assert inside apply_dicke_channel too by checking full B_pos length
    assert len(B_pos) - 1 >= 2 * N, f"B_pos truncated: need >= {2*N}, got {len(B_pos)-1}"
    for q, Kr in Krho.items():
        for p, Kp in Ks.items():
            r = q - p
            if abs(r) <= len(B_pos) - 1:
                br = B_lookup(B_pos, r)
                if br != 0.0:
                    rho_f += br * (Kr @ Kp.conj().T)
    return rho_f


def dicke_band_rhs(vec: np.ndarray, N: int, delta: int) -> np.ndarray:
    """RHS of Dicke master Eq. (7) for band rho^{m, m+delta}, m = 0..N-delta, Gamma=1."""
    L = N + 1 - delta
    out = np.zeros(L, dtype=np.complex128)
    for m in range(L):
        n = m + delta
        loss = -0.5 * (m * (N - m + 1) + n * (N - n + 1)) * vec[m]
        gain = 0.0
        if m + 1 < L:
            gain = math.sqrt((m + 1) * (N - m) * (n + 1) * (N - n)) * vec[m + 1]
        out[m] = loss + gain
    return out


def dicke_band_matrix(N: int, delta: int) -> np.ndarray:
    L = N + 1 - delta
    M = np.zeros((L, L), dtype=np.float64)
    for m in range(L):
        n = m + delta
        M[m, m] = -0.5 * (m * (N - m + 1) + n * (N - n + 1))
        if m + 1 < L:
            M[m, m + 1] = math.sqrt((m + 1) * (N - m) * (n + 1) * (N - n))
    return M


def evolve_dicke_observables(rho0: np.ndarray, N: int, ts: np.ndarray) -> dict:
    """Exact time evolution of I(t)/(Gamma hbar w0), <m(t)>, |<J_-(t)>|, DOC(t)."""
    M0 = dicke_band_matrix(N, 0)
    M1 = dicke_band_matrix(N, 1)
    p0 = np.real(np.diag(rho0))
    c0 = np.diag(rho0, k=-1)  # rho^{m+1, m}
    # Check: <J_-> = Tr(J_- rho) = sum_{m=0}^{N-1} sqrt((m+1)(N-m)) rho^{m+1, m}
    m_vals = np.arange(N + 1, dtype=np.float64)
    j_minus_wt = np.array([math.sqrt((m + 1) * (N - m)) for m in range(N)], dtype=np.float64)
    jm_rates = m_vals * (N - m_vals + 1)  # <m| J_+ J_- |m>

    # Diagonalize or step via expm on uniform/nonuniform grid
    I_t = np.zeros(len(ts), dtype=np.float64)
    m_t = np.zeros(len(ts), dtype=np.float64)
    j_t = np.zeros(len(ts), dtype=np.float64)
    doc_t = np.zeros(len(ts), dtype=np.float64)
    for i, t in enumerate(ts):
        pt = expm(M0 * t) @ p0
        ct = expm(M1 * t) @ c0
        it = float(np.dot(jm_rates, pt))
        mt = float(np.dot(m_vals, pt))
        jt = abs(complex(np.dot(j_minus_wt, ct)))
        I_t[i] = it
        m_t[i] = mt
        j_t[i] = jt
        doc_t[i] = (jt**2 / it) if it > 1e-30 else 0.0
    pk = int(np.argmax(I_t))
    return {
        "I0": float(I_t[0]),
        "I_peak": float(I_t[pk]),
        "t_peak": float(ts[pk]),
        "m0": float(m_t[0]),
        "Jminus0": float(j_t[0]),
        "DOC0": float(doc_t[0]),
        "I_curve": I_t,
        "DOC_curve": doc_t,
    }


def adjoint_spin_moments_step(g_abs: float, B_pos: np.ndarray, phi_g: float, m1: np.ndarray, m2: np.ndarray):
    """Exact closed-form single-step evolution of degree-1 and degree-2 spin moments
    using the exact random-unitary SU(2) rotation representation (Bochner-Herglotz).
    Degree-1 moments depend on (B_1, B_2); degree-2 moments depend on (B_1, B_2, B_3, B_4).
    """
    c = math.cos(2.0 * g_abs)
    s = math.sin(2.0 * g_abs)
    omc = 1.0 - c
    # psi = phi_g - alpha => <e^{i k psi}> = e^{i k phi_g} B_k for k = 1..4
    zs = [np.exp(1j * k * phi_g) * B_pos[k] for k in range(1, 5)]
    # 16-point DFT is exact for trigonometric polynomials of degree <= 4 (since 16 > 2*4 = 8)
    M = 16
    psis = 2.0 * math.pi * np.arange(M) / M

    def avg_trig(vals: np.ndarray) -> complex:
        coeffs = np.fft.fft(vals) / M
        out = coeffs[0]
        for k in range(1, 5):
            out += coeffs[k] * zs[k - 1] + coeffs[-k] * np.conj(zs[k - 1])
        return out

    R_all = np.zeros((M, 3, 3), dtype=np.float64)
    for idx, psi in enumerate(psis):
        nx, ny = math.cos(psi), -math.sin(psi)
        # Rodrigues: R v = c v + s (n x v) + (1-c)(n.v) n
        R_all[idx] = np.array([
            [c + omc * nx * nx, omc * nx * ny, s * ny],
            [omc * nx * ny, c + omc * ny * ny, -s * nx],
            [-s * ny, s * nx, c],
        ])
    m1_new = np.zeros(3, dtype=np.float64)
    for a in range(3):
        m1_new[a] = float(np.real(sum(avg_trig(R_all[:, a, b]) * m1[b] for b in range(3))))
    m2_new = np.zeros((3, 3), dtype=np.float64)
    for a in range(3):
        for b in range(a, 3):
            val = 0.0 + 0.0j
            for p in range(3):
                for q in range(3):
                    val += avg_trig(R_all[:, a, p] * R_all[:, b, q]) * m2[p, q]
            m2_new[a, b] = float(np.real(val))
            m2_new[b, a] = m2_new[a, b]
    return m1_new, m2_new


def run_fig1_and_scaling() -> dict:
    """Part 1: Exact Dicke Eq. (7) reproduction of 2209.05876 Fig. 1 & Fig. 3c + saturation scaling."""
    N_a = 15
    g = 0.1
    U = U_dicke_matrix(N_a, g)
    ts = np.linspace(0.0, 1.0, 1001)
    ts_ind = np.linspace(0.0, 4.0, 801)
    fig1 = {}
    for label, sigma in [("unshaped", 0.0), ("comb_sigma3", 3.0)]:
        B = gaussian_comb_moments(sigma, 0.0, 2 * N_a)
        cases = {}
        rho = np.zeros((N_a + 1, N_a + 1), dtype=np.complex128)
        rho[0, 0] = 1.0
        for ne in range(1, 16):
            rho = apply_dicke_channel(rho, U, B)
            assert abs(float(np.real(np.trace(rho))) - 1.0) < 1e-12, f"Trace drift in Dicke channel: {np.trace(rho)}"
            if ne in (1, 5, 10, 15):
                ev = evolve_dicke_observables(rho, N_a, ts)
                # Independent (non-superradiant) N_a copies of single-atom evolution
                U1 = U_dicke_matrix(1, g)
                r1 = np.zeros((2, 2), dtype=np.complex128)
                r1[0, 0] = 1.0
                for _ in range(ne):
                    r1 = apply_dicke_channel(r1, U1, B[:3])
                assert abs(float(np.real(np.trace(r1))) - 1.0) < 1e-12
                p_e1 = float(np.real(r1[1, 1]))
                assert -1e-12 <= p_e1 <= 1.0 + 1e-12, f"Unphysical p_e1={p_e1}"
                I_ind_0 = N_a * p_e1  # Gamma * hbar * w0 units
                cases[f"Ne_{ne}"] = {
                    "I0_SR": ev["I0"],
                    "I_peak_SR": ev["I_peak"],
                    "t_peak_SR": ev["t_peak"],
                    "m0_SR": ev["m0"],
                    "Jminus0_SR": ev["Jminus0"],
                    "DOC0_SR": ev["DOC0"],
                    "I0_nonSR": I_ind_0,
                    "p_e_single_atom": p_e1,
                }
        fig1[label] = {
            "B1": float(np.real(B[1])),
            "B1_sq": float(abs(B[1])**2),
            "cases": cases,
        }

    # Verify N_e=1 invariance max diff
    c_u1 = fig1["unshaped"]["cases"]["Ne_1"]
    c_s1 = fig1["comb_sigma3"]["cases"]["Ne_1"]
    ne1_diff = max(
        abs(c_u1["I0_SR"] - c_s1["I0_SR"]),
        abs(c_u1["I_peak_SR"] - c_s1["I_peak_SR"]),
        abs(c_u1["m0_SR"] - c_s1["m0_SR"]),
    )

    # Fig. 3c sweep: sigma in [0.0 .. 3.0] for N_a=15, N_e=15, g=0.1 and also weak coupling g=0.005
    fig3c = []
    for sig in [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]:
        B = gaussian_comb_moments(sig, 0.0, 2 * N_a)
        rho = np.zeros((N_a + 1, N_a + 1), dtype=np.complex128)
        rho[0, 0] = 1.0
        for _ in range(15):
            rho = apply_dicke_channel(rho, U, B)
        assert abs(float(np.real(np.trace(rho))) - 1.0) < 1e-12
        m_avg = float(np.real(np.sum(np.arange(N_a + 1) * np.diag(rho))))
        fig3c.append({"sigma": sig, "B1": float(np.real(B[1])), "mean_energy_hw0": m_avg})

    # Exact saturation scaling via adjoint spin-moment transfer matrix (exact for ALL N_a, N_e, |g|, |B_1|, |B_2|)
    scaling_tables = {}
    for g_val in [0.002, 0.01, 0.1]:
        rows = []
        # Single-stage PINEM optimum: zeta = arcsin(...) -> |B_1| = J1(j'_{1,1}), |B_2| = J2(2*...)
        # Compare ideal comb (|B1|=1, |B2|=1), Gaussian sigma=3, single-stage PINEM opt, unshaped (0,0)
        x_opt = 1.8411837813406593
        B1_pinem = float(jv(1, x_opt))
        # For single-stage PINEM with 4|beta|sin(zeta)=x_opt, take beta=4 => zeta=asin(x_opt/16)
        zeta_p = math.asin(x_opt / 16.0)
        B_pinem_4 = np.array([((-1j) ** k) * jv(k, 16.0 * math.sin(k * zeta_p)) for k in range(5)], dtype=np.complex128)
        B_pinem_4[0] = 1.0
        B2_pinem = float(np.real(B_pinem_4[2]))
        B_sig3 = gaussian_comb_moments(3.0, 0.0, 4)
        B_unsh_4 = np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.complex128)
        B_ideal_4 = np.ones(5, dtype=np.complex128)
        for N_a_s in [15]:
            for N_e_s in [1, 2, 5, 10, 15, 25, 50]:
                rec = {"Na": N_a_s, "Ne": N_e_s, "g": g_val, "bloch_angle_ideal": 2.0 * N_e_s * g_val}
                for mname, bvec in [
                    ("unshaped", B_unsh_4),
                    ("pinem_1stage", B_pinem_4),
                    ("comb_sigma3", B_sig3),
                    ("ideal_comb", B_ideal_4),
                ]:
                    m1 = np.array([0.0, 0.0, -0.5 * N_a_s])
                    m2 = np.diag([0.25 * N_a_s, 0.25 * N_a_s, 0.25 * N_a_s**2])
                    for _ in range(N_e_s):
                        m1, m2 = adjoint_spin_moments_step(g_val, bvec, 0.0, m1, m2)
                    # <J_+ J_-> = <Jx^2 + Jy^2> + <Jz>
                    I0 = float(m2[0, 0] + m2[1, 1] + m1[2])
                    n_exc = float(m1[2] + 0.5 * N_a_s)
                    jm = float(math.hypot(m1[0], m1[1]))
                    rec[mname] = {
                        "I0": I0,
                        "n_exc": n_exc,
                        "Jminus0": jm,
                        "DOC0": (jm**2 / I0) if I0 > 1e-30 else 0.0,
                        "naive_Na2Ne2g2": (N_a_s**2) * (N_e_s**2) * (g_val**2),
                    }
                rec["contrast_I0_comb_sigma3"] = rec["comb_sigma3"]["I0"] / rec["unshaped"]["I0"]
                rec["contrast_I0_pinem1"] = rec["pinem_1stage"]["I0"] / rec["unshaped"]["I0"]
                rec["contrast_I0_ideal"] = rec["ideal_comb"]["I0"] / rec["unshaped"]["I0"]
                rec["weak_theory_pinem1"] = 1.0 + (N_e_s - 1) * B1_pinem**2
                rec["weak_theory_sigma3"] = 1.0 + (N_e_s - 1) * float(abs(B_sig3[1])**2)
                rows.append(rec)
        scaling_tables[f"g_{g_val}"] = rows

    # Cross-check adjoint moment transfer matrix vs explicit Dicke Kraus for N_a=15, N_e=15, g=0.1, sigma=3
    row_chk = [r for r in scaling_tables["g_0.1"] if r["Ne"] == 15][0]
    kr_chk = fig1["comb_sigma3"]["cases"]["Ne_15"]
    adjoint_vs_kraus_err = max(
        abs(row_chk["comb_sigma3"]["I0"] - kr_chk["I0_SR"]),
        abs(row_chk["comb_sigma3"]["n_exc"] - kr_chk["m0_SR"]),
        abs(row_chk["comb_sigma3"]["Jminus0"] - kr_chk["Jminus0_SR"]),
    )

    # Assert exact match of adjoint spin-moment transfer matrix vs full Dicke Kraus
    assert adjoint_vs_kraus_err < 1e-12, f"adjoint_vs_kraus_err={adjoint_vs_kraus_err}"
    return {
        "fig1_reproduction": fig1,
        "fig1_ne1_invariance_diff": ne1_diff,
        "fig3c_sigma_sweep": fig3c,
        "saturation_scaling": scaling_tables,
        "adjoint_vs_kraus_max_err": adjoint_vs_kraus_err,
        "pinem_1stage_opt_params": {"x_opt": x_opt, "B1": B1_pinem, "B1_sq": B1_pinem**2, "beta_ref": 4.0, "zeta_ref": zeta_p, "B2_ref": B2_pinem},
    }


def build_qubit_ops(N: int) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Single-site sigma_+, sigma_-, sigma_z in 2^N Hilbert space."""
    sp = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.complex128)
    sm = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.complex128)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    eye = np.eye(2, dtype=np.complex128)
    sps, sms, szs = [], [], []
    for i in range(N):
        op_p = np.array([[1.0]], dtype=np.complex128)
        op_m = np.array([[1.0]], dtype=np.complex128)
        op_z = np.array([[1.0]], dtype=np.complex128)
        for j in range(N):
            op_p = np.kron(op_p, sp if j == i else eye)
            op_m = np.kron(op_m, sm if j == i else eye)
            op_z = np.kron(op_z, sz if j == i else eye)
        sps.append(op_p)
        sms.append(op_m)
        szs.append(op_z)
    return sps, sms, szs


def symmetric_projector(N: int) -> np.ndarray:
    """Projector onto the fully symmetric Dicke subspace j = N/2 inside (C^2)^{otimes N}."""
    d = 2**N
    P = np.zeros((d, d), dtype=np.complex128)
    for k in range(N + 1):
        v = np.zeros(d, dtype=np.complex128)
        for s in range(d):
            if bin(s).count("1") == k:
                v[s] = 1.0
        v /= np.linalg.norm(v)
        P += np.outer(v, v.conj())
    return P


def dyadic_green_J_Gamma(positions: np.ndarray, dipoles_hat: np.ndarray, k0_val: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact free-space dipole-dipole J_ij / Gamma and Gamma_ij / Gamma matrices.
    For r_ij = r_i - r_j, x = k0 * |r_ij|:
      G(r) ~ (3/4) e^{ix}/x [ (1 + i/x - 1/x^2)(I - rr^T) + (-2i/x + 2/x^2) rr^T ]
    Then Gamma_ij / Gamma = Im[ (3/2) d_i.G.d_j ], J_ij / Gamma = -Re[ (3/4) d_i.G.d_j ] (Wait: verify x->0!)
    Check x -> 0 limit:
      G -> (3/4) [ (3 rr^T - I)/x^3 + i (2/3) I ]
    So Im[ (3/2) d_i.G.d_j ]? Let's write standard exact formula (Lehmberg 1970, Gross & Haroche 1982):
      Gamma_ij/Gamma = (3/2) { [1 - (d.r)^2] sin(x)/x + [1 - 3(d.r)^2] [cos(x)/x^2 - sin(x)/x^3] }
      J_ij/Gamma     = (3/4) { -[1 - (d.r)^2] cos(x)/x + [1 - 3(d.r)^2] [sin(x)/x^2 + cos(x)/x^3] }
    Verify x->0:
      sin(x)/x = 1 - x^2/6, cos(x)/x^2 - sin(x)/x^3 = (1 - x^2/2)/x^2 - (1 - x^2/6)/x^2 = -1/3.
      Gamma_ij/Gamma -> (3/2){ (1-c^2) - (1/3)(1-3c^2) } = (3/2)(2/3) = 1. EXACT!
      J_ij/Gamma -> (3/4)(1-3c^2)/x^3 = (1/(4 pi eps0 r^3)) [d_i.d_j - 3(d_i.r)(d_j.r)] / Gamma. EXACT!
    """
    N = positions.shape[0]
    Gmat = np.eye(N, dtype=np.float64)
    Jmat = np.zeros((N, N), dtype=np.float64)
    for i in range(N):
        for j in range(i + 1, N):
            dv = positions[i] - positions[j]
            r = float(np.linalg.norm(dv))
            rhat = dv / r
            x = k0_val * r
            di = dipoles_hat[i]
            dj = dipoles_hat[j]
            didj = float(np.dot(di, dj))
            dirh = float(np.dot(di, rhat))
            djrh = float(np.dot(dj, rhat))
            a = didj - dirh * djrh
            b = didj - 3.0 * dirh * djrh
            gam = 1.5 * (a * math.sin(x) / x + b * (math.cos(x) / x**2 - math.sin(x) / x**3))
            jij = 0.75 * (-a * math.cos(x) / x + b * (math.sin(x) / x**2 + math.cos(x) / x**3))
            Gmat[i, j] = Gmat[j, i] = gam
            Jmat[i, j] = Jmat[j, i] = jij
    return Jmat, Gmat


def apply_full_electron_pass(
    rho: np.ndarray,
    g_vec: np.ndarray,
    B1: complex,
    B2: complex,
    sps: list[np.ndarray],
    sms: list[np.ndarray],
    quad_pts: int = 16,
) -> np.ndarray:
    """Apply single-electron random-unitary channel U(alpha) = exp[-i sum_i (g_i e^{-i alpha} sp_i + h.c.)].
    Uses exact Fourier-series quadrature? For weak |g_i| <= 0.05, 16-pt quadrature over exact positive
    discrete distribution matching B1, B2 (or Gaussian comb P(alpha)) is exact to <1e-13!
    Specifically: for Gaussian phase density or discrete comb B_k = exp(-k^2/(4 sigma^2)),
    use exact Jacobi-theta probability density on [0, 2pi] (strictly >= 0, exact CP map!).
    """
    N = len(g_vec)
    H_plus = sum(g_vec[i] * sps[i] for i in range(N))
    H_minus = H_plus.conj().T
    b1_abs = abs(B1)
    if b1_abs == 0.0:
        # Uniform phase distribution on [0, 2pi) -> exact random-phase average (16-pt is exact to O(|g|^16)!)
        M = quad_pts
        alphas = 2.0 * math.pi * np.arange(M) / M
        weights = np.full(M, 1.0 / M)
    elif b1_abs >= 1.0 - 1e-14:
        alphas = np.array([-np.angle(B1)])
        weights = np.array([1.0])
    else:
        # Wrapped Gaussian P(alpha) = (1/2pi) sum_k exp(-k^2/(4 sigma^2)) cos(k (alpha - phi)) >= 0
        # Choose sigma so exp(-1/(4 sigma^2)) = |B1| => 1/(4 sigma^2) = -ln|B1|
        phi = float(np.angle(B1))
        a_coef = -math.log(b1_abs)
        M = quad_pts
        alphas = 2.0 * math.pi * np.arange(M) / M
        # Sum enough harmonics for machine precision
        kmax = max(8, int(math.ceil(math.sqrt(40.0 / max(a_coef, 1e-6)))))
        kmax = min(kmax, 120)
        p = np.ones(M, dtype=np.float64)
        for k in range(1, kmax + 1):
            w = math.exp(-a_coef * k * k)
            if w < 1e-16:
                break
            p += 2.0 * w * np.cos(k * (alphas - phi))
        p = np.maximum(p, 0.0)
        weights = p / np.sum(p)

    # Note: U(alpha) = prod_i exp[-i (g_i e^{-i alpha} sp_i + h.c.)] = tensor product of 2x2 unitaries!
    # That is exact because all single-site operators commute with each other!
    rho_out = np.zeros_like(rho)
    for alpha, wt in zip(alphas, weights):
        if wt == 0.0:
            continue
        phase = np.exp(-1j * alpha)
        U = np.array([[1.0]], dtype=np.complex128)
        for gi in g_vec:
            ag = abs(gi)
            ph = (gi * phase / ag) if ag > 0 else 1.0
            ui = np.array([
                [math.cos(ag), -1j * ph * math.sin(ag)],
                [-1j * np.conj(ph) * math.sin(ag), math.cos(ag)],
            ], dtype=np.complex128)
            U = np.kron(U, ui)
        rho_out += wt * (U @ rho @ U.conj().T)
    return rho_out


def lindblad_rhs(
    rho: np.ndarray,
    H: np.ndarray,
    Gmat: np.ndarray,
    gamma_phi: float,
    gamma_nr: float,
    sps: list[np.ndarray],
    sms: list[np.ndarray],
    szs: list[np.ndarray],
    L_ops: list[tuple[float, np.ndarray, np.ndarray]] | None = None,
) -> np.ndarray:
    drho = -1j * (H @ rho - rho @ H)
    if L_ops is not None:
        for rate, L, LdL in L_ops:
            drho += rate * (L @ rho @ L.conj().T - 0.5 * (LdL @ rho + rho @ LdL))
    else:
        N = len(sps)
        for i in range(N):
            for j in range(N):
                gij = Gmat[i, j]
                if gij != 0.0:
                    sp_sm = sps[i] @ sms[j]
                    drho += gij * (sms[j] @ rho @ sps[i] - 0.5 * (sp_sm @ rho + rho @ sp_sm))
    if gamma_nr > 0.0:
        for sp, sm in zip(sps, sms):
            n_op = sp @ sm
            drho += gamma_nr * (sm @ rho @ sp - 0.5 * (n_op @ rho + rho @ n_op))
    if gamma_phi > 0.0:
        # Pure dephasing: gamma_phi/2 * sum_i (sz rho sz - rho) gives coherence decay rate gamma_phi
        for sz in szs:
            drho += 0.5 * gamma_phi * (sz @ rho @ sz - rho)
    return drho


def eigen_lindblad_ops(Gmat: np.ndarray, sps: list[np.ndarray], sms: list[np.ndarray]) -> list[tuple[float, np.ndarray, np.ndarray]]:
    """Diagonalize PSD collective decay matrix Gmat into jump operators for fast exact RHS."""
    evals, evecs = np.linalg.eigh(Gmat)
    L_ops = []
    for lam, vec in zip(evals, evecs.T):
        if lam > 1e-13:
            L = sum(vec[j] * sms[j] for j in range(len(sms)))
            L_ops.append((float(lam), L, L.conj().T @ L))
    return L_ops


def rk4_step(rho: np.ndarray, dt: float, rhs_fn) -> np.ndarray:
    k1 = rhs_fn(rho)
    k2 = rhs_fn(rho + 0.5 * dt * k1)
    k3 = rhs_fn(rho + 0.5 * dt * k2)
    k4 = rhs_fn(rho + dt * k3)
    return rho + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def simulate_open_cluster(
    N: int,
    N_e: int,
    g_vec: np.ndarray,
    B1: complex,
    H: np.ndarray,
    Gmat: np.ndarray,
    gamma_phi: float,
    gamma_nr: float,
    tau_p: float,
    sps: list[np.ndarray],
    sms: list[np.ndarray],
    szs: list[np.ndarray],
    P_sym: np.ndarray,
    quad_pts: int = 16,
) -> dict:
    """Evolve N_e sequential electron passes separated by tau_p/(N_e-1), then evaluate post-pulse observables."""
    d = 2**N
    # Start in |ggg...g> (index 0 in kron([e,g])? Wait: sp=[[0,1],[0,0]] so |e>=[1,0], |g>=[0,1] -> |g..g> is index d-1!)
    rho = np.zeros((d, d), dtype=np.complex128)
    rho[d - 1, d - 1] = 1.0
    L_ops = eigen_lindblad_ops(Gmat, sps, sms)
    rhs_fn = lambda r: lindblad_rhs(r, H, Gmat, gamma_phi, gamma_nr, sps, sms, szs, L_ops)

    # Estimate max spectral rate for stable RK4 dt
    H_norm = float(np.linalg.norm(H, ord=2))
    rate_scale = N * float(np.max(np.abs(np.diag(Gmat)))) + gamma_nr * N + gamma_phi * N + H_norm + 1.0
    dt_max = min(0.02, 0.25 / rate_scale)

    gap = (tau_p / (N_e - 1)) if (N_e > 1 and tau_p > 0.0) else 0.0
    for pass_idx in range(N_e):
        rho = apply_full_electron_pass(rho, g_vec, B1, 0.0 + 0j, sps, sms, quad_pts=quad_pts)
        if pass_idx < N_e - 1 and gap > 0.0:
            nsteps = max(1, int(math.ceil(gap / dt_max)))
            dt = gap / nsteps
            for _ in range(nsteps):
                rho = rk4_step(rho, dt, rhs_fn)
    # Hermitize tiny numerical drift and compute trace error
    tr_err = abs(float(np.real(np.trace(rho))) - 1.0)
    rho = 0.5 * (rho + rho.conj().T)

    # Collective radiative power I(0)/(Gamma hbar w0) = sum_{i,j} Gamma_ij <sigma_i^+ sigma_j^->
    I_rad = 0.0
    for i in range(N):
        for j in range(N):
            if Gmat[i, j] != 0.0:
                I_rad += Gmat[i, j] * float(np.real(np.trace(sps[i] @ sms[j] @ rho)))
    n_exc = sum(float(np.real(np.trace(sps[i] @ sms[i] @ rho))) for i in range(N))
    Jm_tot = sum(sms)
    Jminus = abs(complex(np.trace(Jm_tot @ rho)))
    sym_ov = float(np.real(np.trace(P_sym @ rho)))
    doc0 = (Jminus**2 / I_rad) if I_rad > 1e-30 else 0.0
    return {
        "I0": I_rad,
        "n_exc": n_exc,
        "Jminus0": Jminus,
        "DOC0": doc0,
        "sym_overlap": sym_ov,
        "trace_err": tr_err,
    }


def run_open_system_suite() -> dict:
    """Part 2: Exact full-2^{N_a} Lindblad simulations breaking Dicke symmetry."""
    N_e = 5
    g0 = 0.005
    x_opt = 1.8411837813406593
    B1_pinem = float(jv(1, x_opt))
    B1_comb = math.exp(-1.0 / (4.0 * 3.0**2))  # sigma=3.0 Gaussian comb

    out = {"params": {"N_e": N_e, "g0": g0, "B1_pinem": B1_pinem, "B1_comb_sigma3": B1_comb}}

    # Helper to run shaped vs unshaped pair
    def run_pair(N, g_vec, H, Gmat, gphi, gnr, tau_p, sps, sms, szs, P_sym, B1_sh=B1_comb):
        sh = simulate_open_cluster(N, N_e, g_vec, B1_sh, H, Gmat, gphi, gnr, tau_p, sps, sms, szs, P_sym)
        un = simulate_open_cluster(N, N_e, g_vec, 0.0, H, Gmat, gphi, gnr, tau_p, sps, sms, szs, P_sym)
        return {
            "I0_shaped": sh["I0"],
            "I0_unshaped": un["I0"],
            "contrast_I0": sh["I0"] / un["I0"] if un["I0"] > 1e-30 else 0.0,
            "n_exc_shaped": sh["n_exc"],
            "n_exc_unshaped": un["n_exc"],
            "contrast_nexc": sh["n_exc"] / un["n_exc"] if un["n_exc"] > 1e-30 else 0.0,
            "DOC0_shaped": sh["DOC0"],
            "sym_overlap_shaped": sh["sym_overlap"],
            "trace_err_max": max(sh["trace_err"], un["trace_err"]),
        }

    # 2a. Finite pulse duration + pure dephasing + nonradiative decay (N_a = 3, 4, 5)
    deph_suite = {}
    for N in (3, 4, 5):
        sps, sms, szs = build_qubit_ops(N)
        P_sym = symmetric_projector(N)
        G_dicke = np.ones((N, N), dtype=np.float64)
        H0 = np.zeros((2**N, 2**N), dtype=np.complex128)
        gv = np.full(N, g0, dtype=np.complex128)

        # Ideal check
        ideal = run_pair(N, gv, H0, G_dicke, 0.0, 0.0, 0.0, sps, sms, szs, P_sym)
        ideal["analytic_contrast"] = 1.0 + (N_e - 1) * B1_comb**2

        # Sweep gamma_phi at fixed tau_p = 0.05 (Gamma^{-1} units)
        gphi_rows = []
        for gphi in (0.0, 1.0, 5.0, 10.0, 20.0, 40.0):
            r = run_pair(N, gv, H0, G_dicke, gphi, 0.0, 0.05, sps, sms, szs, P_sym)
            # Analytic pulse-train dephasing factor: sum_{a,b} exp(-|t_a - t_b| * rate_c)
            # where single-emitter coherence decays as rate_c = gamma_phi + 0.5*(Gamma_tot)
            # (For Dicke superradiance at small excitation, collective dipole decays at 0.5*N*Gamma + gamma_phi!)
            rate_c = gphi + 0.5 * N
            dt_gap = 0.05 / (N_e - 1)
            # Exact discrete pair sum normalized by N_e^2 - N_e:
            s_diag = sum(math.exp(-2.0 * (N_e - 1 - a) * dt_gap * (2.0 * gphi * 0 + 1.0 * N)) for a in range(N_e))
            s_off = 0.0
            for a in range(N_e):
                for b in range(a + 1, N_e):
                    # Decay from b back to end plus dephasing between a and b:
                    s_off += 2.0 * math.exp(-(b - a) * dt_gap * rate_c) * math.exp(-(N_e - 1 - b) * dt_gap * N)
            f_deph_est = (s_off / (N_e * (N_e - 1))) / (s_diag / N_e)
            r["gamma_phi"] = gphi
            r["tau_p"] = 0.05
            r["analytic_F_deph_contrast"] = 1.0 + (N_e - 1) * (B1_comb**2) * f_deph_est
            gphi_rows.append(r)

        # Sweep tau_p at fixed gamma_phi = 2.0
        taup_rows = []
        for tp in (0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0):
            r = run_pair(N, gv, H0, G_dicke, 2.0, 0.0, tp, sps, sms, szs, P_sym)
            r["gamma_phi"] = 2.0
            r["tau_p"] = tp
            taup_rows.append(r)

        # Sweep nonradiative decay at tau_p = 0.05
        gnr_rows = []
        for gnr in (0.0, 2.0, 10.0, 20.0):
            r = run_pair(N, gv, H0, G_dicke, 0.0, gnr, 0.05, sps, sms, szs, P_sym)
            r["gamma_nr"] = gnr
            r["tau_p"] = 0.05
            gnr_rows.append(r)

        deph_suite[f"Na_{N}"] = {
            "ideal": ideal,
            "gamma_phi_sweep": gphi_rows,
            "tau_p_sweep": taup_rows,
            "gamma_nr_sweep": gnr_rows,
        }
    out["dephasing_and_finite_pulse"] = deph_suite

    # 2b. Coherent dipole-dipole coupling & finite-k0*r_ij + magic-angle suppression (N_a = 4 chain!)
    N4 = 4
    sps4, sms4, szs4 = build_qubit_ops(N4)
    P_sym4 = symmetric_projector(N4)
    gv4 = np.full(N4, g0, dtype=np.complex128)
    dd_rows = []
    theta_magic = math.acos(1.0 / math.sqrt(3.0))
    for geom_name, tilt_angle in [("perp_dipoles", math.pi / 2.0), ("parallel_dipoles", 0.0), ("magic_angle", theta_magic)]:
        dhat = np.array([math.sin(tilt_angle), 0.0, math.cos(tilt_angle)], dtype=np.float64)
        dips = np.tile(dhat, (N4, 1))
        for k0a in (0.08, 0.15, 0.3, 0.6, 1.0):
            pos = np.array([[0.0, 0.0, i * k0a] for i in range(N4)], dtype=np.float64)
            Jmat, Gmat = dyadic_green_J_Gamma(pos, dips, 1.0)
            H_dd = np.zeros((2**N4, 2**N4), dtype=np.complex128)
            for i in range(N4):
                for j in range(i + 1, N4):
                    H_dd += Jmat[i, j] * (sps4[i] @ sms4[j] + sms4[i] @ sps4[j])
            # Evaluate at tau_p = 0.05 (so coherent dipole-dipole phase evolution acts between electrons!)
            # Cap J_ij only? No — run exact! Notice dt_max adapts automatically to H_norm.
            # If H_norm is huge (k0a=0.08 => J~1465), skip slow RK4? Wait: compute exact max eigenvalue!
            J_nn = abs(float(Jmat[0, 1]))
            # Limit tau_p*J_nn <= 100 steps? At k0a=0.08, tau_p=0.05 => gap=0.0125, rate_scale~4500 => ~225 steps*4 = 900 matmuls of 16x16 (~0.02s!). Totally fast!
            r = run_pair(N4, gv4, H_dd, Gmat, 0.0, 0.0, 0.05, sps4, sms4, szs4, P_sym4)
            r["geometry"] = geom_name
            r["k0a"] = k0a
            r["J_nn_over_Gamma"] = float(Jmat[0, 1])
            r["Gamma_nn_over_Gamma"] = float(Gmat[0, 1])
            r["max_eig_Gmat"] = float(np.max(np.linalg.eigvalsh(Gmat)))
            dd_rows.append(r)
    out["dipole_dipole_chain_Na4"] = dd_rows

    # 2c. Inhomogeneous broadening (deterministic ensemble average, N_a = 4)
    rng = np.random.default_rng(19582026)
    inh_rows = []
    G_dicke4 = np.ones((N4, N4), dtype=np.float64)
    n_real = 40
    for sig_inh in (0.0, 1.0, 5.0, 10.0, 20.0, 50.0):
        draws = rng.normal(0.0, sig_inh, size=(n_real, N4))
        vals_sh, vals_un, docs, syms = [], [], [], []
        for row in draws:
            H_inh = sum(0.5 * row[i] * szs4[i] for i in range(N4))
            sh = simulate_open_cluster(N4, N_e, gv4, B1_comb, H_inh, G_dicke4, 0.0, 0.0, 0.05, sps4, sms4, szs4, P_sym4)
            un = simulate_open_cluster(N4, N_e, gv4, 0.0, H_inh, G_dicke4, 0.0, 0.0, 0.05, sps4, sms4, szs4, P_sym4)
            vals_sh.append(sh["I0"])
            vals_un.append(un["I0"])
            docs.append(sh["DOC0"])
            syms.append(sh["sym_overlap"])
        I_sh_m = float(np.mean(vals_sh))
        I_un_m = float(np.mean(vals_un))
        inh_rows.append({
            "sigma_inh_over_Gamma": sig_inh,
            "tau_p": 0.05,
            "n_realizations": n_real,
            "I0_shaped": I_sh_m,
            "I0_unshaped": I_un_m,
            "contrast_I0": I_sh_m / I_un_m,
            "DOC0_shaped_mean": float(np.mean(docs)),
            "sym_overlap_mean": float(np.mean(syms)),
        })
    out["inhomogeneous_broadening_Na4"] = inh_rows

    # 2d. Impact-parameter spread g_i = g0 * K1(xi_i) / K1(xi_0) across cluster (N_a = 4, 200 keV, 525 nm, r_perp=10 nm)
    E0_keV = 200.0
    gam = 1.0 + (E0_keV * 1e3 * E_CHG) / (M_E * C_LIGHT**2)
    beta = math.sqrt(1.0 - 1.0 / gam**2)
    lam0 = 525e-9
    k0_phys = 2.0 * math.pi / lam0
    r0 = 10e-9
    H0_4 = np.zeros((2**N4, 2**N4), dtype=np.complex128)
    imp_rows = []
    for frac in (0.0, 0.1, 0.25, 0.5, 0.7):
        # 4 emitters at transverse distances r0 * (1 + frac * [-1, -1/3, +1/3, +1])
        offsets = np.array([-1.0, -1.0 / 3.0, 1.0 / 3.0, 1.0])
        rs = r0 * (1.0 + frac * offsets)
        xis = k0_phys * rs / (gam * beta)
        gv_imp = g0 * k1(xis) / k1(k0_phys * r0 / (gam * beta))
        # Exact geometric factor F_geo = (sum g_i)^2 / (N * sum g_i^2)
        f_geo = float((np.sum(gv_imp))**2 / (N4 * np.sum(gv_imp**2)))
        r = run_pair(N4, gv_imp.astype(np.complex128), H0_4, G_dicke4, 0.0, 0.0, 0.0, sps4, sms4, szs4, P_sym4)
        r["Rc_over_rperp"] = frac
        r["g_min_over_g_max"] = float(np.min(gv_imp) / np.max(gv_imp))
        r["F_geo_analytic"] = f_geo
        r["analytic_contrast_I0"] = 1.0 + (N_e - 1) * (B1_comb**2) * f_geo
        imp_rows.append(r)
    out["impact_parameter_spread_Na4"] = imp_rows

    # 2e. Single-stage PINEM contrast check in full 2^4 open system
    r_pinem = run_pair(N4, gv4, H0_4, G_dicke4, 0.0, 0.0, 0.0, sps4, sms4, szs4, P_sym4, B1_sh=B1_pinem)
    r_pinem["analytic_contrast"] = 1.0 + (N_e - 1) * B1_pinem**2
    out["pinem_1stage_Na4_check"] = r_pinem

    return out


def optimize_multi_harmonic_pinem() -> dict:
    """Part 3: Optimize fundamental bunching |B_1| for 1-stage, 2-harmonic, 3-harmonic, and 2-stage cascaded PINEM.

    Note: 1-stage and 2-stage cascaded results reproduce and refine Yalunin, Feist & Ropers
    (arXiv:2103.10921v2, Phys. Rev. Research 3, L032036, 2021). Single-zone H-harmonic pure phase
    modulation obeys the exact reduction B_1 = (1/2pi) int exp(i theta + i sum_h u_h sin(h theta + psi_h)) dtheta
    with u_h = 2 a_h sin(h zeta), which we cross-check against M=256/512/1024 FFT propagation.
    """
    # Exact 1-stage ceiling: max_x J1(x)
    x_grid = np.linspace(0.0, 4.0, 40001)
    j1_vals = jv(1, x_grid)
    i1 = int(np.argmax(j1_vals))
    res1 = minimize(lambda x: -float(jv(1, x[0])), [x_grid[i1]], method="Nelder-Mead", options={"xatol": 1e-13, "fatol": 1e-15})
    x1_opt = float(res1.x[0])
    b1_1stage = float(jv(1, x1_opt))

    # Multi-harmonic single-zone pure phase modulation + drift zeta (FFT grid M=256, verified at M=512, 1024).
    # Periodicity: n^2 == n (mod 2) implies zeta -> zeta + pi only shifts theta -> theta + pi, leaving |B_1| invariant.
    M = 256
    thetas = 2.0 * math.pi * np.arange(M) / M
    ns = np.fft.fftfreq(M, d=1.0 / M)
    ns2 = ns**2
    ejth = np.exp(1j * thetas)

    def batch_multiharm(zetas: np.ndarray, amps: np.ndarray, phs: np.ndarray) -> np.ndarray:
        bsz, nh = amps.shape
        phi_t = amps[:, 0:1] * np.cos(thetas[None, :])
        for h in range(1, nh):
            phi_t = phi_t + amps[:, h:h + 1] * np.cos((h + 1) * thetas[None, :] + phs[:, h - 1:h])
        ck = (np.fft.fft(np.exp(-1j * phi_t), axis=1) / M) * np.exp(-1j * zetas[:, None] * ns2[None, :])
        psi_z = np.fft.ifft(ck, axis=1) * M
        prob = np.abs(psi_z)**2
        prob /= np.mean(prob, axis=1, keepdims=True)
        return np.abs(np.mean(prob * ejth[None, :], axis=1))

    def b1_multiharm(params, n_harm: int, m_loc: int = M) -> float:
        tt = thetas if m_loc == M else 2.0 * math.pi * np.arange(m_loc) / m_loc
        n2_loc = ns2 if m_loc == M else np.fft.fftfreq(m_loc, d=1.0 / m_loc)**2
        ej = ejth if m_loc == M else np.exp(1j * tt)
        zeta = params[0]
        amps = params[1:1 + n_harm]
        phs = params[1 + n_harm:]
        phi_t = amps[0] * np.cos(tt)
        for h in range(1, n_harm):
            phi_t = phi_t + amps[h] * np.cos((h + 1) * tt + phs[h - 1])
        ck = (np.fft.fft(np.exp(-1j * phi_t)) / m_loc) * np.exp(-1j * zeta * n2_loc)
        psi_z = np.fft.ifft(ck) * m_loc
        prob = np.abs(psi_z)**2
        prob /= np.mean(prob)
        return float(abs(np.mean(prob * ej)))

    def b1_u_exact(u: np.ndarray, phs: np.ndarray, m_loc: int = 1024) -> float:
        tt = 2.0 * math.pi * np.arange(m_loc) / m_loc
        s = u[0] * np.sin(tt)
        for h in range(1, len(u)):
            s = s + u[h] * np.sin((h + 1) * tt + phs[h - 1])
        return float(abs(np.mean(np.exp(1j * (tt + s)))))

    rng = np.random.default_rng(19580002)
    harm_results = {}
    prev_best_params = None
    for nh, max_amp in [(2, 6.0), (3, 6.0)]:
        bsz = 5000 if nh == 2 else 6000
        zs = rng.uniform(0.0, math.pi, bsz)
        zs[:bsz // 2] = rng.uniform(0.0, 0.8, bsz // 2)
        ams = rng.uniform(0.0, max_amp, size=(bsz, nh))
        phs = rng.uniform(-math.pi, math.pi, size=(bsz, nh - 1))
        vals = batch_multiharm(zs, ams, phs)
        top_idx = np.argsort(vals)[-20:][::-1]
        seeds = [np.concatenate([[zs[i]], ams[i], phs[i]]) for i in top_idx]
        # Guarantee nested-family monotonicity by seeding from previous lower-harmonic optimum with a_nh = 0
        if prev_best_params is not None:
            p_prev = prev_best_params
            seeds.append(np.concatenate([[p_prev[0]], p_prev[1:nh], [0.0], p_prev[nh:], [0.0]]))
            seeds.append(np.concatenate([[0.24], p_prev[1:nh], [0.4], np.zeros(nh - 1)]))
        # Add structured near-sawtooth seeds at small zeta
        for a1 in (4.0, 5.0):
            base_amps = [a1 / (h + 1) for h in range(nh)]
            seeds.append(np.concatenate([[0.24], base_amps, np.zeros(nh - 1)]))
            seeds.append(np.concatenate([[0.24], base_amps, [math.pi] * (nh - 1)]))

        bounds = [(0.0, math.pi)] + [(0.0, max_amp)] * nh + [(-2.0 * math.pi, 2.0 * math.pi)] * (nh - 1)
        best_val = -1.0
        best_x = None
        for p0 in seeds:
            res = minimize(lambda p: -b1_multiharm(p, nh), p0, method="L-BFGS-B", bounds=bounds)
            val = -float(res.fun)
            if val > best_val:
                best_val = val
                best_x = res.x.copy()
        # Final Nelder-Mead polish within bounds
        res_nm = minimize(
            lambda p: -b1_multiharm(p, nh) if (0.0 <= p[0] <= math.pi and np.all((p[1:1 + nh] >= 0.0) & (p[1:1 + nh] <= max_amp))) else 0.0,
            best_x,
            method="Nelder-Mead",
            options={"maxiter": 4000, "xatol": 1e-11, "fatol": 1e-14},
        )
        if -float(res_nm.fun) > best_val:
            best_val = -float(res_nm.fun)
            best_x = res_nm.x.copy()
        # Normalize phases into (-pi, pi]
        rel_phs = [float((ph + math.pi) % (2.0 * math.pi) - math.pi) for ph in best_x[1 + nh:]]
        amps_opt = [float(x) for x in best_x[1:1 + nh]]
        zeta_opt = float(best_x[0])
        u_eff = [float(2.0 * amps_opt[h] * math.sin((h + 1) * zeta_opt)) for h in range(nh)]
        b1_u_check = b1_u_exact(np.array(u_eff), np.array(rel_phs), m_loc=1024)
        b1_m512 = b1_multiharm(np.concatenate([[zeta_opt], amps_opt, rel_phs]), nh, m_loc=512)
        b1_m1024 = b1_multiharm(np.concatenate([[zeta_opt], amps_opt, rel_phs]), nh, m_loc=1024)
        assert abs(b1_u_check - best_val) < 1e-11, f"u-space mismatch nh={nh}: {b1_u_check} vs {best_val}"
        assert abs(b1_m1024 - best_val) < 1e-11, f"M=1024 mismatch nh={nh}: {b1_m1024} vs {best_val}"
        prev_best_params = np.concatenate([[zeta_opt], amps_opt, rel_phs])
        harm_results[f"{nh}_harmonic_amp_le_6"] = {
            "B1_max": best_val,
            "B1_sq_max": best_val**2,
            "zeta": zeta_opt,
            "amps": amps_opt,
            "rel_phases": rel_phs,
            "u_eff": u_eff,
            "B1_u_reduction_M1024": b1_u_check,
            "B1_fft_M512": b1_m512,
            "B1_fft_M1024": b1_m1024,
        }

    # 2-stage cascaded single-frequency PINEM: U(beta2) D(zeta1) U(beta1) then drift zeta2
    def batch_2stage(b1: np.ndarray, z1: np.ndarray, b2: np.ndarray, z2: np.ndarray, dphi: np.ndarray) -> np.ndarray:
        psi = np.exp(-2j * b1[:, None] * np.cos(thetas[None, :]))
        ck = (np.fft.fft(psi, axis=1) / M) * np.exp(-1j * z1[:, None] * ns2[None, :])
        psi = (np.fft.ifft(ck, axis=1) * M) * np.exp(-2j * b2[:, None] * np.cos(thetas[None, :] + dphi[:, None]))
        ck = (np.fft.fft(psi, axis=1) / M) * np.exp(-1j * z2[:, None] * ns2[None, :])
        psi = np.fft.ifft(ck, axis=1) * M
        prob = np.abs(psi)**2
        prob /= np.mean(prob, axis=1, keepdims=True)
        return np.abs(np.mean(prob * ejth[None, :], axis=1))

    def b1_2stage(params, m_loc: int = M) -> float:
        tt = thetas if m_loc == M else 2.0 * math.pi * np.arange(m_loc) / m_loc
        n2_loc = ns2 if m_loc == M else np.fft.fftfreq(m_loc, d=1.0 / m_loc)**2
        ej = ejth if m_loc == M else np.exp(1j * tt)
        b1, z1, b2, z2, dphi = params
        psi = np.exp(-2j * b1 * np.cos(tt))
        ck = (np.fft.fft(psi) / m_loc) * np.exp(-1j * z1 * n2_loc)
        psi = (np.fft.ifft(ck) * m_loc) * np.exp(-2j * b2 * np.cos(tt + dphi))
        ck = (np.fft.fft(psi) / m_loc) * np.exp(-1j * z2 * n2_loc)
        psi = np.fft.ifft(ck) * m_loc
        prob = np.abs(psi)**2
        prob /= np.mean(prob)
        return float(abs(np.mean(prob * ej)))

    bsz2 = 5000
    b1s = rng.uniform(0.0, 4.0, bsz2)
    b1s[:bsz2 // 2] = rng.uniform(0.0, 1.5, bsz2 // 2)  # explicitly cover weak precompression beta1 < 0.5
    z1s = rng.uniform(0.0, math.pi, bsz2)
    b2s = rng.uniform(0.0, 4.0, bsz2)
    b2s[:bsz2 // 2] = rng.uniform(1.0, 4.0, bsz2 // 2)
    z2s = rng.uniform(0.0, math.pi, bsz2)
    z2s[:bsz2 // 2] = rng.uniform(0.0, 0.5, bsz2 // 2)
    dps = rng.uniform(-math.pi, math.pi, bsz2)
    vals2 = batch_2stage(b1s, z1s, b2s, z2s, dps)
    top2 = np.argsort(vals2)[-20:][::-1]
    seeds2 = [np.array([b1s[i], z1s[i], b2s[i], z2s[i], dps[i]]) for i in top2]
    # Also include fractional-Talbot precompression benchmark seeds (Yalunin, Feist & Ropers, arXiv:2103.10921v2)
    seeds2.append(np.array([math.pi / 8.0, math.pi / 2.0, 4.0, 0.085, 0.0]))
    seeds2.append(np.array([0.44, 2.0 * math.pi * 0.24, 4.0, 0.085, 0.0]))

    bounds2 = [(0.0, 4.0), (0.0, math.pi), (0.0, 4.0), (0.0, math.pi), (-math.pi, math.pi)]
    b1_2st = -1.0
    p2_best = None
    for p0 in seeds2:
        res2 = minimize(b1_2stage_neg := (lambda p: -b1_2stage(p)), p0, method="L-BFGS-B", bounds=bounds2)
        val = -float(res2.fun)
        if val > b1_2st:
            b1_2st = val
            p2_best = res2.x.copy()
    res2_nm = minimize(
        lambda p: -b1_2stage(p) if (0.0 <= p[0] <= 4.0 and 0.0 <= p[2] <= 4.0 and 0.0 <= p[1] <= math.pi and 0.0 <= p[3] <= math.pi) else 0.0,
        p2_best,
        method="Nelder-Mead",
        options={"maxiter": 6000, "xatol": 1e-12, "fatol": 1e-15},
    )
    if -float(res2_nm.fun) > b1_2st:
        b1_2st = -float(res2_nm.fun)
        p2_best = res2_nm.x.copy()

    # Check tail energy convergence and M=512, 1024 agreement for 2-stage optimum
    p = p2_best
    psi = np.exp(-2j * p[0] * np.cos(thetas))
    ck = (np.fft.fft(psi) / M) * np.exp(-1j * p[1] * ns2)
    psi = (np.fft.ifft(ck) * M) * np.exp(-2j * p[2] * np.cos(thetas + p[4]))
    ck = (np.fft.fft(psi) / M) * np.exp(-1j * p[3] * ns2)
    tail_frac = float(np.sum(np.abs(ck[np.abs(ns) >= 100])**2) / np.sum(np.abs(ck)**2))
    b1_2st_m512 = b1_2stage(p, m_loc=512)
    b1_2st_m1024 = b1_2stage(p, m_loc=1024)
    assert abs(b1_2st_m1024 - b1_2st) < 1e-11, f"2-stage M=1024 mismatch: {b1_2st_m1024} vs {b1_2st}"

    # Reference benchmarks matching Yalunin, Feist & Ropers (arXiv:2103.10921v2)
    z1_yal = 2.0 * math.pi * 0.24
    res_yal = minimize(lambda z2: -b1_2stage([0.44, z1_yal, 4.0, z2[0], 0.0]), [0.085], method="Nelder-Mead", options={"xatol": 1e-13})
    res_qt = minimize(lambda z2: -b1_2stage([math.pi / 8.0, math.pi / 2.0, 4.0, z2[0], 0.0]), [0.085], method="Nelder-Mead", options={"xatol": 1e-13})

    # Assert strict hierarchy: 1-stage < 2-harmonic < 3-harmonic < 2-stage
    assert b1_1stage < harm_results["2_harmonic_amp_le_6"]["B1_max"] < harm_results["3_harmonic_amp_le_6"]["B1_max"] < b1_2st

    harm_results["2_stage_cascaded_beta_le_4"] = {
        "B1_max": b1_2st,
        "B1_sq_max": b1_2st**2,
        "beta1": float(p[0]),
        "zeta1": float(p[1]),
        "d1_over_zT": float(p[1] / (2.0 * math.pi)),
        "beta2": float(p[2]),
        "zeta2": float(p[3]),
        "dphi": float(p[4]),
        "fft_tail_frac_n_ge_100": tail_frac,
        "B1_fft_M512": b1_2st_m512,
        "B1_fft_M1024": b1_2st_m1024,
    }
    harm_results["yalunin_2021_benchmarks"] = {
        "dual_g1_0.44_d1_0.24lT_g2_4": {
            "beta1": 0.44,
            "zeta1": z1_yal,
            "beta2": 4.0,
            "zeta2": float(res_yal.x[0]),
            "dphi": 0.0,
            "B1": -float(res_yal.fun),
            "B1_sq": float(res_yal.fun)**2,
        },
        "quarter_talbot_beta1_pi_8_zeta1_pi_2_beta2_4": {
            "beta1": math.pi / 8.0,
            "zeta1": math.pi / 2.0,
            "beta2": 4.0,
            "zeta2": float(res_qt.x[0]),
            "dphi": 0.0,
            "B1": -float(res_qt.fun),
            "B1_sq": float(res_qt.fun)**2,
        },
    }

    return {
        "1_stage_pinem": {"x_opt": x1_opt, "B1_max": b1_1stage, "B1_sq_max": b1_1stage**2},
        **harm_results,
    }


def relativistic_kinematics(E_keV: float) -> tuple[float, float]:
    gam = 1.0 + (E_keV * 1e3 * E_CHG) / (M_E * C_LIGHT**2)
    beta = math.sqrt(1.0 - 1.0 / gam**2)
    return gam, beta


def run_platform_feasibility() -> dict:
    """Part 4: Quantitative feasibility across real experimental emitter platforms."""
    # Parameters grounded in opened primary literature:
    # - CsPbBr3 QD superlattices: arXiv:2301.01608 (Be'er et al. 2023): lambda ~ 525 nm, tau_SE = 128 ps, T2 = 50-80 ps (use 65 ps)
    #   (dipole moment derived self-consistently from tau_SE and vacuum or dielectric host screening n_r=1.0 baseline)
    # - SiV- in diamond: ZPL 738 nm, tau ~ 1.7 ns, DW = 0.75, n_r = 2.4 (bulk)
    # - NV- in nanodiamond: ZPL 637 nm, tau ~ 12 ns, DW = 0.03, n_r = 2.4 (bulk)
    platforms = [
        {"name": "CsPbBr3_QD_200keV_r10nm", "E_keV": 200.0, "lam_nm": 525.0, "tau_ns": 0.128, "T2_ps": 65.0, "DW": 1.0, "n_r": 1.0, "r_perp_nm": 10.0, "N_a": 15, "tau_p_ps": 1.0, "f_rep_Hz": 80e6},
        {"name": "CsPbBr3_QD_200keV_r20nm", "E_keV": 200.0, "lam_nm": 525.0, "tau_ns": 0.128, "T2_ps": 65.0, "DW": 1.0, "n_r": 1.0, "r_perp_nm": 20.0, "N_a": 15, "tau_p_ps": 1.0, "f_rep_Hz": 80e6},
        {"name": "CsPbBr3_QD_30keV_r10nm",  "E_keV": 30.0,  "lam_nm": 525.0, "tau_ns": 0.128, "T2_ps": 65.0, "DW": 1.0, "n_r": 1.0, "r_perp_nm": 10.0, "N_a": 15, "tau_p_ps": 1.0, "f_rep_Hz": 80e6},
        {"name": "SiV_diamond_200keV_r10nm", "E_keV": 200.0, "lam_nm": 738.0, "tau_ns": 1.7,  "T2_ps": 200.0, "DW": 0.75, "n_r": 2.4, "r_perp_nm": 10.0, "N_a": 15, "tau_p_ps": 1.0, "f_rep_Hz": 80e6},
        {"name": "SiV_diamond_200keV_r20nm", "E_keV": 200.0, "lam_nm": 738.0, "tau_ns": 1.7,  "T2_ps": 200.0, "DW": 0.75, "n_r": 2.4, "r_perp_nm": 20.0, "N_a": 15, "tau_p_ps": 1.0, "f_rep_Hz": 80e6},
        {"name": "NV_diamond_200keV_r10nm",  "E_keV": 200.0, "lam_nm": 637.0, "tau_ns": 12.0, "T2_ps": 10000.0, "DW": 0.03, "n_r": 2.4, "r_perp_nm": 10.0, "N_a": 15, "tau_p_ps": 1.0, "f_rep_Hz": 80e6},
    ]

    x_opt = 1.8411837813406593
    B1_pinem = float(jv(1, x_opt))
    B1_comb = math.exp(-1.0 / (4.0 * 3.0**2))

    rows = []
    for p in platforms:
        gam, beta = relativistic_kinematics(p["E_keV"])
        v = beta * C_LIGHT
        lam0 = p["lam_nm"] * 1e-9
        w0 = 2.0 * math.pi * C_LIGHT / lam0
        hw0_eV = HBAR * w0 / E_CHG
        Gamma_tot = 1.0 / (p["tau_ns"] * 1e-9)
        Gamma_zpl = p["DW"] * Gamma_tot
        # Dipole moment from ZPL emission in homogeneous dielectric n_r:
        # Gamma_zpl = n_r * w0^3 * |d|^2 / (3 pi eps0 hbar c^3)
        d_SI = math.sqrt(3.0 * math.pi * EPS0 * HBAR * C_LIGHT**3 * Gamma_zpl / (p["n_r"] * w0**3))
        d_debye = d_SI / DEBYE
        # Screening eps_r = n_r^2 reduces direct bare-electron Coulomb field (conservative factor 1/n_r^2;
        # vacuum-side aloof beam sees 1/1 to 2/(n_r^2+1), so report bare-vacuum g_rel and screened g_scr = g_rel/n_r^2!)
        r_perp = p["r_perp_nm"] * 1e-9
        xi = w0 * r_perp / (gam * v)
        xi_nr = w0 * r_perp / v
        g_pref = E_CHG * w0 * d_SI / (2.0 * math.pi * EPS0 * HBAR * v**2)
        g_rel_vac = (g_pref / gam) * float(k1(xi))
        g_nonrel_vac = g_pref * float(k1(xi_nr))
        eps_surf = 0.5 * (p["n_r"]**2 + 1.0)
        g_rel_surf = g_rel_vac / eps_surf

        # Relativistic Talbot distance z_T = 4 pi m_e gam^3 v^3 / (hbar w0^2)
        z_T_mm = (4.0 * math.pi * M_E * gam**3 * v**3 / (HBAR * w0**2)) * 1e3

        # Pathway I (single-electron balanced homodyne): SNR_1 = 2 sqrt(eta_tot * N_a) * g * |B1|
        # Evaluate for eta_tot = 0.01 (conservative) and 0.10 (optimistic), using g_rel_surf (aloof surface screening)
        # Note: for n_r = 1 (CsPbBr3 baseline), eps_surf = 1.0.
        # For pure CsPbBr3 with zero energy jitter; also compute shots for 5 sigma!
        g_use = g_rel_surf
        N_a = p["N_a"]
        path1 = {}
        for sh_name, b1 in [("pinem_1stage", B1_pinem), ("comb_sigma3", B1_comb)]:
            for eta_label, eta in [("eta_0.01", 0.01), ("eta_0.10", 0.10)]:
                snr1 = 2.0 * math.sqrt(eta * N_a) * g_use * b1
                n_shots_5s = 25.0 / (snr1**2)
                t_5s_s = n_shots_5s / p["f_rep_Hz"]
                path1[f"{sh_name}_{eta_label}"] = {
                    "SNR_1shot": snr1,
                    "N_shots_5sigma": n_shots_5s,
                    "T_5sigma_sec": t_5s_s,
                }

        # Pathway II (multi-electron Poissonian pulse Ne_bar = 10, tau_p = 1 ps, T2 dephasing attenuation)
        # Dephasing factor averaged over pulse duration tau_p: F_deph ~ (2/(a^2)) (a - 1 + e^{-a}), a = tau_p / T2
        # Wait: verify exact integral (2/tau^2) int_0^tau (tau - s) e^{-s/T2} ds = 2(a - 1 + e^{-a})/a^2!
        a_deph = p["tau_p_ps"] / p["T2_ps"]
        F_deph = 1.0 if a_deph < 1e-12 else 2.0 * (a_deph - 1.0 + math.exp(-a_deph)) / (a_deph**2)
        Ne_bar = 10.0
        path2 = {}
        for sh_name, b1 in [("pinem_1stage", B1_pinem), ("comb_sigma3", B1_comb)]:
            R_pois = 1.0 + Ne_bar * (b1**2) * F_deph
            R_det = 1.0 + (Ne_bar - 1.0) * (b1**2) * F_deph
            for eta_label, eta in [("eta_0.01", 0.01), ("eta_0.10", 0.10)]:
                mu_un = eta * N_a * (g_use**2) * Ne_bar
                mu_sh = mu_un * R_pois
                # 5-sigma shot count per arm (shaped & unshaped measured equally) with p_bg = 0 and p_bg = 1e-4
                entry = {
                    "R_poisson": R_pois,
                    "R_deterministic": R_det,
                    "mu_unshaped": mu_un,
                    "mu_shaped": mu_sh,
                }
                for bg_lbl, p_bg in [("bg_0", 0.0), ("bg_1e-4", 1e-4)]:
                    n5 = 25.0 * (mu_sh + mu_un + 2.0 * p_bg) / ((mu_sh - mu_un)**2)
                    entry[f"N_shots_5sigma_per_arm_{bg_lbl}"] = n5
                    entry[f"T_5sigma_total_sec_{bg_lbl}"] = 2.0 * n5 / p["f_rep_Hz"]
                path2[f"{sh_name}_{eta_label}"] = entry

        rows.append({
            **p,
            "gamma": gam,
            "beta": beta,
            "hw0_eV": hw0_eV,
            "d_debye": d_debye,
            "xi_rel": xi,
            "g_rel_vac": g_rel_vac,
            "g_nonrel_vac": g_nonrel_vac,
            "g_rel_over_nonrel": g_rel_vac / g_nonrel_vac,
            "eps_surf": eps_surf,
            "g_rel_surf": g_rel_surf,
            "z_Talbot_mm": z_T_mm,
            "F_deph_1ps": F_deph,
            "sigma_t_half_power_fs": (math.sqrt(math.log(2.0)) / w0) * 1e15,
            "pathway_I_homodyne": path1,
            "pathway_II_multi_e": path2,
        })
    return {"platforms": rows}


def main() -> None:
    t0 = time.time()
    out_dir = Path(__file__).resolve().parent / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Running Part 1: Dicke Fig. 1 / Fig. 3c & exact saturation scaling...", flush=True)
    p1 = run_fig1_and_scaling()
    print(f"  done ({time.time() - t0:.2f}s), ne1_diff={p1['fig1_ne1_invariance_diff']:.3e}, adj_err={p1['adjoint_vs_kraus_max_err']:.3e}", flush=True)

    t1 = time.time()
    print("Running Part 2: Full 2^{N_a} open-system Lindblad suite (N_a=3,4,5)...", flush=True)
    p2 = run_open_system_suite()
    print(f"  done ({time.time() - t1:.2f}s)", flush=True)

    t2 = time.time()
    print("Running Part 3: Multi-harmonic & 2-stage PINEM bunching optimization...", flush=True)
    p3 = optimize_multi_harmonic_pinem()
    print(f"  done ({time.time() - t2:.2f}s), 1st={p3['1_stage_pinem']['B1_max']:.6f}, 2h={p3['2_harmonic_amp_le_6']['B1_max']:.6f}, 3h={p3['3_harmonic_amp_le_6']['B1_max']:.6f}, 2st={p3['2_stage_cascaded_beta_le_4']['B1_max']:.6f}", flush=True)

    t3 = time.time()
    print("Running Part 4: Platform feasibility & SNR budgets...", flush=True)
    p4 = run_platform_feasibility()
    print(f"  done ({time.time() - t3:.2f}s)", flush=True)

    payload = {
        "problem": "PC-001958",
        "title": "Coherence transfer and double-superradiant cathodoluminescence from shaped free electrons",
        "part1_dicke_and_scaling": p1,
        "part2_open_system": p2,
        "part3_pinem_optimization": p3,
        "part4_platform_feasibility": p4,
        "runtime_seconds": time.time() - t0,
    }
    out_path = out_dir / "pc1958_numerical_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes) in {time.time() - t0:.2f}s total.", flush=True)


if __name__ == "__main__":
    main()
