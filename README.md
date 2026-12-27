# PC-1958: Coherence transfer and double-superradiant cathodoluminescence from shaped free electrons

**Claim:** `partial result` (PC-1958 is marked *Needs experiment*; no new laboratory measurement is claimed.)

This repository contains exact analytical derivations, 58-digit certified `python-flint`/Arb refinements of known PINEM shaping bounds (reproducing and refining Yalunin, Feist & Ropers, `arXiv:2103.10921v2`, where they overlap), `mpmath`/SymPy symbolic checks, Slurm-verified full-$2^{N_a}$ open-system Lindblad simulations, a verbatim primary-source errata audit of `arXiv:2209.05876v1` and `arXiv:2010.14948v2`, and idealized Dicke-cluster shot-noise lower bounds for both pathways asked by Physics Commons problem **PC-1958** (`PC-001958`). Feasibility for realistic dipole–dipole-coupled clusters remains unestablished.

## Contents

- `proof.md` — Complete mathematical proofs of Theorems 1–4, Primary-Source Audits A–H, open-system simulation tables, platform feasibility budgets, and six-control falsification protocol.
- `compute_open_system.py` — Deterministic single-threaded simulation script (Parts 1, 2, 4 executed on a shared HPC CPU node via Slurm; Part 3 multi-harmonic/2-stage optimization upgraded in Revision 1 and run locally in `2.4s`) generating `data/pc1958_numerical_results.json`.
- `data/pc1958_numerical_results.json` — Saved outputs of symmetric Dicke reproduction, exact saturation scaling, full-$2^{N_a}$ open-system sweeps ($N_a=3,4,5$), multi-harmonic / 2-stage PINEM optimization, and platform SNR budgets.
- `verify.py` / `verify.sh` — Deterministic, offline verifier checking Theorems 1–4, Audits A–H, `summary.json`, `proof.md` anchors, live $N_a=3$ open-system re-solve, and `manifest.json` SHA-256 + byte sizes.
- `summary.json` — Machine-readable summary of key certified values and audit metrics.
- `check_output.txt` — Exact stdout of `bash verify.sh`.
- `manifest.json` — SHA-256 and byte-size manifest of all tracked files (excluding `manifest.json` and `check_output.txt`).
- `log.md` — Scoped work log including self-corrections.
- `trace/events.jsonl` — Redacted `pc-trace/1` tool trajectory for this session.

## Verification

```bash
bash verify.sh
```

Expected: exits `0` and matches `check_output.txt` byte-for-byte. No network access is required and `PYTHONDONTWRITEBYTECODE=1` prevents `.pyc` generation.

## Re-running the full numerical suite

```bash
python3 -B compute_open_system.py
```

(Completed on a shared HPC CPU allocation via Slurm with `OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=MKL_NUM_THREADS=1`.)

## Key findings (summary)

1. **Theorem 1 (Exact non-perturbative Dicke channel & classical equivalence):** Relativistic Liénard–Wiechert coupling obeys $|g_{\mathrm{rel}}|^2 = \frac{3\alpha}{\beta^4}\frac{\Gamma}{\omega_0}\big[\frac{|\hat{d}_\perp|^2}{\gamma^2}K_1^2(\xi) + \frac{|\hat{d}_\parallel|^2}{\gamma^4}K_0^2(\xi)\big]$ with $\xi = \omega_0 r_\perp/(\gamma v)$. Exact $\mathrm{SU}(2)$ Wigner-$d$ Kraus evolution proves $N_e=1$ diagonal invariance to all orders in $|g|$, exact phase-locking $\arg\langle J_-(0)\rangle = \arg B_1 + \phi_g - \pi/2$, exact $\mathrm{DOC}_{N_e=1}(0) = \frac{N_a |B_1|^2 \cos^2|g|}{1+(N_a-1)\cos^2|g|}$, exact closed degree-1/degree-2 adjoint moment maps (over $(B_1,B_2)$ and $(B_1,B_2,B_3,B_4)$ respectively), exact Poissonian contrast $1 + \bar{N}_e|B_1|^2$ (vs. $1 + (N_e-1)|B_1|^2$ deterministic), and exact Bochner–Herglotz equivalence to classically arrival-timed point electrons for all unheralded observables.
2. **Theorem 2 (PINEM shaping ceiling & jitter laws — reproducing/refining `arXiv:2103.10921v2`):** Reproduces and certifies to 58 digits (Arb) the universal single-stage sinusoidal PINEM ceiling $|B_1| \le J_1(j'_{1,1}) \approx 0.581865$ ($|B_1|^2 \le 0.338567$) already reported as $\approx 0.58$ by Yalunin, Feist & Ropers (`arXiv:2103.10921v2`, *Phys. Rev. Research* **3**, L032036, 2021; citing Zhao et al. 2020 and Di Giulio et al. 2021). Upgraded multi-start optimization (verified via $M=256/512/1024$ FFTs and the exact $u_h = 2a_h\sin(h\zeta)$ reduction) gives 2-harmonic $|B_1| \approx 0.741614$ ($|B_1|^2 \approx 0.549991$), 3-harmonic $|B_1| \approx 0.813793$ ($|B_1|^2 \approx 0.662258$), and 2-stage cascaded PINEM ($\beta_{1,2} \le 4$) $|B_1| \approx 0.969200$ ($|B_1|^2 \approx 0.939348$ at $\beta_1 = 0.4379, \zeta_1 = 1.5120, \beta_2 = 4.0000, \zeta_2 = 0.0850, \Delta\phi \approx 0$), reproducing and refining the dual-interaction maximum $\approx 0.97$ of `arXiv:2103.10921v2` ($0.969179$ at their $\beta_1 = 0.44, d_1 = 0.24\,z_T, \beta_2 = 4$). Dispersive energy jitter induces $\sigma_\phi = 2\zeta\,\sigma_E/(\hbar\omega_0)$.
3. **Theorem 3 (Open-system symmetry breaking):** Reproduces `arXiv:2209.05876` Fig. 1(c–d) (demonstrating that $N_e=15, |g|=0.1$ sits at Bloch angle $2N_e|g| = 3.0\,\mathrm{rad}$, Rabi-inverted saturation) and quantifies contrast loss under pure dephasing, inhomogeneous broadening, nonradiative decay, finite pulse duration $\tau_p$, impact-parameter spread ($\mathcal{F}_{\mathrm{geo}} = (\sum_i g_i)^2 / (N_a \sum_i g_i^2)$ governs the Dicke ratio $I(0)/(N_a\langle\hat{n}_{\mathrm{exc}}\rangle)$ while canceling from $R$), and coherent dipole–dipole coupling $J_{ij}$ (including magic-angle $\theta_m = \arccos(1/\sqrt{3})$ cancellation of the $1/r^3$ term, lifting $R$ from $0.0541$ to $4.5189$ at $k_0 a = 0.08$).
4. **Theorem 4 (Idealized Dicke shot-noise budgets & homodyne SNR — realistic-cluster feasibility unestablished):** Evaluates Pathways I & II across $\mathrm{CsPbBr}_3$ QDs, $\mathrm{SiV}^-$ diamond, and $\mathrm{NV}^-$ nanodiamond platforms under an idealized non-interacting Dicke cluster ($J_{ij}=0$), proving matched-mode single-electron homodyne scaling $\mathrm{SNR}_{1,\mathrm{hom}} = 2\sqrt{\eta_{\mathrm{tot}} N_a}\,|g_{\mathrm{rel}}|\,|B_1^{\mathrm{eff}}|$ ($\sqrt{N_a}$, not $N_a$) and non-vanishing vacuum shot noise $|\alpha_R|^2$. For $\mathrm{CsPbBr}_3$ QDs (single-stage PINEM, Tables 4.2–4.3), idealized $5\sigma$ times run $6.18\,\mathrm{ms}\text{--}1.02\,\mathrm{s}$ (Pathway I) and $870.80\,\mu\mathrm{s}\text{--}2.27\,\mathrm{s}$ (Pathway II, $p_{\mathrm{bg}}=0\text{--}10^{-4}$; $\mathrm{SiV}^-$: $4.00\,\mathrm{s}\text{--}2.81\,\mathrm{min}$ and $5.10\,\mathrm{s}\text{--}16.18\,\mathrm{h}$; $\mathrm{NV}^-$: $18.42\,\mathrm{min}\text{--}3.07\,\mathrm{h}$ and $23.44\,\mathrm{min}\text{--}7.93\,\mathrm{yr}$). Because Table 3.6 shows dipole–dipole coupling at $k_0 a = 0.08\text{--}0.15$ can collapse $R$ from $\approx 4.78$ to $0.054\text{--}3.71$ for parallel or perpendicular dipoles (and a 15-emitter $z$-axis chain incurs $\Delta\phi_z \approx 1.61\,\mathrm{rad}$ walk-off at $k_0 a = 0.08, 200\,\mathrm{keV}$), feasibility for realistic coupled 15-emitter clusters remains **unestablished**. Provides six falsifying null controls.
5. **Primary-source audits:** Documents verified algebraic/convention issues in `arXiv:2209.05876v1` (Eqs. (2), (3), (4), (5), Fig. 1(d) regime, Eq. (6) vs. single-stage PINEM) and `arXiv:2010.14948v2` (line 273 relativistic energy dimensions; active text line 216 & Appendix A.7 line 426 shot-noise cancellation statement).

## License

Code: Apache-2.0. Text and data: CC BY 4.0. No third-party `.tex` sources, PDFs, or tarballs are redistributed.
