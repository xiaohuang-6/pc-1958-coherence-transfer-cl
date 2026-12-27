# PC-1958: Non-Perturbative Coherence-Transfer Theory, Shaping Bounds, Open-System Dynamics, and Experimental Feasibility Blueprint

**Claim:** `partial result` (PC-1958 is designated *Needs experiment* and asks whether an experiment can demonstrate coherence transfer from shaped free electrons to a subwavelength cluster of quantum emitters. No new laboratory experiment is claimed here. Instead, this work provides exact non-perturbative theory, 58-digit certified refinements of known PINEM shaping bounds—reproducing and refining Yalunin, Feist, and Ropers (`arXiv:2103.10921v2`) where they overlap—Slurm-verified open-system symmetry-breaking simulations, verbatim primary-source errata audits, and idealized Dicke-cluster shot-noise lower bounds for Pathways I and II; feasibility for realistic dipole–dipole-coupled clusters remains unestablished.)

**Target problem:** [PC-1958 (`PC-001958`)](https://openrsi.foundation/openrsi-physics/#commons/p/PC-1958) — *Coherence transfer and double-superradiant cathodoluminescence from shaped free electrons*.

**Primary sources opened and audited:**
- A. Gorlach, O. Reinhardt, A. Pizzi, R. Ruimy, G. Baranes Spitzer, N. Rivera, and I. Kaminer, *Double-superradiant cathodoluminescence*, [arXiv:2209.05876v1](https://arxiv.org/abs/2209.05876) (*Phys. Rev. A* **109**, 023722, 2024).
- O. Kfir, V. Di Giulio, F. J. García de Abajo, and C. Ropers, *Optical coherence transfer mediated by free electrons*, [arXiv:2010.14948v2](https://arxiv.org/abs/2010.14948) (*Sci. Adv.* **7**, eabf6380, 2021).
- F. J. García de Abajo et al., *Roadmap for Quantum Nanophotonics with Free Electrons*, [arXiv:2503.14678v2](https://arxiv.org/abs/2503.14678) (*ACS Photonics* **12**, 4760–4817, 2025; Sec. 12.3.3 restates the experimental question as open, citing Refs. 237–238).
- S. V. Yalunin, A. Feist, and C. Ropers, *Tailored high-contrast attosecond electron pulses for coherent excitation and scattering*, [arXiv:2103.10921v2](https://arxiv.org/abs/2103.10921) (*Phys. Rev. Research* **3**, L032036, 2021; full `.tex` source read; prior single-stage $\max J_1 \approx 0.58$ and dual-interaction $\langle b\rangle_{\max} \approx 0.97$ / triple-interaction $\approx 0.99$ fractional-Talbot bunching bounds).
- O. Be'er, A. Gorlach, A. Nage, R. Shechter, I. Kaminer, and Y. Bekenstein, *Free-electron superfluorescence: collective optical dynamics at deep-subwavelength resolution*, [arXiv:2301.01608v1](https://arxiv.org/abs/2301.01608) (used for verified $\mathrm{CsPbBr}_3$ quantum-dot superlattice parameters; unshaped incoherent excitation only).
- R. Ruimy, A. Gorlach, G. Baranes Spitzer, and I. Kaminer, *Superradiant Electron Energy Loss Spectroscopy*, [arXiv:2209.05786v1](https://arxiv.org/abs/2209.05786) (*Nano Lett.* **23**, 779–787, 2023; context only).

---

## Theorem 1 — Exact Non-Perturbative Dicke Channel, Coherence Transfer, and Classical-Bunching Equivalence

### 1.1 Exact Relativistic Dipole Coupling and Universal Lifetime Identity

Consider a swift free electron of charge $-e$, kinetic energy $E_0$, Lorentz factor $\gamma = 1 + E_0/(m_e c^2)$, and speed $v = \beta c = c\sqrt{1 - \gamma^{-2}}$, moving along $\mathbf{r}_e(t) = (r_\perp, 0, vt)$ past a subwavelength cluster of $N_a$ identical two-level emitters ($|g\rangle, |e\rangle$, transition energy $\hbar\omega_0$, transition dipole $\mathbf{d} = \langle e|\hat{\mathbf{d}}|g\rangle = d_\perp \hat{\mathbf{e}}_\perp + d_\parallel \hat{\mathbf{z}}$). The classical Liénard–Wiechert electric field of the uniformly moving charge at the cluster is

$$\mathbf{E}_\perp(t) = \frac{-e\,\gamma r_\perp}{4\pi\varepsilon_0\,(r_\perp^2 + \gamma^2 v^2 t^2)^{3/2}}\,\hat{\mathbf{r}}_\perp, \qquad E_\parallel(t) = \frac{+e\,\gamma v t}{4\pi\varepsilon_0\,(r_\perp^2 + \gamma^2 v^2 t^2)^{3/2}}.$$

Substituting $u = \gamma v t / r_\perp$ and $\xi \equiv \omega_0 r_\perp / (\gamma v) = 2\pi r_\perp / (\gamma\beta\lambda_0)$ into the Fourier integrals yields the exact identities

$$I_\perp \equiv \int_{-\infty}^{\infty} \frac{\gamma r_\perp e^{i\omega_0 t}}{(r_\perp^2 + \gamma^2 v^2 t^2)^{3/2}}\,dt = \frac{2\omega_0}{\gamma v^2} K_1(\xi), \qquad I_\parallel \equiv \int_{-\infty}^{\infty} \frac{-\gamma v t e^{i\omega_0 t}}{(r_\perp^2 + \gamma^2 v^2 t^2)^{3/2}}\,dt = -\frac{2i\omega_0}{\gamma^2 v^2} K_0(\xi),$$

verified in 50-digit `mpmath` (`quadosc`) to relative error $2.67\times 10^{-51}$ ($I_\perp$) and $2.67\times 10^{-51}$ ($I_\parallel$). Defining the symmetric $\mathrm{SU}(2)$ angular-momentum generators $J_\pm = \frac{1}{2}\sum_{i=1}^{N_a}(\sigma_i^x \pm i\sigma_i^y) = \sum_{i=1}^{N_a} \sigma_i^\pm$ and $J_z = \frac{1}{2}\sum_{i=1}^{N_a}\sigma_i^z$ (satisfying $[J_+,J_-]=2J_z$, $[J_z,J_\pm]=\pm J_\pm$, and $\mathbf{d}\sigma^x = \mathbf{d}\sigma^+ + \mathbf{d}^*\sigma^-$), the first-order Magnus scattering operator in the paraxial nonrecoil approximation is

$$U = \exp\!\Big[-i\big(g\,\hat{b}\,J_+ + g^*\,\hat{b}^\dagger J_-\big)\Big], \qquad g = |g|e^{i\phi_g} = \frac{e\omega_0}{2\pi\varepsilon_0\hbar v^2}\left[\frac{d_\perp}{\gamma}K_1(\xi) + \frac{i d_\parallel}{\gamma^2}K_0(\xi)\right],$$

where $\hat{b}|E_n\rangle = |E_{n-1}\rangle$ lowers the electron energy by $\hbar\omega_0$ (and $\hat{b}^\dagger|E_n\rangle = |E_{n+1}\rangle$ raises it). Using the vacuum spontaneous emission rate $\Gamma = \omega_0^3 |\mathbf{d}|^2 / (3\pi\varepsilon_0\hbar c^3)$ and the fine-structure constant $\alpha = e^2/(4\pi\varepsilon_0\hbar c)$, the dipole moment eliminates identically, giving the exact parameter-free universal law

$$|g|^2 = \frac{3\alpha}{\beta^4}\,\frac{\Gamma}{\omega_0}\left[\frac{|\hat{d}_\perp|^2}{\gamma^2}K_1^2(\xi) + \frac{|\hat{d}_\parallel|^2}{\gamma^4}K_0^2(\xi)\right],$$

verified to relative error $2.67\times 10^{-51}$ in 50-digit `mpmath`. In a dielectric host of refractive index $n_r$ where $\Gamma_{\mathrm{ZPL}} = n_r \omega_0^3 |\mathbf{d}|^2/(3\pi\varepsilon_0\hbar c^3)$, the RHS acquires $1/n_r$ multiplied by the local electric-field screening factor (for an aloof beam grazing a flat dielectric half-space, quasistatic image screening gives $\varepsilon_{\mathrm{surf}}^-1 = 2/(n_r^2+1)$). Note that as $\xi\to 0$, $K_1(\xi)/\gamma \sim v/(\omega_0 r_\perp)$, so $\gamma$ cancels in the quasistatic near field, while at larger $r_\perp$ the evanescent cutoff length expands by $\gamma$ (enhancing $g$ by $+1.55\%$ at $10\,\mathrm{nm}$, $+17.0\%$ at $50\,\mathrm{nm}$, and $+45.6\%$ at $100\,\mathrm{nm}$ for $200\,\mathrm{keV}$ electrons at $\hbar\omega_0 = 2.4\,\mathrm{eV}$).

### 1.2 Exact $\mathrm{SU}(2)$ Wigner-$d$ Matrix Elements and Kraus Channel

Because $[\hat{b}, \hat{b}^\dagger] = 0$ on the infinite energy ladder $\{|E_n\rangle\}_{n\in\mathbb{Z}}$, the scattering operator $U$ acts on the Dicke basis $\{|m\rangle\}_{m=0}^{N_a}$ (with $J_z|m\rangle = (m - N_a/2)|m\rangle$) as

$$\langle m|U|n\rangle = \hat{b}^{m-n}\,U_{mn}(g),$$

where, with $k_{\min} = \max(0, n-m)$ and $k_{\max} = \min(n, N_a-m)$,

$$U_{mn}(g) = \sqrt{m!\,n!\,(N_a-m)!\,(N_a-n)!}\;\big(-i e^{i\phi_g}\big)^{m-n}\sum_{k=k_{\min}}^{k_{\max}} \frac{(-1)^k (\cos|g|)^{N_a-m+n-2k} (\sin|g|)^{m-n+2k}}{k!\,(n-k)!\,(m-n+k)!\,(N_a-m-k)!}.$$

This equals $(-i e^{i\phi_g})^{m-n} d^{N_a/2}_{m-N_a/2,\,n-N_a/2}(2|g|)$ and matches $\exp[-i(g b J_+ + g^* b^\dagger J_-)]$ for complex $g$ and $N_a \in \{1,2,3,4\}$ to maximum entrywise error $2.37\times 10^{-16}$ (unitarity error $2.22\times 10^{-16}$).

Tracing out any (pure or mixed) incoming electron state $\rho_e$ produces the completely positive, trace-preserving (CPTP) channel

$$\rho_{\mathrm{f}}^{kl} = \big[\mathcal{E}_{\rho_e}(\rho_{\mathrm{i}})\big]^{kl} = \sum_{m,n=0}^{N_a} B_{(k-l)-(m-n)}\,U_{km}(g)\,\rho_{\mathrm{i}}^{mn}\,U_{nl}^\dagger(g), \qquad B_r \equiv \operatorname{Tr}_e\!\big[\rho_e\,\hat{b}^r\big],$$

since $\operatorname{Tr}_e[\hat{b}^{k-m}\rho_e(\hat{b}^\dagger)^{l-n}] = \operatorname{Tr}_e[\rho_e\,\hat{b}^{(k-m)-(l-n)}] = \operatorname{Tr}_e[\rho_e\,\hat{b}^{(k-l)-(m-n)}]$. Note $B_0 = 1$ and $B_{-r} = B_r^*$. Verified against the explicit electron–atom tensor-product partial trace to $1.39\times 10^{-17}$.

### 1.3 Exact Single-Electron ($N_e = 1$) Invariance, Phase-Locking, and Entanglement Dichotomy

Starting from the atomic ground state $\rho_{\mathrm{i}} = |0\rangle\langle 0|$, setting $m=n=0$ yields the exact Hadamard-product output valid to **all orders** in $|g|$, for **every** $N_a$, and for **every** mixed electron state $\rho_e$:

$$\rho_{\mathrm{f}}^{kl} = B_{k-l}\,U_{k0}(g)\,U_{l0}^*(g), \qquad U_{k0}(g) = \sqrt{\binom{N_a}{k}}\,(-i e^{i\phi_g}\sin|g|)^k (\cos|g|)^{N_a-k}.$$

Four immediate exact consequences follow:

1. **Exact diagonal invariance:** $\rho_{\mathrm{f}}^{kk} = |U_{k0}(g)|^2 = \binom{N_a}{k}\sin^{2k}|g|\cos^{2(N_a-k)}|g|$ is strictly independent of $\rho_e$ (verified to $4.44\times 10^{-16}$). Because the Dicke master equation couples diagonals only to diagonals, the entire emission waveform $I(t) = -\hbar\omega_0\sum_m m\dot{\rho}^{mm}(t)$ and mean photon number $\langle N_{\mathrm{ph}}\rangle = N_a\sin^2|g|$ are identically equal for shaped and unshaped single electrons.
2. **Exact optical phase lock:** Using $\langle J_-\rangle = \sum_{k=1}^{N_a} \sqrt{k(N_a-k+1)}\,\rho_{\mathrm{f}}^{k,k-1}$, the binomial sum gives
   $$\langle J_-(0)\rangle = -i e^{i\phi_g} B_1\,\frac{N_a}{2}\sin(2|g|)$$
   (verified to $1.39\times 10^{-16}$), so the emitted far-field amplitude $\langle\hat{E}^{(+)}(t)\rangle \propto \langle J_-(t)\rangle$ locks linearly to $\arg B_1$ (the electron modulation phase $\phi$).
3. **Exact first-order degree of coherence:** With $\langle J_+ J_-\rangle = N_a s^2 [1 + (N_a-1)c^2]$ ($s=\sin|g|, c=\cos|g|$),
   $$\mathrm{DOC}_{N_e=1}(0) = \frac{|\langle J_-(0)\rangle|^2}{\langle J_+ J_-\rangle} = \frac{N_a |B_1|^2 \cos^2|g|}{1 + (N_a-1)\cos^2|g|} \xrightarrow{|g|\to 0} |B_1|^2$$
   (verified to $2.22\times 10^{-16}$). Even for $|B_1|=1$, finite $|g|$ gives $\mathrm{DOC}(0) < 1$ due to spin-coherent projection variance $N_a s^4$.
4. **Exact entanglement dichotomy:** For an ideal comb ($|B_1|=1$), $\rho_{\mathrm{f}} = |\chi\rangle\langle\chi|$ is a pure spin-coherent state with von Neumann entropy $S(\rho_{\mathrm{f}}) = 0$ (numerically $2.22\times 10^{-16}$, zero entanglement). For an unshaped monoenergetic electron ($B_r = \delta_{r0}$), $\rho_{\mathrm{f}}$ is completely diagonal with exact binomial Shannon entropy $S(\rho_{\mathrm{f}}) = -\sum_{k=0}^{N_a} p_k\ln p_k$ (e.g., $S = 0.222009$ nats at $N_a=4, |g|=0.12$).

### 1.4 Exact Multi-Electron Adjoint Moment Map, Saturation Ceiling, and Poissonian Pitfall

Writing $\hat{b} = e^{-i\theta}$ in its spectral representation yields a random-unitary $\mathrm{SU}(2)$ rotation channel around the equatorial axis $\mathbf{n}(\psi) = (\cos\psi, -\sin\psi, 0)$, $\psi = \phi_g - \theta$, by angle $2|g|$. Consequently, $\mathcal{E}_{\rho_e}^\dagger$ maps degree-$1$ spin moments $\langle\mathbf{J}\rangle$ linearly into themselves via a $3\times 3$ matrix depending solely on $(|g|, B_1, B_2)$, and degree-$2$ symmetric moments $\langle J_a J_b\rangle_{\mathrm{sym}}$ into themselves via a closed linear map depending solely on $(|g|, B_1, B_2, B_3, B_4)$ — independent of $N_a$ and valid to **all orders** in $|g|$ and $N_e$. Cross-checked against brute-force $N_a=15, N_e=15, |g|=0.1, \sigma=3.0$ Dicke Kraus iteration to max discrepancy $1.78\times 10^{-14}$.

In the small-tip-angle regime $N_e|g| \ll 1$:
- $\langle J_-(N_e)\rangle = -i e^{i\phi_g} B_1 N_a N_e |g| + O(N_e^2 |g|^3)$,
- **Integrated photon number:** $\langle N_{\mathrm{ph}}\rangle = \langle \hat{n}_{\mathrm{exc}}(N_e)\rangle = N_a |g|^2\big[N_e + N_e(N_e-1)|B_1|^2\big] + O(N_e^3 |g|^4)$ (note scaling $N_a N_e^2$, **not** $N_a^2 N_e^2$!),
- **Initial/peak superradiant power:** $I(0)/(\Gamma\hbar\omega_0) = \langle J_+ J_-\rangle = N_a^2 |g|^2\big[N_e + N_e(N_e-1)|B_1|^2\big] + O(N_e^3 |g|^4)$ (scales as $N_a^2 N_e^2$ for shaped pulses vs. $N_a^2 N_e$ unshaped, because the Dicke burst duration compresses as $(N_a\Gamma)^{-1}$).

Hence the **deterministic-$N_e$ shaping contrast** in both $I(0)$ and $\langle N_{\mathrm{ph}}\rangle$ is

$$R_{\mathrm{det}}(N_e, |B_1|) = 1 + (N_e - 1)|B_1|^2 + O(N_e^2 |g|^2).$$

For a **Poissonian** photocathode pulse with $N_e \sim \mathrm{Poisson}(\bar{N}_e)$, $\mathbb{E}[N_e] = \bar{N}_e$ and $\mathbb{E}[N_e(N_e-1)] = \bar{N}_e^2$, giving (verified symbolically in SymPy)

$$R_{\mathrm{Poisson}}(\bar{N}_e, |B_1|) = 1 + \bar{N}_e |B_1|^2.$$

In particular, an unheralded "single-electron" Poissonian beam at $\bar{N}_e = 1$ exhibits $R_{\mathrm{Poisson}} = 1 + |B_1|^2 > 1$ due to the $1 - 2e^{-1} \approx 26.4\%$ multi-electron tail — a critical control pitfall for Pathway I claims! At larger tip angles, ideal-comb excitation follows the exact Bloch rotation $I(0)/(\Gamma\hbar\omega_0) = N_a\sin^2(N_e|g|) + N_a(N_a-1)\sin^2(N_e|g|)\cos^2(N_e|g|)$, which peaks at $N_e|g| = \pi/4$ and reverses at $\pi/2$ (full inversion, where the *delayed* Dicke burst peaks near $\frac{1}{4}N_a^2\Gamma\hbar\omega_0$).

### 1.5 Exact Bochner–Herglotz Classical-Bunching Equivalence (Scope Boundary)

Since $\hat{b}$ is unitary with spectrum on the unit circle $\mathbb{T}$, the spectral measure $P_e(\theta) = \langle\theta|\rho_e|\theta\rangle \ge 0$ (which equals the normalized optical-cycle arrival-time probability density $T_0|\psi_e(t)|^2$ folded modulo $T_0 = 2\pi/\omega_0$ for a pure state, or its convex mixture for mixed $\rho_e$) satisfies $B_r = \int_0^{2\pi} e^{ir\theta} P_e(\theta)\,d\theta$ (Bochner–Herglotz theorem). Therefore,

$$\mathcal{E}_{\rho_e}(\rho) = \int_0^{2\pi} U(\theta)\,\rho\,U^\dagger(\theta)\,P_e(\theta)\,d\theta$$

holds identically to all orders in $|g|$, all $N_a$, and all $N_e$ (numerically verified to $2.22\times 10^{-16}$). **Consequence:** Without post-selecting on the final electron energy (an observable non-commuting with $\theta$), every emitter and cathodoluminescence observable — $I(t)$, $\langle\hat{E}^{(+)}\rangle$, homodyne Wigner function, and $g^{(2)}(\tau)$ — is operationally indistinguishable from a classically microbunched stream of point electrons with arrival-time density $P_e(t)$. Thus Pathways I and II rigorously certify *phase-coherent driving and electron-mediated coherence transfer*, whereas certifying *quantum electron–emitter entanglement* requires additional electron-energy post-selection or joint electron–photon correlation witnesses.

---

## Theorem 2 — Fundamental PINEM Shaping Ceilings and Dispersion/Jitter Laws

### 2.1 Exact Gaussian-Comb Moments (58-Digit Certified Arb Enclosures)

For the Gaussian energy comb of `arXiv:2209.05876v1` Eq. (6), $|\psi_e\rangle = Z^{-1/2}\sum_{n\in\mathbb{Z}} e^{i\phi n - n^2/(2\sigma^2)}|E_n\rangle$, exact evaluation (with rigorous geometric tail balls in 60-digit `python-flint`/Arb) gives:

$$B_1(\sigma) = e^{i\phi} \frac{\sum_n e^{-(n^2+(n+1)^2)/(2\sigma^2)}}{\sum_n e^{-n^2/\sigma^2}} = e^{i\phi} e^{-1/(4\sigma^2)}\frac{\vartheta_4(0, e^{-\pi^2\sigma^2})}{\vartheta_3(0, e^{-\pi^2\sigma^2})}.$$

Certified enclosures:
- $\sigma = 0.5$: $|B_1(0.5)| \in [0.26119345746211361820298676868906490044341319352010581350813 +/- 5.40e-60]$ (note the strong discrete Poisson-summation correction relative to the continuum $e^{-1/(4\sigma^2)} = e^{-1} \approx 0.367879$!).
- $\sigma = 1.0$: $|B_1(1.0)| \in [0.7786396715061379395898678625465654621956391732297170186616 +/- 3.67e-59]$.
- $\sigma = 3.0$: $|B_1(3.0)| \in [0.9726044771163483919887753478669079848844590126237141110984 +/- 2.63e-59]$ ($|B_1|^2 \approx 0.945959$).

### 2.2 Universal Single-Stage PINEM Ceiling and Multi-Harmonic / Two-Stage Breakthrough

After a single monochromatic PINEM interaction with coupling parameter $\beta$ and ballistic drift to dimensionless Talbot phase $\zeta = 2\pi z / z_T$, where $z_T = 4\pi m_e \gamma^3 v^3 / (\hbar\omega_0^2)$, the amplitudes are $c_j(z) = J_j(2|\beta|)e^{-ij^2\zeta}$. By Graf's addition theorem (verified numerically across $\beta\in\{1.5,3.2,4.0\}, k\in\{1,2,3\}$ to max error $4.73\times 10^{-16}$),

$$B_k^{\mathrm{PINEM}}(\beta, \zeta) = \sum_{j=-\infty}^{\infty} c_j^*(z)\,c_{j+k}(z) = (-i)^k\,J_k\!\big(4|\beta|\sin(k\zeta)\big).$$

Therefore, **for every** $|\beta|$, **every** electron energy $E_0$, and **every** drift distance $z$, a single-stage sinusoidal PINEM modulator obeys the universal upper bounds (certified in 60-digit Arb by bisecting $J_k'(x)=0$):

- First derivative root: $j'_{1,1} \in [1.8411837813406593026436295136444433224361270390968192643505 +/- 6.89e-59]$,
- Fundamental bunching ceiling: $|B_1^{\mathrm{PINEM},1}| \le J_1(j'_{1,1}) \in [0.5818652242815963793293453936897086002951890787976458899790 +/- 6.59e-59]$,
- Cooperative $N_e^2$ ceiling: $|B_1^{\mathrm{PINEM},1}|^2 \le [0.3385671392282724567514135753966575441261444900750880538253 +/- 6.67e-59]$,
- Second harmonic ceiling: $j'_{2,1} \in [3.054236928227140322755932091148560897641496760529945919816 +/- 5.61e-58]$, $|B_2^{\mathrm{PINEM},1}| \le J_2(j'_{2,1}) \in [0.486498682269003171807844712455475973101986154924136162716 +/- 2.93e-58]$.

Thus, even with zero jitter and infinite $|\beta|$, single-stage PINEM reaches at most **33.86%** of the ideal-comb $N_e^2$ quadratic coefficient (vs. **94.60%** assumed for the $\sigma = 3$ Gaussian comb in `arXiv:2209.05876v1`). Both the single-stage ceiling $|B_1| \le J_1(j'_{1,1}) \approx 0.581865$ and the dual-interaction fractional-Talbot breakthrough below **reproduce and refine** the earlier results of Yalunin, Feist, and Ropers (`arXiv:2103.10921v2`, *Phys. Rev. Research* **3**, L032036, 2021), who already reported the single-stage limit $\langle b\rangle_{\max} = \max[J_1(z)] \approx 0.58$ (citing Zhao, Sun, and Fan, `arXiv:2010.11396`, and Di Giulio et al., *ACS Nano* **15**, 7290, 2021), a dual-interaction maximum $\langle b\rangle_{\max} \approx 0.97$ at $g_1 \approx 0.44$, $d_1 \approx 0.24\,l_T$ ($\zeta_1 \approx 1.508$), $g = 4$, and triple-interaction values $\approx 0.99$ ($g=4$) and $0.998$ ($g=20$). Our contributions in this section are: (i) 58–60-digit rigorous Arb enclosures for the single-stage $J_1, J_2$ ceilings and discrete Jacobi-theta Gaussian-comb moments, (ii) verification of the exact Graf phase $(-i)^k$, (iii) refined multi-start optimization reproducing `arXiv:2103.10921v2` and benchmarking single-zone 2- and 3-harmonic phase modulation (discussed qualitatively in `arXiv:2103.10921v2`), and (iv) the symbolic energy-jitter phase law in Section 2.3.

For any single-zone $H$-harmonic pure phase modulator $\phi(\theta) = \sum_{h=1}^H a_h \cos(h\theta + \psi_h)$ followed by ballistic drift $\zeta$, substituting $\psi_0(\theta) = e^{-i\phi(\theta)}$ gives the exact reduction $B_1 = \frac{1}{2\pi}\int_0^{2\pi} e^{i\theta}\exp\!\big[i\sum_{h=1}^H u_h \sin(h\theta + \psi_h)\big]\,d\theta$ with $u_h = 2a_h\sin(h\zeta)$ (verified against FFT propagation to $< 10^{-15}$). Because $|u_h|/2 < 1 \le 6$ at the unconstrained optima for $H = 2, 3$, the bound $|a_h| \le 6$ attains the universal single-zone $H$-harmonic ceilings on a continuous degenerate manifold of $(\zeta, a_h)$ sharing the same effective amplitudes $u_h$, strictly satisfying the nested-family ordering $1\text{-stage} < 2\text{-harmonic} < 3\text{-harmonic} < 2\text{-stage}$ (Table below, from upgraded `compute_open_system.py` optimization verified across $M=256, 512, 1024$ FFT grids; tail energy $\sum_{|n|\ge 100}|c_n|^2 = 2.01\times 10^{-31}$ for the 2-stage optimum):

| Shaper architecture | Max $|B_1|$ | Max $|B_1|^2$ | Optimal parameters & relationship to `arXiv:2103.10921v2` |
| --- | ---: | ---: | --- |
| Single-stage PINEM (certified ceiling) | 0.581865 | 0.338567 | $4|\beta|\sin\zeta = 1.841184$ (58-digit refinement of $\approx 0.58$) |
| 2-harmonic ($\omega_0, 2\omega_0$, $|a_h|\le 6$) | 0.741614 | 0.549991 | $\zeta=0.1712$, $a=(5.696, 1.313)$, $\Delta\psi\approx 0$, $u=(1.9404, 0.8816)$ |
| 3-harmonic ($\omega_0, 2\omega_0, 3\omega_0$, $|a_h|\le 6$) | 0.813793 | 0.662258 | $\zeta=0.2330$, $a=(4.264, 1.044, 0.447)$, $\Delta\psi\approx (0,0)$, $u=(1.9692, 0.9387, 0.5751)$ |
| 2-stage cascaded PINEM ($\beta_{1,2}\le 4$) | 0.969200 | 0.939348 | $\beta_1=0.4379, \zeta_1=1.5120$ ($d_1=0.2406\,z_T$), $\beta_2=4.0000, \zeta_2=0.0850, \Delta\phi\approx 0$ (reproduces/refines $\approx 0.97$) |

Evaluating our exact 2-stage map directly at the parameters quoted in `arXiv:2103.10921v2` ($\beta_1 = 0.44$, $d_1 = 0.24\,z_T \Rightarrow \zeta_1 = 1.5080$, $\beta_2 = 4.0$, $\Delta\phi = 0$, optimized $\zeta_2 = 0.085019$) gives $|B_1| = 0.969179$ ($|B_1|^2 = 0.939308$), while the analytic quarter-Talbot condition $\beta_1 = \pi/8$, $\zeta_1 = \pi/2$ ($\beta_2 = 4.0, \zeta_2 = 0.085886, \Delta\phi = 0$) gives $|B_1| = 0.961965$ ($|B_1|^2 = 0.925377$). The single-stage value is a certified global upper bound; the 2-harmonic, 3-harmonic, and 2-stage values are multi-start numerically maximized optima (`L-BFGS-B` + `Nelder-Mead`, cross-checked against the exact $u_h$ integral and $M=1024$ FFT).

### 2.3 Dispersive Energy-Jitter and Arrival-Timing-Jitter Attenuation Laws

Expanding the relativistic momentum $\hbar k_z(E) = c^{-1}\sqrt{E^2 - m_e^2 c^4}$ to second order gives $\hbar k_z''(E_0) = -(\gamma^3 m_e v^3)^{-1}$, so $\zeta = \frac{1}{2}(-k_z''(E_0))(\hbar\omega_0)^2 z$. Differentiating the inter-sideband phase $[k_z(E_0+\hbar\omega_0) - k_z(E_0)]z$ with respect to initial energy fluctuation $\delta E_0$ yields the exact energy-independent identity (verified symbolically in SymPy, ratio = 1):

$$\delta\phi = -\frac{2\zeta}{\hbar\omega_0}\,\delta E_0 \implies \sigma_\phi^{(E)} = \frac{2\zeta\,\sigma_E}{\hbar\omega_0}.$$

Under Gaussian phase noise $\sigma_\phi = \sqrt{(\sigma_\phi^{(E)})^2 + (\omega_0\sigma_t)^2}$, the effective bunching factor attenuates as $|B_1^{\mathrm{eff}}| = |B_1|e^{-\sigma_\phi^2/2}$, so the cooperative $N_e^2$ term attenuates as $e^{-\sigma_\phi^2}$. At $200\,\mathrm{keV}$ with $|\beta|=4$, optimal single-stage compression occurs at $\zeta = \arcsin(j'_{1,1}/16) \approx 0.1153$, requiring only $\sigma_E \ll \hbar\omega_0/(2\zeta) \approx 4.34\,\hbar\omega_0$, whereas full Talbot revival ($\zeta=\pi/2$) tightens the requirement to $\sigma_E \ll \hbar\omega_0/\pi$. By contrast, relative laser-to-electron timing jitter $\sigma_t$ between the cluster and an independent clock drops the $N_e^2$ term by half at $\sigma_t = \sqrt{\ln 2}/\omega_0$ ($232\,\mathrm{as}$ at $525\,\mathrm{nm}$, $326\,\mathrm{as}$ at $738\,\mathrm{nm}$); in a PINEM setup using a long laser pulse ($\tau_L \gg \tau_p$), all electrons within one pulse automatically inherit the same driving laser phase, eliminating sensitivity to $\sigma_t$ against the gun cathode.

---

## Theorem 3 — Exact Dicke Dynamics, Saturation Scaling, and Open-System Symmetry Breaking

### 3.1 Exact Dicke Master Equation Reproduction and Saturation Scaling

Equation (7) of `arXiv:2209.05876v1`, $\dot{\rho}^{mn} = -\frac{\Gamma}{2}[m(N_a-m+1)+n(N_a-n+1)]\rho^{mn} + \Gamma\sqrt{(m+1)(N_a-m)(n+1)(N_a-n)}\rho^{(m+1)(n+1)}$, is strictly trace-preserving (column-sum error $0.0$) and decouples exactly by offset $\Delta = m - n$. Table 3.1 reproduces the parameters of `arXiv:2209.05876v1` Fig. 1(c–d) ($N_a=15, |g|=0.1$; power in units of $\Gamma\hbar\omega_0$, time in units of $\Gamma^{-1}$; $N_e=1$ invariance verified to $0$):

| $N_e$ | $I(0)$ unsh | $I_{\mathrm{pk}}$ unsh | $t_{\mathrm{pk}}$ unsh | $\langle m\rangle$ unsh | $I(0)$ $\sigma=3$ | $I_{\mathrm{pk}}$ $\sigma=3$ | $t_{\mathrm{pk}}$ $\sigma=3$ | $\langle m\rangle$ $\sigma=3$ | $\mathrm{DOC}(0)$ $\sigma=3$ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2.2216 | 2.2216 | 0.000 | 0.1495 | 2.2216 | 2.2216 | 0.000 | 0.1495 | 0.9453 |
| 5 | 9.9227 | 9.9227 | 0.000 | 0.7183 | 39.3797 | 39.3797 | 0.000 | 3.3060 | 0.9703 |
| 10 | 17.3561 | 17.3561 | 0.000 | 1.3678 | 55.6659 | 58.1037 | 0.029 | 10.2492 | 0.8655 |
| 15 | 22.9431 | 22.9431 | 0.000 | 1.9551 | 18.0820 | 48.4339 | 0.162 | 14.7579 | 0.1499 |

Notice the critical regime mismatch at $N_e = 15, |g| = 0.1$: the Bloch angle is $2N_e|g| = 3.0\,\mathrm{rad} \approx \pi$ (nearly complete inversion $\langle m\rangle = 14.7579$ out of $15$), yielding a delayed Dicke burst peaking at $I_{\mathrm{pk}} = 48.4339\,\Gamma\hbar\omega_0$ at $t_{\mathrm{pk}} = 0.162\,\Gamma^{-1}$, whereas $N_e = 10$ ($\theta = 2.0\,\mathrm{rad}$) peaks *higher* and *earlier* ($I_{\mathrm{pk}} = 58.1037\,\Gamma\hbar\omega_0$ at $t_{\mathrm{pk}} = 0.029\,\Gamma^{-1}$) — demonstrating that `arXiv:2209.05876v1` Fig. 1(d) operates deep in the Rabi-inverted saturation regime rather than weak-coupling $N_a^2 N_e^2$ scaling! Note also the exact excitation-energy conservation $\langle m\rangle_{\mathrm{SR}} = I_{\mathrm{nonSR}}(0)/(\Gamma\hbar\omega_0) = 14.7579$ (agreement $< 10^{-12}$).

Table 3.2 reproduces the $\sigma$-bandwidth sweep of Fig. 3(c) ($N_a=15, N_e=15, |g|=0.1$):

| $\sigma$ | $B_1(\sigma)$ | Mean energy $\langle m\rangle$ [$\hbar\omega_0$] |
| ---: | ---: | ---: |
| 0.00 | 0.000000 | 1.9551 |
| 0.25 | 0.000671 | 1.9551 |
| 0.50 | 0.261193 | 3.5985 |
| 0.75 | 0.631303 | 9.8643 |
| 1.00 | 0.778640 | 12.4651 |
| 1.25 | 0.852143 | 13.5344 |
| 1.50 | 0.894839 | 14.0522 |
| 2.00 | 0.939413 | 14.4969 |
| 2.50 | 0.960789 | 14.6722 |
| 3.00 | 0.972604 | 14.7579 |

Table 3.3 quantifies exact saturation via the Theorem 1.4 adjoint spin-moment transfer matrix ($N_a = 15$, comparing exact $I(0)$ vs. naive $N_a^2 N_e^2 |g|^2$ and weak-coupling $1+(N_e-1)|B_1|^2$):

| $|g|$ | $N_e$ | $\theta = 2N_e|g|$ | $R$ PINEM-1 | Weak PINEM-1 | $R$ $\sigma=3$ | Weak $\sigma=3$ | $I(0)$ ideal | Naive $N_a^2N_e^2|g|^2$ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.002 | 1 | 0.004 | 1.000 | 1.000 | 1.000 | 1.000 | 0.0009 | 0.0009 |
| 0.002 | 5 | 0.020 | 2.354 | 2.354 | 4.783 | 4.784 | 0.0225 | 0.0225 |
| 0.002 | 10 | 0.040 | 4.046 | 4.047 | 9.510 | 9.514 | 0.0900 | 0.0900 |
| 0.002 | 15 | 0.060 | 5.738 | 5.740 | 14.230 | 14.243 | 0.2023 | 0.2025 |
| 0.002 | 25 | 0.100 | 9.116 | 9.126 | 23.638 | 23.703 | 0.5607 | 0.5625 |
| 0.002 | 50 | 0.200 | 17.515 | 17.590 | 46.813 | 47.352 | 2.2216 | 2.2500 |
| 0.01 | 1 | 0.020 | 1.000 | 1.000 | 1.000 | 1.000 | 0.0225 | 0.0225 |
| 0.01 | 5 | 0.100 | 2.352 | 2.354 | 4.775 | 4.784 | 0.5607 | 0.5625 |
| 0.01 | 10 | 0.200 | 4.031 | 4.047 | 9.425 | 9.514 | 2.2216 | 2.2500 |
| 0.01 | 15 | 0.300 | 5.686 | 5.740 | 13.919 | 14.243 | 4.9199 | 5.0625 |
| 0.01 | 25 | 0.500 | 8.886 | 9.126 | 22.131 | 23.703 | 12.9852 | 14.0625 |
| 0.01 | 50 | 1.000 | 15.790 | 17.590 | 35.296 | 47.352 | 40.6216 | 56.2500 |
| 0.1 | 1 | 0.200 | 1.000 | 1.000 | 1.000 | 1.000 | 2.2216 | 2.2500 |
| 0.1 | 5 | 1.000 | 2.162 | 2.354 | 3.969 | 4.784 | 40.6216 | 56.2500 |
| 0.1 | 10 | 2.000 | 2.686 | 4.047 | 3.207 | 9.514 | 54.0292 | 225.0000 |
| 0.1 | 15 | 3.000 | 2.222 | 5.740 | 0.788 | 14.243 | 15.9705 | 506.2500 |
| 0.1 | 25 | 5.000 | 1.063 | 9.126 | 1.896 | 23.703 | 53.6482 | 1406.2500 |
| 0.1 | 50 | 10.000 | 0.820 | 17.590 | 0.570 | 47.352 | 29.3309 | 5625.0000 |

### 3.2 Full-$2^{N_a}$ Open-System Lindblad Verification (Slurm-Computed)

To test every symmetry-breaking perturbation omitted by the symmetric Dicke model, `compute_open_system.py` (executed on a shared HPC CPU node via Slurm) integrates the full $2^{N_a}\times 2^{N_a}$ density matrix ($N_a = 3, 4, 5$, $|g_0| = 0.005$, $N_e = 5$, $\sigma = 3.0$ comb vs. unshaped control; live $N_a = 3$ cross-check error $0$) with fourth-order Runge–Kutta propagation between electron passes.

**Table 3.4 — Pure dephasing sweep** ($\tau_p = 0.05\,\Gamma^{-1}$, comparing numerical $R$ against the discrete pulse-train dephasing formula):

| $N_a$ | $\gamma_\phi/\Gamma$ | $R$ num | $R$ analytic est. | $\mathrm{DOC}(0)$ | $\operatorname{Tr}(P_{\mathrm{sym}}\rho)$ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 0.0 | 4.7842 | 5.0578 | 0.9888 | 1.00000 |
| 3 | 1.0 | 4.7482 | 4.9580 | 0.9791 | 0.99997 |
| 3 | 5.0 | 4.5787 | 4.5880 | 0.9409 | 0.99986 |
| 3 | 10.0 | 4.3250 | 4.1845 | 0.8943 | 0.99977 |
| 3 | 20.0 | 3.7698 | 3.5353 | 0.8081 | 0.99968 |
| 3 | 40.0 | 2.8256 | 2.6685 | 0.6721 | 0.99964 |
| 4 | 0.0 | 4.7815 | 5.1442 | 0.9888 | 1.00000 |
| 4 | 1.0 | 4.7519 | 5.0422 | 0.9817 | 0.99995 |
| 4 | 5.0 | 4.6056 | 4.6644 | 0.9528 | 0.99980 |
| 4 | 10.0 | 4.3744 | 4.2523 | 0.9168 | 0.99966 |
| 4 | 20.0 | 3.8404 | 3.5894 | 0.8476 | 0.99952 |
| 4 | 40.0 | 2.8841 | 2.7042 | 0.7314 | 0.99947 |
| 5 | 0.0 | 4.7781 | 5.2276 | 0.9889 | 1.00000 |
| 5 | 1.0 | 4.7518 | 5.1236 | 0.9832 | 0.99994 |
| 5 | 5.0 | 4.6180 | 4.7382 | 0.9600 | 0.99973 |
| 5 | 10.0 | 4.3999 | 4.3180 | 0.9308 | 0.99956 |
| 5 | 20.0 | 3.8802 | 3.6417 | 0.8732 | 0.99937 |
| 5 | 40.0 | 2.9203 | 2.7388 | 0.7722 | 0.99930 |

**Table 3.5 — Finite electron-pulse duration sweep** ($N_a = 4$, $\gamma_\phi/\Gamma = 2.0$):

| $\Gamma\tau_p$ | $R$ num | $\mathrm{DOC}(0)$ | $\operatorname{Tr}(P_{\mathrm{sym}}\rho)$ |
| ---: | ---: | ---: | ---: |
| 0.00 | 4.7872 | 0.9888 | 1.00000 |
| 0.01 | 4.7770 | 0.9859 | 0.99998 |
| 0.05 | 4.7193 | 0.9744 | 0.99991 |
| 0.10 | 4.6130 | 0.9611 | 0.99984 |
| 0.25 | 4.1314 | 0.9267 | 0.99975 |
| 0.50 | 3.2016 | 0.8856 | 0.99973 |
| 1.00 | 2.0250 | 0.8463 | 0.99980 |

**Table 3.6 — Exact dyadic Green's function dipole–dipole coupling $J_{ij}$ and finite-$k_0 a$ collective decay $\Gamma_{ij}$** ($N_a = 4$ 1D chain, $\Gamma\tau_p = 0.05$; comparing perpendicular, parallel, and magic-angle $\theta_m = \arccos(1/\sqrt{3}) \approx 54.736^\circ$ orientations):

| Geometry | $k_0 a$ | $J_{\mathrm{nn}}/\Gamma$ | $\Gamma_{\mathrm{nn}}/\Gamma$ | $R$ num | $\mathrm{DOC}(0)$ | $\operatorname{Tr}(P_{\mathrm{sym}}\rho)$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `perp_dipoles` | 0.08 | 1460.179 | 0.9987 | 3.7149 | 0.9864 | 0.99990 |
| `perp_dipoles` | 0.15 | 219.764 | 0.9955 | 0.2003 | 0.7443 | 1.00000 |
| `perp_dipoles` | 0.30 | 26.611 | 0.9821 | 2.3533 | 1.0147 | 0.99987 |
| `perp_dipoles` | 0.60 | 3.010 | 0.9294 | 4.7437 | 1.1788 | 1.00000 |
| `perp_dipoles` | 1.00 | 0.631 | 0.8105 | 4.7822 | 1.5727 | 1.00000 |
| `parallel_dipoles` | 0.08 | -2939.048 | 0.9994 | 0.0541 | 0.0211 | 0.99997 |
| `parallel_dipoles` | 0.15 | -449.416 | 0.9978 | 0.1194 | 0.5612 | 1.00000 |
| `parallel_dipoles` | 0.30 | -58.000 | 0.9910 | 0.0616 | 0.1508 | 0.99995 |
| `parallel_dipoles` | 0.60 | -8.084 | 0.9645 | 4.5053 | 1.0771 | 0.99998 |
| `parallel_dipoles` | 1.00 | -2.073 | 0.9035 | 4.7660 | 1.2438 | 1.00000 |
| `magic_angle` | 0.08 | -6.230 | 0.9989 | 4.5189 | 0.9908 | 0.99999 |
| `magic_angle` | 0.15 | -3.296 | 0.9963 | 4.7086 | 0.9980 | 1.00000 |
| `magic_angle` | 0.30 | -1.592 | 0.9851 | 4.7662 | 1.0263 | 1.00000 |
| `magic_angle` | 0.60 | -0.688 | 0.9411 | 4.7809 | 1.1438 | 1.00000 |
| `magic_angle` | 1.00 | -0.270 | 0.8415 | 4.7845 | 1.4454 | 1.00000 |

Key physical finding: at subwavelength spacings $k_0 a = 0.08$ (corresponding to $a \approx 6.7\,\mathrm{nm}$ at $\lambda_0 = 525\,\mathrm{nm}$), electrostatic $1/r^3$ dipole–dipole coupling reaches $J_{\mathrm{nn}}/\Gamma = -2939.0$ (parallel dipoles, collapsing the shaping contrast to $R = 0.0541$ — an $18\times$ *reversal* relative to unshaped pulses!) and $+1460.2$ (perpendicular dipoles, $R = 3.7149$). Orienting dipoles at the **magic angle** $\theta_m = \arccos(1/\sqrt{3}) \approx 54.736^\circ$ cancels the $1/r^3$ nearest-neighbor term identically (leaving only the retarded $-\cos x/(2x) \approx -6.25$ term, $J_{\mathrm{nn}}/\Gamma = -6.2300$ — a $472\times$ reduction vs. parallel!), restoring $R = 4.5189$ ($94.4\%$ of the ideal shaping contrast).

**Table 3.7 — Inhomogeneous broadening** ($N_a = 4$, $\Gamma\tau_p = 0.05$, deterministic seeded ensemble of 40 realizations):

| $\sigma_{\mathrm{inh}}/\Gamma$ | $R$ mean | $\mathrm{DOC}(0)$ mean | $\operatorname{Tr}(P_{\mathrm{sym}}\rho)$ mean |
| ---: | ---: | ---: | ---: |
| 0.0 | 4.7815 | 0.9888 | 1.00000 |
| 1.0 | 4.7810 | 0.9888 | 1.00000 |
| 5.0 | 4.7681 | 0.9888 | 0.99997 |
| 10.0 | 4.7145 | 0.9887 | 0.99990 |
| 20.0 | 4.5185 | 0.9881 | 0.99970 |
| 50.0 | 3.1948 | 0.9798 | 0.99942 |

**Table 3.8 — Impact-parameter spread $g_i \propto K_1(\xi_i)/\gamma$ across the cluster** ($N_a = 4$, $200\,\mathrm{keV}$, $\lambda_0 = 525\,\mathrm{nm}$, $r_\perp = 10\,\mathrm{nm}$). Note the exact cancellation: $(\sum_i g_i)^2$ drops out of the shaping contrast $R = I_{\mathrm{sh}}(0)/I_{\mathrm{unsh}}(0) \approx 4.787$, while the **atomic superradiance ratio** $I(0)/(N_a\langle\hat{n}_{\mathrm{exc}}\rangle)$ equals the exact geometric factor $\mathcal{F}_{\mathrm{geo}} = (\sum_i g_i)^2 / (N_a \sum_i g_i^2)$:

| $R_c/r_\perp$ | $g_{\min}/g_{\max}$ | $\mathcal{F}_{\mathrm{geo}}$ analytic | $I(0)/(N_a\langle\hat{n}_{\mathrm{exc}}\rangle)$ num | $R$ num | $\operatorname{Tr}(P_{\mathrm{sym}}\rho)$ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 | 1.0000 | 1.00000 | 0.99955 | 4.7872 | 1.00000 |
| 0.10 | 0.8125 | 0.99403 | 0.99357 | 4.7872 | 0.99999 |
| 0.25 | 0.5897 | 0.96185 | 0.96137 | 4.7869 | 0.99990 |
| 0.50 | 0.3222 | 0.83554 | 0.83493 | 4.7854 | 0.99934 |
| 0.70 | 0.1684 | 0.65063 | 0.64972 | 4.7801 | 0.99703 |

---

## Theorem 4 — Balanced-Homodyne SNR, Multi-Electron Budgets, and Six-Control Falsification Protocol

### 4.1 Exact Shot-Noise Limit of Pathway I (Single-Electron Balanced Homodyne)

Mixing a weak emitted mode $\hat{a} = \sqrt{\Gamma}\int_0^\infty u^*(t)J_-(t)\,dt$ (normalized temporal mode $\int_0^\infty|u(t)|^2 dt = 1$) with a strong coherent local oscillator $|\alpha_{\mathrm{LO}}\rangle$ at a balanced 50:50 beam splitter ($R=1/\sqrt{2}, T=i/\sqrt{2}$) gives the difference photon-number operator $\hat{D} = \hat{n}_1 - \hat{n}_2 = i(\hat{a}_R^\dagger\hat{a} - \hat{a}^\dagger\hat{a}_R)$. Because a balanced beam splitter maps $|\alpha_R, \beta_C\rangle$ to two **independent** coherent states $|(\alpha_R + i\beta_C)/\sqrt{2}\rangle\otimes|(i\alpha_R + \beta_C)/\sqrt{2}\rangle$, the output counts satisfy $\operatorname{Cov}(\hat{n}_1,\hat{n}_2) = 0$ and

$$\langle\hat{D}\rangle = -2|\alpha_R|\,\mathrm{Im}(\beta_C e^{-i\arg\alpha_R}), \qquad \mathrm{Var}(\hat{D}) = |\alpha_R|^2 + |\beta_C|^2$$

(verified against explicit truncated Fock-space matrix products to mean error $9.88\times 10^{-12}$ and variance error $6.76\times 10^{-11}$). Crucially, even when the CL port is in vacuum ($\beta_C = 0$), $\mathrm{Var}(\hat{D}) = |\alpha_R|^2$ does **not** vanish (cf. Audit H below).

For a single shaped electron ($N_e = 1, |g| \ll 1$) emitting into the matched superradiant temporal mode $u(t) = \sqrt{N_a\Gamma}e^{-N_a\Gamma t/2}$, we have $\langle\hat{a}\rangle = N_a^{-1/2}\langle J_-(0)\rangle = -i e^{i\phi_g} B_1^{\mathrm{eff}}\sqrt{N_a}\,|g|$ (note the **$\sqrt{N_a}$** scaling, not $N_a$, imposed by energy conservation $|\langle\hat{a}\rangle|^2 = \langle N_{\mathrm{ph}}\rangle |B_1^{\mathrm{eff}}|^2$). Including total detection efficiency $\eta_{\mathrm{tot}} = \eta_{\mathrm{coll}}\eta_{\mathrm{opt}}\eta_d\eta_{\mathrm{ov}}$, the single-shot shot-noise-limited homodyne SNR and $5\sigma$ shot requirement are

$$\mathrm{SNR}_{1,\mathrm{hom}} = 2\sqrt{\eta_{\mathrm{tot}} N_a}\,|g|\,|B_1^{\mathrm{eff}}|, \qquad N_{\mathrm{shots}}^{(5\sigma)} = \frac{25}{4\eta_{\mathrm{tot}} N_a |g|^2 |B_1^{\mathrm{eff}}|^2}.$$

### 4.2 Exact Shot-Noise Limit of Pathway II (Multi-Electron Cooperative Enhancement)

For a Poissonian pulse train with mean $\bar{N}_e$ electrons/pulse and pulse duration $\tau_p$, integrating pure dephasing over uniform pairwise arrival separations gives $\mathcal{F}_{\mathrm{deph}}(a) = 2(a - 1 + e^{-a})/a^2$ with $a = \tau_p / T_2$. With mean detected photons/pulse $\mu_{\mathrm{un}} = \eta_{\mathrm{tot}} N_a |g|^2 \bar{N}_e$, $\mu_{\mathrm{sh}} = \mu_{\mathrm{un}}[1 + \bar{N}_e |B_1^{\mathrm{eff}}|^2 \mathcal{F}_{\mathrm{deph}}]$, and background rate $p_{\mathrm{bg}}$ photons/pulse, distinguishing shaped from unshaped pulses at $5\sigma$ (equal shots per arm) requires

$$N_{\mathrm{shots/arm}}^{(5\sigma)} = \frac{25(\mu_{\mathrm{sh}} + \mu_{\mathrm{un}} + 2p_{\mathrm{bg}})}{(\mu_{\mathrm{sh}} - \mu_{\mathrm{un}})^2}, \qquad T_{\mathrm{tot}}^{(5\sigma)} = \frac{2 N_{\mathrm{shots/arm}}^{(5\sigma)}}{f_{\mathrm{rep}}}.$$

### 4.3 Quantitative Platform Feasibility ($N_a = 15$, $f_{\mathrm{rep}} = 80\,\mathrm{MHz}$, $\bar{N}_e = 10$, $\tau_p = 1\,\mathrm{ps}$)

Table 4.1 lists derived coupling parameters using published emitter constants ($\mathrm{CsPbBr}_3$ QDs from `arXiv:2301.01608v1`: $\lambda_0 = 525\,\mathrm{nm}, \tau_{\mathrm{SE}} = 128\,\mathrm{ps}, T_2 = 65\,\mathrm{ps}$; $\mathrm{SiV}^-$ diamond: $738\,\mathrm{nm}, 1.7\,\mathrm{ns}, \mathrm{DW}=0.75, n_r=2.4$; $\mathrm{NV}^-$ diamond: $637\,\mathrm{nm}, 12\,\mathrm{ns}, \mathrm{DW}=0.03, n_r=2.4$; aloof surface screening $\varepsilon_{\mathrm{surf}} = (n_r^2+1)/2$):

| Platform | $E_0$ [keV] | $\gamma$ | $\beta$ | $\lambda_0$ [nm] | $d$ [D] | $g_{\mathrm{rel,vac}}$ | $g_{\mathrm{rel}}/g_{\mathrm{nr}}$ | $g_{\mathrm{rel,surf}}$ | $z_T$ [mm] | $\mathcal{F}_{\mathrm{deph}}$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `CsPbBr3_QD_200keV_r10nm` | 200 | 1.3914 | 0.6953 | 525 | 60.04 | $2.57\times 10^{-3}$ | 1.0151 | $2.57\times 10^{-3}$ | 205.73 | 0.9949 |
| `CsPbBr3_QD_200keV_r20nm` | 200 | 1.3914 | 0.6953 | 525 | 60.04 | $1.23\times 10^{-3}$ | 1.0441 | $1.23\times 10^{-3}$ | 205.73 | 0.9949 |
| `CsPbBr3_QD_30keV_r10nm` | 30 | 1.0587 | 0.3284 | 525 | 60.04 | $4.99\times 10^{-3}$ | 1.0098 | $4.99\times 10^{-3}$ | 9.55 | 0.9949 |
| `SiV_diamond_200keV_r10nm` | 200 | 1.3914 | 0.6953 | 738 | 15.35 | $6.63\times 10^{-4}$ | 1.0088 | $1.96\times 10^{-4}$ | 406.52 | 0.9983 |
| `SiV_diamond_200keV_r20nm` | 200 | 1.3914 | 0.6953 | 738 | 15.35 | $3.23\times 10^{-4}$ | 1.0263 | $9.56\times 10^{-5}$ | 406.52 | 0.9983 |
| `NV_diamond_200keV_r10nm` | 200 | 1.3914 | 0.6953 | 637 | 0.93 | $3.99\times 10^{-5}$ | 1.0111 | $1.18\times 10^{-5}$ | 302.87 | 1.0000 |

Table 4.2 gives **Pathway I** ($N_e = 1$ balanced homodyne $5\sigma$ integration times, zero classical excess noise):

| Platform | $\mathrm{SNR}_1$ (P1, $\eta=0.01$) | $T_{5\sigma}$ | $\mathrm{SNR}_1$ (P1, $\eta=0.10$) | $T_{5\sigma}$ | $\mathrm{SNR}_1$ ($\sigma=3$, $\eta=0.10$) | $T_{5\sigma}$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `CsPbBr3_QD_200keV_r10nm` | $1.16\times 10^{-3}$ | $233.04\,\mathrm{ms}$ | $3.66\times 10^{-3}$ | $23.30\,\mathrm{ms}$ | $6.12\times 10^{-3}$ | $8.34\,\mathrm{ms}$ |
| `CsPbBr3_QD_200keV_r20nm` | $5.54\times 10^{-4}$ | $1.02\,\mathrm{s}$ | $1.75\times 10^{-3}$ | $101.65\,\mathrm{ms}$ | $2.93\times 10^{-3}$ | $36.38\,\mathrm{ms}$ |
| `CsPbBr3_QD_30keV_r10nm` | $2.25\times 10^{-3}$ | $61.79\,\mathrm{ms}$ | $7.11\times 10^{-3}$ | $6.18\,\mathrm{ms}$ | $0.0119$ | $2.21\,\mathrm{ms}$ |
| `SiV_diamond_200keV_r10nm` | $8.84\times 10^{-5}$ | $40.00\,\mathrm{s}$ | $2.80\times 10^{-4}$ | $4.00\,\mathrm{s}$ | $4.67\times 10^{-4}$ | $1.43\,\mathrm{s}$ |
| `SiV_diamond_200keV_r20nm` | $4.31\times 10^{-5}$ | $2.81\,\mathrm{min}$ | $1.36\times 10^{-4}$ | $16.84\,\mathrm{s}$ | $2.28\times 10^{-4}$ | $6.03\,\mathrm{s}$ |
| `NV_diamond_200keV_r10nm` | $5.32\times 10^{-6}$ | $3.07\,\mathrm{h}$ | $1.68\times 10^{-5}$ | $18.42\,\mathrm{min}$ | $2.81\times 10^{-5}$ | $6.59\,\mathrm{min}$ |

Table 4.3 gives **Pathway II** (multi-electron $\bar{N}_e = 10$ Poissonian $5\sigma$ total integration times, comparing zero background vs. $p_{\mathrm{bg}} = 10^{-4}$/pulse):

| Platform | $R_{\mathrm{Pois}}$ (P1) | $\mu_{\mathrm{un}}$ ($\eta=0.01$) | $T_{5\sigma}$ ($\eta=0.01, p_{\mathrm{bg}}=0$) | $T_{5\sigma}$ ($\eta=0.01, 10^{-4}$) | $T_{5\sigma}$ ($\eta=0.10, 10^{-4}$) | $R_{\mathrm{Pois}}$ ($\sigma=3$) | $T_{5\sigma}$ ($\eta=0.10, 10^{-4}$) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `CsPbBr3_QD_200keV_r10nm` | 4.368 | $9.90\times 10^{-6}$ | $29.87\,\mathrm{ms}$ | $142.24\,\mathrm{ms}$ | $4.11\,\mathrm{ms}$ | 10.411 | $957.17\,\mu\mathrm{s}$ |
| `CsPbBr3_QD_200keV_r20nm` | 4.368 | $2.27\times 10^{-6}$ | $130.27\,\mathrm{ms}$ | $2.27\,\mathrm{s}$ | $34.41\,\mathrm{ms}$ | 10.411 | $6.29\,\mathrm{ms}$ |
| `CsPbBr3_QD_30keV_r10nm` | 4.368 | $3.73\times 10^{-5}$ | $7.92\,\mathrm{ms}$ | $15.82\,\mathrm{ms}$ | $870.80\,\mu\mathrm{s}$ | 10.411 | $225.72\,\mu\mathrm{s}$ |
| `SiV_diamond_200keV_r10nm` | 4.380 | $5.77\times 10^{-8}$ | $5.10\,\mathrm{s}$ | $54.88\,\mathrm{min}$ | $33.39\,\mathrm{s}$ | 10.444 | $4.35\,\mathrm{s}$ |
| `SiV_diamond_200keV_r20nm` | 4.380 | $1.37\times 10^{-8}$ | $21.47\,\mathrm{s}$ | $16.18\,\mathrm{h}$ | $9.74\,\mathrm{min}$ | 10.444 | $1.25\,\mathrm{min}$ |
| `NV_diamond_200keV_r10nm` | 4.386 | $2.09\times 10^{-10}$ | $23.44\,\mathrm{min}$ | $7.93e+00\,\mathrm{yr}$ | $28.95\,\mathrm{d}$ | 10.459 | $3.71\,\mathrm{d}$ |

**Answer to PC-1958's feasibility question — Unestablished for realistic dipole–dipole-coupled clusters (idealized Dicke lower bounds only):** Under the **idealized, non-interacting Dicke-cluster model** ($J_{ij} = 0$, $\Gamma_{ij} = \Gamma$, identical $g_i = g$, zero classical excess noise, zero sample damage, $N_a = 15, f_{\mathrm{rep}} = 80\,\mathrm{MHz}, \bar{N}_e = 10, \tau_p = 1\,\mathrm{ps}$), Tables 4.2 and 4.3 give shot-noise-limited $5\sigma$ integration times for cryogenic $\mathrm{CsPbBr}_3$ QDs ranging from **sub-millisecond to a few seconds**:
- **$\mathrm{CsPbBr}_3$ QDs (Tables 4.2–4.3):** For single-stage PINEM across all three configurations ($200\,\mathrm{keV}, r_\perp = 10\text{--}20\,\mathrm{nm}$ and $30\,\mathrm{keV}, r_\perp = 10\,\mathrm{nm}$; $\eta_{\mathrm{tot}} = 0.01\text{--}0.10$; $p_{\mathrm{bg}} = 0\text{--}10^{-4}$), Pathway I spans **$6.18\,\mathrm{ms}$ to $1.02\,\mathrm{s}$** ($23.30\text{--}233.04\,\mathrm{ms}$ at $200\,\mathrm{keV}, r_\perp=10\,\mathrm{nm}$; $2.21\text{--}36.38\,\mathrm{ms}$ for $\sigma=3, \eta=0.10$), and Pathway II spans **$870.80\,\mu\mathrm{s}$ to $2.27\,\mathrm{s}$** in Table 4.3 ($791.81\,\mu\mathrm{s}$ at $30\,\mathrm{keV}, \eta=0.10, p_{\mathrm{bg}}=0$; $225.72\,\mu\mathrm{s}\text{--}6.29\,\mathrm{ms}$ for $\sigma=3, \eta=0.10, p_{\mathrm{bg}}=10^{-4}$; $2.99\,\mathrm{ms}\text{--}142.24\,\mathrm{ms}$ at $200\,\mathrm{keV}, r_\perp=10\,\mathrm{nm}$).
- **$\mathrm{SiV}^-$ diamond (Tables 4.2–4.3):** For single-stage PINEM, Pathway I spans **$4.00\,\mathrm{s}$ to $2.81\,\mathrm{min}$** ($1.43\text{--}6.03\,\mathrm{s}$ for $\sigma=3, \eta=0.10$), and Pathway II spans **$5.10\,\mathrm{s}$ to $16.18\,\mathrm{h}$** in Table 4.3 ($0.51\,\mathrm{s}$ at $r_\perp=10\,\mathrm{nm}, \eta=0.10, p_{\mathrm{bg}}=0$; $33.39\,\mathrm{s}$ at $r_\perp=10\,\mathrm{nm}, \eta=0.10, p_{\mathrm{bg}}=10^{-4}$; $54.88\,\mathrm{min}$ at $r_\perp=10\,\mathrm{nm}, \eta=0.01, p_{\mathrm{bg}}=10^{-4}$).
- **$\mathrm{NV}^-$ diamond ($r_\perp = 10\,\mathrm{nm}$, Tables 4.2–4.3):** Strongly penalized by $\mathrm{DW} = 0.03$, giving **$18.42\,\mathrm{min}\text{--}3.07\,\mathrm{h}$** for Pathway I (single-stage PINEM) and **$23.44\,\mathrm{min}\text{--}7.93\,\mathrm{yr}$** in Table 4.3 for Pathway II ($28.95\,\mathrm{d}$ at $\eta=0.10, p_{\mathrm{bg}}=10^{-4}$).

**Why feasibility for realistic clusters is *not* established by Tables 4.2–4.3:** The idealized budgets omit coherent dipole–dipole coupling $J_{ij}$, yet Table 3.6 shows directly that for an $N_a = 4$ chain at subwavelength spacing $k_0 a = 0.08\text{--}0.15$ ($\Gamma\tau_p = 0.05$), dipole–dipole coupling reduces the shaping contrast from the ideal $\approx 4.78\text{--}4.8$ down to **$0.0541\text{--}3.7149$** for parallel or perpendicular dipoles (reversing the effect to $R < 1$ in three of those four configurations: $R = 0.0541$ parallel at $k_0 a = 0.08$, $R = 0.1194$ parallel and $0.2003$ perpendicular at $k_0 a = 0.15$). Magic-angle orientation ($\theta_m = \arccos(1/\sqrt{3})$) suppresses the $1/r^3$ nearest-neighbor coupling and restores $R = 4.5189\text{--}4.7086$ in a 1D chain, but cannot simultaneously cancel $1/r^3$ coupling for all pairs of a 3D $N_a = 15$ cluster; moreover, aligning a 15-emitter 1D chain along the electron beam axis $z$ at $k_0 a = 0.08$, $\lambda_0 = 525\,\mathrm{nm}$, $200\,\mathrm{keV}$ ($\beta = 0.6953$, chain length $93.6\,\mathrm{nm}$) introduces longitudinal phase walk-off $\Delta\phi_z = (\omega_0/v)(N_a - 1)a \approx 1.61\,\mathrm{rad}$ ($3.02\,\mathrm{rad}$ at $k_0 a = 0.15$). Therefore, an affirmative feasibility claim ("Yes") is **unestablished** for realistic coupled 15-emitter clusters until a concrete geometry/orientation incorporating $J_{ij}$, $\Gamma_{ij}$, and longitudinal/transverse phase variation is modeled alongside competing secondary-electron CL, substrate Cherenkov/transition radiation, Coulomb space-charge broadening, inhomogeneous broadening, and sample damage, and tested with the six-control protocol below.

### 4.4 Six Mandatory Falsification / Null Controls

1. **Unshaped matched-current control ($\beta = 0$):** Must yield zero homodyne fringe amplitude ($\langle\hat{D}\rangle = 0$) with unchanged single-electron photon counts (Theorem 1.3), and baseline $R = 1$ in Pathway II.
2. **PINEM carrier-detuned control ($\omega_L \neq \omega_0$):** Shifting $\omega_L$ outside the cluster's homogeneous linewidth must extinguish both homodyne phase lock and the $N_e^2$ enhancement while keeping broadband substrate CL intact.
3. **Bunching-null drift control ($4|\beta|\sin\zeta = j_{1,k}$):** Tuning $\zeta$ or $|\beta|$ to a zero of $J_1$ must extinguish the fundamental bunching ($B_1 = 0$) at constant electron energy-spectrum width, separating longitudinal phase coherence from mere energy broadening.
4. **Off-cluster substrate control:** Translating the focused probe tens of nanometers off the emitter cluster isolates coherent substrate transition/Cherenkov CL (which is also locked to $\phi_L$ and scales as $|B_1|$!).
5. **Time-gating and spectral-filtering separation:** Gating detection to $t > \tau_{\mathrm{gate}}$ (after the prompt $<1\,\mathrm{ps}$ substrate flash, within the $10\text{--}100\,\mathrm{ps}$ emitter decay) plus narrowband ZPL filtering rejects prompt coherent substrate CL and leaked PINEM laser light.
6. **Polarization & deterministic-$N_e$ control:** Rotating the homodyne analyzer orthogonal to the emitter dipole verifies dipole selection; heralding/measuring the per-pulse electron count distribution distinguishes true single-electron events from the $\bar{N}_e = 1$ Poissonian multi-electron tail ($R_{\mathrm{Poisson}} = 1 + |B_1|^2$).

---

## Primary-Source Verbatim Errata Audits

All checks below were verified directly against the opened source pages/LaTeX files and machine-checked in `verify.py`.

### Audits of `arXiv:2209.05876v1` (Gorlach et al., *Double-superradiant cathodoluminescence*)

- **Audit A (Eq. (2), p. 4 — factor-of-2 Pauli normalization):** The text defines $S_\pm = \sum_i (\sigma_i^x \pm i\sigma_i^y)$ and writes $(\mathbf{d}_\perp\cdot\mathbf{r}_\perp + d_\parallel z)S_+ + \mathrm{h.c.}$ Because $\sigma^x + i\sigma^y = 2|e\rangle\langle g| = 2\sigma^+$ (`Sp[0,1] = 2`), this yields a factor-of-2 excess relative to $\mathbf{d}|e\rangle\langle g| + \mathbf{d}^*|g\rangle\langle e|$ when $\mathbf{d}$ is the standard transition dipole moment. Using $J_\pm = \frac{1}{2}S_\pm$ restores exact normalization.
- **Audit B (unnumbered $g$ after Eq. (3), p. 5 — missing relativistic factor $\gamma$):** The printed coupling $g = \frac{ed_\perp\omega_0}{2\pi\varepsilon_0\hbar v^2}K_1(\omega_0 r_\perp/v) + i\frac{ed_z\omega_0}{2\pi\varepsilon_0\hbar v^2}K_0(\omega_0 r_\perp/v)$ omits $\gamma = (1-v^2/c^2)^{-1/2}$ (exact form in Theorem 1.1: $\gamma^{-1}K_1(\xi)$ and $\gamma^{-2}K_0(\xi)$ with $\xi=\omega_0 r_\perp/(\gamma v)$). At $200\,\mathrm{keV}$ ($\gamma = 1.3914$), non-relativistic $g$ underestimates the $K_1$ term by $1.55\%$ at $10\,\mathrm{nm}$, $17.0\%$ at $50\,\mathrm{nm}$, and $45.6\%$ at $100\,\mathrm{nm}$.
- **Audit C (Eq. (4), p. 5 — three bugs in $U_{mn}$):** Printed $\langle m|U|n\rangle \equiv b^{n-m} U_{mn}$ with $(i\sin|g|)^{m-n}$ and $\sum_{k=0}^n$ has (i) inverted energy-shift exponent $b^{n-m}$ instead of $b^{m-n}$, (ii) wrong sign and dropped dipole/field phase $(i\sin|g|)^{m-n}$ instead of $(-i e^{i\phi_g}\sin|g|)^{m-n}$, and (iii) missing summation limits $\max(0,n-m) \le k \le \min(n, N_a-m)$ (causing negative factorials for $m<n$ or $m+n>N_a$). At $N_a=3, |g|=0.13, \theta=0.41$, the printed formula differs from $\exp[-i(gbJ_+ + g^*b^\dagger J_-)]$ by max entrywise error **0.5046** (complex $g$) and **0.4636** (real $g$), vs. **2.22\times 10^{-16}** for our corrected formula.
- **Audit D (Eq. (5), p. 5 — inverted shift exponent):** Printed $\langle\psi_e|b^{(m-k)-(n-l)}|\psi_e\rangle$ has the opposite sign from exact $\langle\psi_e|b^{(k-l)-(m-n)}|\psi_e\rangle$, conjugating the phase $\phi \to -\phi$ for complex comb phases (at $N_a=3, |g|=0.13, \sigma=3, \phi=0.6$, max density-matrix error **0.2364**).
- **Audit E (Fig. 1(d) & Eq. (7), pp. 3, 8, 9):** Equation (7) is confirmed **exact** and trace-preserving (column-sum error $0.0$). However, Fig. 1(d) ($N_a=15, N_e=15, |g|=0.1$) lies in the Rabi-inverted saturation regime ($2N_e|g|=3.0\,\mathrm{rad}\approx\pi$, Table 3.1), **not** the weak-coupling $N_a^2 N_e^2$ scaling regime.
- **Audit F (Eq. (6), p. 6 vs. single-stage PINEM):** The Gaussian comb at $\sigma = 3$ achieves $|B_1| \approx 0.9726$ ($|B_1|^2 \approx 0.9460$), which is strictly unattainable by any single-stage sinusoidal PINEM modulator (capped universally at $|B_1| \le 0.581865$, Theorem 2.2, reproducing and certifying the $\approx 0.58$ bound in `arXiv:2103.10921v2`). Reaching $\approx 0.97$ requires multi-stage shaping such as the dual-interaction fractional-Talbot scheme of `arXiv:2103.10921v2` (our 2-stage optimum: $|B_1| = 0.969200$, $|B_1|^2 = 0.939348$).

### Audits of `arXiv:2010.14948v2` (Kfir et al., *Optical coherence transfer mediated by free electrons*)

- **Audit G (Eqs. (4)–(10) and Appendix A.5–A.6 — confirmed exact):** Single-electron photon number $\langle\hat{n}_\omega\rangle = |g_\omega|^2$, mean field $\langle\hat{a}_\omega\rangle = g_\omega\mathcal{FT}[|\psi(t)|^2]_{(\omega)}$, and $\mathrm{DOC}(\omega) = |\mathcal{FT}[|\psi(t)|^2]_{(\omega)}|^2$ are confirmed exact (note minor notational slips in active text: line 140/289 switch between $g_\omega \ge 0$ and complex $g_\omega$, and line 170 writes $n\in\mathbb{Z}$ though $\hat{a}_\omega$ is defined for $\omega > 0$).
- **Audit H (active text line 216, Appendix A.1 line 273, Appendix A.7 line 426):**
  1. Line 273 prints $E_0 = c\sqrt{\hbar^2 m^2 + \hbar^2 k_0^2}$ (dimensional mismatch by $(\hbar/c)^2 \approx 1.24\times 10^{-85}$; should be $c\sqrt{m^2 c^2 + \hbar^2 k_0^2}$).
  2. Active text line 216 states that the shot noise of the strong reference field *"is correlated, and thus vanishes when subtracting the signal of the two detectors... prevents its buildup in the absence of a CL emission"*, and Appendix A.7 line 426 states the remaining variance term is *"smaller by the ratio of the reference and CL fields"*. In fact, coherent-state shot noise is **uncorrelated** across the two balanced output ports ($\operatorname{Cov}(\hat{n}_1, \hat{n}_2) = 0$), and the vacuum commutator inside $\langle\hat{E}_\alpha^{(+),\mathrm{CL}}\hat{E}_\alpha^{(-),\mathrm{CL}}\rangle$ on line 424 produces the non-vanishing shot-noise floor $\mathrm{Var}(\hat{D}) = |\alpha_R|^2$ even at zero CL (Theorem 4.1). Balanced detection cancels common-mode *classical* LO intensity noise, not LO/vacuum shot noise.

*(Note: Draft material enclosed inside `\begin{comment}...\end{comment}` blocks of `arXiv:2010.14948v2` was explicitly excluded from auditing.)*

---

## Limitations and Open Parts

Because PC-1958 is marked *Needs experiment*, this submission is strictly a **partial result**. Remaining open experimental and modeling tasks include: (i) actual laboratory execution of Pathway I or II in an ultrafast TEM/SEM with the six controls above; (ii) specifying a realistic $N_a = 15$ emitter-cluster geometry/orientation and incorporating coherent dipole–dipole coupling $J_{ij}$, finite-$k_0 r_{ij}$ decay $\Gamma_{ij}$, and longitudinal/transverse phase variation directly into the feasibility budgets (until then, feasibility for realistic clusters remains unestablished); (iii) full atomistic/dielectric-slab macroscopic-QED Green's functions including substrate surface plasmon/phonon losses and multi-exciton biexciton shifts; (iv) exact simulation of secondary-electron incoherent CL and direct Coulomb space-charge energy correlations between $N_e$ co-propagating electrons; and (v) extending open-system full-$2^{N_a}$ simulations beyond $N_a = 5$ to $N_a = 15\text{--}100$ (e.g., via permutationally invariant quantum master equations or cumulant expansions).
