# caw-cat-qubits

**Chord-Action Wigner (CAW) Spectral Solver for Non-Gaussian Cat Qubits and Multi-Mode Quantum Circuits**

Reference implementation and verification scripts accompanying:  
> K. A. Menard, *"Exact Phase-Space Transport of Non-Gaussian Cat Qubits and Multi-Mode Quantum Circuits"* (2026).

---

## Overview

The CAW solver evaluates continuous-variable Wigner–Moyal dynamics in dual Fourier $(\boldsymbol{\xi}, \boldsymbol{\eta})$ coordinates using exact Weyl-chord generators and second-order symplectic Strang splitting, avoiding finite-difference derivative stiffness on macroscopic superpositions without truncating the Moyal generator.

This repository provides standalone verification scripts for:
- **Nodal-Flux Conservation Law** under spatial mesh refinement ($256^2 \to 512^2 \to 1024^2$) on a squeezed Duffing–Kerr cat state.
- **Full Non-Separable Two-Mode Cross-Kerr Evolution** ($e^{-i\chi t \hat{n}_1\hat{n}_2}$) on a $64^4$ phase-space mesh validated against an independent two-mode Fock-space reference.
- **Full Non-Separable Single-Mode Kerr Gate** ($e^{-i\chi t \hat{n}^2}$) via the Symplectic-Chord decomposition and three-shear FFT rotations validated against exact Fock-space evolution.
- **Non-Polynomial Josephson Cosine Barrier Splitting** ($U(x) = E_J \cos(\phi_0 x)$) resumming all infinite odd Moyal orders in dual chord space against an independent Schrödinger wavefunction solver.

---

## Repository Contents

| Script | Benchmark & Physics Verified | Independent Reference |
|---|---|---|
| `s1.py` | 1D Duffing–Kerr squeezed cat ($x_0=\pm 2.5, \sigma=0.8$); 3-grid Nodal-Flux convergence ($256^2, 512^2, 1024^2$); $\mathcal{V}_{\mathrm{neg}}$, $\min W$, and Mana | Centered $d\mathcal{V}_{\mathrm{neg}}/dt$ vs. Weyl-chord nodal divergence integral |
| `s2.py` | 2-mode Bell-cat-like superposition under complete $\chi\hat{n}_1\hat{n}_2$ cross-Kerr on $64^4$ mesh (GPU/CuPy with CPU fallback) | Exact 2-mode Fock-space propagation ($N_{\mathrm{cut}}=28$ per mode) |
| `s3.py` | 1D full $\hat{n}^2$ Kerr gate via Symplectic-Chord decomposition & 3-shear FFT rotations ($256^2$ mesh, $\mathcal{O}(\Delta t^2)$ convergence) | Exact 1-mode Fock-space propagation ($N_{\mathrm{cut}}=40$) |
| `s4.py` | 1D non-polynomial Josephson cosine barrier ($U(x) = E_J \cos(\phi_0 x)$, $512^2$ mesh) vs. 3rd-order truncated spectral Moyal | 1D split-step Schrödinger wavefunction solver ($\Delta t_{\mathrm{ref}}=5\times 10^{-4}$) |

---

## Installation

Python 3.11+ is recommended.

```bash
git clone https://github.com/kamtalk/caw-cat-qubits.git
cd caw-cat-qubits
pip install -r requirements.txt
```

For NVIDIA GPU acceleration (CUDA 12.x, e.g., Google Colab T4):

```bash
pip install cupy-cuda12x
```

*(Note: `s4.py` also requires `matplotlib` for figure generation.)*

---

## Usage

Run each verification benchmark independently:

```bash
python s1.py
python s2.py
python s3.py
python s4.py
```

### Expected Reference Outputs
- **`s1.py`**: Nodal-Flux discrepancy converges from `295.58%` ($256^2$) and `32.60%` ($512^2$) to `0.283%` ($1024^2$), with `Norm = 1.000000000000000`, `min(W) = -0.24060`, `V_neg = 0.299740`, and `Mana = 0.469679` at $t = 0.60$.
- **`s2.py`**: On a $64^4$ mesh at $t = 0.50$, matches exact 2-mode Fock space with `Full 4D Rel. L2 Error = 5.649e-07`, `S_L = 0.488214` (exact Fock `0.488214`), `Norm = 1.000000000000000`, and `Purity = 1.000000000000` (~`19.7 s` on a Tesla T4 GPU).
- **`s3.py`**: Demonstrates 2nd-order convergence (`Order = 2.00`) down to `Rel L2 Error = 2.757e-05` at $\Delta t = 0.005$ and `V_neg = 0.020996` (exact Fock `0.020993`), compared with `62.08%` error for a spatial-only quartic approximation.
- **`s4.py`**: Non-polynomial Josephson cosine barrier ($E_J = 1.5, \phi_0 = 1.0, \sigma = 0.7, t = 1.5$) matches independent Schrödinger mechanics with `Rel L2 Error = 7.799e-06 (0.0008%)`, `V_neg = 0.18769` (reference `0.18769`), `Norm = 1.000000000000000`, and boundary tail `8.30e-15`, whereas 3rd-order truncated spectral Moyal incurs `32.93%` error and overpredicts negativity (`V_neg = 0.30716`).

![Josephson Cosine Potential: CAW vs 3rd-Order Truncated Moyal](s4_josephson_flex_barrier.png)

---

## License

This project is released under the MIT License (see `LICENSE`).

## Citation

If you use this code in your research, please cite the accompanying manuscript:

```bibtex
@misc{Menard2026CAW,
  author = {Menard, Kenneth A.},
  title  = {Exact Phase-Space Transport of Non-Gaussian Cat Qubits and Multi-Mode Quantum Circuits},
  year   = {2026},
  note   = {Code repository: https://github.com/kamtalk/caw-cat-qubits}
}
```
