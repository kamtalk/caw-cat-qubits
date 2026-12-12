import numpy as np
from numpy.fft import fft, ifft, fftfreq
import matplotlib.pyplot as plt

# ==============================================================================
# s4.py: Non-Polynomial Josephson Cosine Potential U(x) = +E_J * cos(phi_0 * x)
# Squeezed state at barrier top (x=0) splits symmetrically into wells at +-pi.
# Compares CAW against independent Schrodinger mechanics and 3rd-order Moyal.
# ==============================================================================

hbar, m = 1.0, 1.0
Nx, Np = 512, 512
Lx, Lp = 12.0 * np.pi, 20.0   # Exact integer multiple of 2*pi; half-width ~ 18.85
dx, dp = Lx / Nx, Lp / Np

x = np.linspace(-Lx / 2, Lx / 2, Nx, endpoint=False)
p = np.linspace(-Lp / 2, Lp / 2, Np, endpoint=False)
X, P = x[:, None], p[None, :]

xi_1d = 2.0 * np.pi * fftfreq(Nx, d=dx)
xi = xi_1d[:, None]
eta = 2.0 * np.pi * hbar * fftfreq(Np, d=dp)[None, :]

# Josephson cosine barrier centered at x = 0 (wells at x = +-pi)
EJ, phi0 = 1.5, 1.0
U_func = lambda q: EJ * np.cos(phi0 * q)

# Initial squeezed state at barrier top x0 = 0
sigma = 0.7
W0 = (1.0 / (np.pi * hbar)) * np.exp(-(X**2) / sigma**2 - (P**2) * sigma**2 / hbar**2)
W0 /= np.sum(W0) * dx * dp

dt = 0.005
t_final = 1.5
n_steps = int(round(t_final / dt))

# 1. Exact CAW chord: U(x+eta/2) - U(x-eta/2) = -2*EJ*sin(phi0*x)*sin(phi0*eta/2)
delta_U_caw = -2.0 * EJ * np.sin(phi0 * X) * np.sin(0.5 * phi0 * eta)
Phi_V_caw = np.exp(+1j * (0.5 * dt / hbar) * delta_U_caw)
Phi_T = np.exp(-1j * dt * (P * xi) / m)

# 2. True 3rd-order truncated spectral Moyal for U(x) = +EJ*cos(phi0*x):
#    U'(x) = -EJ*phi0*sin(phi0*x), U'''(x) = +EJ*phi0^3*sin(phi0*x)
U_prime = -EJ * phi0 * np.sin(phi0 * X)
U_triple = +EJ * (phi0**3) * np.sin(phi0 * X)
delta_U_trunc = U_prime * eta + (1.0 / 24.0) * U_triple * (eta**3)
Phi_V_trunc = np.exp(+1j * (0.5 * dt / hbar) * delta_U_trunc)

def step_phase_space(W, Phi_V):
    W = np.real(ifft(Phi_V * fft(W, axis=1), axis=1))
    W = np.real(ifft(Phi_T * fft(W, axis=0), axis=0))
    W = np.real(ifft(Phi_V * fft(W, axis=1), axis=1))
    return W

W_CAW = W0.copy()
W_TM = W0.copy()
for _ in range(n_steps):
    W_CAW = step_phase_space(W_CAW, Phi_V_caw)
    W_TM = step_phase_space(W_TM, Phi_V_trunc)

# 3. Independent Split-Step Schrodinger Ground Truth (psi -> exact Wigner on (x, p))
psi = (np.pi * sigma**2) ** (-0.25) * np.exp(-(x**2) / (2.0 * sigma**2)).astype(np.complex128)
dt_ref = 0.0005
Phi_V_psi = np.exp(-1j * (0.5 * dt_ref / hbar) * U_func(x))
Phi_T_psi = np.exp(-1j * (dt_ref * hbar / (2.0 * m)) * (xi_1d**2))
for _ in range(int(round(t_final / dt_ref))):
    psi = Phi_V_psi * ifft(Phi_T_psi * fft(Phi_V_psi * psi))

# Exact Fourier interpolation centered at x[0] = -Lx/2 (zero outside [-Lx/2, Lx/2])
c_k = fft(psi) / Nx
def psi_interp(q):
    val = np.exp(1j * np.outer(q - x[0], xi_1d)) @ c_k
    return np.where(np.abs(q) < 0.5 * Lx, val, 0.0)

# Direct y -> p Wigner transform on the exact same (x, p) grid (chunked over x)
y_q = np.linspace(-18.0, 18.0, 400)
dy = y_q[1] - y_q[0]
exp_yp = np.exp(-1j * y_q[:, None] * p[None, :] / hbar) * dy / (2.0 * np.pi * hbar)

W_ref = np.zeros((Nx, Np), dtype=np.float64)
for i0 in range(0, Nx, 32):
    x_blk = x[i0:i0 + 32, None]
    z_p = (x_blk + 0.5 * y_q[None, :]).ravel()
    z_m = (x_blk - 0.5 * y_q[None, :]).ravel()
    rho_blk = psi_interp(z_p).reshape(-1, len(y_q)) * np.conj(psi_interp(z_m).reshape(-1, len(y_q)))
    W_ref[i0:i0 + 32, :] = np.real(rho_blk @ exp_yp)

# Metrics
vneg = lambda W: -np.sum(W[W < 0]) * dx * dp
err_caw = np.linalg.norm(W_CAW - W_ref) / np.linalg.norm(W_ref)
err_tm = np.linalg.norm(W_TM - W_ref) / np.linalg.norm(W_ref)

print(f"Norms: Ref={np.sum(W_ref)*dx*dp:.10f} | CAW={np.sum(W_CAW)*dx*dp:.15f}")
print(f"Boundary tail max |W_CAW| at |x|=Lx/2: {np.max(np.abs(W_CAW[0, :])):.2e}")
print(f"V_neg:  Ref={vneg(W_ref):.5f} | CAW={vneg(W_CAW):.5f} | 3rd-Order Moyal={vneg(W_TM):.5f}")
print(f"Rel L2 Error vs Schrodinger: CAW={err_caw:.3e} ({err_caw:.4%}) | 3rd-Order Moyal={err_tm:.2%}")

# Plot
fig, axes = plt.subplots(2, 3, figsize=(16, 9))

for ax, W_plot, title in [
    (axes[0, 0], W0, r'Initial Squeezed State ($x_0=0$)'),
    (axes[0, 1], W_CAW, rf'CAW Exact Chord ($t={t_final}$, Err={err_caw:.4%}, $\mathcal{{V}}_{{\mathrm{{neg}}}}$={vneg(W_CAW):.3f})'),
    (axes[0, 2], W_TM, rf'3rd-Order Truncated Moyal (Err={err_tm:.1%}, $\mathcal{{V}}_{{\mathrm{{neg}}}}$={vneg(W_TM):.3f})'),
]:
    vm = max(np.max(W_plot), -np.min(W_plot))
    im = ax.pcolormesh(x, p, W_plot.T, cmap='RdBu_r', vmin=-vm, vmax=vm, shading='auto')
    ax.set_xlim(-10, 10); ax.set_ylim(-8, 8)
    ax.set_title(title); ax.set_xlabel('$x$'); ax.set_ylabel('$p$')
    fig.colorbar(im, ax=ax, label='$W(x,p)$')

idx0 = Nx // 2
axes[1, 0].plot(p, W0[idx0, :], 'k-', lw=2)
axes[1, 0].set_title(r'Initial Slice $W(x=0, p)$')

axes[1, 1].plot(p, W_ref[idx0, :], 'k-', lw=3.0, alpha=0.35, label='Schrödinger Ref.')
axes[1, 1].plot(p, W_CAW[idx0, :], 'b--', lw=1.5, label='CAW')
axes[1, 1].set_title(r'CAW vs. Schrödinger at $x=0$'); axes[1, 1].legend()

axes[1, 2].plot(p, W_ref[idx0, :], 'k-', lw=3.0, alpha=0.35, label='Schrödinger Ref.')
axes[1, 2].plot(p, W_TM[idx0, :], 'r--', lw=1.3, label='3rd-Order Moyal')
axes[1, 2].set_title(r'3rd-Order Truncated Moyal at $x=0$'); axes[1, 2].legend()

for ax in axes[1, :]:
    ax.set_xlim(-8, 8); ax.set_xlabel('$p$'); ax.set_ylabel('$W(0, p)$'); ax.grid(True, alpha=0.3)

plt.suptitle(r'Josephson Cosine Potential $U(x) = E_J \cos(\phi_0 x)$: Infinite-Order Moyal Resummation', fontsize=13)
plt.tight_layout()
plt.savefig('s4_josephson_flex_barrier.png', dpi=300, bbox_inches='tight')
plt.show()