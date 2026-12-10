import time
import numpy as np

try:
    import cupy as xp
    ON_GPU = True
except ImportError:
    xp = np
    ON_GPU = False

print(f"Running Validated Full Cross-Kerr (n1*n2) 4D (64^4) CAW on {'GPU (CuPy)' if ON_GPU else 'CPU (NumPy)'}...")

hbar, m = 1.0, 1.0
N = 64
L = 16.0
dx = dp = L / N
grid_1d = np.linspace(-L / 2.0, L / 2.0, N, endpoint=False)

xi_full = 2.0 * np.pi * np.fft.fftfreq(N, d=dx)
xi_half = 2.0 * np.pi * np.fft.rfftfreq(N, d=dx)
eta_full = 2.0 * np.pi * hbar * np.fft.fftfreq(N, d=dp)
eta_half = 2.0 * np.pi * hbar * np.fft.rfftfreq(N, d=dp)

# 1. Exact 2-Mode Fock-Space Setup (N_cut = 28 per mode)
chi = 0.10
dt = 0.005
n_steps = 100
t_final = n_steps * dt
x0 = 2.0
alpha0 = x0 / np.sqrt(2.0 * hbar)  # alpha0 = sqrt(2), |alpha0|^2 = 2.0
N_cut = 28

def coh_fock(alpha, n_cut):
    c = np.zeros(n_cut, dtype=np.complex128)
    c[0] = np.exp(-0.5 * abs(alpha) ** 2)
    for k in range(n_cut - 1):
        c[k + 1] = c[k] * alpha / np.sqrt(k + 1)
    return c

c_0L = coh_fock(alpha0, N_cut) + coh_fock(-alpha0, N_cut)
c_0L /= np.linalg.norm(c_0L)
c_1L = coh_fock(1j * alpha0, N_cut) + coh_fock(-1j * alpha0, N_cut)
c_1L /= np.linalg.norm(c_1L)

C0 = np.outer(c_0L, c_0L) + np.outer(c_1L, c_1L)
C0 /= np.linalg.norm(C0)

n_vec = np.arange(N_cut)
Ct = C0 * np.exp(-1j * chi * t_final * np.outer(n_vec, n_vec))

def hermite_basis(q, n_cut):
    phi = np.zeros((n_cut, len(q)), dtype=np.float64)
    phi[0] = (np.pi * hbar) ** (-0.25) * np.exp(-(q**2) / (2.0 * hbar))
    if n_cut > 1:
        phi[1] = np.sqrt(2.0 / hbar) * q * phi[0]
    for k in range(1, n_cut - 1):
        phi[k + 1] = np.sqrt(2.0 / ((k + 1) * hbar)) * q * phi[k] - np.sqrt(k / (k + 1)) * phi[k - 1]
    return phi

def fock_2mode_to_wigner_4d(C_mat):
    """Exact 4D Wigner distribution W(x1, p1, x2, p2) from 2-mode Fock matrix C[n1, n2]."""
    dy = 2.0 * np.pi * hbar / L
    y_1d = np.arange(-N // 2, N // 2) * dy
    z_plus = (grid_1d[:, None] + 0.5 * y_1d[None, :]).ravel()
    z_minus = (grid_1d[:, None] - 0.5 * y_1d[None, :]).ravel()

    Phi_p = hermite_basis(z_plus, N_cut).reshape(N_cut, N, N)
    Phi_m = hermite_basis(z_minus, N_cut).reshape(N_cut, N, N)

    # Psi(x1, y1, x2, y2) = sum_{n1, n2} C[n1,n2] Phi[n1, x1, y1] Phi[n2, x2, y2]
    T_p = np.tensordot(C_mat, Phi_p, axes=([0], [0]))  # (n2, x1, y1)
    Psi_p = np.tensordot(T_p, Phi_p, axes=([0], [0]))    # (x1, y1, x2, y2)
    del T_p

    T_m = np.tensordot(C_mat, Phi_m, axes=([0], [0]))
    Psi_m = np.tensordot(T_m, Phi_m, axes=([0], [0]))
    del T_m

    rho_od = Psi_p * np.conj(Psi_m)
    del Psi_p, Psi_m

    rho_od = np.fft.ifftshift(rho_od, axes=(1, 3))
    W_4d = np.fft.fftshift(np.fft.fftn(rho_od, axes=(1, 3)), axes=(1, 3)).real * (dy / (2.0 * np.pi * hbar)) ** 2
    return W_4d

print("Building exact 2-mode Fock initial state and reference...")
W_fock_0 = fock_2mode_to_wigner_4d(C0)
W_fock_t = fock_2mode_to_wigner_4d(Ct)

rho1_fock_0 = C0 @ C0.conj().T
rho1_fock_t = Ct @ Ct.conj().T
SL_fock_0 = 1.0 - float(np.real(np.trace(rho1_fock_0 @ rho1_fock_0)))
SL_fock_t = 1.0 - float(np.real(np.trace(rho1_fock_t @ rho1_fock_t)))

# 2. Initialize 4D CAW from W_fock_0 (or analytic Bell-cat synthesis—identical to machine precision)
W = xp.asarray(W_fock_0, dtype=xp.float64)
del W_fock_0

# 3. Full Cross-Kerr H = chi * n1 * n2 propagators
g = xp.asarray(grid_1d)
ef, eh = xp.asarray(eta_full), xp.asarray(eta_half)
xf, xh = xp.asarray(xi_full), xp.asarray(xi_half)

x1, e1, x2, e2 = g[:,None,None,None], ef[None,:,None,None], g[None,None,:,None], eh[None,None,None,:]
dU_xx = (chi / 4.0) * (
    ((x1 + 0.5*e1)**2 * (x2 + 0.5*e2)**2 - (x1 - 0.5*e1)**2 * (x2 - 0.5*e2)**2)
    - 2.0 * (x1 * e1 + x2 * e2)
)
Phi_xx_half = xp.exp(+1j * (0.5 * dt / hbar) * dU_xx)
del dU_xx, x1, e1, x2, e2

s1, p1, s2, p2 = xh[:,None,None,None], g[None,:,None,None], xf[None,None,:,None], g[None,None,None,:]
dT_pp = (chi / 4.0) * (
    ((p1 + 0.5*hbar*s1)**2 * (p2 + 0.5*hbar*s2)**2 - (p1 - 0.5*hbar*s1)**2 * (p2 - 0.5*hbar*s2)**2)
    - 2.0 * hbar * (p1 * s1 + p2 * s2)
)
Phi_pp_half = xp.exp(-1j * (0.5 * dt / hbar) * dT_pp)
del dT_pp, s1, p1, s2, p2

x1, e1, s2, p2 = g[:,None,None,None], ef[None,:,None,None], xh[None,None,:,None], g[None,None,None,:]
dM_xp = (chi / 4.0) * (
    (x1 + 0.5*e1)**2 * (p2 - 0.5*hbar*s2)**2 - (x1 - 0.5*e1)**2 * (p2 + 0.5*hbar*s2)**2
)
Phi_xp_half = xp.exp(+1j * (0.5 * dt / hbar) * dM_xp)
del dM_xp, x1, e1, s2, p2

s1, p1, x2, e2 = xf[:,None,None,None], g[None,:,None,None], g[None,None,:,None], eh[None,None,None,:]
dM_px = (chi / 4.0) * (
    (p1 - 0.5*hbar*s1)**2 * (x2 + 0.5*e2)**2 - (p1 + 0.5*hbar*s1)**2 * (x2 - 0.5*e2)**2
)
Phi_px_full = xp.exp(+1j * (1.0 * dt / hbar) * dM_px)
del dM_px, s1, p1, x2, e2

if ON_GPU:
    xp.get_default_memory_pool().free_all_blocks()

def apply(W_in, Phi, axes):
    Wk = xp.fft.rfftn(W_in, axes=axes)
    Wk *= Phi
    return xp.fft.irfftn(Wk, s=(N, N), axes=axes)

def observables(W_4d):
    norm = float(xp.sum(W_4d)) * (dx * dp) ** 2
    purity_global = float(xp.sum(W_4d**2)) * (2.0 * np.pi * hbar) ** 2 * (dx * dp) ** 2
    W1_red = xp.sum(W_4d, axis=(2, 3)) * (dx * dp)
    S_L = 1.0 - float(xp.sum(W1_red**2)) * (2.0 * np.pi * hbar) * (dx * dp)
    return norm, purity_global, S_L

n0, pg0, sl0 = observables(W)
print(f"t = 0.00 | CAW: Norm={n0:.15f}, Purity={pg0:.12f}, S_L={sl0:.6f} | Fock S_L={SL_fock_0:.6f}")

# 4. Evolve 100 7-stage Strang-Split 4D CAW Steps
t0 = time.perf_counter()
for _ in range(n_steps):
    W = apply(W, Phi_xx_half, (1, 3))
    W = apply(W, Phi_pp_half, (2, 0))
    W = apply(W, Phi_xp_half, (1, 2))
    W = apply(W, Phi_px_full, (0, 3))
    W = apply(W, Phi_xp_half, (1, 2))
    W = apply(W, Phi_pp_half, (2, 0))
    W = apply(W, Phi_xx_half, (1, 3))
if ON_GPU:
    xp.cuda.Stream.null.synchronize()
elapsed = time.perf_counter() - t0

nf, pgf, slf = observables(W)

# Free GPU propagator buffers before bringing W to CPU for Fock comparison
del Phi_xx_half, Phi_pp_half, Phi_xp_half, Phi_px_full
W_caw_cpu = xp.asnumpy(W) if ON_GPU else W

# 5. Direct Full 4D Comparison vs Independent Fock-Space Reference
rel_l2_4d = np.linalg.norm(W_caw_cpu - W_fock_t) / np.linalg.norm(W_fock_t)
fidelity_4d = float(np.sum(W_caw_cpu * W_fock_t)) * (2.0 * np.pi * hbar) ** 2 * (dx * dp) ** 2

W1_caw = np.sum(W_caw_cpu, axis=(2, 3)) * (dx * dp)
W1_fock = np.sum(W_fock_t, axis=(2, 3)) * (dx * dp)
rel_l2_1d_red = np.linalg.norm(W1_caw - W1_fock) / np.linalg.norm(W1_fock)

print(f"t = {t_final:.2f} | CAW: Norm={nf:.15f}, Purity={pgf:.12f}, S_L={slf:.6f} | Fock S_L={SL_fock_t:.6f}")
print(f"4D Cross-Kerr Validation vs Exact Fock (N_cut={N_cut}^2):")
print(f"  Full 4D Rel. L2 Error : {rel_l2_4d:.3e} ({rel_l2_4d:.4%})")
print(f"  Full 4D State Fidelity: {fidelity_4d:.12f} (1 - F = {1.0 - fidelity_4d:.3e})")
print(f"  Reduced 1-Mode L2 Err : {rel_l2_1d_red:.3e}")
print(f"  100-step GPU runtime  : {elapsed:.3f} s")