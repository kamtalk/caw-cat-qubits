import numpy as np
from numpy.fft import fft, ifft, fftfreq

# 1. Phase-Space Grid (hbar = m = omega = 1)
hbar = 1.0
N = 256
L = 16.0
dx = dp = L / N
x = np.linspace(-L / 2.0, L / 2.0, N, endpoint=False)
p = np.linspace(-L / 2.0, L / 2.0, N, endpoint=False)

xi = 2.0 * np.pi * fftfreq(N, d=dx)
eta = 2.0 * np.pi * hbar * fftfreq(N, d=dp)

X, P = x[:, None], p[None, :]
XI, ETA = xi[:, None], eta[None, :]

# 2. Exact Fock-Space Reference for e^{-i * chi * t * n^2} |alpha_0>
chi = 0.25
t_final = 0.40
alpha0 = np.sqrt(2.0)  # <x> = sqrt(2)*alpha0 = 2.0, <n> = 2.0
N_cut = 40

n_idx = np.arange(N_cut)
# Coherent state coefficients c_n(0) = exp(-|a|^2/2) * a^n / sqrt(n!) via stable recurrence
c0 = np.zeros(N_cut, dtype=np.complex128)
c0[0] = np.exp(-0.5 * abs(alpha0) ** 2)
for n in range(N_cut - 1):
    c0[n + 1] = c0[n] * alpha0 / np.sqrt(n + 1)

def hermite_basis(q, n_max):
    """Harmonic oscillator eigenstates phi_n(q) via stable 3-term recurrence."""
    phi = np.zeros((n_max, len(q)), dtype=np.float64)
    phi[0] = (np.pi ** -0.25) * np.exp(-0.5 * q**2)
    if n_max > 1:
        phi[1] = np.sqrt(2.0) * q * phi[0]
    for n in range(1, n_max - 1):
        phi[n + 1] = np.sqrt(2.0 / (n + 1)) * q * phi[n] - np.sqrt(n / (n + 1)) * phi[n - 1]
    return phi

def fock_to_wigner(coeffs):
    """Exact Wigner distribution W(x, p) from Fock state coefficients."""
    y_quad = np.linspace(-10.0, 10.0, 400)
    dy = y_quad[1] - y_quad[0]
    phi_plus = hermite_basis((X + 0.5 * y_quad[None, :]).ravel(), N_cut)
    phi_minus = hermite_basis((X - 0.5 * y_quad[None, :]).ravel(), N_cut)
    psi_plus = (coeffs @ phi_plus).reshape(N, len(y_quad))
    psi_minus = (coeffs @ phi_minus).reshape(N, len(y_quad))
    rho_offdiag = psi_plus * np.conj(psi_minus)  # (Nx, Ny)
    # Transform y -> p: (Nx, Ny) @ (Ny, Np)
    exp_kernel = np.exp(-1j * y_quad[:, None] * p[None, :] / hbar)
    return np.real(rho_offdiag @ exp_kernel) * dy / (2.0 * np.pi * hbar)

W_init = fock_to_wigner(c0)
c_exact = c0 * np.exp(-1j * chi * t_final * (n_idx**2))
W_exact = fock_to_wigner(c_exact)

# 3. Exact 3-Shear FFT Symplectic Rotation R(theta) (clockwise by theta)
def make_rotation_shears(theta):
    c_sh = np.tan(0.5 * theta)
    s_sh = -np.sin(theta)
    shear_x = np.exp(-1j * c_sh * P * XI)
    shear_p = np.exp(-1j * s_sh * X * ETA / hbar)
    return shear_x, shear_p

shx_p, shp_p = make_rotation_shears(+np.pi / 4.0)
shx_m, shp_m = make_rotation_shears(-np.pi / 4.0)

def rotate_3shear(W_in, shear_x, shear_p):
    W_cur = np.real(ifft(shear_x * fft(W_in, axis=0), axis=0))
    W_cur = np.real(ifft(shear_p * fft(W_cur, axis=1), axis=1))
    W_cur = np.real(ifft(shear_x * fft(W_cur, axis=0), axis=0))
    return W_cur

# 4. Theorem 5 Chord Operators for H = (chi/6)*(x^4 + p^4 + x_+^4 + x_-^4) - (chi/2)*(x^2 + p^2)
Ux = lambda q: (chi / 6.0) * q**4 - 0.5 * chi * q**2
Tp = lambda k: (chi / 6.0) * k**4 - 0.5 * chi * k**2
U4 = lambda q: (chi / 6.0) * q**4

Delta_Ux = Ux(X + 0.5 * ETA) - Ux(X - 0.5 * ETA)
Delta_Tp = Tp(P + 0.5 * hbar * XI) - Tp(P - 0.5 * hbar * XI)
Delta_U4 = U4(X + 0.5 * ETA) - U4(X - 0.5 * ETA)

def run_theorem5_kerr(dt):
    n_steps = int(np.round(t_final / dt))
    Phi_Ux_half = np.exp(+1j * (0.5 * dt / hbar) * Delta_Ux)
    Phi_Tp_half = np.exp(-1j * (0.5 * dt / hbar) * Delta_Tp)
    Phi_U4_half = np.exp(+1j * (0.5 * dt / hbar) * Delta_U4)
    Phi_U4_full = np.exp(+1j * (1.0 * dt / hbar) * Delta_U4)

    W = W_init.copy()
    for _ in range(n_steps):
        # Symmetric 2nd-order Strang splitting over x, p, x_+, x_-
        W = np.real(ifft(Phi_Ux_half * fft(W, axis=1), axis=1))
        W = np.real(ifft(Phi_Tp_half * fft(W, axis=0), axis=0))

        W = rotate_3shear(W, shx_p, shp_p)
        W = np.real(ifft(Phi_U4_half * fft(W, axis=1), axis=1))
        W = rotate_3shear(W, shx_m, shp_m)

        W = rotate_3shear(W, shx_m, shp_m)
        W = np.real(ifft(Phi_U4_full * fft(W, axis=1), axis=1))
        W = rotate_3shear(W, shx_p, shp_p)

        W = rotate_3shear(W, shx_p, shp_p)
        W = np.real(ifft(Phi_U4_half * fft(W, axis=1), axis=1))
        W = rotate_3shear(W, shx_m, shp_m)

        W = np.real(ifft(Phi_Tp_half * fft(W, axis=0), axis=0))
        W = np.real(ifft(Phi_Ux_half * fft(W, axis=1), axis=1))

    rel_l2 = np.linalg.norm(W - W_exact) / np.linalg.norm(W_exact)
    norm = np.sum(W) * dx * dp
    v_neg = -np.sum(W[W < 0]) * dx * dp
    return rel_l2, norm, v_neg, np.min(W)

print("Theorem 5 Numerical Check: Exact Non-Separable Kerr Gate e^{-i*chi*t*n^2}")
print(f"Exact Fock Reference (t={t_final}): V_neg = {-np.sum(W_exact[W_exact < 0])*dx*dp:.6f}, min(W) = {np.min(W_exact):.6f}")
print("-" * 74)
print(f"{'dt':<8} | {'Rel L2 Error':<14} | {'Order':<8} | {'Norm':<17} | {'V_neg'}")
print("-" * 74)

errs = []
for i, dt in enumerate([0.02, 0.01, 0.005]):
    err, nrm, vneg, wmin = run_theorem5_kerr(dt)
    errs.append(err)
    order = "-" if i == 0 else f"{np.log2(errs[i - 1] / err):.2f}"
    print(f"{dt:<8.4f} | {err:<14.3e} | {order:<8} | {nrm:<17.15f} | {vneg:.6f}")

# Compare with naive spatial-only x^4 potential (missing p^4 and x^2 p^2 + p^2 x^2)
dt_cmp = 0.005
U_naive = lambda q: 0.5 * q**2 + (chi / 4.0) * q**4  # matched quartic anharmonicity only
Delta_Unaive = U_naive(X + 0.5 * ETA) - U_naive(X - 0.5 * ETA)
Phi_Vn = np.exp(+1j * (0.5 * dt_cmp / hbar) * Delta_Unaive)
Phi_Tn = np.exp(-1j * dt_cmp * (P * XI))
Wn = W_init.copy()
for _ in range(int(np.round(t_final / dt_cmp))):
    Wn = np.real(ifft(Phi_Vn * fft(Wn, axis=1), axis=1))
    Wn = np.real(ifft(Phi_Tn * fft(Wn, axis=0), axis=0))
    Wn = np.real(ifft(Phi_Vn * fft(Wn, axis=1), axis=1))
print(f"\nNaive spatial-only potential error vs exact Kerr n^2: {np.linalg.norm(Wn - W_exact) / np.linalg.norm(W_exact):.2%}")