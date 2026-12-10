import time
import numpy as np
from numpy.fft import fft, ifft, fftfreq

hbar, m = 1.0, 1.0
Lx, p_max = 16.0, 8.0
x0, sigma = 2.5, 0.8
lam = 0.03
dt = 0.005
n_steps = 120          # t_final = 0.60
check_step = 60        # t_check = 0.30

U = lambda q: 0.5 * q**2 + lam * q**4
U_prime = lambda q: q + 4.0 * lam * q**3

print("Nodal-Flux Theorem Grid-Convergence Benchmark (t_check = 0.30, t_final = 0.60)")
print("-" * 96)
print(f"{'Grid':<10} | {'dx=dp':<8} | {'dV_neg/dt':<13} | {'Chord RHS':<13} | {'Rel Diff':<9} | {'min(W)':<9} | {'Time(s)'}")
print("-" * 96)

for N in [256, 512, 1024]:
    x = np.linspace(-Lx / 2.0, Lx / 2.0, N, endpoint=False)
    p = np.linspace(-p_max, p_max, N, endpoint=False)
    dx = Lx / N
    dp = 2.0 * p_max / N

    xi = 2.0 * np.pi * fftfreq(N, d=dx)
    eta = 2.0 * np.pi * hbar * fftfreq(N, d=dp)

    X, P = x[:, None], p[None, :]
    XI, ETA = xi[:, None], eta[None, :]

    W_plus = np.exp(-((X - x0) ** 2) / sigma**2 - (P**2) * sigma**2 / hbar**2)
    W_minus = np.exp(-((X + x0) ** 2) / sigma**2 - (P**2) * sigma**2 / hbar**2)
    W_int = np.exp(-(X**2) / sigma**2 - (P**2) * sigma**2 / hbar**2)
    W = W_plus + W_minus + 2.0 * W_int * np.cos(2.0 * x0 * P / hbar)
    W /= np.sum(W) * dx * dp

    Delta_U = U(X + 0.5 * ETA) - U(X - 0.5 * ETA)
    delta_U_NL = Delta_U - ETA * U_prime(X)
    ratio_NL = np.where(ETA == 0.0, 0.0, delta_U_NL / np.where(ETA == 0.0, 1.0, ETA))

    Phi_V = np.exp(+1j * (dt / (2.0 * hbar)) * Delta_U)
    Phi_T = np.exp(-1j * dt * (P * XI) / m)

    t0 = time.perf_counter()
    for step in range(1, n_steps + 1):
        W = np.real(ifft(Phi_V * fft(W, axis=1), axis=1))
        W = np.real(ifft(Phi_T * fft(W, axis=0), axis=0))
        W = np.real(ifft(Phi_V * fft(W, axis=1), axis=1))

        if step == check_step - 1:
            W_prev = W.copy()
        elif step == check_step:
            W_mid = W.copy()
        elif step == check_step + 1:
            W_next = W.copy()
    elapsed = time.perf_counter() - t0

    vneg = lambda w: -np.sum(w[w < 0]) * dx * dp
    dVneg_dt = (vneg(W_next) - vneg(W_prev)) / (2.0 * dt)

    Jp_NL_mid = -np.real(ifft(ratio_NL * fft(W_mid, axis=1), axis=1))
    dJpNL_dp = np.real(ifft((1j * ETA / hbar) * fft(Jp_NL_mid, axis=1), axis=1))
    rhs = np.sum(dJpNL_dp[W_mid < 0]) * dx * dp
    rel_diff = abs(dVneg_dt - rhs) / abs(dVneg_dt)

    print(
        f"{N}x{N:<5} | {dx:<8.5f} | {dVneg_dt:<+13.6e} | {rhs:<+13.6e} | "
        f"{rel_diff:<9.3%} | {np.min(W):<+9.5f} | {elapsed:.2f}"
    )

print(f"\nFinal 1024x1024 check: Norm = {np.sum(W)*dx*dp:.15f}, V_neg = {vneg(W):.6f}, Mana = {np.log(np.sum(np.abs(W))*dx*dp):.6f}")