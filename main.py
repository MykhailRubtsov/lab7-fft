import numpy as np

import matplotlib.pyplot as plt

import time

# Глобальні налаштування стилю звіту
plt.rcParams["figure.figsize"] = (12.5, 8.5)
plt.rcParams["font.size"] = 10
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.linestyle"] = ":"
plt.rcParams["grid.alpha"] = 0.7

def dft_matrix(x: np.ndarray) -> np.ndarray:
    """Еталон векторизованого прямого ДПФ без циклів (через Broadcasting)."""
    N = x.size
    n = np.arange(N)
    k = n.reshape((N, 1))
    W = np.exp(-2j * np.pi * k * n / N)
    return W @ x

def idft_approx(X: np.ndarray, M: int) -> np.ndarray:
    """Відновлення дійсного сигналу за першими M гармоніками."""
    N = X.size
    X_trunc = np.zeros_like(X, dtype=np.complex128)
    X_trunc[0] = X[0]
    X_trunc[1:M+1] = X[1:M+1]
    X_trunc[-M:] = X[-M:]
    n = np.arange(N)
    k = n.reshape((N, 1))
    W_inv = np.exp(2j * np.pi * k * n / N)
    x_rec = (W_inv @ X_trunc) / N
    return np.real(x_rec)

def fft_recursive(x: np.ndarray) -> np.ndarray:
    """Рекурсивний алгоритм ШПФ (Кулі — Тьюкі) для N = 2^p."""
    N = x.size
    if N <= 1:
        return x.astype(np.complex128)
    even = fft_recursive(x[::2])
    odd = fft_recursive(x[1::2])
    factor = np.exp(-2j * np.pi * np.arange(N // 2) / N) * odd
    return np.concatenate([even + factor, even - factor])


# main
T = 1.0
N = 256
variant = 5
sigma = 0.15
t = np.linspace(0, T, N, endpoint=False)
rng = np.random.default_rng(seed=variant)
x_clean = (1.5 + 0.7 * np.cos(2 * np.pi * 2 * t)) * np.sin(2 * np.pi * 24 * t)
noise = rng.normal(0, sigma, size=N)
x = x_clean + noise
np.savez("signal_data.npz", t=t, x=x)
data = np.load("signal_data.npz")
t = data["t"]
x = data["x"]
X = dft_matrix(x)

# comparing dft_matrix and fft_recursive with benchmarks and measuring time of it's executing
X_fft = fft_recursive(x)
X_ref = np.fft.fft(x)
print("DFT comparing with benchmark:", np.allclose(X, X_ref))
print("FFT comparing with benchmark:", np.allclose(X_fft, X_ref))
x_bench = rng.normal(size=1024)
t0 = time.perf_counter()
dft_matrix(x_bench)
t_dft = time.perf_counter() - t0
t0 = time.perf_counter()
fft_recursive(x_bench)
t_fft = time.perf_counter() - t0
print(f"Time for DFT: {t_dft * 1000:.2f} ms")
print(f"Time for FFT: {t_fft * 1000:.2f} ms")
print(f"Acceleration: {t_dft / t_fft:.1f}x")

rmse_max = 0.18
rmse_list = []
M_values = np.arange(1, N // 2 + 1)
for M in M_values:
    x_rec = idft_approx(X, M)
    rmse_list.append(np.sqrt(np.mean((x - x_rec) ** 2)))
rmse_values = np.array(rmse_list)
valid = M_values[rmse_values <= rmse_max]
M_opt = int(valid[0]) if valid.size > 0 else N // 2

# drawing graphs
M1, M2, rmse_max, fs = 20, 24, 0.18, N / T
x_rec_opt = idft_approx(X, M_opt)
fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(13, 8.5), layout="constrained")

# 1. Time-domain signals
ax1.scatter(t, x, s=10, color="0.6", label="Noisy signal x(t)")
for M, ls, c in [(M1, ":", "C1"), (M2, "--", "C2"), (M_opt, "-", "C0")]:
    ax1.plot(t, idft_approx(X, M), ls=ls, color=c, lw=1.6, label=f"M={M} (RMSE={rmse_values[M-1]:.3f})")
ax1.set(title="1. Signal Oscillogram", xlabel="Time t, s", ylabel="Amplitude, V")
ax1.legend(fontsize=8.5, ncol=2)

# 2. Amplitude spectrum
freqs = np.arange(N // 2 + 1) * (fs / N)
amp = np.abs(X[:N // 2 + 1]) / N
amp[1:-1] *= 2

ax2.bar(freqs, amp, width=0.8, color="steelblue", edgecolor="k", lw=0.4)
ax2.set(xlim=(0, fs / 2), ylim=(0, amp.max() * 1.25), title="2. Amplitude Spectrum", xlabel="Frequency f, Hz", ylabel="|X(f)|, V")
ax2.annotate(f"Carrier 24 Hz ({amp[24]:.2f} V)", xy=(24, amp[24]), xytext=(38, amp[24]*0.9),
             arrowprops=dict(arrowstyle="->"), fontweight="bold")
info = (f"np.allclose: DFT={np.allclose(X, X_ref)}, FFT={np.allclose(X_fft, X_ref)}\n"
        f"N=1024: DFT={t_dft*1e3:.1f} ms, FFT={t_fft*1e3:.1f} ms ({t_dft/t_fft:.1f}x)")
ax2.text(0.97, 0.95, info, transform=ax2.transAxes, va="top", ha="right", fontsize=8.5,
         bbox=dict(boxstyle="round", facecolor="whitesmoke", alpha=0.9))

# 3. RMSE vs Harmonics M
ax3.plot(M_values, rmse_values, label="RMSE(M)")
ax3.axhline(rmse_max, color="C3", ls="--", label=f"RMSE_max={rmse_max}")
ax3.scatter([M_opt], [rmse_values[M_opt - 1]], color="C2", zorder=5)
ax3.annotate(f"M_opt={M_opt} ({rmse_values[M_opt-1]:.4f})", xy=(M_opt, rmse_values[M_opt - 1]),
             xytext=(M_opt + 15, rmse_values[M_opt - 1] * 1.8), arrowprops=dict(arrowstyle="->"), fontweight="bold")
ax3.set(yscale="log", title="3. Reconstruction Error RMSE(M)", xlabel="Number of harmonics M", ylabel="RMSE, V")
ax3.legend(fontsize=8.5)

# 4. Residuals histogram
res = x - x_rec_opt
mu, std = res.mean(), res.std(ddof=1)
grid = np.linspace(res.min(), res.max(), 200)
ax4.hist(res, bins=18, density=True, color="lightgray", edgecolor="k", label="Residuals e")
ax4.plot(grid, np.exp(-0.5 * ((grid - mu) / std) ** 2) / (std * np.sqrt(2 * np.pi)),
         color="C3", lw=2, label=f"N({mu:.3f}, {std:.3f}²)")
ax4.set(title=f"4. Residuals Histogram (M_opt={M_opt})", xlabel="Error e, V", ylabel="Probability density")
ax4.legend(fontsize=8.5)

fig.savefig("fourier_analysis_report.png", dpi=300, bbox_inches="tight")
plt.show()
