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

rmse_list = []
M_values = np.arange(1, N // 2 + 1)
for M in M_values:
    x_rec = idft_approx(X, M)
    rmse_list.append(np.sqrt(np.mean((x - x_rec) ** 2)))
rmse_values = np.array(rmse_list)
valid = M_values[rmse_values <= 0.18]
M_opt = int(valid[0]) if valid.size > 0 else N // 2