"""
metrics.py — 量化誤差評估指標
"""

import numpy as np
from scipy.stats import kurtosis as scipy_kurtosis


def mse(x: np.ndarray, x_hat: np.ndarray) -> float:
    """Mean Squared Error"""
    return float(np.mean((x - x_hat) ** 2))


def snr_db(x: np.ndarray, x_hat: np.ndarray) -> float:
    """
    Signal-to-Noise Ratio (dB)
    SNR = 10 * log10( ||x||^2 / MSE )
    """
    signal_power = np.mean(x ** 2)
    noise_power  = mse(x, x_hat)
    if noise_power == 0:
        return float("inf")
    return float(10 * np.log10(signal_power / noise_power))


def cosine_similarity(x: np.ndarray, x_hat: np.ndarray) -> float:
    """Cosine similarity between original and reconstructed vector."""
    denom = np.linalg.norm(x) * np.linalg.norm(x_hat)
    if denom == 0:
        return 0.0
    return float(np.dot(x, x_hat) / denom)


def max_absolute_error(x: np.ndarray, x_hat: np.ndarray) -> float:
    """Max absolute error（最大單元誤差，受 outlier 影響大）"""
    return float(np.max(np.abs(x - x_hat)))


def kurtosis(x: np.ndarray) -> float:
    """
    Excess kurtosis（Fisher 定義，正態分布 = 0）。
    值越高代表分布越尖峰/重尾，outlier 越嚴重。
    """
    return float(scipy_kurtosis(x, fisher=True, bias=False))


def effective_bits(x: np.ndarray, bits: int) -> float:
    """
    有效位元數：實際量化步長 vs 理想步長的比值換算。
    若 outlier 使 scale 被撐大，有效位元數 < bits。

    effective_bits = log2(2 * qmax / (range_of_x / std_of_x) * std_of_x / scale)
    簡化計算：effective_bits = bits - log2(max|x| / std(x))
    """
    from quantize import symmetric_uniform_quantize
    _, scale = symmetric_uniform_quantize(x, bits)
    qmax = (1 << (bits - 1)) - 1
    ideal_scale = x.std() / qmax      # 假設最理想情況以 std 填滿量化範圍
    if ideal_scale == 0:
        return float(bits)
    return float(bits - np.log2(scale / ideal_scale))


def compute_all(x: np.ndarray, x_hat: np.ndarray, bits: int) -> dict:
    """一次回傳所有指標（dict）。"""
    return {
        "mse":              mse(x, x_hat),
        "snr_db":           snr_db(x, x_hat),
        "cosine_sim":       cosine_similarity(x, x_hat),
        "max_abs_err":      max_absolute_error(x, x_hat),
        "kurtosis_orig":    kurtosis(x),
        "effective_bits":   effective_bits(x, bits),
    }


# ---------------------------------------------------------------------------
# 自我測試
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    x = rng.standard_normal(1024)
    x[5] = 30.0    # outlier

    from quantize import quantize_dequantize
    for bits in (8, 4):
        x_hat = quantize_dequantize(x, bits)
        m = compute_all(x, x_hat, bits)
        print(f"\n--- bits={bits} ---")
        for k, v in m.items():
            print(f"  {k:20s}: {v:.4f}")
