"""
quantize.py — 對稱均勻量化模組
支援任意 bit 寬，回傳整數碼與 scale；dequantize 還原浮點。
"""

import numpy as np


def symmetric_uniform_quantize(x: np.ndarray, bits: int):
    """
    對稱均勻量化（per-tensor absmax scaling）。

    量化步驟：
        scale = max(|x|) / (2^(bits-1) - 1)
        x_int = clamp(round(x / scale), -qmax, qmax)

    Parameters
    ----------
    x    : 原始浮點向量
    bits : 量化位元數（e.g. 8 or 4）

    Returns
    -------
    x_int : np.ndarray (int32)  量化整數碼
    scale : float               scale factor
    """
    qmax = (1 << (bits - 1)) - 1          # 2^(b-1) - 1
    abs_max = np.max(np.abs(x))

    if abs_max == 0.0:
        return np.zeros_like(x, dtype=np.int32), 1.0

    scale = abs_max / qmax
    x_int = np.round(x / scale).astype(np.int32)
    x_int = np.clip(x_int, -qmax, qmax)
    return x_int, scale


def dequantize(x_int: np.ndarray, scale: float) -> np.ndarray:
    """
    反量化：x_hat = x_int * scale

    Parameters
    ----------
    x_int : 量化整數碼
    scale : symmetric_uniform_quantize 回傳的 scale

    Returns
    -------
    x_hat : np.ndarray (float64)
    """
    return x_int.astype(np.float64) * scale


def quantize_dequantize(x: np.ndarray, bits: int) -> np.ndarray:
    """一步完成量化 → 反量化（方便計算誤差）。"""
    x_int, scale = symmetric_uniform_quantize(x, bits)
    return dequantize(x_int, scale)


# ---------------------------------------------------------------------------
# 自我測試
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    x = rng.standard_normal(16)
    x[3] = 25.0   # 注入一個 outlier

    for bits in (8, 4):
        x_int, scale = symmetric_uniform_quantize(x, bits)
        x_hat = dequantize(x_int, scale)
        mse = np.mean((x - x_hat) ** 2)
        print(f"bits={bits}  scale={scale:.4f}  MSE={mse:.6f}")
        print(f"  x    : {x[:6].round(3)}")
        print(f"  x_hat: {x_hat[:6].round(3)}")
