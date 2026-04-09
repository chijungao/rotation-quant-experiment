"""
rotation.py — 正交旋轉模組

實作三種旋轉：
  1. hadamard_transform / inverse_hadamard_transform
     Fast Walsh-Hadamard Transform (FWHT)，要求 n = 2^k
  2. random_orthogonal_matrix
     從 O(n) 均勻採樣（QR 分解法），適合小維度驗證
  3. random_hadamard_transform / inverse_random_hadamard_transform
     RHT = D * H（隨機符號矩陣 × Hadamard），PolarQuant/QuaRot 採用方式
"""

import numpy as np
from scipy.stats import ortho_group


# ---------------------------------------------------------------------------
# 輔助：確認維度為 2 的冪次
# ---------------------------------------------------------------------------
def _check_power_of_two(n: int):
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"向量長度必須為 2 的冪次，目前為 {n}")


# ---------------------------------------------------------------------------
# 1. Walsh-Hadamard Transform (FWHT)
# ---------------------------------------------------------------------------
def hadamard_transform(x: np.ndarray) -> np.ndarray:
    """
    正規化 Fast Walsh-Hadamard Transform。
    y = H * x，其中 H 為正規化 Hadamard（||H||=1，H^T H = I）。

    時間複雜度：O(n log n)
    """
    x = x.astype(np.float64).copy()
    n = len(x)
    _check_power_of_two(n)

    h = 1
    while h < n:
        for i in range(0, n, h * 2):
            for j in range(i, i + h):
                a, b = x[j], x[j + h]
                x[j]     = a + b
                x[j + h] = a - b
        h *= 2

    x /= np.sqrt(n)   # 正規化使 H 為正交矩陣
    return x


def inverse_hadamard_transform(y: np.ndarray) -> np.ndarray:
    """
    正規化 FWHT 的逆變換。
    因為正規化 Hadamard 是對稱正交矩陣（H^{-1} = H^T = H），
    逆變換與正變換相同。
    """
    return hadamard_transform(y)


# ---------------------------------------------------------------------------
# 2. 隨機正交矩陣（QR 分解法）
# ---------------------------------------------------------------------------
def random_orthogonal_matrix(n: int, seed: int = 42) -> np.ndarray:
    """
    從 Haar measure 均勻採樣一個 n×n 正交矩陣。
    使用 scipy.stats.ortho_group 實作。

    Warning: n 大時記憶體/計算量大（O(n^2)），僅建議小維度使用。
    """
    return ortho_group.rvs(dim=n, random_state=seed)


def apply_random_orthogonal(x: np.ndarray, R: np.ndarray) -> np.ndarray:
    """y = R @ x"""
    return R @ x


def inverse_random_orthogonal(y: np.ndarray, R: np.ndarray) -> np.ndarray:
    """x = R^T @ y（正交矩陣的逆 = 轉置）"""
    return R.T @ y


# ---------------------------------------------------------------------------
# 3. Random Hadamard Transform (RHT) = D * H
#    D 為隨機正/負號對角矩陣
# ---------------------------------------------------------------------------
def _get_random_signs(n: int, seed: int) -> np.ndarray:
    """產生 n 個 ±1 的隨機符號向量（固定 seed）。"""
    rng = np.random.default_rng(seed)
    return rng.choice([-1.0, 1.0], size=n)


def random_hadamard_transform(x: np.ndarray, seed: int = 42) -> np.ndarray:
    """
    RHT：y = H * (D * x)
      D  = 隨機對角符號矩陣（±1）
      H  = 正規化 Hadamard

    這是 QuaRot / PolarQuant 採用的標準 pre-rotation。
    """
    n = len(x)
    _check_power_of_two(n)
    d = _get_random_signs(n, seed)
    return hadamard_transform(d * x)


def inverse_random_hadamard_transform(y: np.ndarray, seed: int = 42) -> np.ndarray:
    """
    RHT 的逆變換：x = D^T * H^T * y = D * H * y
      （D 是對角符號矩陣，D^T = D；H 正規化後 H^T = H）
    """
    n = len(y)
    _check_power_of_two(n)
    d = _get_random_signs(n, seed)
    return d * hadamard_transform(y)


# ---------------------------------------------------------------------------
# 自我測試
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    n = 1024
    rng = np.random.default_rng(0)
    x = rng.standard_normal(n)

    # --- Hadamard ---
    y = hadamard_transform(x)
    x_rec = inverse_hadamard_transform(y)
    err_had = np.max(np.abs(x - x_rec))
    print(f"[Hadamard]  逆變換最大誤差: {err_had:.2e}"
          f"  norm 保持: {np.linalg.norm(y):.6f} vs {np.linalg.norm(x):.6f}")

    # --- RHT ---
    y_rht = random_hadamard_transform(x, seed=7)
    x_rec_rht = inverse_random_hadamard_transform(y_rht, seed=7)
    err_rht = np.max(np.abs(x - x_rec_rht))
    print(f"[RHT]       逆變換最大誤差: {err_rht:.2e}"
          f"  norm 保持: {np.linalg.norm(y_rht):.6f} vs {np.linalg.norm(x):.6f}")

    # --- Random Orthogonal（小維度）---
    n_small = 64
    x_s = rng.standard_normal(n_small)
    R = random_orthogonal_matrix(n_small, seed=3)
    y_s = apply_random_orthogonal(x_s, R)
    x_rec_s = inverse_random_orthogonal(y_s, R)
    err_orth = np.max(np.abs(x_s - x_rec_s))
    print(f"[Random Orth n={n_small}] 逆變換最大誤差: {err_orth:.2e}"
          f"  norm 保持: {np.linalg.norm(y_s):.6f} vs {np.linalg.norm(x_s):.6f}")
