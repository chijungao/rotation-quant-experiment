"""
generate.py — 向量生成模組
產生具有不同 outlier 特性的測試向量
"""

import numpy as np


def generate_sparse_outlier(n: int = 1024,
                             num_outliers: int = 4,
                             outlier_scale: float = 20.0,
                             seed: int = 42) -> np.ndarray:
    """
    大多數維度為 N(0,1)，少數維度疊加大幅值 outlier。

    Parameters
    ----------
    n             : 向量長度（建議為 2 的冪次，方便 Hadamard）
    num_outliers  : outlier 數量
    outlier_scale : outlier 幅度倍數（相對於背景標準差）
    seed          : 隨機種子

    Returns
    -------
    x : np.ndarray, shape (n,), float64
    """
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    outlier_idx = rng.choice(n, size=num_outliers, replace=False)
    x[outlier_idx] += rng.choice([-1, 1], size=num_outliers) * outlier_scale
    return x


def generate_moderate_outlier(n: int = 1024,
                               num_outliers: int = 16,
                               outlier_scale: float = 10.0,
                               seed: int = 42) -> np.ndarray:
    """中等比例 outlier（比 sparse 多但幅度小）。"""
    return generate_sparse_outlier(n, num_outliers, outlier_scale, seed)


def generate_heavy_tail(n: int = 1024,
                         distribution: str = "pareto",
                         seed: int = 42) -> np.ndarray:
    """
    重尾分布向量（無明確 outlier 注入，整體分布本身就有厚尾）。

    Parameters
    ----------
    distribution : 'pareto' | 'laplace'
    """
    rng = np.random.default_rng(seed)
    if distribution == "pareto":
        # Pareto(a=1.5)，去掉偏移使均值接近 0
        x = rng.pareto(a=1.5, size=n)
        x = x - x.mean()
    elif distribution == "laplace":
        x = rng.laplace(loc=0.0, scale=1.0, size=n)
    else:
        raise ValueError(f"Unknown distribution: {distribution}")
    return x.astype(np.float64)


# ---------------------------------------------------------------------------
# 場景字典，方便 main.py 迭代
# ---------------------------------------------------------------------------
SCENARIOS = {
    "sparse_outlier":   lambda seed: generate_sparse_outlier(seed=seed),
    "moderate_outlier": lambda seed: generate_moderate_outlier(seed=seed),
    "heavy_tail":       lambda seed: generate_heavy_tail(seed=seed),
}


# ---------------------------------------------------------------------------
# 自我測試
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    for name, fn in SCENARIOS.items():
        x = fn(seed=0)
        print(f"[{name}]  shape={x.shape}  mean={x.mean():.3f}"
              f"  std={x.std():.3f}  max={x.max():.3f}  min={x.min():.3f}")
