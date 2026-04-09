"""
visualize.py — 實驗結果視覺化

圖表：
  Fig 1  分布對比（原始 vs 旋轉後）直方圖
  Fig 2  量化誤差分布（逐維度 |error|）
  Fig 3  MSE/SNR 條形圖（方法 × 場景 × bits）
  Fig 4  Bits 掃描曲線（SNR vs bits）
  Fig 5  Outlier 比例掃描（MSE 改善比 vs outlier 比例）
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import pandas as pd

# 統一設定字體（避免中文亂碼用英文標籤）
plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "figure.dpi": 120,
})

METHOD_COLORS = {
    "Direct":   "#E74C3C",
    "Hadamard": "#2ECC71",
    "RHT":      "#3498DB",
}

# ---------------------------------------------------------------------------
# Fig 1：分布直方圖
# ---------------------------------------------------------------------------
def plot_distribution(x_orig: np.ndarray,
                       x_had: np.ndarray,
                       x_rht: np.ndarray,
                       scenario: str,
                       save_path: str = None):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=False)
    datasets = [("Original", x_orig), ("After Hadamard", x_had), ("After RHT", x_rht)]
    colors   = ["#E74C3C", "#2ECC71", "#3498DB"]

    for ax, (title, data), color in zip(axes, datasets, colors):
        ax.hist(data, bins=60, color=color, alpha=0.75, edgecolor="none")
        ax.set_title(f"{title}\nkurt={float(np.array(data).std()):.2f}  "
                     f"max|x|={np.max(np.abs(data)):.2f}")
        ax.set_xlabel("Value")
        ax.set_ylabel("Count")

    fig.suptitle(f"Distribution Comparison — {scenario}", fontweight="bold")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
# Fig 2：逐維度量化誤差
# ---------------------------------------------------------------------------
def plot_error_per_dim(x: np.ndarray,
                        x_hat_direct: np.ndarray,
                        x_hat_rot: np.ndarray,
                        outlier_indices: np.ndarray = None,
                        scenario: str = "",
                        bits: int = 4,
                        rot_label: str = "Rotation",
                        save_path: str = None):
    fig, axes = plt.subplots(2, 1, figsize=(14, 6), sharex=True)
    dims = np.arange(len(x))

    for ax, x_hat, label, color in zip(
        axes,
        [x_hat_direct, x_hat_rot],
        [f"Direct (INT{bits})", f"{rot_label} (INT{bits})"],
        ["#E74C3C", "#2ECC71"],
    ):
        err = np.abs(x - x_hat)
        ax.bar(dims, err, width=1.0, color=color, alpha=0.6, label=label)
        if outlier_indices is not None:
            ax.scatter(outlier_indices, err[outlier_indices],
                       color="black", zorder=5, s=30, label="Outlier positions")
        ax.set_ylabel("|error|")
        ax.legend(loc="upper right")
        ax.set_yscale("log")

    axes[-1].set_xlabel("Dimension index")
    fig.suptitle(f"Per-dimension Quantization Error — {scenario}", fontweight="bold")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
# Fig 3：MSE/SNR 條形圖
# ---------------------------------------------------------------------------
def plot_bar_comparison(df: pd.DataFrame,
                         metric: str = "snr_db",
                         save_path: str = None):
    """
    df 欄位需包含：scenario, bits, method, <metric>
    """
    scenarios = df["scenario"].unique()
    bits_list = sorted(df["bits"].unique())
    methods   = df["method"].unique()

    n_groups = len(scenarios) * len(bits_list)
    x_pos    = np.arange(n_groups)
    width    = 0.22
    offsets  = np.linspace(-width, width, len(methods))

    fig, ax = plt.subplots(figsize=(max(10, n_groups * 1.2), 5))
    x_labels = [f"{s}\nINT{b}" for s in scenarios for b in bits_list]

    for i, method in enumerate(methods):
        vals = []
        for scenario in scenarios:
            for bits in bits_list:
                row = df[(df["scenario"] == scenario) &
                         (df["bits"] == bits) &
                         (df["method"] == method)]
                vals.append(row[metric].values[0] if len(row) else 0.0)
        ax.bar(x_pos + offsets[i], vals, width=width,
               label=method, color=METHOD_COLORS.get(method, "gray"), alpha=0.85)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels, fontsize=9)
    ax.set_ylabel(metric.upper())
    ax.set_title(f"{metric.upper()} Comparison by Scenario & Bits", fontweight="bold")
    ax.legend()
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
# Fig 4：Bits 掃描曲線
# ---------------------------------------------------------------------------
def plot_bits_sweep(bits_arr: np.ndarray,
                    snr_dict: dict,
                    scenario: str = "",
                    save_path: str = None):
    """
    snr_dict = {"Direct": [...], "Hadamard": [...], "RHT": [...]}
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    for method, snrs in snr_dict.items():
        ax.plot(bits_arr, snrs, marker="o",
                label=method, color=METHOD_COLORS.get(method, "gray"), linewidth=2)
    ax.set_xlabel("Quantization Bits")
    ax.set_ylabel("SNR (dB)")
    ax.set_title(f"SNR vs Bits — {scenario}", fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
# Fig 5：Outlier 比例掃描
# ---------------------------------------------------------------------------
def plot_outlier_ratio_sweep(ratios: np.ndarray,
                              improvement_had: np.ndarray,
                              improvement_rht: np.ndarray,
                              bits: int = 4,
                              save_path: str = None):
    """
    improvement = MSE(direct) / MSE(rotation)
    值 > 1 代表旋轉後 MSE 更小（改善）
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ratios * 100, improvement_had, marker="s",
            label="Hadamard", color=METHOD_COLORS["Hadamard"], linewidth=2)
    ax.plot(ratios * 100, improvement_rht, marker="^",
            label="RHT", color=METHOD_COLORS["RHT"], linewidth=2)
    ax.axhline(1.0, color="gray", linestyle="--", alpha=0.6, label="No improvement")
    ax.set_xlabel("Outlier Ratio (%)")
    ax.set_ylabel("MSE Improvement Ratio (Direct / Rotation)")
    ax.set_title(f"MSE Improvement vs Outlier Ratio (INT{bits})", fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig
