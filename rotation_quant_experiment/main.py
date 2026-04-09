"""
main.py — 旋轉量化實驗主流程

執行：
    cd rotation_quant_experiment
    python main.py

輸出：
    results/  目錄下各圖表 PNG 檔
    results/summary.csv  所有指標彙整
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # 無顯示器環境下也能輸出 PNG

# 確保 import 路徑正確（從此目錄執行）
sys.path.insert(0, os.path.dirname(__file__))

from generate  import generate_sparse_outlier, generate_moderate_outlier, generate_heavy_tail
from quantize  import symmetric_uniform_quantize, dequantize
from rotation  import (hadamard_transform, inverse_hadamard_transform,
                        random_hadamard_transform, inverse_random_hadamard_transform)
from metrics   import compute_all
import visualize as viz

# ---------------------------------------------------------------------------
# 設定
# ---------------------------------------------------------------------------
SEED       = 42
N          = 1024        # 向量長度（2^10）
BITS_LIST  = [8, 4]
OUT_DIR    = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(OUT_DIR, exist_ok=True)

SCENARIOS = {
    "sparse_outlier":   generate_sparse_outlier(N, num_outliers=4,  outlier_scale=20.0, seed=SEED),
    "moderate_outlier": generate_moderate_outlier(N, num_outliers=16, outlier_scale=10.0, seed=SEED),
    "heavy_tail":       generate_heavy_tail(N, distribution="pareto", seed=SEED),
}

# ---------------------------------------------------------------------------
# 輔助：對一個向量執行三種方法的量化，回傳重建向量
# ---------------------------------------------------------------------------
def run_all_methods(x: np.ndarray, bits: int, seed: int = SEED):
    results = {}

    # 1. 直接量化
    x_int, scale = symmetric_uniform_quantize(x, bits)
    results["Direct"] = dequantize(x_int, scale)

    # 2. Hadamard 旋轉量化
    y_had = hadamard_transform(x)
    y_int, scale_h = symmetric_uniform_quantize(y_had, bits)
    y_rec = dequantize(y_int, scale_h)
    results["Hadamard"] = inverse_hadamard_transform(y_rec)

    # 3. RHT 旋轉量化
    y_rht = random_hadamard_transform(x, seed=seed)
    y_int2, scale_r = symmetric_uniform_quantize(y_rht, bits)
    y_rec2 = dequantize(y_int2, scale_r)
    results["RHT"] = inverse_random_hadamard_transform(y_rec2, seed=seed)

    return results


# ---------------------------------------------------------------------------
# 主實驗迴圈
# ---------------------------------------------------------------------------
def main():
    records = []

    for scenario, x in SCENARIOS.items():
        print(f"\n{'='*55}")
        print(f" Scenario: {scenario}  (n={len(x)}, kurtosis={float(np.array(x).std()):.2f})")
        print(f"{'='*55}")

        # --- Fig 1：分布直方圖（只需做一次，與 bits 無關）---
        x_had_full = hadamard_transform(x)
        x_rht_full = random_hadamard_transform(x, seed=SEED)
        viz.plot_distribution(
            x, x_had_full, x_rht_full,
            scenario=scenario,
            save_path=os.path.join(OUT_DIR, f"fig1_dist_{scenario}.png"),
        )
        plt_close()

        for bits in BITS_LIST:
            recons = run_all_methods(x, bits)

            for method, x_hat in recons.items():
                m = compute_all(x, x_hat, bits)
                m.update({"scenario": scenario, "bits": bits, "method": method})
                records.append(m)
                print(f"  [{method:8s} INT{bits}]  "
                      f"SNR={m['snr_db']:6.2f} dB  "
                      f"MSE={m['mse']:.4e}  "
                      f"CosSim={m['cosine_sim']:.6f}")

            # --- Fig 2：逐維度誤差（比較 Direct vs RHT）---
            viz.plot_error_per_dim(
                x,
                x_hat_direct=recons["Direct"],
                x_hat_rot=recons["RHT"],
                scenario=scenario,
                bits=bits,
                rot_label="RHT",
                save_path=os.path.join(OUT_DIR, f"fig2_errdim_{scenario}_int{bits}.png"),
            )
            plt_close()

    # --- DataFrame 彙整 ---
    df = pd.DataFrame(records)
    df.to_csv(os.path.join(OUT_DIR, "summary.csv"), index=False)
    print(f"\n[結果已存至 {OUT_DIR}/summary.csv]")

    # --- Fig 3：MSE/SNR 條形圖 ---
    for metric in ("snr_db", "mse"):
        viz.plot_bar_comparison(
            df, metric=metric,
            save_path=os.path.join(OUT_DIR, f"fig3_bar_{metric}.png"),
        )
        plt_close()

    # --- Fig 4：Bits 掃描（用 sparse_outlier 場景）---
    _bits_sweep()

    # --- Fig 5：Outlier 比例掃描 ---
    _outlier_ratio_sweep()

    print("\n[所有圖表已存至 results/ 目錄]")


# ---------------------------------------------------------------------------
# Fig 4 helper：bits 掃描
# ---------------------------------------------------------------------------
def _bits_sweep():
    bits_arr = np.arange(2, 9)
    x = SCENARIOS["sparse_outlier"]
    snr_dict = {m: [] for m in ("Direct", "Hadamard", "RHT")}

    for b in bits_arr:
        recons = run_all_methods(x, int(b))
        for method, x_hat in recons.items():
            snr_dict[method].append(
                float(np.nan_to_num(
                    10 * np.log10(np.mean(x**2) / np.mean((x - x_hat)**2)),
                    nan=0.0, posinf=60.0
                ))
            )

    viz.plot_bits_sweep(
        bits_arr, snr_dict,
        scenario="sparse_outlier",
        save_path=os.path.join(OUT_DIR, "fig4_bits_sweep.png"),
    )
    plt_close()


# ---------------------------------------------------------------------------
# Fig 5 helper：outlier 比例掃描
# ---------------------------------------------------------------------------
def _outlier_ratio_sweep():
    n = N
    ratios = np.array([0.001, 0.005, 0.01, 0.02, 0.05, 0.10])
    bits = 4
    imp_had, imp_rht = [], []

    for ratio in ratios:
        k = max(1, int(n * ratio))
        x = generate_sparse_outlier(n, num_outliers=k, outlier_scale=20.0, seed=SEED)
        recons = run_all_methods(x, bits)
        mse_direct = float(np.mean((x - recons["Direct"]) ** 2))
        mse_had    = float(np.mean((x - recons["Hadamard"]) ** 2))
        mse_rht    = float(np.mean((x - recons["RHT"]) ** 2))
        imp_had.append(mse_direct / (mse_had + 1e-15))
        imp_rht.append(mse_direct / (mse_rht + 1e-15))

    viz.plot_outlier_ratio_sweep(
        ratios,
        np.array(imp_had),
        np.array(imp_rht),
        bits=bits,
        save_path=os.path.join(OUT_DIR, "fig5_outlier_ratio.png"),
    )
    plt_close()


# ---------------------------------------------------------------------------
# 關閉圖（避免記憶體累積）
# ---------------------------------------------------------------------------
def plt_close():
    import matplotlib.pyplot as plt
    plt.close("all")


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    main()
