# 旋轉量化（Rotation-based Quantization）實驗企畫書

## 1. 研究背景與動機

### 問題：Outlier 對量化的破壞

現代大型語言模型（LLM）的權重與激活值中，存在少量但數值極大的 **outlier**（異常值）。這些 outlier 使得量化範圍（quantization range）被迫拉大，導致絕大多數正常值的解析度下降，量化誤差（quantization error）顯著增加。

### 解法：先旋轉再量化

PolarQuant、QuaRot、SmoothQuant 等研究發現：透過對向量施加**正交旋轉矩陣**（如 Hadamard transform 或隨機正交矩陣），可以將 outlier 的能量均勻分散到所有維度，使得旋轉後的向量在統計上更接近均勻分布，從而大幅降低量化誤差。

### 本實驗目標

設計一組可重現的 Python 模擬實驗，定量比較：

| 方法 | 流程 |
|------|------|
| 直接量化 | 原始向量 → 量化 → 反量化 |
| 旋轉量化 | 原始向量 → 旋轉 → 量化 → 反量化 → 逆旋轉 |

---

## 2. 理論基礎

### 2.1 量化（Quantization）

對一個浮點向量 $\mathbf{x} \in \mathbb{R}^n$，對稱均勻量化為 $b$ bits：

$$\hat{x}_i = \text{round}\left(\frac{x_i}{\Delta}\right) \cdot \Delta, \quad \Delta = \frac{\max(|\mathbf{x}|)}{2^{b-1} - 1}$$

outlier 使 $\max(|\mathbf{x}|)$ 偏大，導致 $\Delta$ 過大，正常值精度喪失。

### 2.2 正交旋轉（Orthogonal Rotation）

設 $R \in \mathbb{R}^{n \times n}$ 為正交矩陣（$R^T R = I$），旋轉後：

$$\mathbf{y} = R \mathbf{x}$$

旋轉保范（norm-preserving）：$\|\mathbf{y}\|_2 = \|\mathbf{x}\|_2$

若 $R$ 選為 **Hadamard 矩陣**（縮放版），每個輸出分量都是所有輸入的均勻混合，outlier 被稀釋。

### 2.3 Hadamard 矩陣

$n = 2^k$ 時，Walsh-Hadamard 矩陣定義為：

$$H_1 = [1], \quad H_{2^k} = \frac{1}{\sqrt{2}} \begin{bmatrix} H_{2^{k-1}} & H_{2^{k-1}} \\ H_{2^{k-1}} & -H_{2^{k-1}} \end{bmatrix}$$

Fast Walsh-Hadamard Transform (FWHT) 可在 $O(n \log n)$ 完成。

---

## 3. 實驗設計

### 3.1 向量生成模型

模擬具有 outlier 的激活向量，設計三種場景：

| 場景 | 描述 | 參數 |
|------|------|------|
| **Sparse Outlier** | 少數維度極大值 | n=1024, k=4 個 outlier，幅度 ×20 |
| **Moderate Outlier** | 中等比例異常值 | n=1024, k=16 個 outlier，幅度 ×10 |
| **Heavy-tail** | 遵循重尾分布（Pareto/Laplace）| n=1024 |

生成公式（Sparse Outlier 範例）：
```
x ~ N(0, 1)  # 背景正常值
x[outlier_indices] += U(scale_min, scale_max)  # 注入 outlier
```

### 3.2 量化方案

比較兩種精度等級：

- **INT8**（8-bit）：$b = 8$，動態範圍較大
- **INT4**（4-bit）：$b = 4$，量化壓力更大，差異更明顯

### 3.3 旋轉方案

實作三種旋轉矩陣：

1. **Hadamard（FWHT）**：確定性，計算高效，理論性質好
2. **隨機正交矩陣（Random Orthogonal）**：從 $O(n)$ 均勻採樣（QR 分解法）
3. **Random Sign Flip + Hadamard（RHT）**：PolarQuant/QuaRot 採用的標準做法，先乘對角符號矩陣 $D$（$D_{ii} \in \{+1, -1\}$），再做 Hadamard

---

## 4. 實作規劃

### 4.1 模組結構

```
rotation_quant_experiment/
├── main.py                  # 主實驗流程
├── generate.py              # 向量生成
├── quantize.py              # 量化/反量化函數
├── rotation.py              # 旋轉矩陣實作
├── metrics.py               # 評估指標
└── visualize.py             # 繪圖輸出
```

### 4.2 核心函數

**generate.py**
```python
def generate_vector_with_outliers(n, num_outliers, outlier_scale, seed)
def generate_heavy_tail_vector(n, distribution='pareto', seed)
```

**quantize.py**
```python
def symmetric_uniform_quantize(x, bits)  -> (x_hat, scale)
def dequantize(x_int, scale)
def quantization_error(x_original, x_reconstructed)
```

**rotation.py**
```python
def hadamard_transform(x)           # FWHT，要求 n=2^k
def random_orthogonal_matrix(n, seed)
def random_hadamard_transform(x, seed)  # D * H，RHT
```

**metrics.py**
```python
def mse(x, x_hat)
def snr_db(x, x_hat)
def cosine_similarity(x, x_hat)
def kurtosis(x)                      # 衡量 outlier 程度
def entropy_of_quantized(x_int)      # 量化後熵（資訊利用率）
```

### 4.3 實驗流程（main.py）

```
for scenario in [sparse, moderate, heavy_tail]:
    for bits in [8, 4]:
        x = generate_vector(scenario)

        # 直接量化
        x_int, scale = quantize(x, bits)
        x_recon_direct = dequantize(x_int, scale)

        # Hadamard 旋轉量化
        y = hadamard_transform(x)
        y_int, scale_r = quantize(y, bits)
        y_recon = dequantize(y_int, scale_r)
        x_recon_had = inverse_hadamard(y_recon)

        # RHT 旋轉量化（隨機符號 + Hadamard）
        y_rht = rht_transform(x)
        ...
        x_recon_rht = inverse_rht(y_recon_rht)

        # 記錄指標
        record_metrics(x, x_recon_direct, x_recon_had, x_recon_rht)
```

---

## 5. 評估指標

| 指標 | 公式 / 說明 | 期望 |
|------|------------|------|
| **MSE** | $\frac{1}{n}\|\mathbf{x} - \hat{\mathbf{x}}\|^2$ | 越小越好 |
| **SNR (dB)** | $10 \log_{10}(\|\mathbf{x}\|^2 / \text{MSE})$ | 越大越好 |
| **Cosine Similarity** | $\frac{\mathbf{x}^T \hat{\mathbf{x}}}{\|\mathbf{x}\|\|\hat{\mathbf{x}}\|}$ | 越接近 1 越好 |
| **Max Absolute Error** | $\max_i |x_i - \hat{x}_i|$ | 反映 outlier 影響 |
| **Kurtosis（旋轉前後）** | 衡量分布峰度，outlier 指標 | 旋轉後應下降 |
| **Effective Bits** | $\log_2(\text{range} / \Delta_{\text{actual}})$ | 實際有效精度 |

---

## 6. 視覺化規劃

### 圖表 1：向量分布對比
- 原始向量直方圖 vs 旋轉後向量直方圖
- 清楚呈現 outlier 被稀釋的效果

### 圖表 2：量化誤差分布
- 每個維度的 $|x_i - \hat{x}_i|$（直接 vs 旋轉）
- 用顏色標示 outlier 位置

### 圖表 3：MSE/SNR 比較條形圖
- X 軸：場景 × 量化位數組合
- Y 軸：MSE（對數刻度）
- 分組：直接量化 / Hadamard / RHT

### 圖表 4：Bits 掃描曲線
- X 軸：量化位數（2, 3, 4, 5, 6, 7, 8）
- Y 軸：SNR (dB)
- 呈現在極低 bits 下旋轉的優勢更顯著

### 圖表 5：Outlier 比例掃描
- X 軸：outlier 比例（0.1%, 0.5%, 1%, 5%）
- Y 軸：MSE 改善比（旋轉量化 / 直接量化）

---

## 7. 預期結果假設

1. **INT4 下差異最顯著**：位數越低，outlier 的破壞比例越高，旋轉效果越明顯
2. **Sparse outlier 受益最大**：少數極端值被 Hadamard 均勻稀釋，改善最明顯
3. **RHT > Hadamard > 直接量化**：隨機符號翻轉進一步打破對稱性，理論更優
4. **旋轉後 Kurtosis 下降**：分布更接近 Gaussian，量化效率提升
5. **Cosine Similarity 的改善比 MSE 小**：旋轉保方向性，但重建精度仍受限

---

## 8. 技術依賴

```
numpy >= 1.24
scipy >= 1.10        # 正交矩陣生成（scipy.stats.ortho_group）
matplotlib >= 3.7
pandas >= 2.0        # 結果彙整表格
```

---

## 9. 驗證計畫

1. **正確性驗證**：對零 outlier 向量，直接量化 ≈ 旋轉量化（MSE 應相近）
2. **旋轉逆變換驗證**：$R^{-1}(R\mathbf{x}) = \mathbf{x}$，浮點誤差應 < $10^{-10}$
3. **量化範圍驗證**：INT8 旋轉後的 $\Delta$ 應 ≪ 直接量化的 $\Delta$
4. **再現性**：固定 seed，每次執行結果完全一致

---

## 10. 後續延伸方向

- **Block-wise quantization**：將向量分段，局部旋轉
- **Per-channel vs per-tensor**：不同量化粒度的旋轉效果
- **真實模型激活值測試**：使用 LLaMA / BERT 的中間層輸出驗證
- **矩陣量化**：從向量擴展到 Weight matrix 的旋轉量化（對應 QuaRot 原文設定）
