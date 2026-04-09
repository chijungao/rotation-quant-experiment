# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Running the Experiment

```bash
cd rotation_quant_experiment
python main.py          # full experiment — generates results/ PNG figures + summary.csv
```

Run individual modules for targeted testing (each has a `__main__` self-test):

```bash
python generate.py      # verify vector generation for all 3 scenarios
python quantize.py      # verify quantization/dequantization correctness
python rotation.py      # verify inverse transform error < 2e-11 and norm preservation
python metrics.py       # verify all 6 metrics on a single vector with outlier
```

## Dependencies

No requirements file exists. Install manually:

```bash
pip install numpy scipy matplotlib pandas
```

## Architecture

The experiment compares three quantization approaches across three vector scenarios:

**Flow:**
```
generate.py → rotation.py → quantize.py → rotation.py (inverse) → metrics.py → visualize.py
```

**Quantization methods** (`main.py:run_all_methods`):
- **Direct**: `quantize(x)` → `dequantize`
- **Hadamard**: `H(x)` → `quantize` → `dequantize` → `H⁻¹` (H is its own inverse since it's symmetric orthogonal)
- **RHT**: `H(D·x)` → `quantize` → `dequantize` → `H⁻¹·D` (D = random ±1 diagonal; same seed required for forward/inverse)

**Key constraint**: Hadamard transform requires vector length `n = 2^k`. Default `n=1024`.

**RHT seed coupling**: `random_hadamard_transform(x, seed)` and `inverse_random_hadamard_transform(y, seed)` must use the same seed to recover the sign vector D. The global `SEED=42` in `main.py` is passed through.

**Scenarios** (`generate.py:SCENARIOS`):
- `sparse_outlier` — 4 outliers at ×20 scale injected into N(0,1) background
- `moderate_outlier` — 16 outliers at ×10 scale
- `heavy_tail` — Pareto(a=1.5) distribution with no explicit injection

**Metrics** (`metrics.py:compute_all`): Returns MSE, SNR (dB), cosine similarity, max absolute error, kurtosis, effective bits. `effective_bits` quantifies how many bits are wasted due to outlier-induced scale expansion.

**Output**: `results/summary.csv` + 14 PNG files (Fig1–5, with Fig1/Fig2 repeated per scenario/bits).
