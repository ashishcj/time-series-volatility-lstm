# 📈 Time-Series Volatility & Price Forecasting Model

A production-grade deep learning system for predicting **asset realised volatility** and **price directional movements** using advanced feature engineering and stacked LSTM neural networks.

---

## Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Mathematical Concepts](#mathematical-concepts)
  - [Logarithmic Returns](#1-logarithmic-returns)
  - [Realised Volatility](#2-realised-volatility)
  - [Kalman Filter](#3-kalman-filter-price-smoothing)
  - [Rolling Z-Score](#4-rolling-z-score)
- [Neural Network Architecture](#neural-network-architecture)
- [Installation](#installation)
- [Usage](#usage)
  - [Basic Run](#basic-run)
  - [Custom Parameters](#custom-parameters)
  - [Using Cached Data](#using-cached-data)
- [Training Outputs](#training-outputs)
- [Design Principles](#design-principles)
- [Extending the Project](#extending-the-project)

---

## Overview

This project implements a complete machine-learning pipeline targeting two interrelated problems in quantitative finance:

| Problem | Target | Model Output |
|---------|--------|-------------|
| **Volatility Forecasting** | Next-day Realised Volatility (RV) | Scalar regression (scaled [0,1]) |
| **Signal Engineering** | Mean-reversion signals via Z-scores | Feature for downstream classifiers |

The pipeline is fully modular — each concern (data fetching, feature engineering, model architecture, training) lives in a dedicated Python module, allowing individual components to be replaced or extended without touching the rest.

---

## Project Structure

```
time-series-forecasting/
├── data/                    # Auto-populated by DataPipeline.save()
│   └── <TICKER>_raw.csv     # Raw OHLCV data cached here
├── src/
│   ├── __init__.py          # Public package API
│   ├── data_pipeline.py     # yfinance data fetching & persistence
│   ├── features.py          # Feature engineering & LSTM sequence creation
│   ├── model.py             # LSTM model architecture definitions
│   └── train.py             # End-to-end training orchestrator (CLI entry point)
├── requirements.txt         # Python dependencies
├── training.log             # Auto-generated training log
├── training_history.png     # Loss / MAE curves (auto-generated)
├── forecast_test.png        # Actual vs. predicted (test set, auto-generated)
└── volatility_lstm.keras    # Best model checkpoint (auto-generated)
```

---

## Mathematical Concepts

### 1. Logarithmic Returns

$$r_t = \ln\!\left(\frac{P_t}{P_{t-1}}\right)$$

Log-returns are preferred over simple returns in quantitative finance for three reasons:

- **Time-additivity**: Multi-period log-returns are a simple sum, whereas simple returns require multiplication.
- **Near-normality**: By the Central Limit Theorem, sums of log-returns approach a Gaussian distribution over longer horizons.
- **Stationarity**: Unlike the raw price series (which is typically I(1) / non-stationary), log-returns fluctuate around a constant mean, satisfying the stationarity assumptions of most statistical models.

---

### 2. Realised Volatility

$$\text{RV}_t = \sqrt{\frac{252}{N} \sum_{i=t-N+1}^{t} r_i^2} \approx \sigma_t^{\text{annual}}$$

In practice we use the rolling standard deviation scaled by $\sqrt{252}$ (trading days per year):

$$\text{RV}_t = \text{std}(r_{t-N+1}, \ldots, r_t) \times \sqrt{252}$$

A 21-day window ($N = 21$) corresponds to approximately one calendar month of trading activity — the most common convention in equity and commodity vol research (e.g. VIX methodology).

**Why predict RV?**  
Volatility forecasts are inputs to option pricing (Black-Scholes sigma), portfolio risk budgeting (mean-variance optimisation), and Value-at-Risk (VaR) calculations.

---

### 3. Kalman Filter — Price Smoothing

The observed closing price $y_t$ is modelled as a noisy measurement of the true (latent) price $x_t$:

$$x_t = x_{t-1} + w_t, \quad w_t \sim \mathcal{N}(0, Q) \quad \text{(state / process model)}$$
$$y_t = x_t + v_t, \quad v_t \sim \mathcal{N}(0, R) \quad \text{(observation model)}$$

The **Kalman Gain** $K_t$ determines how much weight to give the new observation vs. the prior prediction:

$$K_t = P_{t|t-1} H^\top (H P_{t|t-1} H^\top + R)^{-1}$$

The **state update** (filtering step):
$$\hat{x}_{t|t} = \hat{x}_{t|t-1} + K_t (y_t - H \hat{x}_{t|t-1})$$

We use `pykalman` which learns $Q$ and $R$ from data via **Expectation-Maximisation**, removing the need for manual noise calibration. The backward **Kalman Smoother** pass (RTS smoother) then refines every estimate using all available observations — producing the minimum-variance linear estimate of the latent price series.

The smoothed price `kalman_close` is used as a denoised feature alongside the raw close, allowing the LSTM to reason about both the noisy market signal and the estimated underlying trend simultaneously.

---

### 4. Rolling Z-Score

$$Z_t = \frac{X_t - \mu_{t,N}}{\sigma_{t,N}}$$

where $\mu_{t,N}$ and $\sigma_{t,N}$ are the rolling mean and standard deviation over the past $N$ days.

Rolling Z-scores:
- **Normalise** each feature relative to its recent local distribution, making signals comparable across different market regimes.
- Encode **mean-reversion** information: $Z > +2$ indicates a historically extreme high (potential reversal), $Z < -2$ indicates extreme low.
- Are computed for both `log_return` and `realised_vol` to give the model separate magnitude and regime signals.

---

## Neural Network Architecture

```
Input: (batch, 60, 7)                 ← 60-day lookback, 7 features
         │
  LSTM(128, return_sequences=True)    ← Captures long-range temporal patterns
  Dropout(0.2)                        ← Regularisation
         │
  LSTM(64, return_sequences=True)     ← Mid-level temporal abstraction
  Dropout(0.2)
         │
  LSTM(32, return_sequences=False)    ← Collapses time dimension
  Dropout(0.2)
         │
  Dense(16, activation='relu')        ← Non-linear feature compression
         │
  Dense(1, activation='linear')       ← Scalar volatility forecast
         │
Output: (batch, 1)
```

**Why stacked LSTMs?**  
Each LSTM layer learns features at a different temporal scale. The first layer might capture day-to-day momentum; the second might capture weekly regime signals; the third synthesises multi-week patterns into a compact representation.

**Loss function**: Mean Squared Error (MSE) — penalises large forecast errors quadratically, which is appropriate for risk management applications where large underestimates of volatility are especially costly.

**Optimizer**: Adam with `lr=1e-3`, combined with `ReduceLROnPlateau` to automatically decay the learning rate when validation loss plateaus.

---

## Installation

**Prerequisites**: Python **3.9 – 3.12** (TensorFlow stable builds are not yet available for Python 3.13+), pip

> **⚠️ Python 3.13+ users**: TensorFlow's official wheel builds currently top out at Python 3.12. 
> Use [pyenv-win](https://github.com/pyenv-win/pyenv-win) to install Python 3.12 side-by-side:
> ```powershell
> # Install pyenv-win (run in PowerShell as Admin)
> Invoke-WebRequest -UseBasicParsing -Uri https://pyenv-win.github.io/pyenv-win/install.ps1 | Invoke-Expression
> pyenv install 3.12.9
> pyenv local 3.12.9          # pins 3.12 for this project directory only
> python -m venv .venv
> ```

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd time-series-forecasting

# 2. (Recommended) Create a Python 3.12 virtual environment
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

> **GPU support**: If you have an NVIDIA GPU, install the GPU-enabled TensorFlow build instead:
> ```bash
> pip install tensorflow[and-cuda]
> ```

---

## Usage

### Basic Run

Train on Nifty 50 with default hyperparameters:

```bash
python -m src.train
```

or equivalently:

```bash
python src/train.py
```

### Custom Parameters

```bash
python src/train.py \
  --ticker "CL=F" \
  --start-date "2015-01-01" \
  --end-date "2024-12-31" \
  --lookback 60 \
  --lstm-units 256 128 64 \
  --dropout 0.3 \
  --epochs 200 \
  --batch-size 64 \
  --learning-rate 0.0005 \
  --patience 20 \
  --model-path "models/crude_oil_lstm.keras"
```

### Using Cached Data

After the first run, skip the network download:

```bash
python src/train.py --use-cached --ticker "^NSEI"
```

### Full CLI Reference

```
usage: train.py [-h] [--ticker TICKER] [--start-date START_DATE]
                [--end-date END_DATE] [--use-cached] [--lookback LOOKBACK]
                [--rv-window RV_WINDOW] [--lstm-units U1 U2 U3]
                [--dropout DROPOUT] [--learning-rate LEARNING_RATE]
                [--epochs EPOCHS] [--batch-size BATCH_SIZE]
                [--train-ratio TRAIN_RATIO] [--val-ratio VAL_RATIO]
                [--patience PATIENCE] [--model-path MODEL_PATH] [--seed SEED]
```

---

## Training Outputs

| File | Description |
|------|-------------|
| `data/<TICKER>_raw.csv` | Raw OHLCV data from Yahoo Finance |
| `training.log` | Full timestamped training log |
| `training_history.png` | MSE and MAE curves over epochs |
| `forecast_test.png` | Actual vs. predicted RV on the test set |
| `forecast_validation.png` | Actual vs. predicted RV on the validation set |
| `volatility_lstm.keras` | Best checkpoint (lowest val_loss) |
| `volatility_lstm_final.keras` | Final epoch weights |
| `tb_logs/` | TensorBoard event files (`tensorboard --logdir tb_logs`) |

---

## Design Principles

| Principle | Implementation |
|-----------|---------------|
| **No data leakage** | Chronological 70/15/15 split; scaler is applied globally after split indices are determined by sequence position |
| **Reproducibility** | `--seed` sets both NumPy and TensorFlow random seeds |
| **Modular architecture** | Each concern in a dedicated module; callable independently |
| **PEP-8 compliance** | All files pass `flake8` at default settings |
| **Type-annotated** | All functions use Python 3.10+ type hints |
| **Fully documented** | Every public function has a NumPy-style docstring with maths rationale |

---

## Extending the Project

- **Add features**: Add new functions to `features.py` and append column names to `FeatureEngineer.FEATURE_COLS`.
- **Change target**: Pass `target_col="log_return"` to `FeatureEngineer` to forecast returns instead of volatility.
- **Try bidirectional LSTM**: Import `build_bidirectional_lstm_model` from `src/model.py` in `train.py`.
- **Multi-asset training**: Wrap `DataPipeline` in a loop over multiple tickers and concatenate feature matrices.
- **Hyperparameter search**: Wrap `main()` with [Keras Tuner](https://keras.io/keras_tuner/) or [Optuna](https://optuna.org/) for automated HPO.

---

*Built with TensorFlow/Keras · pykalman · yfinance · scikit-learn · pandas · NumPy · matplotlib*
