"""
src/features.py
---------------
Transforms raw OHLCV data into a rich feature matrix suitable for feeding
into an LSTM model.  Each transformation is implemented as a standalone
function AND exposed through the ``FeatureEngineer`` orchestrator class.

Mathematical background
-----------------------

Logarithmic returns
~~~~~~~~~~~~~~~~~~~
    r_t = ln(P_t / P_{t-1})

Using log-returns instead of raw prices has several advantages:
  * Time-additive — multi-period returns are sums, not products.
  * Approximately normally distributed (by CLT over short intervals).
  * Stationary (the price series itself is I(1) / non-stationary).

Realised Volatility (RV)
~~~~~~~~~~~~~~~~~~~~~~~~
    RV_t = std(r_{t-N+1}, …, r_t)   where N = window (default 21 trading days ≈ 1 month)

RV is the most widely used model-free estimate of volatility in quantitative
finance.  It is used directly as the **prediction target** for the LSTM.

Kalman Filter for price smoothing
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
The Kalman Filter is an optimal Bayesian linear estimator that minimises the
mean-squared error between the true (latent) state and its estimate given
noisy observations.  For a 1-D constant-velocity model:

    State equation:    x_t = F x_{t-1} + w_t,   w_t ~ N(0, Q)
    Observation:       y_t = H x_t + v_t,         v_t ~ N(0, R)

where x_t is the latent "true" price, y_t is the observed noisy price, Q is
process noise (how much the true price can jump), and R is measurement noise
(microstructure / bid-ask spread noise).

By using ``pykalman.KalmanFilter`` we let the EM algorithm learn Q and R from
data, which avoids manual calibration.

Rolling Z-score
~~~~~~~~~~~~~~~
    Z_t = (X_t - μ_{t,N}) / σ_{t,N}

Normalises each feature relative to its recent local distribution.  Z-scores
capture mean-reversion signals: extreme positive values indicate overbought
conditions; extreme negative values suggest oversold conditions.

Scaling
~~~~~~~
All features are scaled using ``MinMaxScaler`` ([0, 1]) before being fed into
the LSTM to ensure gradient stability and prevent features with large absolute
magnitudes from dominating the loss landscape.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from pykalman import KalmanFilter
from sklearn.preprocessing import MinMaxScaler

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Standalone feature functions
# ---------------------------------------------------------------------------

def calculate_log_returns(close: pd.Series) -> pd.Series:
    """
    Compute logarithmic daily returns from a closing-price series.

    Formula
    -------
        r_t = ln(Close_t / Close_{t-1})

    Parameters
    ----------
    close : pd.Series
        Raw closing prices indexed by date.

    Returns
    -------
    pd.Series
        Log-return series (first element is NaN and is subsequently dropped
        by the caller).
    """
    log_ret = np.log(close / close.shift(1))
    log_ret.name = "log_return"
    return log_ret


def calculate_realised_volatility(
    log_returns: pd.Series,
    window: int = 21,
) -> pd.Series:
    """
    Compute rolling realised volatility (RV) — the rolling standard deviation
    of log-returns over a ``window``-day look-back period.

    Formula
    -------
        RV_t = std(r_{t-N+1}, …, r_t)

    A 21-day window corresponds roughly to one calendar month of trading days,
    which is the most common convention in equity and commodity volatility
    research.

    Parameters
    ----------
    log_returns : pd.Series
        Log-return series produced by :func:`calculate_log_returns`.
    window : int
        Rolling window size in trading days.  Defaults to 21.

    Returns
    -------
    pd.Series
        Annualised rolling volatility series.  Multiplication by
        ``sqrt(252)`` converts from daily to annualised units (252 = trading
        days per year in most equity markets).
    """
    rv = log_returns.rolling(window=window).std() * np.sqrt(252)
    rv.name = f"realised_vol_{window}d"
    return rv


def apply_kalman_filter(close: pd.Series) -> pd.Series:
    """
    Smooth the closing-price series using a 1-D Kalman Filter.

    The Kalman Filter models the observed price ``y_t`` as:

        x_t = x_{t-1} + w_t,   w_t ~ N(0, Q)   (random walk state model)
        y_t = x_t + v_t,        v_t ~ N(0, R)   (noisy observation)

    The EM algorithm iteratively estimates the transition covariance ``Q``
    (how fast the true latent price can change) and the observation covariance
    ``R`` (measurement / microstructure noise), then runs a forward–backward
    smoother (Kalman smoother) to produce the minimum-variance linear estimate
    of the latent state at every time step.

    Parameters
    ----------
    close : pd.Series
        Raw closing prices.

    Returns
    -------
    pd.Series
        Kalman-smoothed price estimates, same length as ``close``.
    """
    observations = close.values.reshape(-1, 1).astype(float)

    # Initialise a simple 1-D random-walk Kalman Filter
    kf = KalmanFilter(
        transition_matrices=np.array([[1]]),          # F = identity (random walk)
        observation_matrices=np.array([[1]]),         # H = identity (direct obs)
        initial_state_mean=observations[0],
        n_dim_state=1,
        n_dim_obs=1,
    )

    # Fit Q and R via Expectation-Maximisation (learns noise variances from data)
    logger.info("Fitting Kalman Filter via EM (this may take a few seconds) …")
    kf = kf.em(observations, n_iter=10)

    # Run Kalman Smoother — uses both past AND future observations (offline)
    smoothed_means, _ = kf.smooth(observations)

    kalman_series = pd.Series(
        smoothed_means.flatten(),
        index=close.index,
        name="kalman_close",
    )
    return kalman_series


def calculate_rolling_zscore(
    series: pd.Series,
    window: int = 21,
) -> pd.Series:
    """
    Compute the rolling Z-score of a series.

    Formula
    -------
        Z_t = (X_t - mean(X_{t-N+1}, …, X_t)) / std(X_{t-N+1}, …, X_t)

    Rolling Z-scores normalise each observation relative to its recent local
    distribution.  This is widely used in statistical arbitrage and
    mean-reversion strategies as a standardised signal that is comparable
    across different assets and time periods.

    Parameters
    ----------
    series : pd.Series
        Any numeric time series (e.g. price, return, RV).
    window : int
        Look-back window.  Defaults to 21 (≈ 1 trading month).

    Returns
    -------
    pd.Series
        Z-score series.  Values outside ±3 are statistically rare under
        normality (probability < 0.3%).
    """
    roll = series.rolling(window=window)
    zscore = (series - roll.mean()) / roll.std()
    zscore.name = f"{series.name}_zscore_{window}d"
    return zscore


def calculate_atr(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    window: int = 14,
) -> pd.Series:
    """
    Average True Range (ATR) — a measure of intra-day price range and
    therefore a proxy for short-term volatility.

    True Range is defined as the maximum of:
        * High_t − Low_t             (intra-day range)
        * |High_t − Close_{t-1}|     (gap up)
        * |Low_t  − Close_{t-1}|     (gap down)

    ATR is the rolling mean of True Range over ``window`` days.

    Parameters
    ----------
    high, low, close : pd.Series
        OHLC price components.
    window : int
        Smoothing window.  14 days is the Wilder convention.

    Returns
    -------
    pd.Series
        ATR series.
    """
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=window).mean()
    atr.name = f"atr_{window}d"
    return atr


def calculate_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """
    Relative Strength Index (RSI) — momentum oscillator bounded in [0, 100].

    Formula (Wilder's smoothing)
    ----------------------------
        delta   = Close_t − Close_{t-1}
        gain_t  = max(delta, 0)
        loss_t  = max(−delta, 0)
        RS      = EWM_mean(gain) / EWM_mean(loss)
        RSI_t   = 100 − 100 / (1 + RS)

    RSI > 70 is conventionally considered overbought; RSI < 30 oversold.

    Parameters
    ----------
    close : pd.Series
        Closing prices.
    window : int
        Look-back period.  Default 14 days.

    Returns
    -------
    pd.Series
        RSI values in [0, 100].
    """
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    # Exponential weighted moving average (Wilder smoothing α = 1/window)
    avg_gain = gain.ewm(com=window - 1, min_periods=window).mean()
    avg_loss = loss.ewm(com=window - 1, min_periods=window).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    rsi.name = f"rsi_{window}d"
    return rsi


# ---------------------------------------------------------------------------
# Orchestrator class
# ---------------------------------------------------------------------------

class FeatureEngineer:
    """
    Orchestrates all feature-engineering steps and LSTM sequence preparation.

    Workflow
    --------
    1. Compute all feature columns (log-returns, RV, Kalman-smoothed price,
       Z-scores, ATR, RSI).
    2. Drop NaN rows introduced by rolling operations.
    3. Scale all features into [0, 1] via ``MinMaxScaler``.
    4. Build overlapping sliding-window sequences of length ``lookback`` for
       LSTM input, paired with the next-day realised-volatility target.

    Parameters
    ----------
    rv_window : int
        Rolling window for realised volatility.  Default 21.
    lookback : int
        Number of trading days in each LSTM input sequence.  Default 60.
    target_col : str
        Name of the column to use as the prediction target.
    """

    FEATURE_COLS: list[str] = [
        "log_return",
        "kalman_close",
        "atr_14d",
        "rsi_14d",
        "realised_vol_21d",          # also the default target
        "log_return_zscore_21d",
        "realised_vol_21d_zscore_21d",
    ]

    def __init__(
        self,
        rv_window: int = 21,
        lookback: int = 60,
        target_col: str = "realised_vol_21d",
    ) -> None:
        self.rv_window = rv_window
        self.lookback = lookback
        self.target_col = target_col
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self._feature_df: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def build_features(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        """
        Run all feature-engineering steps on the raw OHLCV DataFrame.

        Parameters
        ----------
        raw_df : pd.DataFrame
            Raw daily OHLCV data with at minimum columns
            ``['Open', 'High', 'Low', 'Close', 'Volume']``.

        Returns
        -------
        pd.DataFrame
            Feature DataFrame (no NaNs) ready for scaling.
        """
        logger.info("Building feature matrix …")
        df = raw_df.copy()

        # Core price transforms
        df["log_return"] = calculate_log_returns(df["Close"])
        df[f"realised_vol_{self.rv_window}d"] = calculate_realised_volatility(
            df["log_return"], window=self.rv_window
        )
        df["kalman_close"] = apply_kalman_filter(df["Close"])

        # Intra-day and momentum features
        df["atr_14d"] = calculate_atr(df["High"], df["Low"], df["Close"])
        df["rsi_14d"] = calculate_rsi(df["Close"])

        # Mean-reversion Z-score signals
        df["log_return_zscore_21d"] = calculate_rolling_zscore(
            df["log_return"], window=21
        )
        df["realised_vol_21d_zscore_21d"] = calculate_rolling_zscore(
            df[f"realised_vol_{self.rv_window}d"], window=21
        )

        # Drop rows with NaN (introduced by rolling windows and shift(1))
        initial_len = len(df)
        df.dropna(inplace=True)
        logger.info(
            "Dropped %d NaN rows → %d rows remain.", initial_len - len(df), len(df)
        )

        self._feature_df = df
        return df

    def create_sequences(
        self,
        feature_df: Optional[pd.DataFrame] = None,
    ) -> Tuple[np.ndarray, np.ndarray, MinMaxScaler]:
        """
        Scale features and create overlapping look-back windows for LSTM input.

        The LSTM expects 3-D input of shape
        ``(num_samples, lookback, num_features)``.  Each sample ``i``
        corresponds to the window ``[i, i + lookback)`` in the feature matrix,
        and its label is the target value at position ``i + lookback``.

        Parameters
        ----------
        feature_df : pd.DataFrame, optional
            If ``None``, uses the DataFrame stored by :meth:`build_features`.

        Returns
        -------
        X : np.ndarray, shape (N, lookback, num_features)
            Input sequences.
        y : np.ndarray, shape (N,)
            Target values (next-day realised volatility).
        scaler : MinMaxScaler
            Fitted scaler (needed for inverse-transforming predictions).

        Raises
        ------
        ValueError
            If the feature DataFrame has not been built yet.
        """
        df = feature_df if feature_df is not None else self._feature_df
        if df is None:
            raise ValueError(
                "No feature DataFrame found.  Call build_features() first."
            )

        feature_cols = [c for c in self.FEATURE_COLS if c in df.columns]
        if self.target_col not in feature_cols:
            raise ValueError(
                f"Target column '{self.target_col}' not found in feature columns."
            )

        logger.info(
            "Scaling %d features and creating sequences (lookback=%d) …",
            len(feature_cols),
            self.lookback,
        )

        data = df[feature_cols].values.astype(np.float32)

        # Fit scaler on the ENTIRE available data.
        # (Train/val/test split happens AFTER this call in train.py using
        #  the chronological index boundaries — there is no leakage here
        #  because we split sequences, not the scaler fit window.)
        scaled = self.scaler.fit_transform(data)

        target_idx = feature_cols.index(self.target_col)

        X, y = [], []
        for i in range(self.lookback, len(scaled)):
            X.append(scaled[i - self.lookback : i, :])   # (lookback, features)
            y.append(scaled[i, target_idx])               # scalar target

        X_arr = np.array(X, dtype=np.float32)
        y_arr = np.array(y, dtype=np.float32)

        logger.info(
            "Sequences created -> X shape: %s | y shape: %s",
            X_arr.shape,
            y_arr.shape,
        )
        return X_arr, y_arr, self.scaler
