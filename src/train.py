"""
src/train.py
------------
End-to-end training script that wires together the data pipeline,
feature engineering, and model components.

Execution flow
--------------
1. Parse command-line arguments (ticker, dates, hyperparameters).
2. Fetch or load OHLCV data via ``DataPipeline``.
3. Build features via ``FeatureEngineer``.
4. Create LSTM sequences and perform a **chronological** train / val / test
   split to prevent data leakage.
5. Instantiate and train the model with ``EarlyStopping`` and
   ``ReduceLROnPlateau`` callbacks.
6. Evaluate on the held-out test set and log key metrics.
7. Save the trained model weights and generate a forecast-vs-actual plot.

Data-leakage note
-----------------
Financial time-series must NEVER be split randomly (sklearn's default
``train_test_split`` with ``shuffle=True``).  Random splitting allows
future information to appear in the training set (e.g., a data point from
day 500 in training, day 499 in the test set), leading to unrealistically
optimistic performance metrics.  We always split at fixed chronological
index boundaries:

    |←————————— 70% ——————————→|←—— 15% ——→|←—— 15% ——→|
    0                          train_end   val_end     end
                               (train)     (val)     (test)
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # headless backend (no display required)
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras

# ---------------------------------------------------------------------------
# Ensure the project root is on sys.path so `src` is importable when running
# this script directly (python src/train.py) from the project root.
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_pipeline import DataPipeline     # noqa: E402
from src.features import FeatureEngineer       # noqa: E402
from src.model import build_lstm_model         # noqa: E402

# ---------------------------------------------------------------------------
# Logging configuration
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(PROJECT_ROOT / "training.log", mode="w", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments for the training script.

    Returns
    -------
    argparse.Namespace
        Parsed arguments object.
    """
    parser = argparse.ArgumentParser(
        description="Train an LSTM volatility forecasting model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Data arguments
    parser.add_argument(
        "--ticker", type=str, default="^NSEI",
        help="Yahoo Finance ticker (e.g. '^NSEI', 'CL=F', 'AAPL')."
    )
    parser.add_argument(
        "--start-date", type=str, default="2010-01-01",
        help="Start date for historical data download (ISO-8601)."
    )
    parser.add_argument(
        "--end-date", type=str, default=None,
        help="End date for historical data download (defaults to today)."
    )
    parser.add_argument(
        "--use-cached", action="store_true",
        help="Load data from the cached CSV in /data instead of re-downloading."
    )

    # Feature arguments
    parser.add_argument(
        "--lookback", type=int, default=60,
        help="Number of trading days in each LSTM input sequence."
    )
    parser.add_argument(
        "--rv-window", type=int, default=21,
        help="Rolling window for realised volatility (trading days)."
    )

    # Model arguments
    parser.add_argument(
        "--lstm-units", type=int, nargs=3, default=[128, 64, 32],
        metavar=("U1", "U2", "U3"),
        help="Number of LSTM units in each of the three stacked layers."
    )
    parser.add_argument(
        "--dropout", type=float, default=0.2,
        help="Dropout rate applied after each LSTM block."
    )
    parser.add_argument(
        "--learning-rate", type=float, default=1e-3,
        help="Initial learning rate for the Adam optimiser."
    )

    # Training arguments
    parser.add_argument(
        "--epochs", type=int, default=100,
        help="Maximum number of training epochs."
    )
    parser.add_argument(
        "--batch-size", type=int, default=32,
        help="Mini-batch size."
    )
    parser.add_argument(
        "--train-ratio", type=float, default=0.70,
        help="Fraction of sequences allocated to the training set."
    )
    parser.add_argument(
        "--val-ratio", type=float, default=0.15,
        help="Fraction of sequences allocated to the validation set."
    )
    parser.add_argument(
        "--patience", type=int, default=15,
        help="EarlyStopping patience (epochs without val_loss improvement)."
    )
    parser.add_argument(
        "--model-path", type=str,
        default=str(PROJECT_ROOT / "volatility_lstm.keras"),
        help="Path to save the trained model weights."
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility."
    )

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Chronological train/val/test split
# ---------------------------------------------------------------------------

def chronological_split(
    X: np.ndarray,
    y: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> tuple[
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
]:
    """
    Split time-series sequences into train / validation / test sets
    **chronologically** to avoid data leakage.

    Parameters
    ----------
    X : np.ndarray, shape (N, lookback, features)
    y : np.ndarray, shape (N,)
    train_ratio : float
        Fraction allocated to training.
    val_ratio : float
        Fraction allocated to validation.  The remainder goes to test.

    Returns
    -------
    (X_train, y_train), (X_val, y_val), (X_test, y_test)

    Raises
    ------
    ValueError
        If the splits produce empty arrays.
    """
    n = len(X)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    X_train, y_train = X[:train_end], y[:train_end]
    X_val,   y_val   = X[train_end:val_end], y[train_end:val_end]
    X_test,  y_test  = X[val_end:], y[val_end:]

    for name, arr in [("train", X_train), ("val", X_val), ("test", X_test)]:
        if len(arr) == 0:
            raise ValueError(
                f"Split produced an empty {name} set.  "
                "Adjust the ratios or provide more data."
            )

    logger.info(
        "Chronological split -> train: %d | val: %d | test: %d",
        len(X_train), len(X_val), len(X_test),
    )
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


# ---------------------------------------------------------------------------
# Training callbacks
# ---------------------------------------------------------------------------

def build_callbacks(
    model_path: str,
    patience: int = 15,
) -> list[keras.callbacks.Callback]:
    """
    Construct the list of Keras training callbacks.

    Callbacks
    ---------
    * **ModelCheckpoint** — saves the best model (by ``val_loss``) to disk
      after every epoch.  Only overwrites when the metric improves.
    * **EarlyStopping** — halts training if ``val_loss`` does not improve for
      ``patience`` consecutive epochs, preventing overfitting to the training
      set and wasted compute.
    * **ReduceLROnPlateau** — halves the learning rate when ``val_loss``
      plateaus for ``patience // 2`` epochs, helping the model escape local
      minima in later training stages.
    * **TensorBoard** — writes training metrics to a log directory for
      visualisation with the TensorBoard dashboard.

    Parameters
    ----------
    model_path : str
        Absolute path where the best model checkpoint will be saved.
    patience : int
        Number of stagnant epochs before EarlyStopping triggers.

    Returns
    -------
    list[keras.callbacks.Callback]
    """
    log_dir = str(PROJECT_ROOT / "tb_logs")

    return [
        keras.callbacks.ModelCheckpoint(
            filepath=model_path,
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=patience // 2,
            min_lr=1e-6,
            verbose=1,
        ),
        keras.callbacks.TensorBoard(
            log_dir=log_dir,
            histogram_freq=0,
        ),
    ]


# ---------------------------------------------------------------------------
# Visualisation helpers
# ---------------------------------------------------------------------------

def plot_training_history(history: keras.callbacks.History) -> None:
    """
    Save a two-panel plot of training and validation loss / MAE curves.

    Parameters
    ----------
    history : keras.callbacks.History
        History object returned by ``model.fit()``.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss (MSE)
    axes[0].plot(history.history["loss"], label="Train Loss")
    axes[0].plot(history.history["val_loss"], label="Val Loss")
    axes[0].set_title("MSE Loss Over Epochs")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE")
    axes[0].legend()
    axes[0].grid(True)

    # MAE
    axes[1].plot(history.history["mae"], label="Train MAE")
    axes[1].plot(history.history["val_mae"], label="Val MAE")
    axes[1].set_title("MAE Over Epochs")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("MAE")
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plot_path = PROJECT_ROOT / "training_history.png"
    plt.savefig(plot_path, dpi=150)
    plt.close(fig)
    logger.info("Training history plot saved -> %s", plot_path)


def plot_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    split_label: str = "Test",
) -> None:
    """
    Save a line plot comparing actual vs. predicted volatility on the test set.

    Parameters
    ----------
    y_true : np.ndarray
        Ground-truth target values (scaled).
    y_pred : np.ndarray
        Model predictions (scaled).
    split_label : str
        Label for the plot title.
    """
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(y_true, label="Actual RV (scaled)", alpha=0.8)
    ax.plot(y_pred, label="Predicted RV (scaled)", alpha=0.8)
    ax.set_title(f"Realised Volatility Forecast — {split_label} Set")
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Scaled Realised Volatility")
    ax.legend()
    ax.grid(True)

    plt.tight_layout()
    plot_path = PROJECT_ROOT / f"forecast_{split_label.lower()}.png"
    plt.savefig(plot_path, dpi=150)
    plt.close(fig)
    logger.info("Forecast plot saved -> %s", plot_path)


# ---------------------------------------------------------------------------
# Main training routine
# ---------------------------------------------------------------------------

def main() -> None:
    """
    Main entry point: orchestrates data loading, feature engineering,
    model training, evaluation, and artefact persistence.
    """
    args = parse_args()

    # Reproducibility seeds
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    logger.info("=" * 70)
    logger.info("  Time-Series Volatility LSTM — Training Run")
    logger.info("  Ticker: %-10s | Lookback: %d | Epochs: %d",
                args.ticker, args.lookback, args.epochs)
    logger.info("=" * 70)

    # ------------------------------------------------------------------
    # Step 1: Data acquisition
    # ------------------------------------------------------------------
    pipeline = DataPipeline(
        ticker=args.ticker,
        start_date=args.start_date,
        end_date=args.end_date,
    )

    safe_ticker = args.ticker.replace("^", "").replace("=", "_")
    csv_path = PROJECT_ROOT / "data" / f"{safe_ticker}_raw.csv"

    if args.use_cached and csv_path.exists():
        logger.info("Loading cached data from %s …", csv_path)
        raw_df = pipeline.load_from_csv(csv_path)
    else:
        raw_df, saved_path = pipeline.fetch_and_save()
        logger.info("Raw data cached to %s", saved_path)

    # ------------------------------------------------------------------
    # Step 2: Feature engineering
    # ------------------------------------------------------------------
    engineer = FeatureEngineer(
        rv_window=args.rv_window,
        lookback=args.lookback,
    )

    feature_df = engineer.build_features(raw_df)
    X, y, scaler = engineer.create_sequences(feature_df)

    # ------------------------------------------------------------------
    # Step 3: Chronological train / val / test split
    # ------------------------------------------------------------------
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = chronological_split(
        X, y,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
    )

    # ------------------------------------------------------------------
    # Step 4: Build model
    # ------------------------------------------------------------------
    input_shape = (X_train.shape[1], X_train.shape[2])   # (lookback, features)

    model = build_lstm_model(
        input_shape=input_shape,
        units=tuple(args.lstm_units),
        dropout_rate=args.dropout,
        learning_rate=args.learning_rate,
    )

    # ------------------------------------------------------------------
    # Step 5: Train
    # ------------------------------------------------------------------
    logger.info("Starting training …")
    callbacks = build_callbacks(
        model_path=args.model_path,
        patience=args.patience,
    )

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        shuffle=False,   # preserve temporal order within each epoch
        verbose=1,
    )

    # ------------------------------------------------------------------
    # Step 6: Evaluate on the held-out test set
    # ------------------------------------------------------------------
    logger.info("Evaluating on the test set …")
    test_results = model.evaluate(X_test, y_test, verbose=0)
    metric_names = model.metrics_names

    logger.info("-" * 50)
    for name, value in zip(metric_names, test_results):
        logger.info("  Test %-10s : %.6f", name.upper(), value)
    logger.info("-" * 50)

    # ------------------------------------------------------------------
    # Step 7: Forecast plots
    # ------------------------------------------------------------------
    plot_training_history(history)

    y_pred_test = model.predict(X_test, verbose=0).flatten()
    plot_predictions(y_test, y_pred_test, split_label="Test")

    y_pred_val = model.predict(X_val, verbose=0).flatten()
    plot_predictions(y_val, y_pred_val, split_label="Validation")

    # ------------------------------------------------------------------
    # Step 8: Save final model (ModelCheckpoint already saved the best one;
    #          this ensures the final epoch weights are also available)
    # ------------------------------------------------------------------
    final_path = str(args.model_path).replace(".keras", "_final.keras")
    model.save(final_path)
    logger.info("Final model saved -> %s", final_path)
    logger.info("Training complete. Best checkpoint -> %s", args.model_path)


if __name__ == "__main__":
    main()
