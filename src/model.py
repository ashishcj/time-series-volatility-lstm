"""
src/model.py
------------
Defines the deep-learning architecture used for time-series volatility
and price-direction forecasting.

Architecture rationale
----------------------

Why LSTM?
~~~~~~~~~
Standard feedforward networks treat each time step independently and therefore
cannot retain information about distant past events.  Long Short-Term Memory
(Hochreiter & Schmidhuber, 1997) networks maintain two internal states:

    * **Cell state** ``c_t`` — long-term "memory" (controlled by forget / input gates)
    * **Hidden state** ``h_t`` — short-term "working memory" passed between cells

The three gates (forget, input, output) are themselves learned sigmoid
functions of the current input and previous hidden state, allowing the network
to selectively remember or discard information — critical for capturing
multi-horizon dependencies in financial time series (e.g. earnings cycles,
macro regimes).

Architecture (default)
~~~~~~~~~~~~~~~~~~~~~~~

    Input → LSTM(128, return_sequences=True)
           → Dropout(0.2)
           → LSTM(64, return_sequences=True)
           → Dropout(0.2)
           → LSTM(32, return_sequences=False)
           → Dropout(0.2)
           → Dense(16, activation='relu')
           → Dense(1, activation='linear')   ← scalar target (next-day RV)

* Stacking multiple LSTM layers allows the network to learn features at
  different temporal resolutions.
* The first two layers return the full sequence (``return_sequences=True``) so
  the next LSTM layer can process the full temporal context.
* The final LSTM layer returns only the last hidden state (``return_sequences=False``),
  collapsing the temporal dimension before the Dense head.
* Dropout after each LSTM block regularises by randomly zeroing hidden
  activations during training, reducing co-adaptation of neurons.
* A single ``Dense(1, linear)`` output is suitable for regression on a
  min-max scaled target in [0, 1].

Optimizer & loss
~~~~~~~~~~~~~~~~
Adam (Kingma & Ba, 2015) is used with its default learning rate (lr=1e-3).
Adam adapts per-parameter learning rates using first and second moment
estimates of gradients, making it robust to sparse gradients and non-stationary
loss landscapes — both common in financial data.

MSE is chosen as the loss function because:
  * It is differentiable everywhere and convex in the output.
  * It penalises large errors quadratically, which aligns with the goal of
    minimising large volatility forecast errors that would adversely affect
    downstream risk models.
"""

from __future__ import annotations

import logging
from typing import Tuple

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers

logger = logging.getLogger(__name__)


def build_lstm_model(
    input_shape: Tuple[int, int],
    units: Tuple[int, int, int] = (128, 64, 32),
    dropout_rate: float = 0.2,
    l2_reg: float = 1e-4,
    learning_rate: float = 1e-3,
) -> keras.Model:
    """
    Construct and compile a stacked-LSTM regression model.

    Parameters
    ----------
    input_shape : tuple (lookback, num_features)
        Shape of a single input sample (excluding batch dimension).
        Example: ``(60, 7)`` for 60-day lookback with 7 features.
    units : tuple of three ints
        Number of LSTM units in each of the three stacked layers.
        Defaults to ``(128, 64, 32)``.
    dropout_rate : float
        Dropout probability applied after each LSTM block.  Must be in [0, 1).
    l2_reg : float
        L2 weight-decay coefficient applied to LSTM kernel weights to
        further mitigate overfitting.
    learning_rate : float
        Initial learning rate for the Adam optimiser.

    Returns
    -------
    keras.Model
        Compiled Keras model ready for ``.fit()``.

    Notes
    -----
    The model summary is printed at INFO level via the logger, so it will
    appear in training logs without requiring a manual ``model.summary()`` call.
    """
    logger.info("Building LSTM model with input_shape=%s …", input_shape)

    model = keras.Sequential(
        [
            # ----------------------------------------------------------
            # Explicit Input layer (Keras 3 best practice)
            # ----------------------------------------------------------
            keras.Input(shape=input_shape, name="input"),

            # ----------------------------------------------------------
            # Layer 1 — first LSTM block (return full sequence)
            # ----------------------------------------------------------
            layers.LSTM(
                units=units[0],
                return_sequences=True,
                kernel_regularizer=regularizers.l2(l2_reg),
                recurrent_regularizer=regularizers.l2(l2_reg),
                name="lstm_1",
            ),
            layers.Dropout(rate=dropout_rate, name="dropout_1"),

            # ----------------------------------------------------------
            # Layer 2 — second LSTM block (return full sequence)
            # ----------------------------------------------------------
            layers.LSTM(
                units=units[1],
                return_sequences=True,
                kernel_regularizer=regularizers.l2(l2_reg),
                recurrent_regularizer=regularizers.l2(l2_reg),
                name="lstm_2",
            ),
            layers.Dropout(rate=dropout_rate, name="dropout_2"),

            # ----------------------------------------------------------
            # Layer 3 — third LSTM block (collapse temporal dimension)
            # ----------------------------------------------------------
            layers.LSTM(
                units=units[2],
                return_sequences=False,
                kernel_regularizer=regularizers.l2(l2_reg),
                recurrent_regularizer=regularizers.l2(l2_reg),
                name="lstm_3",
            ),
            layers.Dropout(rate=dropout_rate, name="dropout_3"),

            # ----------------------------------------------------------
            # Dense head — non-linear transformation before output
            # ----------------------------------------------------------
            layers.Dense(
                units=16,
                activation="relu",
                kernel_regularizer=regularizers.l2(l2_reg),
                name="dense_hidden",
            ),

            # ----------------------------------------------------------
            # Output layer — single scalar regression target
            # Linear activation because the target is min-max scaled to
            # [0, 1] and we do not want to cap predictions at sigmoid/tanh
            # bounds.
            # ----------------------------------------------------------
            layers.Dense(units=1, activation="linear", name="output"),
        ],
        name="volatility_lstm",
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mean_squared_error",
        metrics=[
            keras.metrics.MeanAbsoluteError(name="mae"),
            keras.metrics.RootMeanSquaredError(name="rmse"),
        ],
    )

    # Log summary at INFO level
    summary_lines: list[str] = []
    model.summary(print_fn=lambda line: summary_lines.append(line))
    logger.info("Model architecture:\n%s", "\n".join(summary_lines))

    return model


def build_bidirectional_lstm_model(
    input_shape: Tuple[int, int],
    units: Tuple[int, int] = (64, 32),
    dropout_rate: float = 0.3,
    learning_rate: float = 1e-3,
) -> keras.Model:
    """
    Alternative bidirectional LSTM architecture.

    Bidirectional LSTMs process the sequence in both forward and reverse
    order and concatenate the resulting hidden states.  This can capture
    context from "future" time steps **within the look-back window** (not
    the actual future — there is no look-ahead bias because predictions are
    always made after the full window is observed).

    This architecture is offered as an alternative to the standard stacked
    LSTM for experimentation.

    Parameters
    ----------
    input_shape : tuple (lookback, num_features)
    units : tuple of two ints
        LSTM units for each bidirectional layer.
    dropout_rate : float
    learning_rate : float

    Returns
    -------
    keras.Model
        Compiled Keras model.
    """
    logger.info("Building Bidirectional LSTM with input_shape=%s …", input_shape)

    model = keras.Sequential(
        [
            layers.Bidirectional(
                layers.LSTM(units=units[0], return_sequences=True),
                name="bidir_lstm_1",
                input_shape=input_shape,
            ),
            layers.Dropout(rate=dropout_rate, name="dropout_1"),

            layers.Bidirectional(
                layers.LSTM(units=units[1], return_sequences=False),
                name="bidir_lstm_2",
            ),
            layers.Dropout(rate=dropout_rate, name="dropout_2"),

            layers.Dense(16, activation="relu", name="dense_hidden"),
            layers.Dense(1, activation="linear", name="output"),
        ],
        name="bidirectional_volatility_lstm",
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mean_squared_error",
        metrics=[
            keras.metrics.MeanAbsoluteError(name="mae"),
            keras.metrics.RootMeanSquaredError(name="rmse"),
        ],
    )
    return model
