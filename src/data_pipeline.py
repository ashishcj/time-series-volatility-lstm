"""
src/data_pipeline.py
--------------------
Responsible for fetching, validating, and persisting historical OHLCV
(Open / High / Low / Close / Volume) time-series data from Yahoo Finance.

Design decisions
----------------
* A class-based approach (``DataPipeline``) centralises configuration
  (ticker, date range, output path) and keeps helper logic private via
  name-mangled methods, making it easy to mock in unit tests.
* ``yfinance`` is used as the market-data backend because it is free, requires
  no API key, and returns pandas DataFrames directly.
* All I/O errors, network failures, and empty-data scenarios are trapped and
  re-raised with informative messages so that the caller (``train.py``) can
  decide how to handle them.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

import pandas as pd
import yfinance as yf

# ---------------------------------------------------------------------------
# Module-level logger – honours the root-level configuration set by train.py
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)


class DataPipeline:
    """
    Fetches and persists historical daily OHLCV data for a given ticker.

    Parameters
    ----------
    ticker : str
        Yahoo Finance ticker symbol.  Defaults to '^NSEI' (Nifty 50 Index).
        Other examples: 'CL=F' (Crude Oil front-month future), 'AAPL', 'BTC-USD'.
    start_date : str
        ISO-8601 start date, e.g. ``'2010-01-01'``.
    end_date : str
        ISO-8601 end date, e.g. ``'2024-12-31'``.
        When ``None`` defaults to today's date.
    data_dir : str | Path
        Directory where the raw CSV will be saved.  Created automatically if
        it does not exist.
    """

    DEFAULT_TICKER: str = "^NSEI"
    DEFAULT_START: str = "2010-01-01"

    def __init__(
        self,
        ticker: str = DEFAULT_TICKER,
        start_date: str = DEFAULT_START,
        end_date: Optional[str] = None,
        data_dir: str | Path = Path(__file__).resolve().parents[1] / "data",
    ) -> None:
        self.ticker = ticker
        self.start_date = start_date
        self.end_date = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        self.data_dir = Path(data_dir)
        self._raw_df: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def fetch(self) -> pd.DataFrame:
        """
        Download historical daily OHLCV data from Yahoo Finance.

        Returns
        -------
        pd.DataFrame
            DataFrame indexed by ``Date`` with columns
            ``['Open', 'High', 'Low', 'Close', 'Volume', 'Adj Close']``.

        Raises
        ------
        ValueError
            If Yahoo Finance returns an empty DataFrame for the requested
            ticker / date range combination.
        RuntimeError
            If the network request fails for any reason.
        """
        logger.info(
            "Fetching '%s' from %s to %s via yfinance …",
            self.ticker,
            self.start_date,
            self.end_date,
        )

        try:
            raw: pd.DataFrame = yf.download(
                tickers=self.ticker,
                start=self.start_date,
                end=self.end_date,
                progress=False,
                auto_adjust=False,   # keep 'Adj Close' column explicit
            )
        except Exception as exc:
            raise RuntimeError(
                f"Network error while downloading '{self.ticker}': {exc}"
            ) from exc

        if raw.empty:
            raise ValueError(
                f"yfinance returned an empty DataFrame for ticker '{self.ticker}' "
                f"between {self.start_date} and {self.end_date}.  "
                "Check the ticker symbol and date range."
            )

        raw = self._clean(raw)
        self._raw_df = raw
        logger.info("Successfully fetched %d rows for '%s'.", len(raw), self.ticker)
        return raw

    def save(self, df: Optional[pd.DataFrame] = None) -> Path:
        """
        Persist the DataFrame to ``<data_dir>/<ticker>_raw.csv``.

        Parameters
        ----------
        df : pd.DataFrame, optional
            If ``None``, uses the DataFrame already stored by :meth:`fetch`.

        Returns
        -------
        Path
            Absolute path to the saved CSV file.

        Raises
        ------
        RuntimeError
            If no DataFrame is available (i.e. :meth:`fetch` was never called).
        """
        target_df = df if df is not None else self._raw_df
        if target_df is None:
            raise RuntimeError(
                "No data to save.  Call DataPipeline.fetch() first."
            )

        self.data_dir.mkdir(parents=True, exist_ok=True)

        # Sanitise the ticker symbol so it is safe as a filename
        safe_ticker = self.ticker.replace("^", "").replace("=", "_")
        output_path = self.data_dir / f"{safe_ticker}_raw.csv"

        target_df.to_csv(output_path)
        logger.info("Raw data saved → %s", output_path)
        return output_path

    def fetch_and_save(self) -> tuple[pd.DataFrame, Path]:
        """
        Convenience wrapper: :meth:`fetch` + :meth:`save` in one call.

        Returns
        -------
        tuple[pd.DataFrame, Path]
            The cleaned DataFrame and the path to the saved CSV.
        """
        df = self.fetch()
        path = self.save(df)
        return df, path

    def load_from_csv(self, csv_path: str | Path) -> pd.DataFrame:
        """
        Load previously saved raw data from a CSV file.

        Parameters
        ----------
        csv_path : str | Path
            Path to the CSV file produced by :meth:`save`.

        Returns
        -------
        pd.DataFrame
            DataFrame with ``Date`` as a ``DatetimeIndex``.

        Raises
        ------
        FileNotFoundError
            If the file does not exist.
        """
        csv_path = Path(csv_path)
        if not csv_path.exists():
            raise FileNotFoundError(f"CSV not found: {csv_path}")

        df = pd.read_csv(csv_path, index_col="Date", parse_dates=True)
        self._raw_df = df
        logger.info("Loaded %d rows from %s.", len(df), csv_path)
        return df

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _clean(df: pd.DataFrame) -> pd.DataFrame:
        """
        Perform minimal cleaning on the raw Yahoo Finance output.

        Steps
        -----
        1. Flatten multi-level column index (yfinance ≥ 0.2 returns one by
           default, but guard against edge cases).
        2. Ensure the index is a ``DatetimeIndex`` sorted ascending.
        3. Drop rows where both Close and Volume are NaN (non-trading days
           occasionally appear for some tickers).
        4. Forward-fill remaining NaN values (e.g. suspended trading sessions)
           — a standard practice in quantitative finance.

        Parameters
        ----------
        df : pd.DataFrame
            Raw DataFrame from ``yf.download``.

        Returns
        -------
        pd.DataFrame
            Cleaned DataFrame.
        """
        # Flatten MultiIndex columns produced by some yfinance versions
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = ["_".join(col).strip() for col in df.columns.values]

        # Normalise column names (strip ticker suffix if present)
        df.columns = [
            col.split("_")[0] if "_" in col else col for col in df.columns
        ]

        df.index = pd.to_datetime(df.index)
        df.sort_index(inplace=True)

        # Drop rows with no price AND no volume information at all
        df.dropna(subset=["Close", "Volume"], how="all", inplace=True)

        # Forward-fill isolated NaN cells (e.g. a single holiday gap)
        df.ffill(inplace=True)

        logger.debug("After cleaning: shape=%s, date range=[%s, %s]",
                     df.shape, df.index.min().date(), df.index.max().date())
        return df
