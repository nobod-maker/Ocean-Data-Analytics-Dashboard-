"""
Forecasting — SARIMA seasonal time-series forecasting for SST.

Uses statsmodels SARIMAX(1,1,1)(1,1,1,12) on monthly-aggregated data.
Falls back to Exponential Smoothing if SARIMA fails.
"""
import warnings
import pandas as pd
import numpy as np

warnings.filterwarnings("ignore")


def _prepare_monthly_series(df: pd.DataFrame, region: str) -> pd.Series:
    """Monthly mean SST for a given region, indexed by PeriodIndex."""
    mask  = df["region"] == region
    grp   = df[mask].copy()
    grp["period"] = grp["date"].dt.to_period("M")
    series = (
        grp.groupby("period")["sst"]
        .mean()
        .sort_index()
    )
    series.index = series.index.to_timestamp()
    return series


def sarima_forecast(
    df: pd.DataFrame,
    region: str,
    horizon_months: int = 12,
) -> pd.DataFrame:
    """
    Fit SARIMA and return a forecast DataFrame with columns:
      date, forecast, lower_ci, upper_ci, is_forecast
    Also returns the historical fitted values.
    """
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    series = _prepare_monthly_series(df, region)

    if len(series) < 24:
        return _fallback_forecast(series, horizon_months)

    try:
        model = SARIMAX(
            series,
            order=(1, 1, 1),
            seasonal_order=(1, 1, 1, 12),
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        fit = model.fit(disp=False, maxiter=200)

        # In-sample fitted
        fitted = fit.fittedvalues.reset_index()
        fitted.columns = ["date", "forecast"]
        fitted["lower_ci"]    = fitted["forecast"] - 1.0
        fitted["upper_ci"]    = fitted["forecast"] + 1.0
        fitted["is_forecast"] = False

        # Out-of-sample forecast
        pred  = fit.get_forecast(steps=horizon_months)
        pmean = pred.predicted_mean
        pci   = pred.conf_int(alpha=0.10)

        fc = pd.DataFrame({
            "date":        pmean.index,
            "forecast":    pmean.values,
            "lower_ci":    pci.iloc[:, 0].values,
            "upper_ci":    pci.iloc[:, 1].values,
            "is_forecast": True,
        })

        combined = pd.concat([fitted, fc], ignore_index=True)

        # Attach original actuals
        actuals = series.reset_index()
        actuals.columns = ["date", "actual_sst"]
        combined = combined.merge(actuals, on="date", how="left")

        combined["forecast"]  = combined["forecast"].round(3)
        combined["lower_ci"]  = combined["lower_ci"].round(3)
        combined["upper_ci"]  = combined["upper_ci"].round(3)

        return combined

    except Exception:
        return _fallback_forecast(series, horizon_months)


def _fallback_forecast(series: pd.Series, horizon: int) -> pd.DataFrame:
    """Simple Holt-Winters exponential smoothing fallback."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    try:
        model = ExponentialSmoothing(
            series,
            trend="add",
            seasonal="add",
            seasonal_periods=12,
            initialization_method="estimated",
        )
        fit  = model.fit(optimized=True)
        pred = fit.forecast(horizon)

        fitted_df = pd.DataFrame({
            "date":        series.index,
            "forecast":    fit.fittedvalues.values,
            "lower_ci":    fit.fittedvalues.values - 1.2,
            "upper_ci":    fit.fittedvalues.values + 1.2,
            "is_forecast": False,
            "actual_sst":  series.values,
        })
        fc_df = pd.DataFrame({
            "date":        pred.index,
            "forecast":    pred.values,
            "lower_ci":    pred.values - 1.5,
            "upper_ci":    pred.values + 1.5,
            "is_forecast": True,
            "actual_sst":  np.nan,
        })
        return pd.concat([fitted_df, fc_df], ignore_index=True)

    except Exception:
        # Last-resort: flat carry-forward
        last_val  = float(series.iloc[-1])
        fc_dates  = pd.date_range(
            series.index[-1] + pd.DateOffset(months=1),
            periods=horizon, freq="MS",
        )
        hist_df = pd.DataFrame({
            "date":        series.index,
            "forecast":    series.values,
            "lower_ci":    series.values - 1.5,
            "upper_ci":    series.values + 1.5,
            "is_forecast": False,
            "actual_sst":  series.values,
        })
        fc_df = pd.DataFrame({
            "date":        fc_dates,
            "forecast":    [last_val] * horizon,
            "lower_ci":    [last_val - 1.5] * horizon,
            "upper_ci":    [last_val + 1.5] * horizon,
            "is_forecast": True,
            "actual_sst":  np.nan,
        })
        return pd.concat([hist_df, fc_df], ignore_index=True)


def forecast_metrics(fc_df: pd.DataFrame) -> dict:
    """Compute MAE and RMSE on the historical in-sample fitted values."""
    hist = fc_df[~fc_df["is_forecast"]].dropna(subset=["actual_sst"])
    if hist.empty:
        return {"mae": None, "rmse": None}
    residuals = hist["actual_sst"] - hist["forecast"]
    mae  = round(float(residuals.abs().mean()), 4)
    rmse = round(float(np.sqrt((residuals ** 2).mean())), 4)
    return {"mae": mae, "rmse": rmse}
