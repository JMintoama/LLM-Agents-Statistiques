from statsmodels.tsa.arima.model import ARIMA
from statsmodels.stats.diagnostic import acorr_ljungbox
from .common import read_df

def fit_arima(path: str, order=(1, 1, 1), seasonal_order=(0, 0, 0, 0),
              column: str = "cnt", horizon: int = 30) -> dict:
    """Ajuste un ARIMA/SARIMA, renvoie AIC, test de Ljung-Box sur les résidus et prévision."""
    y = read_df(path).set_index("dteday")[column].asfreq("D")
    res = ARIMA(y, order=tuple(order), seasonal_order=tuple(seasonal_order)).fit()

    resid = res.resid.iloc[1:]  # le premier résidu est dégénéré quand d >= 1
    lb_p = float(acorr_ljungbox(resid, lags=[14], return_df=True)["lb_pvalue"].iloc[0])
    fc = res.get_forecast(horizon).summary_frame()

    return {
        "order": list(order),
        "seasonal_order": list(seasonal_order),
        "aic": round(float(res.aic), 1),
        "params": {k: round(float(v), 4) for k, v in res.params.items()},
        "ljung_box_pvalue_lag14": round(lb_p, 4),
        "residuals_look_white": lb_p > 0.05,
        "forecast_mean": [round(float(v), 0) for v in fc["mean"]],
        "forecast_lower": [round(float(v), 0) for v in fc["mean_ci_lower"]],
        "forecast_upper": [round(float(v), 0) for v in fc["mean_ci_upper"]],
    }