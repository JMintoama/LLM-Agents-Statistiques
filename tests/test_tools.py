from src.tools.load_data import load_data
from src.tools.arima import fit_arima
from src.tools.glm import fit_glm

PATH = "data/day.csv"

def test_load_data():
    out = load_data(PATH)
    assert out["n_rows"] > 700
    assert sum(out["missing"].values()) == 0

def test_arima_forecast_length():
    out = fit_arima(PATH, horizon=30)
    assert len(out["forecast_mean"]) == 30
    assert 0 <= out["ljung_box_pvalue_lag14"] <= 1

def test_glm_poisson_is_overdispersed():
    out = fit_glm(PATH, family="poisson")
    assert out["overdispersed"] is True   # attendu sur ces données

def test_glm_temp_effect_positive():
    out = fit_glm(PATH, family="negbin")
    assert out["coefficients"]["temp"]["coef"] > 0