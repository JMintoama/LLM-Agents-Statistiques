import numpy as np
from statsmodels.stats.diagnostic import acorr_ljungbox
import statsmodels.api as sm
import statsmodels.formula.api as smf
from .common import read_df

def fit_glm(path: str,
            formula: str = "cnt ~ temp + hum + windspeed + C(weathersit) + workingday + yr",
            family: str = "poisson") -> dict:
    """Ajuste un modèle de comptage (poisson ou negbin, alpha estimé) avec diagnostics."""
    df = read_df(path)
    if family == "poisson":
        res = smf.glm(formula, data=df, family=sm.families.Poisson()).fit()
        mu = res.fittedvalues
        var = mu
        alpha_hat = None
        names = list(res.params.index)
    else:
        res = smf.negativebinomial(formula, data=df).fit(disp=0)
        mu = res.predict()
        alpha_hat = float(res.params["alpha"])
        var = mu + alpha_hat * mu**2
        names = [n for n in res.params.index if n != "alpha"]

    y = res.model.endog
    dispersion = float((((y - mu) ** 2) / var).sum() / res.df_resid)
    ci = res.conf_int()
    pearson = (np.asarray(y) - np.asarray(mu)) / np.sqrt(np.asarray(var))
    lb_p = float(acorr_ljungbox(pearson, lags=[14], return_df=True)["lb_pvalue"].iloc[0])
    return {
        "family": family,
        "formula": formula,
        "alpha_estimated": None if alpha_hat is None else round(alpha_hat, 4),
        "aic": round(float(res.aic), 1),
        "coefficients": {
            n: {"coef": round(float(res.params[n]), 4),
                "p_value": round(float(res.pvalues[n]), 4),
                "ci_95": [round(float(ci.loc[n, 0]), 4), round(float(ci.loc[n, 1]), 4)]}
            for n in names
        },
        "pearson_dispersion": round(dispersion, 2),
        "overdispersed": dispersion > 1.5,
        "resid_autocorr_pvalue_lag14": round(lb_p, 4),
        "resid_autocorrelated": lb_p < 0.05,
    }