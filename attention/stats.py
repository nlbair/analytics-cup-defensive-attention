import numpy as np
import statsmodels.formula.api as smf
from scipy.stats import spearmanr


def logit_effect(df, outcome, term, controls):
    d = df.copy()
    d[outcome] = d[outcome].astype(int)
    m0 = smf.logit(f"{outcome} ~ {controls}", d).fit(disp=0, maxiter=300)
    m1 = smf.logit(f"{outcome} ~ {term} + {controls}", d).fit(disp=0, maxiter=300)
    key = [k for k in m1.params.index if k == term or k.startswith(term + "[")][0]
    lo, hi = np.exp(m1.conf_int().loc[key])
    return {"n": int(m1.nobs), "odds_ratio": float(np.exp(m1.params[key])), "ci_low": float(lo), "ci_high": float(hi),
            "p": float(m1.pvalues[key]), "lr": float(2 * (m1.llf - m0.llf)), "converged": bool(m1.mle_retvals["converged"] and m0.mle_retvals["converged"])}


def rate_table(df, by, value):
    g = df.groupby(by, observed=True)[value].agg(["mean", "size"]).reset_index()
    g[by] = g[by].astype(str)
    return g.rename(columns={"mean": "rate", "size": "n"}).to_dict("records")


def _corr_halves(g, min_n):
    g = g[(g["size"][0] >= min_n) & (g["size"][1] >= min_n)]
    r = float(np.corrcoef(g["mean"][0], g["mean"][1])[0, 1])
    return {"units": int(len(g)), "r": r, "spearman_brown": 2 * r / (1 + r)}


def split_half_by_match(df, unit, value, min_n):
    d = df.copy()
    d["k"] = (d.groupby(unit)["match_id"].transform(lambda s: s.rank(method="dense")) % 2).astype(int)
    return _corr_halves(d.groupby([unit, "k"])[value].agg(["mean", "size"]).unstack(), min_n)


def split_half_by_time(df, unit, value, min_n):
    d = df.copy()
    d["k"] = d.groupby("match_id")["frame"].transform(lambda s: s > s.median()).astype(int)
    return _corr_halves(d.groupby([unit, "k"])[value].agg(["mean", "size"]).unstack(), min_n)


def spearman(x, y):
    s = spearmanr(x, y, nan_policy="omit")
    return {"rho": float(s.statistic), "p": float(s.pvalue), "n": int(np.isfinite(np.asarray(x, float) + np.asarray(y, float)).sum())}
