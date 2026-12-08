"""Helpers for the Best New Music (BNM) section of main_analysis.ipynb: does Pitchfork's BNM label
raise Discogs wants / ratings?

load_bnm_data() data/pitchfork_discogs_reviews.csv + Discogs original year, with analysis columns added
fit()           OLS with fixed effects (dummies or absorbed) and artist-clustered standard errors
"""
import numpy as np
import pandas as pd
from scipy import stats

REVIEWS_CSV = "data/pitchfork_discogs_reviews.csv"
DISCOGS_CSV = "data/discogs.csv"
BNM_START = 2003            # first Best New Music: January 2003
REISSUE_GAP = 3             # reviewed >= 3 years after the original (Discogs) release -> reissue
# archival releases Discogs dates as new, but Pitchfork treated as reissues (Best New Reissue)
ARCHIVAL = {("Hüsker Dü", "Savage Young Dü"), ("Prince", "Originals")}



def load_bnm_data():
    """Load the reviews with BNM labels and add the columns the BNM analysis uses."""
    d = pd.read_csv(REVIEWS_CSV, dtype={"best_new_album": "Int64"})
    g = pd.read_csv(DISCOGS_CSV).drop_duplicates(["artist", "album"])[
        ["artist", "album", "discogs_year", "match_quality"]]
    d = d.merge(g, on=["artist", "album"], how="left")

    d["date"] = pd.to_datetime(d["date"])
    d["review_year"] = d["date"].dt.year
    d["bnm"] = d["best_new_album"].astype("float")          # NaN = unlabeled
    d["log_want"] = np.log1p(d["want"])
    d["want_share"] = d["want"] / (d["want"] + d["have"])
    d["score_bin"] = d["score"].round(1)

    archival = pd.Series(list(zip(d["artist"], d["album"])), index=d.index).isin(ARCHIVAL)
    d["reissue"] = ((d["review_year"] - d["discogs_year"]) >= REISSUE_GAP) | archival
    # years between release and review: the larger of the gaps to Pitchfork's and Discogs' release year
    d["release_gap"] = pd.concat([(d["review_year"] - d["releaseyear"]).abs(),
                                  (d["review_year"] - d["discogs_year"]).abs()], axis=1).max(axis=1)

    # artist popularity from EARLIER albums only (this album's own have/want are affected by BNM)
    d = d.sort_values("date").reset_index(drop=True)
    by_artist = d.groupby("artist")
    d["album_number"] = by_artist.cumcount() + 1
    d["prior_log_want"] = by_artist["log_want"].transform(lambda x: x.shift().expanding().mean())
    d["prior_log_have"] = by_artist["have"].transform(lambda x: np.log1p(x).shift().expanding().mean())
    d["debut"] = d["prior_log_want"].isna().astype(int)      # first album of this artist in the data
    d[["prior_log_want", "prior_log_have"]] = d[["prior_log_want", "prior_log_have"]].fillna(0)
    return d


# ---------------------------------------------------------------- regression
def _ols_cr1(y, X, groups):
    """OLS with cluster-robust (CR1) standard errors; pinv tolerates collinear dummy columns."""
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta
    codes, uniq = pd.factorize(np.asarray(groups))
    S = np.zeros((len(uniq), X.shape[1]))
    np.add.at(S, codes, X * resid[:, None])                 # per-cluster score sums
    n, k, G = len(y), np.linalg.matrix_rank(X), len(uniq)
    V = XtX_inv @ (S.T @ S) @ XtX_inv * (G / (G - 1)) * ((n - 1) / (n - k))
    return beta, np.sqrt(np.diag(V)), G


def fit(df, y, terms, fe=(), absorb=None, cluster="artist", label=None):
    """OLS of y on `terms` + one dummy set per column in `fe`; `absorb` (e.g. "artist") is removed by
    within-group demeaning instead of dummies. Standard errors are clustered by `cluster`.
    Returns one row per term: coef, se, 95% CI, p, n, clusters, and exp(coef)-1 (% effect for log outcomes)."""
    cols = [y, *terms, *fe, cluster] + ([absorb] if absorb else [])
    x = df.dropna(subset=list(dict.fromkeys(cols))).copy()
    if absorb:  # singleton groups carry no within-group information
        x = x[x.groupby(absorb)[y].transform("size") > 1]
    X = x[list(terms)].astype(float)
    for f in fe:
        X = X.join(pd.get_dummies(x[f].astype(str), prefix=f, drop_first=True, dtype=float))
    yv = x[y].astype(float)
    if absorb:
        X = X - X.groupby(x[absorb]).transform("mean")
        yv = yv - yv.groupby(x[absorb]).transform("mean")
        X = X.loc[:, X.abs().max() > 1e-12]
    else:
        X.insert(0, "const", 1.0)
    beta, se, G = _ols_cr1(yv.to_numpy(), X.to_numpy(), x[cluster])
    idx = [X.columns.get_loc(t) for t in terms]
    b, s = beta[idx], se[idx]
    out = pd.DataFrame({"coef": b, "se": s, "ci_lo": b - 1.96 * s, "ci_hi": b + 1.96 * s,
                        "p": 2 * stats.norm.sf(np.abs(b / s)), "n": len(x), "clusters": G,
                        "pct_effect": np.expm1(b)}, index=list(terms))
    if label:
        out.index = [label] if len(terms) == 1 else [f"{label}: {t}" for t in terms]
    return out
