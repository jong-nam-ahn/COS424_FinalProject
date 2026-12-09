"""Critic vs public regressions for main_analysis.ipynb (from regression/Pitchfork_Discogs_Regression_Final.ipynb).

Every regression stacks the data to long format: each album contributes one row with its Pitchfork score
and one with its Discogs rating (x2, so both are on a 0-10 scale). `IsCritic` marks the Pitchfork row, so
its coefficient is the critic - public gap after the other terms are held fixed.

naive()               scores ~ IsCritic
spotify_interaction() scores ~ IsCritic * (10 Spotify features)
llm()                 scores ~ IsCritic + 4 LLM review features
llm_spotify()         llm() + the 10 Spotify features

Standard errors are clustered by album: the two rows of an album (critic and public) are not independent.

No regression controls for release year. Both rows of an album share its release year, so a year effect
cancels out of the critic - public difference: it could only move the level coefficients (Intercept and
features), never IsCritic or the IsCritic:feature interactions. Whether the gap itself changes with release
year is checked separately, in the appendix functions year_interaction() and gap_by_year().

llm() and llm_spotify() use the LLM sample (`llm_sample()`): albums with all four LLM features, with the
Spotify and LLM features min-max scaled to [0, 1]. Their coefficients are therefore the change in score
from the lowest to the highest value of a feature, and are not comparable in size to spotify_interaction(),
which uses every album and the raw features.
"""
import matplotlib.pyplot as plt
import pandas as pd
import statsmodels.formula.api as smf

DATA_PATH = "data/textual_analysis_results.csv"   # pitchfork_discogs.csv + review text + LLM features

SPOTIFY_FEATURES = ["danceability", "energy", "key", "loudness", "speechiness",
                    "acousticness", "instrumentalness", "liveness", "valence", "tempo"]
# LLM ratings of each review. cultural_significance is left out: only ~30% of reviews have it.
LLM_FEATURES = ["emotional_impact", "coherence", "lyrics", "innovation"]


# ----------------------------------------------------------------------------- data
def load_data(path=DATA_PATH):
    """Load the Pitchfork x Discogs dataset with the LLM review features."""
    df = pd.read_csv(path)
    df["reviewdate"] = pd.to_datetime(df["reviewdate"])
    return df


def llm_sample(df):
    """Albums that have all four LLM features, with Spotify and LLM features min-max scaled to [0, 1]."""
    out = df.dropna(subset=LLM_FEATURES).copy()
    for col in SPOTIFY_FEATURES + LLM_FEATURES:
        out[col] = (out[col] - out[col].min()) / (out[col].max() - out[col].min())
    return out


def to_long(df, features=()):
    """One row per (album, source): `scores` is the Pitchfork score or 2 x the Discogs rating.

    Keeps `features` for each row, and adds `IsCritic` (True for the Pitchfork row) and `album_index`.
    """
    wide = df[["score", "rating_avg", *features]].copy()
    wide["rating_avg"] = wide["rating_avg"] * 2
    wide["album_index"] = wide.index
    long = wide.melt(id_vars=["album_index", *features], value_vars=["score", "rating_avg"],
                     var_name="source", value_name="scores")
    long["IsCritic"] = long["source"] == "score"
    return long


# ----------------------------------------------------------------------------- regressions
def fit(long, formula, cluster="album_index"):
    """OLS of `formula` on the long data, with standard errors clustered by the column `cluster`."""
    return smf.ols(formula, data=long).fit(cov_type="cluster", cov_kwds={"groups": long[cluster]})


def _terms(features):
    return " + ".join(features)


def naive(df):
    """Average critic - public gap, nothing else controlled."""
    return fit(to_long(df), "scores ~ IsCritic")


def spotify_interaction(df):
    """Spotify features and their interaction with IsCritic: does a feature move critics and the public
    differently? The `IsCritic[T.True]:feature` coefficients are the critic-minus-public difference."""
    long = to_long(df, SPOTIFY_FEATURES)
    return fit(long, f"scores ~ IsCritic * ({_terms(SPOTIFY_FEATURES)})")


def llm(df):
    """IsCritic + LLM review features, on the LLM sample."""
    long = to_long(llm_sample(df), LLM_FEATURES)
    return fit(long, f"scores ~ IsCritic + {_terms(LLM_FEATURES)}")


def llm_spotify(df):
    """IsCritic + Spotify features + LLM review features, on the LLM sample."""
    features = SPOTIFY_FEATURES + LLM_FEATURES
    long = to_long(llm_sample(df), features)
    return fit(long, f"scores ~ IsCritic + {_terms(features)}")


# ----------------------------------------------------------------------------- comparison
def compare(models, terms=("IsCritic[T.True]",)):
    """Side-by-side coefficients (with standard errors) of `terms`, plus n and R^2, for {name: fitted model}."""
    rows = {}
    for name, m in models.items():
        row = {}
        for t in terms:
            row[t] = f"{m.params[t]:.3f} ({m.bse[t]:.3f})" if t in m.params else ""
        row["n (rows)"] = int(m.nobs)
        row["R²"] = round(m.rsquared, 3)
        rows[name] = row
    return pd.DataFrame(rows).T


# ----------------------------------------------------------------------------- appendix: release year
REFERENCE_YEAR = 2010   # release year the appendix models are measured against (a large, mid-sample year)


def _long_with_year(df):
    long = to_long(df, ["releaseyear"])
    long["releaseyear"] = long["releaseyear"].astype(int)
    return long


def year_interaction(df):
    """scores ~ IsCritic * years_since_2010: does the critic - public gap change with release year?

    `years_since_2010` is the release year minus REFERENCE_YEAR (negative before 2010), so `Intercept` is the
    public's average for a 2010 album and `IsCritic[T.True]` is the gap in 2010.
    `IsCritic[T.True]:years_since_2010` is the change in the gap per year; `years_since_2010` is the
    public's yearly trend."""
    long = _long_with_year(df)
    long["years_since_2010"] = long["releaseyear"] - REFERENCE_YEAR
    return fit(long, "scores ~ IsCritic * years_since_2010")


def gap_by_year(df, min_albums=20):
    """Critic - public gap in each release year, from scores ~ IsCritic * C(releaseyear), with REFERENCE_YEAR
    as the baseline category. The gaps do not depend on which year is the baseline.

    Years with fewer than `min_albums` albums are left out (1998 has only 2). Returns one row per year:
    gap, its standard error and 95% CI, and the number of albums."""
    years = df["releaseyear"].astype(int)
    counts = years.value_counts()
    long = _long_with_year(df[years.isin(counts[counts >= min_albums].index)])
    year = f"C(releaseyear, Treatment({REFERENCE_YEAR}))"
    model = fit(long, f"scores ~ IsCritic * {year}")

    kept = sorted(long["releaseyear"].unique())
    rows = {}
    for y in kept:  # gap in year y = IsCritic (the gap in REFERENCE_YEAR) + IsCritic:year_y
        expr = "IsCritic[T.True]" + ("" if y == REFERENCE_YEAR else f" + IsCritic[T.True]:{year}[T.{y}]")
        test = model.t_test(f"{expr} = 0")
        lo, hi = test.conf_int()[0]
        rows[y] = {"gap": float(test.effect[0]), "se": float(test.sd.ravel()[0]),
                   "ci_lo": lo, "ci_hi": hi, "n_albums": int(counts[y])}
    table = pd.DataFrame(rows).T.rename_axis("releaseyear")
    table["n_albums"] = table["n_albums"].astype(int)
    return table


def plot_gap_by_year(table):
    """Critic - public gap per release year with 95% CIs; dashed line = the average gap over all years."""
    plt.figure(figsize=(10, 5))
    plt.errorbar(table.index, table["gap"], yerr=[table["gap"] - table["ci_lo"], table["ci_hi"] - table["gap"]],
                 fmt="o-", color="cornflowerblue", ecolor="lightsteelblue", capsize=3)
    avg = (table["gap"] * table["n_albums"]).sum() / table["n_albums"].sum()
    plt.axhline(avg, color="tomato", linestyle="--", label=f"Average gap: {avg:.2f}")
    plt.xticks(list(table.index), rotation=45)
    plt.legend(loc="lower right")
    plt.title("Critic - Public Gap by Release Year (Pitchfork score - 2 x Discogs rating)")
    plt.xlabel("Release year")
    plt.ylabel("Gap (points on a 0-10 scale)")
    plt.tight_layout()
    plt.show()
