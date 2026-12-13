"""Critic vs public regressions for main_analysis.ipynb (from regression/Pitchfork_Discogs_Regression_Final.ipynb).

Every regression stacks the data to long format: each album contributes one row with its Pitchfork score
and one with its Discogs rating (x2, so both are on a 0-10 scale). `IsCritic` marks the Pitchfork row, so
its coefficient is the critic - public gap after the other terms are held fixed.

Models in main_analysis.ipynb (regression_table() shows them side by side):
naive()               scores ~ IsCritic
spotify_interaction() scores ~ IsCritic * (9 Spotify features)
spotify()             scores ~ IsCritic + 9 Spotify features               (LLM sample)
llm_spotify()         scores ~ IsCritic + Spotify + 4 LLM review features  (LLM sample)
Appendix:
r2_by_audience()      R² of Spotify / LLM / both, fit on critic scores and on public ratings separately
llm_interaction()     scores ~ IsCritic * (4 LLM review features)          (LLM sample)

Release-year robustness (appendix): spotify_interaction(), spotify() and llm_spotify() take year_fe=True,
and year_fe_check() summarizes how much the coefficients move.

Not used in the notebook: llm() (IsCritic + LLM only) and public_given_critic() (public ~ critic score + features).

Standard errors in the long-format models are clustered by album: the two rows of an album (critic and
public) are not independent. The one-audience models have one row per album and use robust (HC1) errors.

No regression controls for release year. Both rows of an album share its release year, so a year effect
cancels out of the critic - public difference: it could only move the level coefficients (Intercept and
features), never IsCritic or the IsCritic:feature interactions. Whether the gap itself changes with release
year is checked separately, in the appendix functions year_interaction() and gap_by_year().

Every model with LLM features uses the LLM sample (`llm_sample()`): albums with all four LLM features. The
LLM features are scored from the Pitchfork review itself, so they are expected to track the critic score
much more closely than the public rating; this is why r2_by_audience() fits each audience on its own.

Features are z-scored (`scale="z"`, the default) on the sample each model uses, so every coefficient is the
change in score for a one-standard-deviation increase in the feature, and coefficients of different features
are on the same scale. In spotify_interaction() this also makes `IsCritic` the gap for an album with average
audio features, instead of the gap at the (impossible) value 0 for every feature. `scale="minmax"` gives the
change from the lowest to the highest value of a feature; `scale=None` keeps the raw features.
Rescaling a feature never changes R², t-statistics or p-values: only the units of its coefficient.
"""
import matplotlib.pyplot as plt
import pandas as pd
import statsmodels.formula.api as smf

DATA_PATH = "data/final_dataset.csv"   # built by src/build_final.py

# `key` is left out: it is a pitch class (0-11), and here an average over the album's tracks
# (only ~17% of values are whole numbers), so neither a linear term nor dummies are meaningful.
SPOTIFY_FEATURES = ["danceability", "energy", "loudness", "speechiness",
                    "acousticness", "instrumentalness", "liveness", "valence", "tempo"]
# LLM ratings of each review. cultural_significance is left out: only ~30% of reviews have it.
LLM_FEATURES = ["emotional_impact", "coherence", "lyrics", "innovation"]


# ----------------------------------------------------------------------------- data
def load_data(path=DATA_PATH):
    """Load the Pitchfork x Discogs dataset with the LLM review features."""
    df = pd.read_csv(path)
    df["reviewdate"] = pd.to_datetime(df["reviewdate"])
    return df


def scale_features(df, features, scale="z"):
    """Copy of `df` with `features` rescaled on this sample: "z" = z-score (mean 0, sd 1),
    "minmax" = [0, 1], None = unchanged."""
    out = df.copy()
    for col in features:
        if scale == "z":
            out[col] = (out[col] - out[col].mean()) / out[col].std()
        elif scale == "minmax":
            out[col] = (out[col] - out[col].min()) / (out[col].max() - out[col].min())
        elif scale is not None:
            raise ValueError(f"unknown scale: {scale!r}")
    return out


def llm_sample(df, scale="z"):
    """Albums that have all four LLM features, with Spotify and LLM features rescaled (see scale_features)."""
    return scale_features(df.dropna(subset=LLM_FEATURES), SPOTIFY_FEATURES + LLM_FEATURES, scale)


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


YEAR_FE = "C(releaseyear)"


def _fit_features(df, features, rhs, year_fe):
    """Long-format fit of `scores ~ rhs`, adding release-year fixed effects when `year_fe` is True."""
    if not year_fe:
        return fit(to_long(df, features), f"scores ~ {rhs}")
    long = to_long(df.assign(releaseyear=df["releaseyear"].astype(int)), [*features, "releaseyear"])
    return fit(long, f"scores ~ {rhs} + {YEAR_FE}")


def spotify_interaction(df, scale="z", year_fe=False):
    """Spotify features and their interaction with IsCritic: does a feature move critics and the public
    differently? The `IsCritic[T.True]:feature` coefficients are the critic-minus-public difference.
    Uses every album; features rescaled on that sample (see scale_features)."""
    return _fit_features(scale_features(df, SPOTIFY_FEATURES, scale), SPOTIFY_FEATURES,
                         f"IsCritic * ({_terms(SPOTIFY_FEATURES)})", year_fe)


def spotify(df, scale="z", year_fe=False):
    """IsCritic + Spotify features, on the LLM sample: the audio-only counterpart of llm()."""
    return _fit_features(llm_sample(df, scale), SPOTIFY_FEATURES,
                         f"IsCritic + {_terms(SPOTIFY_FEATURES)}", year_fe)


def llm(df, scale="z"):
    """IsCritic + LLM review features, on the LLM sample."""
    long = to_long(llm_sample(df, scale), LLM_FEATURES)
    return fit(long, f"scores ~ IsCritic + {_terms(LLM_FEATURES)}")


def llm_spotify(df, scale="z", year_fe=False):
    """IsCritic + Spotify features + LLM review features, on the LLM sample."""
    features = SPOTIFY_FEATURES + LLM_FEATURES
    return _fit_features(llm_sample(df, scale), features, f"IsCritic + {_terms(features)}", year_fe)


def llm_interaction(df, scale="z"):
    """LLM review features and their interaction with IsCritic, on the LLM sample: the text counterpart of
    spotify_interaction()."""
    long = to_long(llm_sample(df, scale), LLM_FEATURES)
    return fit(long, f"scores ~ IsCritic * ({_terms(LLM_FEATURES)})")


# ----------------------------------------------------------------------------- one audience at a time
def _wide(df, scale="z"):
    """LLM sample in wide format: `critic` = Pitchfork score, `public` = 2 x Discogs rating."""
    out = llm_sample(df, scale)
    return out.assign(critic=out["score"], public=out["rating_avg"] * 2)


FEATURE_SETS = {"Spotify": SPOTIFY_FEATURES, "LLM": LLM_FEATURES, "LLM + Spotify": SPOTIFY_FEATURES + LLM_FEATURES}


def r2_by_audience(df, scale="z"):
    """R² of each feature set, fit separately on the critic score and on the public rating (one row per
    album, LLM sample). Rows: audience; columns: feature set."""
    wide = _wide(df, scale)
    table = {aud: {name: smf.ols(f"{aud} ~ {_terms(f)}", data=wide).fit().rsquared
                   for name, f in FEATURE_SETS.items()}
             for aud in ["critic", "public"]}
    table = pd.DataFrame(table).T
    table["gain from adding LLM to Spotify"] = table["LLM + Spotify"] - table["Spotify"]
    return table.round(3).rename_axis("fit on")


def public_given_critic(df, scale="z"):
    """Does text or audio tell us anything about the public rating once the critic score is known?
    public ~ critic (+ each feature set), LLM sample. Returns R², the gain over critic alone, and the
    coefficient on the critic score."""
    wide = _wide(df, scale)
    sets = {"critic score only": [], **{f"critic score + {k}": v for k, v in FEATURE_SETS.items()}}
    rows = {}
    for name, f in sets.items():
        m = smf.ols(f"public ~ critic{' + ' + _terms(f) if f else ''}", data=wide).fit(cov_type="HC1")
        rows[name] = {"R²": m.rsquared, "critic coef": f"{m.params['critic']:.3f} ({m.bse['critic']:.3f})"}
    table = pd.DataFrame(rows).T
    table["R²"] = table["R²"].astype(float)
    table.insert(1, "gain over critic only", table["R²"] - table["R²"].iloc[0])
    return table.round(3)


# ----------------------------------------------------------------------------- tables
def coef_table(m):
    """Coefficient, standard error, p-value and 95% CI of every term."""
    ci = m.conf_int()
    return pd.DataFrame({"coef": m.params, "se": m.bse, "p": m.pvalues,
                         "ci_lo": ci[0], "ci_hi": ci[1]}).round(3)


def interaction_table(m, features):
    """One row per feature of an IsCritic * features model: its effect on the public rating, how much more
    it moves the critic score (critic - public, with its p-value), and its total effect on the critic score.
    Effects are per unit of the feature (per SD when features are z-scored)."""
    rows = {}
    for f in features:
        crit = m.t_test(f"{f} + IsCritic[T.True]:{f} = 0")
        diff = f"IsCritic[T.True]:{f}"
        rows[f] = {"public": m.params[f], "public p": m.pvalues[f],
                   "critic - public": m.params[diff], "diff p": m.pvalues[diff],
                   "critic": float(crit.effect[0]), "critic p": float(crit.pvalue)}
    return pd.DataFrame(rows).T.round(3)


def _r2_beyond_iscritic(m):
    """Model R² minus the R² of scores ~ IsCritic on the same rows."""
    return m.rsquared - smf.ols("scores ~ IsCritic", data=m.model.data.frame).fit().rsquared


def regression_table(models):
    """Side-by-side regression table for {column name: fitted long-format model}: coefficients with clustered
    standard errors in parentheses and significance stars, then the number of albums, R² and the R² beyond
    IsCritic alone. Rows: intercept and IsCritic, Spotify features, LLM features, then interactions."""
    from statsmodels.iolib.summary2 import summary_col
    names = set().union(*(m.params.index for m in models.values()))
    order = ["Intercept", "IsCritic[T.True]"]
    order += [f for f in SPOTIFY_FEATURES + LLM_FEATURES if f in names]
    order += [f"IsCritic[T.True]:{f}" for f in SPOTIFY_FEATURES + LLM_FEATURES if f"IsCritic[T.True]:{f}" in names]
    table = summary_col(
        list(models.values()), model_names=list(models), stars=True, float_format="%.3f",
        regressor_order=order, drop_omitted=True,
        info_dict={"Release-year FE": lambda m: "Yes" if YEAR_FE in m.model.formula else "No",
                   "Albums": lambda m: f"{int(m.nobs) // 2:,}",
                   "R²": lambda m: f"{m.rsquared:.3f}",
                   "R² beyond IsCritic": lambda m: f"{_r2_beyond_iscritic(m):.3f}"})
    body = table.tables[0]
    body = body.drop(index=[i for i in ["R-squared", "R-squared Adj."] if i in body.index])
    body.index = [i.replace("IsCritic[T.True]", "IsCritic") for i in body.index]
    table.tables[0] = body
    table.add_text("Features are z-scored: coefficients are points (0-10 scale) per SD.")
    table.add_text("Standard errors clustered by album.")
    if any(YEAR_FE in m.model.formula for m in models.values()):
        table.add_text("Year dummies not shown; with them, Intercept is the level for the earliest release year.")
    return table


def year_fe_check(pairs):
    """For {name: (model without year FE, same model with year FE)}: R² of each, the change in IsCritic,
    the largest change in any other coefficient shown in the regression table, and the term it belongs to."""
    rows = {}
    for name, (a, b) in pairs.items():
        terms = [t for t in a.params.index if t not in ("Intercept", "IsCritic[T.True]")]
        change = (b.params[terms] - a.params[terms]).abs()
        rows[name] = {"R² without": a.rsquared, "R² with year FE": b.rsquared,
                      "change in IsCritic": b.params["IsCritic[T.True]"] - a.params["IsCritic[T.True]"],
                      "largest coefficient change": change.max(),
                      "for": change.idxmax().replace("IsCritic[T.True]", "IsCritic")}
    return pd.DataFrame.from_dict(rows, orient="index").round(3)


def compare(models, terms=("IsCritic[T.True]",)):
    """Side-by-side coefficients (with standard errors) of `terms`, plus n and R^2, for {name: fitted model}.

    `R² beyond IsCritic` is the model's R² minus that of scores ~ IsCritic on the same rows: the share of the
    variance the features explain on top of the average critic - public gap (about 0.3 of R² on its own)."""
    rows = {}
    for name, m in models.items():
        row = {}
        for t in terms:
            row[t] = f"{m.params[t]:.3f} ({m.bse[t]:.3f})" if t in m.params else ""
        row["n (rows)"] = int(m.nobs)
        row["R²"] = round(m.rsquared, 3)
        base = smf.ols("scores ~ IsCritic", data=m.model.data.frame).fit().rsquared
        row["R² beyond IsCritic"] = round(m.rsquared - base, 3)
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
