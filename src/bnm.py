"""Helpers for the Best New Music (BNM) section of main_analysis.ipynb: are BNM albums more wanted by the
public (Discogs wants) than other albums with the same Pitchfork score?

Every function returns a table or a fitted regression, prints a short sample description, or draws one
figure, so the notebook only needs one-line calls.

Data      load_bnm_data(), analysis_samples()
Step 1    overlap_table(), plot_bnm_share(), plot_wants_by_score(), balance_table(), genre_mix()
Step 2    popularity_controls()         BNM effect, controlling for the artist's earlier popularity
Step 3    same_artist()                 BNM effect, artist fixed effects (main estimate)
Step 4    premium_by_label()            extra wants for a score >= 8.0 after BNM was introduced, split into
                                        albums with and without BNM, by era
Paper     high_score_premium_by_year()  the extra wants for each review year, BNM and non-BNM pooled; not in
          plot_premium_by_year()        the notebook, draws figures/bnm_premium_by_year.png for the paper

All regressions use fit(): OLS with fixed effects (dummies or absorbed) and artist-clustered standard errors.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

REVIEWS_CSV = "data/STAR.csv"
DISCOGS_CSV = "data/raw/discogs.csv"
BNM_START = 2003            # first Best New Music: January 2003
REISSUE_GAP = 3             # reviewed >= 3 years after the original (Discogs) release -> reissue
# archival releases Discogs dates as new, but Pitchfork treated as reissues (Best New Reissue)
ARCHIVAL = {("Hüsker Dü", "Savage Young Dü"), ("Prince", "Originals")}
MAX_GAP = 1                 # keep albums reviewed at most 1 year from release

HIGH_SCORE = 8.0            # no album below this score is BNM
BAND = (8.0, 8.9)           # scores where both BNM and non-BNM albums are common
ERAS = ["2003-09", "2010-19"]

BNM_COLOR, OTHER_COLOR = "#c0392b", "#555"


# ---------------------------------------------------------------- setup and data
def setup_style():
    """Number format and plot style for this section."""
    pd.set_option("display.float_format",
                  lambda v: f"{v:,.0f}" if abs(v) >= 100 and float(v).is_integer() else f"{v:,.3f}")
    plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})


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


def describe_labels(raw):
    """Print the number of reviews, the years they cover, and where the BNM labels come from."""
    print(f"{len(raw):,} reviews, {raw['review_year'].min()}-{raw['review_year'].max()}")
    print("label source:", raw["bnm_source"].value_counts(dropna=False).to_dict())


def analysis_samples(raw):
    """Drop reissues and albums reviewed more than MAX_GAP years from release, print the sample sizes, and
    return (full, d): `full` = every remaining review; `d` = the labeled ones from BNM_START on (main sample)."""
    full = raw[~raw["reissue"] & (raw["release_gap"] <= MAX_GAP)].copy()
    d = full[(full["review_year"] >= BNM_START) & full["bnm"].notna()].copy()

    late_review = ~raw["reissue"] & (raw["release_gap"] > MAX_GAP)
    print(f"reissues dropped: {raw['reissue'].sum()} (of which BNM-labeled: {int(raw.loc[raw['reissue'], 'bnm'].sum())})")
    print(f"reviewed more than {MAX_GAP} year from release, dropped: {late_review.sum()} "
          f"(of which BNM-labeled: {int(raw.loc[late_review, 'bnm'].sum())})")
    print(f"full sample: {len(full):,}   main sample d: {len(d):,}   BNM albums in d: {int(d['bnm'].sum())}")
    print(f"unlabeled {BNM_START}+ reviews left out (scrape not finished / not found): "
          f"{int(((full['review_year'] >= BNM_START) & full['bnm'].isna()).sum())}")
    return full, d


def _band(d):
    return d[d["score"].between(*BAND)]


# ---------------------------------------------------------------- regression engine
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


# ---------------------------------------------------------------- Step 1: descriptives
def overlap_table(d):
    """Number of albums, BNM albums and share BNM, by range of Pitchfork score."""
    bins = pd.cut(d["score"], [0, 7.5, 7.8, 8.0, 8.2, 8.4, 8.6, 8.8, 9.0, 10.01], right=False)
    return d.groupby(bins, observed=True).agg(albums=("bnm", "size"), bnm=("bnm", "sum"), share_bnm=("bnm", "mean"))


def plot_bnm_share(d, min_score=7.5):
    """Bars: share of albums labeled BNM at each score; line (right axis): number of albums behind each share."""
    share = d[d["score"] >= min_score].groupby("score_bin")["bnm"].agg(["mean", "size"])
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.bar(share.index, share["mean"], width=0.08, color=BNM_COLOR, label="share BNM (left)")
    ax.set(xlabel="Pitchfork score", ylabel="share BNM", title="Share of albums labeled BNM, by score (2003+)")

    ax2 = ax.twinx()
    ax2.plot(share.index, share["size"], "o-", color=OTHER_COLOR, ms=3, lw=1, label="number of albums (right)")
    ax2.set_ylabel("number of albums")
    ax2.set_ylim(0, None)
    ax2.grid(False)                                    # one set of gridlines (from the left axis)
    ax2.spines["right"].set_visible(True)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    plt.show()


def plot_wants_by_score(d, scores=(7.8, 9.2), min_albums=5):
    """Median Discogs wants of BNM and non-BNM albums at each score (log scale). Points based on fewer than
    `min_albums` albums are hidden (too noisy)."""
    agg = d[d["score"].between(*scores)].groupby(["score_bin", "bnm"])["want"].agg(["median", "size"])
    med = agg["median"].where(agg["size"] >= min_albums).unstack()
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot(med.index, med[0.0], "o-", color=OTHER_COLOR, label="not BNM")
    ax.plot(med.index, med[1.0], "o-", color=BNM_COLOR, label="BNM")
    ax.set(yscale="log", xlabel="Pitchfork score", ylabel="median Discogs wants (log scale)",
           title="Wants by score: BNM vs not")
    ax.legend(frameon=False)
    plt.show()


def balance_table(d):
    """Average characteristics of BNM and non-BNM albums scoring within BAND."""
    columns = ["score", "prior_log_want", "prior_log_have", "debut", "album_number", "review_year"]
    table = _band(d).groupby("bnm")[columns].mean().T
    table.columns = ["not BNM", "BNM"]
    table["difference"] = table["BNM"] - table["not BNM"]
    return table


def genre_mix(d):
    """Share of each genre among BNM and non-BNM albums scoring within BAND (columns sum to 1)."""
    band = _band(d)
    return pd.crosstab(band["genre"], band["bnm"], normalize="columns").rename(columns={0.0: "not BNM", 1.0: "BNM"})


# ---------------------------------------------------------------- Steps 2 and 3: the BNM effect
def popularity_controls(d):
    """Step 2: log_want ~ BNM + the artist's earlier popularity + album number, with score, review-year and
    genre fixed effects, on albums scoring within BAND."""
    return fit(_band(d), "log_want", ["bnm", "prior_log_want", "prior_log_have", "album_number"],
               fe=["score_bin", "review_year", "genre"], label="Step 2")


def same_artist(d):
    """Step 3 (main estimate): log_want ~ BNM + album number, with artist, score and review-year fixed effects."""
    return fit(d, "log_want", ["bnm", "album_number"], fe=["score_bin", "review_year"], absorb="artist", label="Step 3")


def describe_identifying_artists(d):
    """Print how many artists have both a BNM and a non-BNM album: only they identify the Step 3 estimate."""
    g = d.groupby("artist")["bnm"].agg(["min", "max"])
    both = g[(g["min"] == 0) & (g["max"] == 1)].index
    print(f"artists with both a BNM and a non-BNM album: {len(both)} ({d['artist'].isin(both).sum()} albums)")


# ---------------------------------------------------------------- Step 4: before vs. after BNM existed
PREMIUM_FE = ["score_bin", "review_year", "genre"]   # absorb the score and year main effects


def _with_high(full):
    return full.assign(high=(full["score"] >= HIGH_SCORE).astype(int))


def high_score_premium_by_year(full):
    """The extra log wants of a high score in each review year from BNM_START on, relative to 1999-2002 (BNM and
    non-BNM albums pooled). Returns one row per year."""
    p = _with_high(full)
    years = sorted(y for y in p["review_year"].unique() if y >= BNM_START)
    for y in years:
        p[f"high_{y}"] = p["high"] * (p["review_year"] == y)
    table = fit(p, "log_want", [f"high_{y}" for y in years], fe=PREMIUM_FE)
    table.index = pd.Index(years, name="review_year")
    return table


def plot_premium_by_year(by_year):
    """Estimates of high_score_premium_by_year() with 95% CIs."""
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.errorbar(by_year.index, by_year["coef"], yerr=1.96 * by_year["se"], fmt="o", color=BNM_COLOR, capsize=2)
    ax.axhline(0, color="#999", lw=1)
    ax.set(xlabel="review year", ylabel="extra log wants for score ≥ 8.0",
           title="High-score premium by year, relative to 1999–2002")
    plt.show()


def _labeled_eras(full):
    """Reviews before BNM_START (no label needed) and labeled reviews after it, with `high` and `era` added."""
    s = _with_high(full[(full["review_year"] < BNM_START) | full["bnm"].notna()])
    s["era"] = pd.cut(s["review_year"], [1998, 2002, 2009, 2020], labels=["pre", *ERAS]).astype(str)
    return s


def premium_by_label(full):
    """Step 4: the high-score premium relative to 1999-2002, split into albums with and without BNM, by era.
    Returns one row per (label, era)."""
    s = _labeled_eras(full)
    has_bnm = s["bnm"].fillna(0) == 1                  # before BNM_START nothing is BNM
    keys = [(label, era) for era in ERAS for label in ["BNM", "not BNM"]]
    for label, era in keys:
        s[f"{label} {era}"] = s["high"] * (has_bnm if label == "BNM" else ~has_bnm) * (s["era"] == era)
    table = fit(s, "log_want", [f"{label} {era}" for label, era in keys], fe=PREMIUM_FE)
    table.index = pd.MultiIndex.from_tuples(keys, names=["label", "era"])
    return table


def premium_by_label_table(by_label):
    """premium_by_label() laid out with one row per era: coefficient and 95% CI for BNM and not BNM."""
    out = pd.DataFrame(index=ERAS)
    for label in ["BNM", "not BNM"]:
        r = by_label.loc[label].loc[ERAS]
        out[label] = r["coef"]
        out[f"{label} 95% CI"] = [f"[{lo:.2f}, {hi:.2f}]" for lo, hi in zip(r["ci_lo"], r["ci_hi"])]
    return out


def describe_high_scorers(full):
    """Print the share of high-scoring albums that got BNM, by era."""
    s = _labeled_eras(full)
    print(f"share BNM among albums scoring >= {HIGH_SCORE}:",
          s[(s["high"] == 1) & (s["era"] != "pre")].groupby("era")["bnm"].mean().round(2).to_dict())


def plot_premium_by_label(by_label):
    """Estimates of premium_by_label() with 95% CIs."""
    fig, ax = plt.subplots(figsize=(6, 3))
    xs = np.arange(len(ERAS))
    for label, offset, color in [("BNM", -0.1, BNM_COLOR), ("not BNM", 0.1, OTHER_COLOR)]:
        r = by_label.loc[label].loc[ERAS]
        ax.errorbar(xs + offset, r["coef"], yerr=1.96 * r["se"], fmt="o", color=color, capsize=3,
                    label=f"score ≥ 8.0, {label}")
    ax.axhline(0, color="#999", lw=1)
    ax.set_xticks(xs, ERAS)
    ax.set(ylabel="extra log wants vs 1999–2002", title="High-score premium: BNM vs not")
    ax.legend(frameon=False)
    plt.show()
