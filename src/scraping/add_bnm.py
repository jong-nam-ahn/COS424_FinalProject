"""Add a Best New Music flag from Conway's Pitchfork scrape to data/intermediate/pitchfork_discogs_reviews.csv.

Source: data/raw/conway_database.sqlite (github.com/nolanbconaway/pitchfork-data, pitchfork.db),
which covers reviews published 1999-01-05 .. 2017-01-08.

best_new_album:
    1 / 0  -> review published inside Conway's window and matched to a Conway review
    0      -> also any review before 2003-01-01, when Best New Music did not exist yet
    1 / 0  -> after Conway's window: taken from data/raw/bnm_scraped.csv (scrape_bnm.py) when present
    NULL   -> not labeled by any of the above

bnm_source records where each label came from: "conway", "pre_2003", "scraper", or NULL (no label).
Filter on bnm_source == "scraper" to see the albums labeled by scrape_bnm.py.

Matching, in order (each review takes the first pass that finds it):
    1. normalized (artist, album), using any of the review's artists in Conway's artists table
    2. same, after deleting non-ASCII characters (Conway's scraper dropped them: "Beyoncé" -> "beyonc")
    3. normalized album title + identical score + publication date within 3 days (artist spelled differently)
Ties are broken by identical score first, then the closest publication date.
"""
import sqlite3
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from text_norm import normalize  # noqa: E402

CSV = "data/intermediate/pitchfork_discogs_reviews.csv"
DB = "data/raw/conway_database.sqlite"
MAX_DATE_GAP_DAYS = 3
BNM_START = pd.Timestamp("2003-01-01")
SCRAPED = "data/raw/bnm_scraped.csv"  # written by scrape_bnm.py; optional
RED = "rgb(255,53,48)"  # Pitchfork's Best New Music circle border


def ascii_norm(s):
    return normalize("".join(ch for ch in str(s) if ord(ch) < 128))


def load_conway():
    con = sqlite3.connect(DB)
    reviews = pd.read_sql("SELECT reviewid, title, artist, score, best_new_music, pub_date FROM reviews", con)
    artists = pd.read_sql("SELECT reviewid, artist FROM artists", con)
    con.close()
    reviews = reviews.drop_duplicates("reviewid")
    reviews["pub_date"] = pd.to_datetime(reviews["pub_date"])
    # one row per (review, artist name): the combined string plus each individual artist
    names = pd.concat([reviews[["reviewid", "artist"]], artists]).drop_duplicates()
    keyed = names.rename(columns={"artist": "c_artist"}).merge(reviews.drop(columns="artist"), on="reviewid")
    return reviews, keyed


def best_match(left, right, on):
    """Merge and keep, per review row, the candidate with identical score, then closest date."""
    m = left.merge(right, on=on)
    m["score_gap"] = (m["score"] - m["c_score"]).abs()
    m["date_gap"] = (m["date"] - m["pub_date"]).dt.days.abs()
    return m.sort_values(["score_gap", "date_gap"]).drop_duplicates("row")


def main():
    d = pd.read_csv(CSV)
    d = d.drop(columns=["best_new_album", "bnm_source"], errors="ignore")
    date = pd.to_datetime(d["date"])
    reviews, keyed = load_conway()
    window_end = reviews["pub_date"].max()

    in_window = d[date <= window_end]
    left = pd.DataFrame({"row": in_window.index, "artist": in_window["artist"], "album": in_window["album"],
                         "score": in_window["score"], "date": date[in_window.index]})
    right = keyed.rename(columns={"score": "c_score"})

    matched = []
    for norm in (normalize, ascii_norm):
        todo = left[~left["row"].isin(pd.concat(matched)["row"] if matched else [])]
        l = todo.assign(a=todo["artist"].map(norm), t=todo["album"].map(norm))
        r = right.assign(a=right["c_artist"].map(norm), t=right["title"].map(norm))
        matched.append(best_match(l, r, ["a", "t"]).assign(pass_=norm.__name__))

    todo = left[~left["row"].isin(pd.concat(matched)["row"])]
    l = todo.assign(t=todo["album"].map(normalize))
    r = right.drop_duplicates("reviewid").assign(t=right["title"].map(ascii_norm))
    fb = best_match(l, r, ["t"])
    fb = fb[(fb["score_gap"] == 0) & (fb["date_gap"] <= MAX_DATE_GAP_DAYS)]
    matched.append(fb.assign(pass_="title+score+date"))

    matched = pd.concat(matched)
    d["best_new_album"] = pd.Series(matched["best_new_music"].values, index=matched["row"]).astype("Int64")
    d["bnm_source"] = pd.Series("conway", index=matched["row"]).reindex(d.index).astype("string")
    # Best New Music started in January 2003, so earlier reviews are 0 even when Conway lacks them
    # (his scrape skipped one page: 5 reviews from April 2001, checked by hand on pitchfork.com).
    pre = d["best_new_album"].isna() & (date < BNM_START)
    n_pre_bnm_fill = int(pre.sum())
    d.loc[pre, ["best_new_album", "bnm_source"]] = [0, "pre_2003"]

    # Reviews after Conway's window: labels from scrape_bnm.py (red score circle on pitchfork.com)
    n_scraped = n_from_color = 0
    if Path(SCRAPED).exists():
        s = pd.read_csv(SCRAPED)
        # Pages whose score number never filled in (page_score 0, status score_mismatch/score_not_loaded)
        # already passed the title check, so label them from the recorded circle color.
        unloaded = s["status"].isin(["score_mismatch", "score_not_loaded"]) & (s["page_score"] == 0) \
            & s["circle_color"].notna()
        s.loc[unloaded, "best_new_album"] = (s.loc[unloaded, "circle_color"].str.replace(" ", "")
                                             == RED).astype(int)
        n_from_color = int(unloaded.sum())
        s = s[(s["status"] == "ok") | unloaded].drop_duplicates(["artist", "album"], keep="last")
        lab = d[["artist", "album"]].merge(s[["artist", "album", "best_new_album"]], how="left")["best_new_album"]
        fill = d["best_new_album"].isna() & lab.notna().values
        d.loc[fill, "best_new_album"] = lab[fill.values].astype(int).values
        d.loc[fill, "bnm_source"] = "scraper"
        n_scraped = int(fill.sum())
    d.to_csv(CSV, index=False)

    # ---- report ----
    n_out = int((date > window_end).sum())
    print(f"Conway window ends {window_end.date()}")
    print(f"rows: {len(d)}  in window: {len(in_window)}  after window (NULL): {n_out}")
    print("matched per pass:", matched["pass_"].value_counts().to_dict())
    print(f"unmatched in window: {len(in_window) - len(matched)} "
          f"({n_pre_bnm_fill} set to 0 as pre-2003, rest NULL)")
    print(f"matched with score mismatch: {(matched['score_gap'] > 0).sum()}, "
          f"date gap > {MAX_DATE_GAP_DAYS} days: {(matched['date_gap'] > MAX_DATE_GAP_DAYS).sum()}")
    print(f"after-window reviews labeled from {SCRAPED}: {n_scraped} "
          f"({n_from_color} scraped rows read from circle color because the score never loaded)")
    print("best_new_album counts:", d["best_new_album"].value_counts(dropna=False).to_dict())
    print("bnm_source counts:", d["bnm_source"].value_counts(dropna=False).to_dict())


if __name__ == "__main__":
    main()
