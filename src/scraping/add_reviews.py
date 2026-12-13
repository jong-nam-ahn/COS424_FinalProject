"""Add the full Pitchfork review text to data/intermediate/pitchfork_discogs.csv.

Source: data/raw/reviews.csv (https://huggingface.co/datasets/mattismegevand/pitchfork).
Albums are matched on lower-cased, trimmed artist and album names. Albums with no matching review are
dropped, because the LLM features need the text, and so are the 8 with no record label (mixtapes and free
releases). The columns build_dataset.py derives for the
first analyses (match quality, percentiles, prior ratings, atypicality) are not carried forward.

Usage (from the repository root): python src/scraping/add_reviews.py
Writes data/intermediate/pitchfork_discogs_reviews.csv; add_bnm.py then adds Best New Music labels to it.
"""
import pandas as pd

ALBUMS = "data/intermediate/pitchfork_discogs.csv"
REVIEWS = "data/raw/reviews.csv"
OUTPUT = "data/intermediate/pitchfork_discogs_reviews.csv"
DERIVED = ["match_quality", "lag", "pP", "pD", "gap", "prior_P", "prior_D", "atypicality", "log_have"]


def key(df):
    return df["artist"].str.lower().str.strip(), df["album"].str.lower().str.strip()


def main():
    albums = pd.read_csv(ALBUMS).drop(columns=DERIVED)
    reviews = pd.read_csv(REVIEWS)
    albums["artist_key"], albums["album_key"] = key(albums)
    reviews["artist_key"], reviews["album_key"] = key(reviews)
    reviews = reviews.drop_duplicates(["artist_key", "album_key"])[["artist_key", "album_key", "review"]]

    merged = albums.merge(reviews, on=["artist_key", "album_key"], how="left", validate="one_to_one")
    merged = merged.drop(columns=["artist_key", "album_key"])
    print(f"{merged['review'].notna().sum():,} of {len(merged):,} albums matched to a review")
    merged = merged.dropna(subset=["review", "recordlabel"])
    merged.to_csv(OUTPUT, index=False)
    print(f"Wrote {len(merged):,} albums to {OUTPUT}")


if __name__ == "__main__":
    main()
