"""Build data/final_dataset.csv, the single dataset main_analysis.ipynb reads.

Pipeline (each step's output feeds the next):
    data/raw/P4KxSpotify.csv + data/raw/discogs.csv
        -> data/intermediate/pitchfork_discogs.csv          (src/scraping/build_dataset.py)
    + review text from data/raw/reviews.csv
        -> data/intermediate/pitchfork_discogs_reviews.csv  (Textual Analysis/pitchfork_discogs_review.ipynb)
    + Best New Music labels (data/raw/conway_database.sqlite, data/raw/bnm_scraped.csv)
        -> same file, best_new_album / bnm_source             (src/scraping/add_bnm.py)
    + LLM review features
        -> data/intermediate/textual_analysis_results.csv   (src/llm_labeling.py)
    -> data/final_dataset.csv                                (this script)

The final file is pitchfork_discogs_reviews.csv (latest BNM labels) with the five LLM
features taken from textual_analysis_results.csv. Run from the repository root:
    python -m src.build_final
"""
import pandas as pd

REVIEWS_CSV = "data/intermediate/pitchfork_discogs_reviews.csv"
LLM_CSV = "data/intermediate/textual_analysis_results.csv"
OUTPUT = "data/final_dataset.csv"
LLM_FEATURES = ["innovation", "emotional_impact", "coherence", "cultural_significance", "lyrics"]
KEYS = ["artist", "album", "reviewauthor", "score", "review"]


def build(reviews_path=REVIEWS_CSV, llm_path=LLM_CSV):
    reviews = pd.read_csv(reviews_path)
    llm = pd.read_csv(llm_path)
    # The LLM file was labeled row by row from the reviews file, so the rows line up.
    if len(reviews) != len(llm) or not reviews[KEYS].equals(llm[KEYS]):
        raise ValueError(f"{reviews_path} and {llm_path} rows do not line up; re-run src/llm_labeling.py")
    return pd.concat([reviews, llm[LLM_FEATURES]], axis=1)


def main():
    df = build()
    df.to_csv(OUTPUT, index=False)
    print(f"Wrote {len(df):,} albums x {df.shape[1]} columns to {OUTPUT}")


if __name__ == "__main__":
    main()
