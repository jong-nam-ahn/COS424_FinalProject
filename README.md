# COS424_FinalProject

## Critics vs. The Public: a tale of two ratings

Jongnam Ahn, Sawyer Dilks, Kevin Weng

## Repository structure

```
main_analysis.ipynb        main analysis notebook (reads data/final_dataset.csv)
data/
  raw/                     original and scraped sources
    P4KxSpotify.csv        Pitchfork reviews with Spotify audio features (original dataset)
    discogs.csv            Discogs ratings for each Pitchfork album (scraped)
    reviews.csv            full Pitchfork review text
    bnm_scraped.csv        Best New Music labels scraped from Pitchfork (post-2017 reviews)
    conway_database.sqlite Conway's Pitchfork database (Best New Music labels to Jan 2017)
  intermediate/            merge steps, in order (not tracked in git: rebuild with step 1)
    pitchfork_discogs.csv          P4KxSpotify + Discogs, matched and filtered
    pitchfork_discogs_reviews.csv  + review text + Best New Music labels
    textual_analysis_results.csv   + LLM review features
  final_dataset.csv        final aggregate: all of the above in one file
src/
  eda.py                   loading, summary tables and plots called by the notebook
  reg.py                   critic vs public regressions
  bnm.py                   Best New Music analysis helpers
  llm_labeling.py          scores each review with an LLM -> intermediate/textual_analysis_results.csv
  build_final.py           merges the intermediate files into data/final_dataset.csv
  scraping/
    collect_discogs.py     looks up each album on the Discogs API
    combine_discogs.py     combines per-person Discogs scrapes into data/raw/discogs.csv
    build_dataset.py       joins and filters the data into data/intermediate/pitchfork_discogs.csv
    scrape_bnm.py          scrapes Best New Music labels into data/raw/bnm_scraped.csv
    add_bnm.py             adds Best New Music labels to data/intermediate/pitchfork_discogs_reviews.csv
    text_norm.py           album name matching
```

All commands below are run from the repository root.

## Quick start

### 0. Install dependencies

```bash
pip install -r requirements.txt
```

### 1. Scrape Discogs and build the dataset

`data/raw/` and `data/final_dataset.csv` are in the repo, so this step is only needed to reproduce them. `data/intermediate/` is not tracked in git; these steps recreate it. The scraper skips albums already in its output file, so delete `data/raw/discogs.csv` first to scrape everything from scratch.

```bash
# 1a. Set a Discogs API token (https://www.discogs.com/settings/developers)
export DISCOGS_TOKEN=your_token_here

# 1b. Scrape Discogs ratings for the Pitchfork albums into data/raw/discogs.csv
python src/scraping/collect_discogs.py --limit 20 --output data/raw/discogs.csv   # quick test
python src/scraping/collect_discogs.py --hours 4  --output data/raw/discogs.csv   # stops cleanly after 4 hours

# 1c. Join with Pitchfork and save data/intermediate/pitchfork_discogs.csv
python src/scraping/build_dataset.py

# 1d. Add Best New Music labels, LLM review features, then build data/final_dataset.csv
python src/scraping/add_bnm.py
python -m src.llm_labeling      # needs a GPU
python -m src.build_final
```

### 2. Run the EDA

```bash
# 2a. Open the notebook and run all cells
jupyter notebook main_analysis.ipynb

```
