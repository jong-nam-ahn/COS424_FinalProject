# Critics vs. The Public: A Tale of Two Ratings

**COS 424 Final Project** · Jongnam Ahn, Sawyer Dilks, Kevin Weng

Do professional critics and the listening public judge albums the same way? We pair every Pitchfork review with the album's Discogs community rating and ask:

- **How far apart are critics and the public?** Pitchfork scores the same albums about 1.3 points lower (on a 0–10 scale), and the two rank albums very differently.
- **What explains each audience's scores?** We compare an album's sound (Spotify audio features) with what its review says (features an LLM scores from the review text).
- **Do critics shape public demand?** We test whether Pitchfork's *Best New Music* label makes albums more wanted on Discogs.

## Built on

This project extends the **P4KxSpotify** dataset of Pitchfork reviews matched with Spotify audio features:

> Anthony T. Pinter, Jacob M. Paul, Jessie Smith, and Jed R. Brubaker. 2020. [**P4KxSpotify: A Dataset of Pitchfork Music Reviews and Spotify Musical Features**](https://ojs.aaai.org/index.php/ICWSM/article/view/7355/7209). *Proceedings of the International AAAI Conference on Web and Social Media (ICWSM)*, 14(1), 895–902.

We add four things to it: Discogs community ratings, the full review text, Best New Music labels, and LLM-scored review features.

## Data sources

| File | What it is | Source |
|---|---|---|
| `data/raw/P4KxSpotify.csv` | Pitchfork reviews with Spotify audio features | [P4KxSpotify (Zenodo)](https://zenodo.org/records/3603330) |
| `data/raw/discogs.csv` | Discogs community ratings, haves and wants for each album | scraped with `collect_discogs.py` |
| `data/raw/reviews.csv` | Full Pitchfork review text | [mattismegevand/pitchfork (Hugging Face)](https://huggingface.co/datasets/mattismegevand/pitchfork) |
| `data/raw/conway_database.sqlite` | Pitchfork reviews with Best New Music labels, to Jan 2017 | [nolanbconaway/pitchfork-data](https://github.com/nolanbconaway/pitchfork-data) |
| `data/raw/bnm_scraped.csv` | Best New Music labels for reviews after Jan 2017 | scraped with `scrape_bnm.py` |

Everything in `data/raw/` and the final `data/final_dataset.csv` (10,516 albums) is in the repo, so **you can run the analysis without rebuilding anything**.

## Repository structure

```
main_analysis.ipynb            main analysis notebook (reads data/final_dataset.csv)
requirements.txt
data/
├── raw/                       original and scraped sources (see Data sources)
├── intermediate/              merge steps, in order (not tracked in git; rebuilt by the pipeline)
│   ├── pitchfork_discogs.csv              P4KxSpotify + Discogs, matched and filtered
│   ├── pitchfork_discogs_reviews.csv      + review text + Best New Music labels
│   └── textual_analysis_results.csv       + LLM review features
└── final_dataset.csv          final dataset: all of the above in one file
src/
├── eda.py                     summary tables and plots for the EDA
├── reg.py                     critic vs public regressions
├── bnm.py                     Best New Music analysis helpers
├── llm_labeling.py            scores each review with an LLM
├── build_final.py             merges the intermediate files into data/final_dataset.csv
└── scraping/
    ├── collect_discogs.py     looks up each album on the Discogs API
    ├── build_dataset.py       matches Pitchfork with Discogs and filters the albums
    ├── add_reviews.py         adds the full review text
    ├── add_bnm.py             adds Best New Music labels (Conway's database + scraped labels)
    ├── scrape_bnm.py          scrapes Best New Music labels from pitchfork.com
    └── text_norm.py           artist and album name normalization for matching
Milestone2/                    milestone 2 notebook and report
```

## Quick start

Python 3.12. Run every command from the repository root.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook main_analysis.ipynb     # then Run All
```

## Rebuilding the complete dataset

Only needed to reproduce `data/final_dataset.csv` from scratch. The pipeline has seven steps; each one reads the previous step's output.

```
P4KxSpotify.csv ─┐
                 ├─ 2. build_dataset ─ 3. add_reviews ─ 4. add_bnm ─ 5. scrape_bnm ─ 6. llm_labeling ─ 7. build_final ─▶ final_dataset.csv
1. Discogs ──────┘      (match+filter)    (review text)   (Conway BNM)  (BNM after 2017)  (LLM features)
```

### 1. Scrape Discogs ratings

Get a personal access token at [discogs.com/settings/developers](https://www.discogs.com/settings/developers). With a token the scraper runs at 60 requests per minute (about 3 requests per album), so the full run of roughly 18,000 albums takes about 15 hours. It writes each album as it goes and skips albums already in the output, so you can stop and resume it at any time.

```bash
export DISCOGS_TOKEN=your_token_here
rm -f data/raw/discogs.csv                       # only to scrape everything from scratch

python src/scraping/collect_discogs.py --limit 20     # quick test
python src/scraping/collect_discogs.py --hours 4      # stops cleanly after 4 hours; re-run to continue
python src/scraping/collect_discogs.py                # everything
```

### 2. Match Pitchfork with Discogs

Keeps studio albums with Spotify features and at least 10 Discogs ratings, reviewed within 2 years of release.

```bash
python src/scraping/build_dataset.py      # -> data/intermediate/pitchfork_discogs.csv
```

### 3. Add the review text

```bash
python src/scraping/add_reviews.py        # -> data/intermediate/pitchfork_discogs_reviews.csv
```

### 4–5. Add Best New Music labels

Conway's database covers reviews up to January 2017. Reviews after that are labeled by opening each one on pitchfork.com in a headless browser and checking whether the score circle is red. This takes about 1,600 pages at 2 seconds each.

```bash
python src/scraping/add_bnm.py            # 4. labels from Conway's database (and any existing scrape)

playwright install chromium               # once, for the scraper
python src/scraping/scrape_bnm.py --limit 20    # 5. quick test
python src/scraping/scrape_bnm.py               #    the rest; writes data/raw/bnm_scraped.csv and the labels
```

Both steps update `data/intermediate/pitchfork_discogs_reviews.csv` in place. Re-running `add_bnm.py` redoes the merge from the saved scrape.

### 6. Score the reviews with an LLM

Scores each review from 0 to 10 on innovation, emotional impact, coherence, cultural significance and lyrics, using `google/gemma-4-E4B-it`. **This needs a GPU** and extra packages that are not in `requirements.txt`.

```bash
pip install -U transformers accelerate bitsandbytes torch
python -m src.llm_labeling --n 20         # quick check on the first 20 reviews
python -m src.llm_labeling                # all reviews -> data/intermediate/textual_analysis_results.csv
```

### 7. Build the final dataset

```bash
python -m src.build_final                 # -> data/final_dataset.csv
```

Then run `main_analysis.ipynb` as in [Quick start](#quick-start).

## What's in the analysis

`main_analysis.ipynb` runs top to bottom:

1. **Exploratory analysis**: Pitchfork scores, Discogs ratings, Spotify audio features (UMAP, PCA) and the LLM review features.
2. **Critic vs public regressions**: the size of the critic–public gap, and how much audio and review-text features explain for each audience.
3. **Best New Music**: whether the label raises Discogs wants and ratings, using same-score comparisons, artist fixed effects and a pre-2003 placebo.
4. **Appendices**: whether the gap changes with release year, and the regressions with release-year fixed effects.
