"""Label Best New Music for reviews outside Conway's window by checking the score circle on pitchfork.com.

A review is Best New Music when the circle around its score is red. This script opens each review in
a real browser (Playwright/Chromium), finds the ScoreCircle element in the review header and reads its
rendered border color: rgb(255, 53, 48) = red = Best New Music, rgb(43, 43, 43) = not. It also records
whether the red up-arrow icon next to the circle is present, as a cross-check.

Usage (from the repository root):
    # 1. Look at one page: prints what was detected, so you can compare with what you see
    python src/scraping/scrape_bnm.py --inspect https://pitchfork.com/reviews/albums/9472-the-crane-wife/ --score 8.4

    # 2. Label the reviews that are still NULL in data/intermediate/pitchfork_discogs_reviews.csv
    python src/scraping/scrape_bnm.py --limit 20          # quick test
    python src/scraping/scrape_bnm.py                     # everything (~1,585 pages)

Step 2 ends with a summary (albums searched, hits, best new album) and then writes the labels into
data/intermediate/pitchfork_discogs_reviews.csv: best_new_album gets 0/1, and bnm_source = "scraper" marks the
albums labeled this way. Running src/scraping/add_bnm.py on its own redoes that merge.

Results are appended to the output CSV after every album, so the script can be stopped and re-run;
albums already in the output are skipped. Add --headed to watch the browser.
"""
import argparse
import csv
import os
import re
import sys
import time
import unicodedata
from pathlib import Path
from urllib.parse import quote_plus

import pandas as pd
from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).parent))
from text_norm import normalize  # noqa: E402

REVIEWS_CSV = "data/intermediate/pitchfork_discogs_reviews.csv"
OUT = "data/raw/bnm_scraped.csv"
BASE = "https://pitchfork.com"
DELAY_SECONDS = 2.0
FIELDS = ["artist", "album", "score", "date", "url", "status", "page_score", "circle_color", "circle_class", "red_circle",
          "red_arrow", "reissue_text", "best_new_album"]

# Runs inside the page. Pitchfork's review header looks like this (class suffixes are random hashes):
#   ScoreBoxWrapper-...
#     SvgWrapper-...     red up-arrow icon (fill rgb(255, 53, 48)), shown with a red circle
#     ScoreCircle-...    border rgb(255, 53, 48) = Best New Music, rgb(43, 43, 43) = not
#       p.Rating-...     "8.2"
DETECT_JS = r"""
(scoreTexts) => {
  const parse = (c) => {
    const m = c && c.match(/rgba?\(\s*([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)(?:\s*[,/]\s*([\d.]+%?))?/);
    if (!m) return null;
    let a = m[4] === undefined ? 1 : (m[4].endsWith('%') ? parseFloat(m[4]) / 100 : +m[4]);
    return {r: +m[1], g: +m[2], b: +m[3], a};
  };
  const isRed = (c) => { const p = parse(c); return !!p && p.a > 0.3 && p.r >= 170 && p.g <= 110 && p.b <= 110; };

  const circles = [...document.querySelectorAll('[class*="ScoreCircle"]')];
  if (!circles.length) return {found: false, heading: document.title || ''};
  const ratingOf = (c) => (c.querySelector('[class*="Rating"]')?.textContent || c.textContent || '').trim();
  // the review's own circle: the one showing our score (pages can list other reviews too),
  // else the one in the page header, else the first
  const circle = circles.find(c => scoreTexts.includes(ratingOf(c)))
    || document.querySelector('header [class*="ScoreCircle"]') || circles[0];
  const color = getComputedStyle(circle).borderTopColor;
  const box = circle.closest('[class*="ScoreBox"]') || circle.parentElement;
  const arrowFills = [...box.querySelectorAll('[class*="SvgWrapper"] svg, [class*="SvgWrapper"] svg *')]
    .map(s => getComputedStyle(s).fill);
  const header = (circle.closest('header') || box).innerText.toLowerCase();
  return {
    found: true,
    pageScore: ratingOf(circle),
    scoreMatch: scoreTexts.includes(ratingOf(circle)),
    circleColor: color,
    circleClass: circle.className,  // e.g. "ScoreCircle-cIsUFN iWsSHy" (red) / "... cTYdku" (black); hashes can change
    red: isRed(color),
    arrow: arrowFills.some(isRed),
    reissueText: header.includes('best new reissue'),
    heading: document.querySelector('h1')?.innerText || document.title || '',
  };
}
"""


LETTERS = str.maketrans({"æ": "ae", "Æ": "ae", "ø": "o", "Ø": "o", "œ": "oe", "Œ": "oe", "ß": "ss",
                         "ł": "l", "Ł": "l", "đ": "d", "Đ": "d", "þ": "th", "ð": "d"})


def slugify(s):
    s = unicodedata.normalize("NFKD", str(s).translate(LETTERS))
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    s = re.sub(r"[‘’´`'\"]", "", s)
    return re.sub(r"[^a-z0-9]+", "-", s).strip("-")


def candidate_urls(artist, album):
    """Pitchfork's current URLs are /reviews/albums/<artist>-<album>/ (older ones redirect)."""
    artists = [artist] + ([artist[4:]] if artist.lower().startswith("the ") else [])
    albums = [album, re.sub(r"\s*[\(\[].*?[\)\]]|\s+(EP|LP)$", "", album, flags=re.I)]
    out = []
    for a in artists:
        for t in albums:
            u = f"{BASE}/reviews/albums/{slugify(a)}-{slugify(t)}/"
            if u not in out:
                out.append(u)
    return out


def score_texts(score):
    if score is None:
        return []
    s = f"{float(score):.1f}"
    return [s, "10"] if s == "10.0" else [s]


class Checker:
    def __init__(self, headed=False):
        self.pw = sync_playwright().start()
        self.browser = self.pw.chromium.launch(headless=not headed)
        self.page = self.browser.new_page()

    def close(self):
        self.browser.close()
        self.pw.stop()

    def open(self, url):
        resp = self.page.goto(url, wait_until="domcontentloaded", timeout=30000)
        if resp is None or resp.status >= 400:
            return False
        try:
            self.page.wait_for_load_state("networkidle", timeout=8000)
        except Exception:
            pass  # pages with endless ad traffic never go idle; the content is already there
        return True

    def detect(self, score):
        """The score circle is rendered by JavaScript, so wait for it (up to 10 s) before reading it."""
        try:  # wait for the circle showing this album's score (other reviews' circles may load first)
            self.page.wait_for_function(
                """(texts) => [...document.querySelectorAll('[class*="ScoreCircle"]')].some(c => !texts.length ||
                     texts.includes((c.querySelector('[class*="Rating"]')?.textContent || c.textContent).trim()))""",
                arg=score_texts(score), timeout=10000)
        except Exception:
            pass  # not there after 10 s: read whatever is on the page; the score check then fails the page
        return self.page.evaluate(DETECT_JS, score_texts(score))

    def search(self, artist, album):
        """Fallback: Pitchfork's search page, returning album-review links that mention the album slug."""
        if not self.open(f"{BASE}/search/?query={quote_plus(f'{artist} {album}')}"):
            return []
        links = self.page.eval_on_selector_all("a[href*='/reviews/albums/']", "as => as.map(a => a.href)")
        slug = slugify(album)
        return list(dict.fromkeys(u.split("?")[0] for u in links if slug and slug in u))[:3]

    def check_review(self, artist, album, score):
        """Locate the review page from artist + album and return a result row."""
        urls = candidate_urls(artist, album)
        tried_search = False
        status, res, used = "not_found", None, None
        while urls:
            u = urls.pop(0)
            time.sleep(DELAY_SECONDS)
            if self.open(u):
                used = self.page.url  # kept for failed rows too, so they can be checked with --inspect
                res = self.detect(score)
                if not res.get("found"):
                    status = "no_score_circle"
                elif normalize(album) not in normalize(res["heading"]):
                    status = "wrong_page"
                elif not res["scoreMatch"]:
                    status = "score_not_loaded"
                else:
                    status = "ok"
                    break
            if not urls and not tried_search:
                tried_search = True
                time.sleep(DELAY_SECONDS)
                urls = self.search(artist, album)
        row = {"artist": artist, "album": album, "score": score, "url": used or "", "status": status}
        if res and res.get("found"):
            row.update(page_score=res["pageScore"], circle_color=res["circleColor"], circle_class=res["circleClass"])
        if status == "ok":
            bnm = res["red"] and not res["reissueText"]
            row.update(red_circle=int(res["red"]), red_arrow=int(res["arrow"]),
                       reissue_text=int(res["reissueText"]), best_new_album=int(bnm))
        return row


def append(path, row, fields):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def run_inspect(args):
    c = Checker(headed=args.headed)
    try:
        c.open(args.inspect)
        res = c.detect(args.score)
        print("final URL:", c.page.url)
        for k, v in res.items():
            print(f"{k:12s} {v}")
        if not res.get("found"):
            print("No ScoreCircle element on this page.")
    finally:
        c.close()


def run_label(args):
    d = pd.read_csv(REVIEWS_CSV, dtype={"best_new_album": "Int64"})
    todo = d[d["best_new_album"].isna()] if "best_new_album" in d else d
    if os.path.exists(OUT):
        done = pd.read_csv(OUT)
        todo = todo[~todo.set_index(["artist", "album"]).index.isin(done.set_index(["artist", "album"]).index)]
    todo = todo.sample(frac=1, random_state=0)  # random order: a partial run is a random sample
    if args.limit:
        todo = todo.head(args.limit)
    print(f"{len(todo)} reviews to check")
    run_rows = []
    c = Checker(headed=args.headed)
    try:
        for i, s in enumerate(todo.itertuples(), 1):
            try:
                row = c.check_review(s.artist, s.album, s.score)
            except Exception as e:  # network hiccup etc.: record it, retry by deleting the row later
                row = {"artist": s.artist, "album": s.album, "score": s.score, "status": f"error: {e}"[:200]}
            row["date"] = s.date
            append(OUT, row, FIELDS)
            run_rows.append(row)
            print(f"[{i}/{len(todo)}] {row['status']:18s} bnm={row.get('best_new_album', '-')}  {s.artist} - {s.album}")
    except KeyboardInterrupt:
        print("\nStopped early; summarizing what was checked.")
    finally:
        c.close()

    if run_rows:
        summarize("This run", pd.DataFrame(run_rows))
    if os.path.exists(OUT):
        summarize(f"All runs so far ({OUT})", pd.read_csv(OUT))

    # Write the labels into best_new_album / bnm_source of the reviews CSV
    print(f"\nUpdating {REVIEWS_CSV} ...")
    import add_bnm
    add_bnm.main()


def summarize(title, df):
    ok = df[df["status"] == "ok"]
    bnm = int((ok["best_new_album"] == 1).sum())
    print(f"\n=== {title} ===")
    print(f"albums searched:          {len(df)}")
    print(f"hits (review page found): {len(ok)}  ({len(ok) / len(df):.1%})")
    print(f"best new album:           {bnm}  ({bnm / len(ok):.1%} of hits)" if len(ok) else "best new album:           0")
    if len(ok):
        print(f"best new reissue (red circle, labeled 0): {int(ok['reissue_text'].sum())}")
        odd = int((ok["red_circle"] != ok["red_arrow"]).sum())
        if odd:
            print(f"red circle and red arrow disagree (check by hand): {odd}")
    misses = df.loc[df["status"] != "ok", "status"].str.split(":").str[0].value_counts()
    if len(misses):
        print("not labeled, by reason:   " + ", ".join(f"{k} {v}" for k, v in misses.items()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--inspect", metavar="URL", help="check one review page and print what was detected")
    p.add_argument("--score", type=float, help="the review's score (optional with --inspect)")
    p.add_argument("--limit", type=int, help="only check this many reviews")
    p.add_argument("--headed", action="store_true", help="show the browser window")
    args = p.parse_args()
    if args.inspect:
        run_inspect(args)
    else:
        run_label(args)


if __name__ == "__main__":
    main()
