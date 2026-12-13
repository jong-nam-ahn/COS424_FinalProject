"""LLM labeling of Pitchfork reviews (moved out of Textual Analysis/Textual_Analysis.ipynb).

Scores each review on five dimensions (0-10) with Gemma and writes
data/intermediate/textual_analysis_results.csv, which src/build_final.py merges into data/final_dataset.csv.

Needs a GPU and: pip install -U transformers accelerate bitsandbytes torch pandas

Run from the repository root:
    python -m src.llm_labeling            # all reviews
    python -m src.llm_labeling --n 20     # first 20 reviews only (quick check)
"""

import argparse
import json

import pandas as pd

MODEL_NAME = "google/gemma-4-E4B-it"
INPUT_PATH = "data/intermediate/pitchfork_discogs_reviews.csv"
OUTPUT_PATH = "data/intermediate/textual_analysis_results.csv"
DIMENSIONS = ["innovation", "emotional_impact", "coherence", "cultural_significance", "lyrics"]

PROMPT = """
  You are a research assistant analyzing album reviews.

  Analyze the following Pitchfork review and evaluate five dimensions using scores from 0 to 10:

  1. Innovation:
  How original, experimental, or creatively distinctive does the reviewer consider the album?

  2. Emotional impact:
  How emotionally powerful or affecting does the reviewer consider the album?

  3. Coherence:
  How successfully does the album work as a unified and consistent artistic statement?

  4. Cultural significance:
  How influential, culturally relevant, or historically important does the reviewer consider the album?

  5. Lyrics:
  How positively does the reviewer evaluate the album's lyrics, including their writing, imagery, storytelling, wordplay, and thematic depth?

  Score ranges:
  0–2	Strongly negative assessment of the dimension
  3–4	Below-average assessment
  5 Mixed, moderate, or qualified assessment
  6–7	Positive assessment
  8–9	Very strong or exceptional assessment
  10	Extraordinary assessment, supported by explicit language

  RULES:
  - Base scores only on the review text.
  - Do not use external knowledge.
  - Do not infer every dimension from overall positivity.
  - Return null if a dimension is not discussed.
  - Return only valid JSON containing five numerical scores.
  - Each value must be a number from 0 to 10 or null.
  - Do not include explanations outside the JSON.

  Review:
  {review}
  """


def load_model(model_name=MODEL_NAME):
    """Load the 4-bit quantized model and its processor."""
    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor, BitsAndBytesConfig

    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
    processor = AutoProcessor.from_pretrained(model_name)
    model = AutoModelForMultimodalLM.from_pretrained(
        model_name,
        quantization_config=quantization,
        device_map="auto",
        dtype=torch.float16,
    )
    return model, processor


def parse_response(response):
    """Parse the model's JSON answer; all-None scores if it is not valid JSON."""
    cleaned = response.strip().replace("```json", "").replace("```", "").strip()
    try:
        scores = json.loads(cleaned)
    except json.JSONDecodeError:
        return None
    return {key.lower().replace(" ", "_"): value for key, value in scores.items()}


def score_review(review, model, processor):
    """Ask the model to score one review; returns the raw text response."""
    import torch

    messages = [{"role": "user", "content": [{"type": "text", "text": PROMPT.format(review=review)}]}]
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=200, do_sample=False)

    generated = output[0][inputs["input_ids"].shape[-1]:]
    return processor.decode(generated, skip_special_tokens=True)


def label_reviews(df, model, processor):
    """Score every review in df['review']; returns a DataFrame of the five dimensions."""
    n = len(df)
    results = []
    for i, review in enumerate(df["review"]):
        response = score_review(review, model, processor)
        scores = parse_response(response)
        if scores is None:
            scores = {d: None for d in DIMENSIONS}
            print(f"Could not parse review {i + 1}: {response[:150]}")
        results.append(scores)
        print(f"Completed review {i + 1}/{n}")
    return pd.DataFrame(results, index=df.index)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default=INPUT_PATH)
    parser.add_argument("--output", default=OUTPUT_PATH)
    parser.add_argument("--n", type=int, default=None, help="label only the first n reviews")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    if args.n is not None:
        df = df.head(args.n).copy()

    model, processor = load_model()
    scores_df = label_reviews(df, model, processor)
    pd.concat([df, scores_df], axis=1).to_csv(args.output, index=False)
    print(f"Wrote {len(df):,} rows to {args.output}")


if __name__ == "__main__":
    main()
