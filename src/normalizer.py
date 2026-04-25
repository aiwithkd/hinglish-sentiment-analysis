"""
Hinglish Text Normalization Pipeline

Converts noisy, code-mixed Hinglish text to clean English for downstream NLP tasks.

Two-stage normalization:
  Stage 1 — Rule-based:
    - Lowercase and whitespace normalization
    - URL, mention, hashtag, emoji removal via Regex
    - Repeated character normalization (mastttt → mast)
    - Punctuation stripping
    - Slang expansion using slang_map.json

  Stage 2 — Lexicon-based:
    - Multi-word Hinglish phrase substitution (longest match first)
    - Single-word Hinglish token substitution using hinglish_map.json
    - Stopword removal for NLP-ready output

Design choice — longest match first:
  "bohot acha" should map to "very good" as a unit, not "very" + "good" separately.
  Sorting the lexicon by phrase length descending ensures multi-word phrases
  are matched before their constituent words.

Output columns added:
  - normalized_text : cleaned, normalized English text
  - norm_changes    : number of substitutions made (normalization depth)
"""

import re
import json
import pandas as pd

# ── Load lexicons ──────────────────────────────────────────────────────────────
with open("data/lexicons/hinglish_map.json") as f:
    HINGLISH_MAP = json.load(f)

with open("data/lexicons/slang_map.json") as f:
    SLANG_MAP = json.load(f)

# Sort by phrase length descending — ensures longest match first
HINGLISH_SORTED = sorted(HINGLISH_MAP.items(), key=lambda x: len(x[0]), reverse=True)
SLANG_SORTED    = sorted(SLANG_MAP.items(),    key=lambda x: len(x[0]), reverse=True)

# Stopwords to remove after normalization
STOPWORDS = {
    "the","a","an","is","it","in","on","at","to","for","of","and","or",
    "but","not","with","this","that","was","are","be","as","by","from",
    "have","has","had","will","would","could","should","been","via","cc",
    "so","just","also","very","quite","really","actually","still","even",
    "do","did","does","been","being","am","were","he","she","they","we",
    "you","i","me","my","your","our","its","his","her","their","them",
    "who","what","when","where","how","which","if","then","than","both"
}


# ── Stage 1: Rule-based cleaning ───────────────────────────────────────────────
def clean_text(text):
    """Apply rule-based normalization: removes noise, normalizes structure."""
    text = str(text).lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Remove @mentions
    text = re.sub(r"@\w+", "", text)

    # Remove hashtag symbol, keep word
    text = re.sub(r"#(\w+)", r"\1", text)

    # Remove emojis and non-ASCII characters
    text = re.sub(r"[^\x00-\x7F]+", " ", text)

    # Normalize repeated characters: mastttt → mast, niceee → nice
    # Keep max 2 consecutive identical characters, then reduce to 1
    text = re.sub(r"(.)\1{2,}", r"\1", text)

    # Remove punctuation except apostrophes within words
    text = re.sub(r"[^\w\s]", " ", text)

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


# ── Stage 2: Lexicon-based substitution ────────────────────────────────────────
def apply_slang_map(text):
    """Expand slang and abbreviations using slang_map.json."""
    changes = 0
    for slang, expansion in SLANG_SORTED:
        pattern = r"\b" + re.escape(slang) + r"\b"
        if re.search(pattern, text):
            text = re.sub(pattern, expansion, text)
            changes += 1
    return text, changes


def apply_hinglish_map(text):
    """
    Substitute Hinglish tokens/phrases with English equivalents.
    Longest match first to handle multi-word phrases correctly.
    """
    changes = 0
    for hindi_phrase, english_equiv in HINGLISH_SORTED:
        # Use word-boundary aware replacement to avoid partial matches
        pattern = r"\b" + re.escape(hindi_phrase) + r"\b"
        if re.search(pattern, text):
            text = re.sub(pattern, english_equiv, text)
            changes += 1
    return text, changes


def remove_stopwords(text):
    """Remove stopwords from normalized text for cleaner TF-IDF input."""
    tokens = [w for w in text.split() if w not in STOPWORDS and len(w) > 2]
    return " ".join(tokens)


# ── Full normalization pipeline ────────────────────────────────────────────────
def normalize(text):
    """
    Full pipeline:
      raw text → clean → slang expand → Hinglish map → stopword remove

    Returns (normalized_text, total_changes)
    """
    # Stage 1
    text = clean_text(text)

    # Stage 2a: slang
    text, slang_changes = apply_slang_map(text)

    # Stage 2b: Hinglish lexicon
    text, hindi_changes = apply_hinglish_map(text)

    total_changes = slang_changes + hindi_changes

    # Final clean pass after substitutions
    text = re.sub(r"\s+", " ", text).strip()

    # Stage 3: stopword removal (NLP-ready)
    text = remove_stopwords(text)

    return text, total_changes


def run_normalizer(df):
    """Apply normalization pipeline to a dataframe with a 'text' column."""
    print("Running normalization pipeline...")

    results = df["text"].apply(normalize)
    df = df.copy()
    df["normalized_text"] = results.apply(lambda x: x[0])
    df["norm_changes"]    = results.apply(lambda x: x[1])

    # Remove rows where normalization left empty text
    before = len(df)
    df = df[df["normalized_text"].str.strip() != ""].reset_index(drop=True)
    after = len(df)

    print(f"Normalization complete: {before} → {after} records")
    print(f"Avg substitutions per comment : {df['norm_changes'].mean():.2f}")
    print(f"Comments with 0 substitutions : {(df['norm_changes'] == 0).sum()}")
    print(f"Comments with 5+ substitutions: {(df['norm_changes'] >= 5).sum()}")

    # Show normalization examples
    print("\nSample normalization examples:")
    samples = df[df["norm_changes"] > 3].head(5)
    for _, row in samples.iterrows():
        print(f"  RAW  : {row['text'][:80]}")
        print(f"  NORM : {row['normalized_text'][:80]}")
        print()

    return df


if __name__ == "__main__":
    df = pd.read_csv("data/raw/comments.csv")
    from language_tagger import run_tagger
    df = run_tagger(df)
    df = run_normalizer(df)
    df.to_csv("data/processed/normalized.csv", index=False)
    print(f"Saved → data/processed/normalized.csv")
