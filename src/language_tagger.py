"""
Token-level language identification for Hinglish text.

Tags each token in a comment as one of:
  - EN  : English word (found in English vocabulary)
  - HI  : Hindi word written in Roman script (found in Hinglish lexicon)
  - SL  : Slang / internet abbreviation
  - MX  : Mixed / ambiguous (appears in both or neither vocabulary)

This is a core component of the Hinglish NLP pipeline. Language tagging
is a prerequisite to normalization — we need to know which tokens are
Hindi before we can map them to English equivalents.

Approach: Dictionary lookup with fallback heuristics.
  - Exact match against Hinglish lexicon → HI
  - Exact match against slang map → SL
  - Exact match against English word list → EN
  - Contains Devanagari-like phoneme patterns → likely HI
  - Otherwise → MX

Output columns added to dataframe:
  - tagged_tokens  : list of (token, tag) pairs per comment
  - hi_ratio       : fraction of tokens tagged HI
  - en_ratio       : fraction of tokens tagged EN
  - sl_ratio       : fraction of tokens tagged SL
  - mix_type       : overall comment type (HI_DOMINANT/EN_DOMINANT/MIXED/SLANG_HEAVY)
"""

import re
import json
import pandas as pd
import numpy as np

# ── Load lexicons ──────────────────────────────────────────────────────────────
with open("data/lexicons/hinglish_map.json") as f:
    HINGLISH_MAP = json.load(f)

with open("data/lexicons/slang_map.json") as f:
    SLANG_MAP = json.load(f)

HI_VOCAB = set(HINGLISH_MAP.keys())
SL_VOCAB = set(SLANG_MAP.keys())

# Core English vocabulary for lookup — common words that should be tagged EN
EN_VOCAB = {
    "the","a","an","is","it","in","on","at","to","for","of","and","or",
    "but","not","with","this","that","was","are","be","as","by","from",
    "have","has","had","will","would","could","should","been","very","so",
    "good","bad","great","love","hate","like","best","worst","movie","film",
    "watch","team","game","match","play","win","loss","food","app","update",
    "quality","product","service","course","content","post","video","buy",
    "order","price","delivery","review","brand","phone","work","story","one",
    "all","some","just","also","really","actually","never","always","every",
    "today","now","here","there","they","them","their","our","its","his","her",
    "my","your","we","you","he","she","i","me","us","him","who","what","when",
    "where","how","why","which","if","then","than","more","most","only","even",
    "still","again","after","before","same","new","old","high","low","long",
    "people","time","year","day","way","same","first","last","right","wrong",
    "feel","make","take","come","give","know","think","look","want","need",
    "show","tell","try","put","keep","let","run","see","say","get","go","do",
    "place","point","fact","part","case","back","hand","these","those",
    "both","each","few","many","such","own","next","below","top","full",
    "big","small","little","young","old","early","late","hard","strong",
    "true","clear","sure","able","might","must","shall","while","though",
    "since","already","together","without","around","between","through",
    "performance","experience","amazing","fantastic","terrible","excellent",
    "outstanding","disappointed","impressed","recommend","avoid","purchase",
    "support","team","policy","decision","leadership","government","country",
    "season","innings","wicket","century","player","cricket","election",
    "technology","education","channel","creator","influencer","platform",
    "restaurant","delivery","menu","taste","price","rating","score","result",
    "level","class","teacher","college","exam","admission","campus","fee",
    "absolutely","definitely","completely","honestly","seriously","literally",
    "awesome","superb","brilliant","perfect","horrible","pathetic","useless",
    "overrated","underrated","decent","average","okay","fine","solid","smooth",
    "broken","crashed","fixed","improved","updated","launched","released",
    "consistent","reliable","responsive","interactive","modern","fresh",
    "authentic","genuine","fake","staged","misleading","informative","detailed",
    "engaging","entertaining","boring","interesting","confusing","complicated",
    "disappointed","satisfied","happy","angry","excited","worried","surprised",
    "impressed","frustrated","thrilled","grateful","proud","nervous","anxious"
}

# Hindi phoneme patterns — Roman-script Hindi words often contain these sequences
HI_PHONEME_PATTERNS = [
    r"(aa|ee|oo|ai|au|ue)",    # Hindi vowel elongations
    r"(kh|gh|ch|jh|th|dh|ph|bh|sh|kk|tt|dd|nn|ll|rr)",  # Hindi consonant clusters
    r"(wala|wali|wale|baar|gaya|hoon|rahe|raha|rahi|karo|karta|karti|hota|hoti)",
    r"(acha|mast|yaar|bhai|nahi|bohot|bilkul|ekdum|theek|abhi|jaldi)",
]
HI_PATTERN = re.compile("|".join(HI_PHONEME_PATTERNS), re.IGNORECASE)


def tag_token(token):
    """Tag a single token with its language."""
    t = token.lower().strip(".,!?;:'\"")
    if not t or len(t) < 2:
        return "MX"
    if t in SL_VOCAB:
        return "SL"
    if t in HI_VOCAB:
        return "HI"
    # Check multi-word Hindi entries (first word match)
    for phrase in HI_VOCAB:
        if " " in phrase and phrase.startswith(t):
            return "HI"
    if t in EN_VOCAB:
        return "EN"
    # Heuristic: Hindi phoneme patterns
    if HI_PATTERN.search(t):
        return "HI"
    # Short words that are likely Hindi filler
    if len(t) <= 4 and t in {"hai", "hain", "bas", "toh", "bhi", "aur", "mein", "pe", "se", "ko", "ka", "ki", "ke"}:
        return "HI"
    return "MX"


def tag_comment(text):
    """Tag all tokens in a comment. Returns list of (token, tag) tuples."""
    tokens = str(text).split()
    return [(tok, tag_token(tok)) for tok in tokens]


def compute_ratios(tagged):
    """Compute per-language token ratios from tagged token list."""
    if not tagged:
        return 0.0, 0.0, 0.0
    total = len(tagged)
    hi = sum(1 for _, t in tagged if t == "HI") / total
    en = sum(1 for _, t in tagged if t == "EN") / total
    sl = sum(1 for _, t in tagged if t == "SL") / total
    return round(hi, 3), round(en, 3), round(sl, 3)


def classify_mix_type(hi_ratio, en_ratio, sl_ratio):
    """Classify the overall language mix of a comment."""
    if sl_ratio > 0.25:
        return "SLANG_HEAVY"
    if hi_ratio > 0.5:
        return "HI_DOMINANT"
    if en_ratio > 0.5:
        return "EN_DOMINANT"
    return "MIXED"


def run_tagger(df):
    """Apply language tagging to a dataframe with a 'text' column."""
    print("Running language tagger...")
    tagged_list  = df["text"].apply(tag_comment)
    ratios       = tagged_list.apply(compute_ratios)

    df = df.copy()
    df["tagged_tokens"] = tagged_list.apply(
        lambda pairs: " ".join(f"{tok}|{tag}" for tok, tag in pairs)
    )
    df["hi_ratio"] = ratios.apply(lambda r: r[0])
    df["en_ratio"] = ratios.apply(lambda r: r[1])
    df["sl_ratio"] = ratios.apply(lambda r: r[2])
    df["mix_type"] = df.apply(
        lambda row: classify_mix_type(row["hi_ratio"], row["en_ratio"], row["sl_ratio"]),
        axis=1
    )

    print(f"Tagging complete. Mix type distribution:")
    print(df["mix_type"].value_counts())
    print(f"\nAvg Hindi token ratio  : {df['hi_ratio'].mean():.3f}")
    print(f"Avg English token ratio: {df['en_ratio'].mean():.3f}")
    print(f"Avg Slang token ratio  : {df['sl_ratio'].mean():.3f}")
    return df


if __name__ == "__main__":
    df = pd.read_csv("data/raw/comments.csv")
    df = run_tagger(df)
    print(df[["text", "hi_ratio", "en_ratio", "mix_type"]].head(5))
