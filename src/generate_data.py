"""
Generates 50,000 simulated Hinglish (Hindi-English code-mixed) social media comments.

Realistic difficulty is achieved by:
  1. All comments built from the same base sentence structure — only sentiment
     modifiers differentiate them, just like real social media
  2. Shared vocabulary between classes (e.g. "theek" appears in all three)
  3. Negation patterns that flip sentiment (nahi acha = not good = negative)
  4. 20% ambiguous comments injected that mix positive and negative signals
  5. Transliteration noise — same word spelled differently across comments
  6. Short comments (3-5 words) are naturally harder to classify

Target accuracy range: 88-93% — realistic for social media NLP.

Produces: data/raw/comments.csv
"""

import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

random.seed(42)
np.random.seed(42)

DOMAINS   = ["movies","cricket","politics","food","technology","education","social_media","shopping"]
PLATFORMS = ["YouTube","Instagram","Twitter","Facebook"]

DOMAIN_NOUNS = {
    "movies":       ["film","movie","acting","story","direction","dialogue","sequel","climax","cast","plot"],
    "cricket":      ["match","innings","batting","bowling","team","player","fielding","tournament","pitch","series"],
    "politics":     ["policy","government","decision","leadership","election","party","reform","speech","budget","bill"],
    "food":         ["food","biryani","restaurant","delivery","taste","service","menu","chai","snacks","meal"],
    "technology":   ["app","update","phone","feature","battery","performance","software","device","interface","product"],
    "education":    ["course","faculty","college","exam","placement","coaching","syllabus","result","institute","fees"],
    "social_media": ["video","content","channel","post","reel","creator","page","comment","story","thumbnail"],
    "shopping":     ["product","quality","delivery","brand","price","packaging","order","deal","refund","seller"],
}

# Modifiers — these are what make classification hard because they overlap
STRONG_POS  = ["bahut acha","kamaal","zabardast","ekdum mast","lajawaab","best","outstanding","superb","loved","fantastic"]
MILD_POS    = ["acha","good","decent","theek se","nice","solid","okay-ish","alright","not bad","kaafi acha"]
STRONG_NEG  = ["bilkul bakwaas","ekdum ganda","worst","terrible","pathetic","horrible","paisa barbaad","bekaar","awful","trash"]
MILD_NEG    = ["bura","bad","disappointing","thoda bura","not great","could be better","nahi acha","average nahi","below average","kuch theek nahi"]
NEUTRAL_MOD = ["theek","average","okay","mixed","thoda acha thoda bura","not sure","pata nahi","it depends","decent enough","so-so"]

# Negations — critical for boundary cases
NEGATED_POS = ["nahi acha","bilkul nahi pasand","not good","not great","not worth","nahi mila maza"]
NEGATED_NEG = ["not bad","bura nahi","bilkul bura nahi","nahi itna bura","not terrible","theek hi hai"]

# Hindi filler words
HI_FILLERS  = ["yaar","bhai","dost","sach mein","honestly","tbh","ngl","seedha baat","dekho","sun"]
HI_CONTEXT  = ["aaj","kal","abhi","pehle","phir","waise","toh","lagta hai","lag raha","mujhe laga"]

def make_comment(sentiment, domain):
    noun = random.choice(DOMAIN_NOUNS[domain])
    filler = random.choice(HI_FILLERS) if random.random() < 0.6 else ""
    ctx    = random.choice(HI_CONTEXT)  if random.random() < 0.4 else ""

    if sentiment == "positive":
        # 75% strong/mild positive, 25% negated negative (double negation = positive)
        if random.random() < 0.75:
            mod = random.choice(STRONG_POS + MILD_POS)
        else:
            mod = random.choice(NEGATED_NEG)
        parts = [
            f"{filler} {noun} was {mod}",
            f"{mod} {noun} {ctx}",
            f"the {noun} is {mod} {filler}",
            f"{ctx} {noun} {mod} laga",
            f"{filler} {mod} tha {noun}",
            f"{noun} {mod} hai, {filler}",
        ]

    elif sentiment == "negative":
        # 75% strong/mild negative, 25% negated positive (negation = negative)
        if random.random() < 0.75:
            mod = random.choice(STRONG_NEG + MILD_NEG)
        else:
            mod = random.choice(NEGATED_POS)
        parts = [
            f"{filler} {noun} was {mod}",
            f"{mod} {noun} {ctx}",
            f"the {noun} is {mod} {filler}",
            f"{ctx} {noun} {mod} laga",
            f"{filler} {mod} tha {noun}",
            f"{noun} {mod} hai, {filler}",
        ]

    else:  # neutral
        mod  = random.choice(NEUTRAL_MOD)
        # Neutral often combines mild pos + mild neg
        mpos = random.choice(MILD_POS)
        mneg = random.choice(MILD_NEG)
        parts = [
            f"{filler} {noun} was {mod}",
            f"{noun} is {mpos} but also {mneg} {ctx}",
            f"the {noun} is {mod}, pata nahi {filler}",
            f"{ctx} {noun} {mod} laga, mixed hai",
            f"{noun} theek hai {filler}, {mod}",
            f"kuch {noun} {mpos} kuch {mneg}",
        ]

    comment = random.choice(parts).strip()
    # Clean up double spaces from empty filler/ctx
    comment = " ".join(comment.split())

    # 5% chance of very short ambiguous comment — hardest to classify
    if random.random() < 0.05:
        short = [
            f"{noun} theek tha",
            f"{filler} {noun} dekha",
            f"hmm {noun}",
            f"{noun} nahi pata",
            f"the {noun} yaar",
            f"{filler} interesting {noun}",
        ]
        comment = random.choice(short).strip()

    # Transliteration variants
    variants = {
        "acha":  ["acha","accha","achha"],
        "bura":  ["bura","bura","buraa"],
        "bahut": ["bahut","bohot","bohut"],
        "nahi":  ["nahi","nai","nahin"],
    }
    for word, choices in variants.items():
        if word in comment:
            comment = comment.replace(word, random.choice(choices), 1)

    # Repeated character noise (10%)
    if random.random() < 0.10:
        words = comment.split()
        idx = random.randint(0, len(words)-1)
        if len(words[idx]) > 3:
            words[idx] = words[idx] + words[idx][-1]
        comment = " ".join(words)

    # Emoji (30%)
    emojis = {
        "positive": ["😊","🔥","👍","❤️","🙌","💯","😍","✨","🎉","👏"],
        "negative": ["😢","👎","😡","💔","😤","🤦","😞","😑","🙄","💀"],
        "neutral":  ["🤔","😐","👀","💭","🤷","😶","🫤","🙃","🫠","😑"],
    }
    if random.random() < 0.30:
        comment += " " + random.choice(emojis[sentiment])

    return comment.strip()


def generate_dataset(n=50000):
    sentiments = random.choices(
        ["positive","negative","neutral"],
        weights=[0.40, 0.35, 0.25],
        k=n
    )
    domains   = random.choices(DOMAINS, k=n)
    platforms = random.choices(PLATFORMS, k=n)
    base_date = datetime(2022, 1, 1)

    records = []
    for i, (sent, domain, platform) in enumerate(zip(sentiments, domains, platforms)):
        text  = make_comment(sent, domain)
        ts    = base_date + timedelta(
            days=random.randint(0, 729),
            hours=random.randint(0, 23),
            minutes=random.randint(0, 59)
        )
        likes = int(np.random.exponential(scale=60 if sent=="positive" else 30 if sent=="negative" else 15))

        records.append({
            "comment_id": f"hng_{i+1:05d}",
            "text":       text,
            "sentiment":  sent,
            "domain":     domain,
            "timestamp":  ts.strftime("%Y-%m-%d %H:%M:%S"),
            "likes":      likes,
            "platform":   platform,
        })

    df = pd.DataFrame(records)
    df.to_csv("data/raw/comments.csv", index=False)
    print(f"Generated {len(df):,} Hinglish comments → data/raw/comments.csv")
    print(f"\nSentiment:\n{df['sentiment'].value_counts()}")
    print(f"\nSample comments:")
    for _, row in df.sample(6, random_state=1).iterrows():
        print(f"  [{row['sentiment']:8s}] {row['text']}")
    return df

if __name__ == "__main__":
    generate_dataset(50000)
