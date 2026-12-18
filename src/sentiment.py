import argparse
import gc
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

from src.config import DATA_DIR
from src.validator import clean_exa_body, clean_exa_title

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

INPUT_CSV = DATA_DIR / "model_posts.csv"
OUTPUT_CSV = DATA_DIR / "sentiment_posts.csv"

MODEL_REGISTRY = {
    "en": "ProsusAI/finbert",
    "ko": "snunlp/KR-FinBert-SC",
    "tc": "cardiffnlp/twitter-xlm-roberta-base-sentiment",
}

LABEL_MAP = {
    "positive": "pos",
    "pos": "pos",
    "label_2": "pos",
    "negative": "neg",
    "neg": "neg",
    "label_0": "neg",
    "neutral": "neu",
    "neu": "neu",
    "label_1": "neu",
}


def _safe_str(val) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return ""
    s = str(val).strip()
    return "" if s.lower() == "nan" else s


def _safe_float(val) -> float:
    try:
        v = float(val)
        return 0.0 if math.isnan(v) or math.isinf(v) else v
    except (TypeError, ValueError):
        return 0.0


def build_input_text(row: pd.Series) -> str:
    src = _safe_str(row.get("source"))
    if src == "exa":
        title = clean_exa_title(row.get("title"), row.get("text"))
        body = clean_exa_body(row.get("text"))
    else:
        title = _safe_str(row.get("title"))
        body = _safe_str(row.get("text"))
    if not body:
        return title[:500]
    if not title or body.startswith(title):
        return body[:500]
    return f"{title}. {body}"[:500]


def assign_lang_bucket(source: str) -> str:
    if source in ("naver", "naver_hot", "naver_news", "daum_news"):
        return "ko"
    if source == "aastocks_tc":
        return "tc"
    return "en" 


def compute_crowd_score(row: pd.Series) -> float:
    """Directional crowd sentiment ONLY for AAStocks (Positive/利好 vs Negative/利淡)."""
    src = _safe_str(row.get("source"))
    if src not in ("aastocks_en", "aastocks_tc"):
        return np.nan
    pos = max(0.0, _safe_float(row.get("likes")))
    neg = max(0.0, _safe_float(row.get("dislikes")))
    if pos + neg <= 0:
        return np.nan
    return (pos - neg) / (pos + neg + 5.0)


def compute_engagement_weight(row: pd.Series) -> float:
    src = _safe_str(row.get("source"))
    likes = max(0.0, _safe_float(row.get("likes")))
    dislikes = max(0.0, _safe_float(row.get("dislikes")))
    reposts = max(0.0, _safe_float(row.get("reposts")))
    comments = max(0.0, _safe_float(row.get("comments")))
    views = max(0.0, _safe_float(row.get("views")))
    recommend = max(0.0, _safe_float(row.get("recommend")))

    if src in ("naver", "naver_hot"):
        w = 1.0 + math.log1p(views + 3.0 * (likes + dislikes) + 2.0 * comments + 2.0 * reposts)
        if _safe_str(row.get("is_holder_verified")).lower() == "true":
            w *= 1.25
        if src == "naver_hot":
            w *= 1.30
        return round(w, 4)

    if src in ("aastocks_en", "aastocks_tc"):
        return round(1.0 + math.log1p(2.0 * (likes + dislikes + recommend)), 4)
    return 1.5


def score_batch_with_model(texts: list[str], model_name: str, batch_size: int = 32) -> list[dict]:
    if not texts:
        return []

    t0 = time.time()
    print(f"[Model] Loading {model_name} on CPU (n={len(texts)})...")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    clf = pipeline(
        "text-classification",
        model=model,
        tokenizer=tokenizer,
        device=-1,
        top_k=None,
        truncation=True,
        max_length=256,
    )

    outputs: list[dict] = []
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            chunk = [_safe_str(t) or "neutral" for t in texts[i : i + batch_size]]
            batch_res = clf(chunk, batch_size=batch_size)
            for item in batch_res:
                probs = {"pos": 0.0, "neg": 0.0, "neu": 0.0}
                for entry in item:
                    key = LABEL_MAP.get(entry["label"].strip().lower())
                    if key:
                        probs[key] += float(entry["score"])
                score = probs["pos"] - probs["neg"]
                top_label = max(probs, key=probs.get)
                outputs.append({
                    "prob_pos": round(probs["pos"], 4),
                    "prob_neg": round(probs["neg"], 4),
                    "prob_neu": round(probs["neu"], 4),
                    "text_sentiment": round(score, 4),
                    "sentiment_label": top_label,
                })
            if (i // batch_size) % 10 == 0 or i + batch_size >= len(texts):
                print(f"  progress: {min(i + batch_size, len(texts))}/{len(texts)}")

    elapsed = time.time() - t0
    print(f"[Model] Done {model_name} in {elapsed:.1f}s")

    del clf, model, tokenizer
    gc.collect()
    return outputs


def run_sentiment(
    input_csv: Path = INPUT_CSV,
    output_csv: Path = OUTPUT_CSV,
    batch_size: int = 32,
    single_model: bool = False,
) -> pd.DataFrame:
    if not input_csv.exists():
        raise SystemExit(f"Input CSV not found: {input_csv}. Run src.scraper first.")

    df = pd.read_csv(input_csv)
    out_cols = [
        "source", "market", "ticker", "post_id", "published_utc",
        "lang_bucket", "model_used", "title", "input_text",
        "likes", "dislikes", "reposts", "recommend", "comments", "views",
        "author_followers", "match_type", "is_holder_verified",
        "prob_pos", "prob_neg", "prob_neu",
        "text_sentiment", "crowd_score", "final_sentiment",
        "sentiment_label", "engagement_weight", "url",
    ]
    if df.empty:
        empty_df = pd.DataFrame(columns=out_cols)
        empty_df.to_csv(output_csv, index=False, encoding="utf-8-sig")
        print(f"[Saved] Empty sentiment CSV -> {output_csv}")
        return empty_df

    for col in ("title", "text", "url", "match_type"):
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("")
    for col in ("likes", "dislikes", "reposts", "recommend", "comments", "views"):
        if col not in df.columns:
            df[col] = 0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    if "author_followers" not in df.columns:
        df["author_followers"] = np.nan

    df["input_text"] = df.apply(build_input_text, axis=1)
    df["lang_bucket"] = df["source"].map(assign_lang_bucket)
    df["crowd_score"] = df.apply(compute_crowd_score, axis=1)
    df["engagement_weight"] = df.apply(compute_engagement_weight, axis=1)

    for col in ("prob_pos", "prob_neg", "prob_neu", "text_sentiment"):
        df[col] = np.nan
    df["sentiment_label"] = ""
    df["model_used"] = ""

    for bucket in ("en", "tc", "ko"):
        mask = df["lang_bucket"] == bucket
        n = int(mask.sum())
        if n == 0:
            print(f"[Model] Bucket '{bucket}' empty, skipping.")
            continue
        model_name = MODEL_REGISTRY["tc"] if single_model else MODEL_REGISTRY[bucket]
        texts = df.loc[mask, "input_text"].tolist()
        scored = score_batch_with_model(texts, model_name=model_name, batch_size=batch_size)
        scored_df = pd.DataFrame(scored, index=df.index[mask])
        for col in ("prob_pos", "prob_neg", "prob_neu", "text_sentiment", "sentiment_label"):
            df.loc[mask, col] = scored_df[col]
        df.loc[mask, "model_used"] = model_name

    has_crowd = df["crowd_score"].notna()
    df["final_sentiment"] = df["text_sentiment"]
    df.loc[has_crowd, "final_sentiment"] = (
        0.65 * df.loc[has_crowd, "text_sentiment"] + 0.35 * df.loc[has_crowd, "crowd_score"]
    )
    df["final_sentiment"] = df["final_sentiment"].round(4)
    df["crowd_score"] = df["crowd_score"].round(4)

    df[out_cols].to_csv(output_csv, index=False, encoding="utf-8-sig")
    print(f"\n[Saved] {output_csv} ({len(df)} rows)")

    summary = (
        df.groupby(["market", "ticker"])
        .apply(
            lambda g: pd.Series({
                "n": len(g),
                "mean_text": round(g["text_sentiment"].mean(), 4),
                "w_final": round(np.average(g["final_sentiment"], weights=g["engagement_weight"]), 4),
                "pct_pos": round(100 * (g["sentiment_label"] == "pos").mean(), 1),
                "pct_neg": round(100 * (g["sentiment_label"] == "neg").mean(), 1),
            }),
            include_groups=False,
        )
    )
    print("\n=== SENTIMENT SUMMARY BY TICKER ===")
    print(summary.to_string())
    return df


def main():
    parser = argparse.ArgumentParser(description="Multilingual Financial Sentiment Scoring")
    parser.add_argument("--input", type=Path, default=INPUT_CSV)
    parser.add_argument("--output", type=Path, default=OUTPUT_CSV)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--single-model", action="store_true", help="Use only XLM-RoBERTa for all languages (faster first download)")
    args = parser.parse_args()
    run_sentiment(
        input_csv=args.input,
        output_csv=args.output,
        batch_size=args.batch_size,
        single_model=args.single_model,
    )


if __name__ == "__main__":
    main()
