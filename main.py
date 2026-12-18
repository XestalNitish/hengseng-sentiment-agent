"""
  uv run python main.py --mode cached
  uv run python main.py --mode cached --skip-sentiment
  uv run python main.py --mode live --kr-pages 3
  uv run python main.py --mode smoke
"""

import argparse
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _banner(step: str, title: str) -> None:
    print(f"\n{'=' * 68}")
    print(f"[{step}] {title}")
    print(f"{'=' * 68}")


def _validate_live_env() -> None:
    from src.config import APIFY_TOKEN, EXA_API_KEY

    missing = []
    if not APIFY_TOKEN or "your_" in APIFY_TOKEN.lower():
        missing.append("APIFY_TOKEN")
    if not EXA_API_KEY or "your_" in EXA_API_KEY.lower():
        missing.append("EXA_API_KEY")
    if missing:
        raise SystemExit(
            f"[ERROR] Missing required environment variable(s) in .env for live/smoke mode: "
            f"{', '.join(missing)}. Copy .env.example to .env and fill in your credentials locally."
        )


def _run_stage(step: str, title: str, fn) -> float:
    _banner(step, title)
    t0 = time.perf_counter()
    fn()
    elapsed = time.perf_counter() - t0
    print(f"[OK] {title} finished in {elapsed:.2f}s")
    return elapsed


def main() -> int:
    parser = argparse.ArgumentParser(
        description="HKEX & KRX Multilingual Sentiment & n+1 Price Prediction Pipeline"
    )
    parser.add_argument(
        "--mode",
        choices=("cached", "live", "smoke"),
        default="cached",
        help="cached: replay data/raw_scraped.json (0 API credits); live: full Apify+Exa+yfinance; smoke: 1 ticker/market live",
    )
    parser.add_argument(
        "--skip-sentiment",
        action="store_true",
        help="Reuse existing data/sentiment_posts.csv instead of re-running CPU transformers",
    )
    parser.add_argument(
        "--kr-pages",
        type=int,
        default=3,
        help="Max Naver holder discussion pages per KR ticker in live/smoke mode (default: 3)",
    )
    parser.add_argument(
        "--lookback-days",
        type=int,
        default=None,
        help="Override LOOKBACK_DAYS from .env/config (e.g., 10 or 20; yfinance switches to 60d when >14)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Transformer CPU inference batch size (default: 32)",
    )
    parser.add_argument(
        "--single-model",
        action="store_true",
        help="Use only XLM-RoBERTa across all languages for faster first download",
    )
    args = parser.parse_args()

    t_total = time.perf_counter()
    timings: list[tuple[str, float]] = []

    try:
        if args.mode in ("live", "smoke"):
            _validate_live_env()

        from src.analytics import build_ticker_analytics
        from src.build_report import run_build_report
        from src.config import DATA_DIR, LOOKBACK_DAYS
        from src.features import run_features
        from src.model import run_modeling
        from src.scraper import run_ingestion
        from src.sentiment import run_sentiment

        is_live = args.mode in ("live", "smoke")
        limit = 1 if args.mode == "smoke" else None
        kr_pages = 1 if args.mode == "smoke" else max(1, args.kr_pages)
        lookback_days = max(1, args.lookback_days) if args.lookback_days is not None else LOOKBACK_DAYS

        timings.append((
            "1. Ingestion & Validation",
            _run_stage(
                "1/6",
                f"Ingestion & Validation (mode={args.mode}, lookback_days={lookback_days})",
                lambda: run_ingestion(live=is_live, limit=limit, kr_pages=kr_pages, lookback_days=lookback_days),
            ),
        ))

        sent_csv = Path(DATA_DIR) / "sentiment_posts.csv"
        if args.skip_sentiment:
            if not sent_csv.exists():
                raise SystemExit(f"[ERROR] --skip-sentiment requested, but {sent_csv} does not exist.")
            _banner("2/6", f"Sentiment Scoring (SKIPPED — reusing {sent_csv})")
            timings.append(("2. Sentiment Scoring (skipped)", 0.0))
        else:
            timings.append((
                "2. Sentiment Scoring",
                _run_stage(
                    "2/6",
                    "Multilingual Financial Sentiment Scoring (CPU)",
                    lambda: run_sentiment(batch_size=args.batch_size, single_model=args.single_model),
                ),
            ))

        timings.append((
            "3. Feature Alignment",
            _run_stage(
                "3/6",
                f"Price Features & Causal Sentiment Alignment (lookback_days={lookback_days})",
                lambda: run_features(lookback_days=lookback_days),
            ),
        ))

        timings.append((
            "4. Walk-Forward Modeling",
            _run_stage("4/6", "Purged Walk-Forward n+1 Modeling & Figures 01–05", run_modeling),
        ))

        timings.append((
            "5. Ticker Analytics & S/R",
            _run_stage("5/6", "Per-Ticker Analytics, Support/Resistance & Figure 06", build_ticker_analytics),
        ))

        timings.append((
            "6. HTML Report",
            _run_stage("6/6", "Self-Contained Executive Report (reports/report.html)", run_build_report),
        ))

        total_elapsed = time.perf_counter() - t_total
        _banner("DONE", f"Pipeline completed successfully in {total_elapsed:.2f}s")
        for label, secs in timings:
            print(f"  {label:<32s} {secs:6.2f}s")
        return 0

    except SystemExit as exc:
        if exc.code not in (None, 0):
            print(str(exc), file=sys.stderr)
            return int(exc.code) if isinstance(exc.code, int) else 1
        return 0
    except Exception as exc:
        print(f"[FATAL] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
