import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATA_DIR, LOOKBACK_DAYS

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PRICES_CSV = DATA_DIR / "prices.csv"
SENTIMENT_CSV = DATA_DIR / "sentiment_posts.csv"
PANEL_FULL_CSV = DATA_DIR / "panel_full.csv"
PANEL_FEATURES_CSV = DATA_DIR / "panel_features.csv"
AFTER_HOURS_CSV = DATA_DIR / "after_hours_snapshot.csv"

NEWS_SOURCES = {"exa", "naver_news", "daum_news", "aastocks_en", "aastocks_tc", "etnet"}
RETAIL_SOURCES = {"naver", "naver_hot", "telegram"}


def _to_utc_ns(series: pd.Series) -> pd.Series:
    dt = pd.to_datetime(series, utc=True, errors="coerce")
    if hasattr(dt.dt, "as_unit"):
        return dt.dt.as_unit("ns")
    return dt.astype("datetime64[ns, UTC]")


def _compute_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window, min_periods=3).mean()
    loss = (-delta.clip(upper=0)).rolling(window, min_periods=3).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = np.where(loss == 0, np.where(gain > 0, 100.0, 50.0), rsi)
    return pd.Series(rsi, index=close.index)


def _compute_atr(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window, min_periods=3).mean()


def _safe_ratio(num: pd.Series, den: pd.Series) -> pd.Series:
    return np.where(den > 0, num / den, 0.0)


def compute_eval_start(
    panel_full: pd.DataFrame,
    posts: pd.DataFrame | None = None,
    lookback_days: int = LOOKBACK_DAYS,
) -> pd.Timestamp:
    """Derive evaluation start dynamically from LOOKBACK_DAYS and latest bar/post timestamps."""
    latest_bar = pd.to_datetime(panel_full["timestamp_utc"], utc=True).max()
    bar_window_start = latest_bar.normalize() - pd.Timedelta(days=max(1, lookback_days) - 1)
    if posts is not None and not posts.empty and "published_utc" in posts.columns:
        pub = pd.to_datetime(posts["published_utc"], utc=True, errors="coerce").dropna()
        if not pub.empty:
            earliest_post_day = pub.min().normalize()
            return max(bar_window_start, earliest_post_day)
    return bar_window_start


def build_price_features(prices: pd.DataFrame) -> pd.DataFrame:
    prices = prices.copy()
    prices["timestamp_utc"] = _to_utc_ns(prices["timestamp_utc"])
    prices = (
        prices.dropna(subset=["timestamp_utc", "close"])
        .sort_values(["ticker", "timestamp_utc"])
        .drop_duplicates(subset=["ticker", "timestamp_utc"], keep="last")
        .reset_index(drop=True)
    )

    chunks = []
    for _, g in prices.groupby("ticker", sort=False):
        g = g.sort_values("timestamp_utc").copy()
        c = g["close"].astype(float)
        h = g["high"].astype(float)
        l = g["low"].astype(float)
        v = g["volume"].astype(float).fillna(0.0)

        g["ret_1h"] = c.pct_change(1)
        g["ret_3h"] = c.pct_change(3)
        g["ret_6h"] = c.pct_change(6)
        g["volatility_6h"] = g["ret_1h"].rolling(6, min_periods=2).std()
        vol_mean = v.rolling(12, min_periods=3).mean()
        vol_std = v.rolling(12, min_periods=3).std().replace(0, np.nan)
        g["vol_z_12h"] = ((v - vol_mean) / vol_std).clip(-5, 5).fillna(0.0)
        g["rsi_14"] = _compute_rsi(c, 14)
        g["atr_14"] = _compute_atr(h, l, c, 14)
        g["atr_pct"] = (g["atr_14"] / c.replace(0, np.nan)).fillna(0.0)
        g["hl_spread"] = ((h - l) / c.replace(0, np.nan)).fillna(0.0)
        g["market_is_hk"] = (g["market"] == "HK").astype(int)

        for horizon in (1, 3, 6):
            g[f"fwd_ret_{horizon}h"] = c.shift(-horizon) / c - 1.0
            g[f"fwd_up_{horizon}h"] = np.where(
                g[f"fwd_ret_{horizon}h"].notna(),
                (g[f"fwd_ret_{horizon}h"] > 0).astype(float),
                np.nan,
            )
            g[f"target_end_{horizon}h"] = g["timestamp_utc"].shift(-horizon)

        next_gap_sec = (g["timestamp_utc"].shift(-1) - g["timestamp_utc"]).dt.total_seconds()
        g["is_overnight_step"] = (next_gap_sec > 7200).fillna(False).astype(int)
        g["trade_date"] = g["timestamp_utc"].dt.strftime("%Y-%m-%d")
        chunks.append(g)

    return pd.concat(chunks, ignore_index=True)


def align_posts_to_bars(posts: pd.DataFrame, bars: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    posts = posts.copy()
    if posts.empty:
        empty = posts.copy()
        empty["is_date_only_exa"] = pd.Series(dtype=bool)
        empty["effective_ts"] = pd.Series(dtype="datetime64[ns, UTC]")
        empty["timestamp_utc"] = pd.Series(dtype="datetime64[ns, UTC]")
        return empty, empty.copy()

    posts["published_utc"] = _to_utc_ns(posts["published_utc"])
    posts = posts.dropna(subset=["published_utc"]).copy()


    is_exa = posts["source"].astype(str) == "exa"
    is_midnight = (
        (posts["published_utc"].dt.hour == 0)
        & (posts["published_utc"].dt.minute == 0)
        & (posts["published_utc"].dt.second == 0)
    )
    posts["is_date_only_exa"] = is_exa & is_midnight
    posts["effective_ts"] = posts["published_utc"] + pd.to_timedelta(
        np.where(posts["is_date_only_exa"], 24, 0), unit="h"
    )
    posts["effective_ts"] = _to_utc_ns(posts["effective_ts"])

    posts = posts.sort_values("effective_ts").reset_index(drop=True)
    bar_keys = bars[["ticker", "timestamp_utc"]].copy()
    bar_keys["timestamp_utc"] = _to_utc_ns(bar_keys["timestamp_utc"])
    bar_keys = bar_keys.sort_values("timestamp_utc").reset_index(drop=True)

    aligned = pd.merge_asof(
        posts,
        bar_keys,
        left_on="effective_ts",
        right_on="timestamp_utc",
        by="ticker",
        direction="forward",
    )

    in_backtest = aligned[aligned["timestamp_utc"].notna()].copy()
    after_hours = aligned[aligned["timestamp_utc"].isna()].copy()
    return in_backtest, after_hours


def aggregate_sentiment_features(in_backtest: pd.DataFrame, bars: pd.DataFrame) -> pd.DataFrame:
    sum_cols = [
        "w_all", "wsum_final", "wsum_text",
        "w_crowd", "wsum_crowd",
        "w_news", "wsum_news",
        "w_retail", "wsum_retail",
        "is_pos", "is_neg", "post_cnt",
    ]
    if in_backtest.empty:
        panel = bars.copy()
        for col in sum_cols:
            panel[col] = 0.0
    else:
        df = in_backtest.copy()
        w = df["engagement_weight"].astype(float).clip(lower=0.1)
        text_s = df["text_sentiment"].astype(float).fillna(0.0)
        final_s = df["final_sentiment"].astype(float).fillna(0.0)
        crowd_s = pd.to_numeric(df["crowd_score"], errors="coerce")
        has_crowd = crowd_s.notna()
        is_news = df["source"].isin(NEWS_SOURCES)
        is_retail = df["source"].isin(RETAIL_SOURCES)

        df["w_all"] = w
        df["wsum_final"] = final_s * w
        df["wsum_text"] = text_s * w
        df["w_crowd"] = np.where(has_crowd, w, 0.0)
        df["wsum_crowd"] = np.where(has_crowd, crowd_s.fillna(0.0) * w, 0.0)
        df["w_news"] = np.where(is_news, w, 0.0)
        df["wsum_news"] = np.where(is_news, final_s * w, 0.0)
        df["w_retail"] = np.where(is_retail, w, 0.0)
        df["wsum_retail"] = np.where(is_retail, text_s * w, 0.0)
        df["is_pos"] = (df["sentiment_label"] == "pos").astype(float)
        df["is_neg"] = (df["sentiment_label"] == "neg").astype(float)
        df["post_cnt"] = 1.0

        bar_agg = df.groupby(["ticker", "timestamp_utc"], as_index=False)[sum_cols].sum()
        panel = bars.merge(bar_agg, on=["ticker", "timestamp_utc"], how="left")
        for col in sum_cols:
            panel[col] = panel[col].fillna(0.0)

    out_chunks = []
    for _, g in panel.groupby("ticker", sort=False):
        g = g.sort_values("timestamp_utc").copy()
        for win in (3, 6, 18):
            w_all = g["w_all"].rolling(win, min_periods=1).sum()
            w_crowd = g["w_crowd"].rolling(win, min_periods=1).sum()
            w_news = g["w_news"].rolling(win, min_periods=1).sum()
            w_retail = g["w_retail"].rolling(win, min_periods=1).sum()
            cnt = g["post_cnt"].rolling(win, min_periods=1).sum()

            g[f"final_sent_{win}b"] = _safe_ratio(g["wsum_final"].rolling(win, min_periods=1).sum(), w_all)
            g[f"text_sent_{win}b"] = _safe_ratio(g["wsum_text"].rolling(win, min_periods=1).sum(), w_all)
            g[f"crowd_sent_{win}b"] = _safe_ratio(g["wsum_crowd"].rolling(win, min_periods=1).sum(), w_crowd)
            g[f"news_sent_{win}b"] = _safe_ratio(g["wsum_news"].rolling(win, min_periods=1).sum(), w_news)
            g[f"retail_sent_{win}b"] = _safe_ratio(g["wsum_retail"].rolling(win, min_periods=1).sum(), w_retail)
            g[f"post_cnt_{win}b"] = cnt
            g[f"log_post_vol_{win}b"] = np.log1p(cnt)
            g[f"pos_ratio_{win}b"] = _safe_ratio(g["is_pos"].rolling(win, min_periods=1).sum(), cnt)
            g[f"neg_ratio_{win}b"] = _safe_ratio(g["is_neg"].rolling(win, min_periods=1).sum(), cnt)

        g["final_sent_mom"] = g["final_sent_3b"] - g["final_sent_18b"]
        g["text_sent_mom"] = g["text_sent_3b"] - g["text_sent_18b"]
        g["has_sent_1b"] = (g["post_cnt"] > 0).astype(int)
        g["has_sent_6b"] = (g["post_cnt_6b"] > 0).astype(int)
        g["has_crowd_6b"] = (g["w_crowd"].rolling(6, min_periods=1).sum() > 0).astype(int)
        out_chunks.append(g)

    return pd.concat(out_chunks, ignore_index=True)


def run_features(
    prices_csv: Path = PRICES_CSV,
    sentiment_csv: Path = SENTIMENT_CSV,
    lookback_days: int = LOOKBACK_DAYS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not prices_csv.exists() or not sentiment_csv.exists():
        raise SystemExit("Run src.scraper and src.sentiment first (missing prices.csv or sentiment_posts.csv).")

    prices = pd.read_csv(prices_csv)
    posts = pd.read_csv(sentiment_csv)

    bars = build_price_features(prices)
    in_backtest, after_hours = align_posts_to_bars(posts, bars)
    panel_full = aggregate_sentiment_features(in_backtest, bars)

    n_date_only_exa = int(in_backtest["is_date_only_exa"].sum()) + int(after_hours["is_date_only_exa"].sum())
    print(
        f"[Align] Total posts={len(posts)} | backtest_aligned={len(in_backtest)} "
        f"| after_hours={len(after_hours)} | date_only_exa_shifted_+24h={n_date_only_exa}"
    )

    panel_full.to_csv(PANEL_FULL_CSV, index=False, encoding="utf-8")
    after_hours.to_csv(AFTER_HOURS_CSV, index=False, encoding="utf-8-sig")

    eval_start = compute_eval_start(panel_full, posts=posts, lookback_days=lookback_days)
    panel_eval = panel_full[panel_full["timestamp_utc"] >= eval_start].copy().reset_index(drop=True)
    panel_eval.to_csv(PANEL_FEATURES_CSV, index=False, encoding="utf-8")

    eval_end = panel_eval["timestamp_utc"].max() if not panel_eval.empty else None
    print(f"[Saved] {PANEL_FULL_CSV} ({len(panel_full)} rows)")
    print(f"[Saved] {PANEL_FEATURES_CSV} ({len(panel_eval)} rows, dynamic window {eval_start.date()} -> {eval_end.date() if eval_end is not None else 'N/A'})")
    print(f"[Saved] {AFTER_HOURS_CSV} ({len(after_hours)} rows)")

    cov = (
        panel_eval.groupby(["market", "ticker"])
        .agg(
            bars=("timestamp_utc", "count"),
            bars_with_post=("has_sent_1b", "sum"),
            bars_active_6b=("has_sent_6b", "sum"),
            total_posts=("post_cnt", "sum"),
            n_days=("trade_date", "nunique"),
        )
    )
    print(f"\n=== EVAL PANEL COVERAGE ({eval_start.date()} onward) ===")
    print(cov.to_string())

    if len(after_hours) > 0:
        ah = (
            after_hours.groupby(["market", "ticker"])
            .agg(
                ah_posts=("post_id", "count"),
                mean_text=("text_sentiment", "mean"),
                mean_final=("final_sentiment", "mean"),
            )
            .round(4)
        )
        print("\n=== AFTER-HOURS / NEXT-SESSION SNAPSHOT ===")
        print(ah.to_string())

    return panel_full, panel_eval, after_hours


def main():
    run_features()


if __name__ == "__main__":
    main()
