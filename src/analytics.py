import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import DATA_DIR, FIG_DIR, REPORTS_DIR, TICKER_META
from src.validator import clean_exa_title, clean_text

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PRICES_CSV = DATA_DIR / "prices.csv"
PANEL_CSV = DATA_DIR / "panel_features.csv"
SENTIMENT_CSV = DATA_DIR / "sentiment_posts.csv"
AFTER_HOURS_CSV = DATA_DIR / "after_hours_snapshot.csv"
FORECAST_CSV = DATA_DIR / "next_bar_forecast.csv"
METRICS_JSON = REPORTS_DIR / "metrics.json"
SUMMARY_CSV = DATA_DIR / "ticker_summary.csv"
SUMMARY_JSON = DATA_DIR / "ticker_summary.json"

BULL_THRESH = 0.05
BEAR_THRESH = -0.05
OOS_AUC_GATE = 0.52


def compute_pivot_levels(high: float, low: float, close: float) -> dict[str, float]:
    """Classic Pivot Points: S2 <= S1 <= P <= R1 <= R2 whenever low <= close <= high."""
    p = (high + low + close) / 3.0
    r1 = 2.0 * p - low
    s1 = 2.0 * p - high
    r2 = p + (high - low)
    s2 = p - (high - low)
    eps = 1e-9
    assert s2 <= s1 + eps <= p + 2 * eps <= r1 + 3 * eps <= r2 + 4 * eps, (
        f"Invalid pivot ordering: S2={s2}, S1={s1}, P={p}, R1={r1}, R2={r2}"
    )
    return {"pivot": p, "s1": s1, "s2": s2, "r1": r1, "r2": r2}


def classify_direction(weighted_sent: float) -> str:
    if weighted_sent >= BULL_THRESH:
        return "Bullish"
    if weighted_sent <= BEAR_THRESH:
        return "Bearish"
    return "Neutral"


def classify_position(
    direction: str,
    oos_1h_auc: float | None,
    ah_sent: float | None,
) -> tuple[str, str]:
    """Principled, risk-aware illustrative position rule gated on OOS reliability."""
    if oos_1h_auc is None or not np.isfinite(oos_1h_auc) or oos_1h_auc < OOS_AUC_GATE:
        auc_txt = f"{oos_1h_auc:.3f}" if (oos_1h_auc is not None and np.isfinite(oos_1h_auc)) else "N/A"
        return "Flat / No Trade", f"OOS 1h AUC {auc_txt} < {OOS_AUC_GATE:.2f} gate"
    if direction == "Neutral":
        return "Flat / No Trade", f"|sentiment| < {BULL_THRESH:.2f}"
    if ah_sent is not None and np.isfinite(ah_sent):
        if direction == "Bullish" and ah_sent <= BEAR_THRESH:
            return "Watch / Flat", "After-hours sentiment contradicts Bullish signal"
        if direction == "Bearish" and ah_sent >= BULL_THRESH:
            return "Watch / Flat", "After-hours sentiment contradicts Bearish signal"
    return ("Long (Illustrative)" if direction == "Bullish" else "Short (Illustrative)"), "Aligned & OOS gate passed"


def classify_sr_zone(price_pos_pct: float) -> str:
    if not np.isfinite(price_pos_pct):
        return "N/A"
    if price_pos_pct < 0:
        return "Below S1"
    if price_pos_pct <= 25:
        return "Near Support"
    if price_pos_pct >= 100:
        return "Above R1"
    if price_pos_pct >= 75:
        return "Near Resistance"
    return "Mid-Range"


def classify_divergence(weighted_sent: float, ret_6h_pct: float) -> str:
    if not np.isfinite(ret_6h_pct):
        return "Neutral / Mixed"
    if weighted_sent >= BULL_THRESH and ret_6h_pct <= -0.5:
        return "Bullish Sent vs Price Dip"
    if weighted_sent <= BEAR_THRESH and ret_6h_pct >= 0.5:
        return "Bearish Sent vs Rally"
    if weighted_sent >= BULL_THRESH and ret_6h_pct > 0.5:
        return "Aligned (Bullish)"
    if weighted_sent <= BEAR_THRESH and ret_6h_pct < -0.5:
        return "Aligned (Bearish)"
    return "Neutral / Mixed"


def _clean_catalyst_text(row: pd.Series) -> str:
    src = str(row.get("source", ""))
    raw_title = row.get("title", "")
    raw_body = row.get("input_text", "") if "input_text" in row else row.get("text", "")
    if src == "exa":
        t = clean_exa_title(raw_title, raw_body)
    else:
        t = clean_text(raw_title) or clean_text(raw_body)
    t = t.replace("\n", " ").strip()
    if len(t) > 105:
        t = t[:102].rstrip() + "..."
    return t


def _pick_catalyst(sub: pd.DataFrame, kind: str) -> str:
    if sub.empty:
        return "None"
    scored = sub.copy()
    scored["score"] = pd.to_numeric(scored["final_sentiment"], errors="coerce").fillna(0.0)
    if kind == "bull":
        row = scored.sort_values("score", ascending=False).iloc[0]
        if row["score"] <= 0:
            return "None"
    else:
        row = scored.sort_values("score", ascending=True).iloc[0]
        if row["score"] >= 0:
            return "None"
    txt = _clean_catalyst_text(row)
    return f"[{row['source']} {row['score']:+.2f}] {txt}" if txt else "None"


def plot_support_resistance(summary_df: pd.DataFrame):
    """06_support_resistance_levels.png: Current & Predicted n+1 price relative to S2/S1/P/R1/R2."""
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 6.2))
    legend_handles = {}

    for ax, mkt, title in [
        (axes[0], "HK", "HKEX (HKD) — Support / Resistance & n+1 Forecast"),
        (axes[1], "KR", "KRX (KRW) — Support / Resistance & n+1 Forecast"),
    ]:
        sub = summary_df[summary_df["market"] == mkt].sort_values("social_mentions", ascending=True).reset_index(drop=True)
        if sub.empty:
            ax.set_visible(False)
            continue

        y_pos = np.arange(len(sub))
        for i, row in sub.iterrows():
            s2, s1, p, r1, r2 = row["s2"], row["s1"], row["pivot"], row["r1"], row["r2"]
            span = max(r2 - s2, 1e-6)

            # Normalize each ticker to [0, 100] from S2 to R2 so disparate share prices share one clean axis
            def norm(val):
                return (val - s2) / span * 100.0

            ax.plot([0, 100], [i, i], color="#CBD5E1", linewidth=3.2, zorder=1)
            ax.plot([norm(s1), norm(r1)], [i, i], color="#64748B", linewidth=6.5, alpha=0.45, zorder=2)
            h_p = ax.scatter(norm(p), i, color="#475569", marker="|", s=160, linewidths=2.0, zorder=3, label="Pivot (P)")
            h_c = ax.scatter(norm(row["current_price"]), i, color="#2563EB", s=80, zorder=5, label="Current Close")
            legend_handles.setdefault("Pivot (P)", h_p)
            legend_handles.setdefault("Current Close", h_c)
            if pd.notna(row.get("pred_n1_price")):
                h_n = ax.scatter(
                    np.clip(norm(row["pred_n1_price"]), -15, 115),
                    i,
                    color="#F59E0B",
                    marker="D",
                    s=55,
                    edgecolor="#78350F",
                    linewidth=0.7,
                    zorder=6,
                    label="Pred n+1 Close",
                )
                legend_handles.setdefault("Pred n+1 Close", h_n)

            dec = 2 if mkt == "HK" else 0
            ax.text(0, i - 0.31, f"S2 {s2:,.{dec}f}", fontsize=6.6, color="#15803D", ha="left", va="center")
            ax.text(norm(s1), i + 0.27, f"S1 {s1:,.{dec}f}", fontsize=6.6, color="#166534", ha="center", va="center")
            ax.text(norm(r1), i + 0.27, f"R1 {r1:,.{dec}f}", fontsize=6.6, color="#B91C1C", ha="center", va="center")
            ax.text(100, i - 0.31, f"R2 {r2:,.{dec}f}", fontsize=6.6, color="#991B1B", ha="right", va="center")

        ax.set_yticks(y_pos)
        ax.set_yticklabels([f"{r['ticker']}\n({r['asset_name']})" for _, r in sub.iterrows()], fontsize=8.2)
        ax.set_xlim(-12, 112)
        ax.set_ylim(-0.72, len(sub) - 0.35)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xticklabels(["S2", "S1/Zone", "Pivot", "R1/Zone", "R2"], fontsize=8)
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10)
        ax.grid(axis="x", alpha=0.2)

    if legend_handles:
        fig.legend(
            legend_handles.values(),
            legend_handles.keys(),
            loc="upper center",
            ncol=3,
            frameon=True,
            fontsize=8.5,
            bbox_to_anchor=(0.5, 0.925),
        )
    fig.suptitle("Normalized Classic Pivot Support/Resistance Band (S2=0, R2=100) — Sorted by Social Mentions", fontsize=11.5, y=0.975)
    plt.tight_layout(rect=[0, 0, 1, 0.875])
    plt.savefig(FIG_DIR / "06_support_resistance_levels.png", dpi=150)
    plt.close(fig)


def build_ticker_analytics(
    prices_csv: Path = PRICES_CSV,
    panel_csv: Path = PANEL_CSV,
    sentiment_csv: Path = SENTIMENT_CSV,
    after_hours_csv: Path = AFTER_HOURS_CSV,
    forecast_csv: Path = FORECAST_CSV,
    metrics_json: Path = METRICS_JSON,
) -> pd.DataFrame:
    if not prices_csv.exists() or not panel_csv.exists() or not sentiment_csv.exists():
        raise SystemExit("Run scraper, sentiment, and features first.")

    prices = pd.read_csv(prices_csv)
    prices["timestamp_utc"] = pd.to_datetime(prices["timestamp_utc"], utc=True)
    panel = pd.read_csv(panel_csv)
    panel["timestamp_utc"] = pd.to_datetime(panel["timestamp_utc"], utc=True)
    sent_df = pd.read_csv(sentiment_csv)
    ah_df = pd.read_csv(after_hours_csv) if after_hours_csv.exists() else pd.DataFrame()
    fc_df = pd.read_csv(forecast_csv) if forecast_csv.exists() else pd.DataFrame()
    fc_map = fc_df.set_index("ticker").to_dict(orient="index") if not fc_df.empty else {}

    oos_1h_auc = None
    if metrics_json.exists():
        m = json.loads(metrics_json.read_text(encoding="utf-8"))
        oos_1h_auc = (m.get("1h", {}).get("price_plus_full", {}).get("all_oos", {}) or {}).get("cls_auc")

    rows = []
    for ticker, meta in TICKER_META.items():
        market = meta["market"]
        exchange = "HKEX" if market == "HK" else "KRX"
        currency = meta.get("currency", "HKD" if market == "HK" else "KRW")
        decimals = 2 if currency == "HKD" else 0

        pg = prices[prices["ticker"] == ticker].sort_values("timestamp_utc")
        lg = panel[panel["ticker"] == ticker].sort_values("timestamp_utc")
        sg = sent_df[sent_df["ticker"] == ticker].copy()
        ag = ah_df[ah_df["ticker"] == ticker].copy() if not ah_df.empty else pd.DataFrame()

        if pg.empty or lg.empty:
            continue

        last_bar = lg.iloc[-1]
        cur_price = float(last_bar["close"])
        bar_ts = str(last_bar["timestamp_utc"])

        # Classic Pivot Points from the latest session day with >= 3 hourly bars (avoids partial 1-bar skew)
        pg_day = pg.assign(d=pg["timestamp_utc"].dt.strftime("%Y-%m-%d"))
        day_counts = pg_day.groupby("d").size()
        valid_days = day_counts[day_counts >= 3].index.tolist()
        pivot_day = valid_days[-1] if valid_days else pg_day["d"].iloc[-1]
        day_slice = pg_day[pg_day["d"] == pivot_day]
        piv = compute_pivot_levels(
            high=float(day_slice["high"].max()),
            low=float(day_slice["low"].min()),
            close=float(day_slice["close"].iloc[-1]),
        )
        swing_low = float(lg["low"].min())
        swing_high = float(lg["high"].max())
        atr_14 = float(last_bar["atr_14"]) if "atr_14" in last_bar and pd.notna(last_bar["atr_14"]) else float((day_slice["high"] - day_slice["low"]).mean())
        atr_pct = (atr_14 / cur_price * 100.0) if cur_price > 0 else 0.0

        sr_span = piv["r1"] - piv["s1"]
        price_pos_pct = ((cur_price - piv["s1"]) / sr_span * 100.0) if sr_span > 1e-9 else 50.0
        sr_zone = classify_sr_zone(price_pos_pct)

        # Social & sentiment aggregations
        social_total = int(len(sg))
        ah_cnt = int(len(ag))
        in_window_aligned = max(0, social_total - ah_cnt)
        src_counts = sg["source"].value_counts().sort_index().to_dict() if not sg.empty else {}
        src_breakdown = ", ".join(f"{k}:{v}" for k, v in src_counts.items()) if src_breakdown_flag(src_counts) else "none"

        if not sg.empty:
            weights = pd.to_numeric(sg["engagement_weight"], errors="coerce").fillna(1.0).clip(lower=0.1)
            text_s = float(pd.to_numeric(sg["text_sentiment"], errors="coerce").fillna(0.0).mean())
            w_sent = float(np.average(pd.to_numeric(sg["final_sentiment"], errors="coerce").fillna(0.0), weights=weights))
            crowd_vals = pd.to_numeric(sg["crowd_score"], errors="coerce").dropna()
            crowd_s = float(crowd_vals.mean()) if not crowd_vals.empty else np.nan
            crowd_skew = (crowd_s - text_s) if np.isfinite(crowd_s) else np.nan
            pct_pos = float((sg["sentiment_label"] == "pos").mean() * 100.0)
            pct_neg = float((sg["sentiment_label"] == "neg").mean() * 100.0)
        else:
            text_s, w_sent, crowd_s, crowd_skew, pct_pos, pct_neg = 0.0, 0.0, np.nan, np.nan, 0.0, 0.0

        ah_sent = float(pd.to_numeric(ag["final_sentiment"], errors="coerce").mean()) if not ag.empty else np.nan
        direction = classify_direction(w_sent)
        position, pos_reason = classify_position(direction, oos_1h_auc, ah_sent if np.isfinite(ah_sent) else None)

        # Technical / creative quant signals
        ret_6h_pct = float(last_bar["ret_6h"]) * 100.0 if pd.notna(last_bar["ret_6h"]) else 0.0
        rsi_14 = float(last_bar["rsi_14"]) if pd.notna(last_bar["rsi_14"]) else 50.0
        rsi_regime = "Overbought" if rsi_14 >= 70 else ("Oversold" if rsi_14 <= 30 else "Neutral")
        vol_z = float(last_bar["vol_z_12h"]) if pd.notna(last_bar["vol_z_12h"]) else 0.0
        vol_alert = "Spike" if vol_z >= 1.5 else ("Low" if vol_z <= -1.0 else "Normal")
        divergence = classify_divergence(w_sent, ret_6h_pct)

        fc = fc_map.get(ticker, {})
        rows.append({
            "exchange": exchange,
            "market": market,
            "ticker": ticker,
            "asset_name": meta["name"],
            "local_name": meta["local"],
            "currency": currency,
            "current_price": round(cur_price, decimals),
            "bar_timestamp_utc": bar_ts,
            "social_mentions": social_total,
            "in_window_aligned_posts": in_window_aligned,
            "after_hours_posts": ah_cnt,
            "sources_breakdown": src_breakdown,
            "text_sentiment": round(text_s, 4),
            "crowd_score": round(crowd_s, 4) if np.isfinite(crowd_s) else None,
            "crowd_vs_text_skew": round(crowd_skew, 4) if np.isfinite(crowd_skew) else None,
            "weighted_sentiment": round(w_sent, 4),
            "after_hours_sentiment": round(ah_sent, 4) if np.isfinite(ah_sent) else None,
            "pct_pos": round(pct_pos, 1),
            "pct_neg": round(pct_neg, 1),
            "direction": direction,
            "position": position,
            "position_reason": pos_reason,
            "pivot_day_utc": pivot_day,
            "s2": round(piv["s2"], decimals),
            "s1": round(piv["s1"], decimals),
            "pivot": round(piv["pivot"], decimals),
            "r1": round(piv["r1"], decimals),
            "r2": round(piv["r2"], decimals),
            "swing_low_10d": round(swing_low, decimals),
            "swing_high_10d": round(swing_high, decimals),
            "atr_14": round(atr_14, decimals),
            "atr_pct": round(atr_pct, 3),
            "price_pos_pct": round(price_pos_pct, 1),
            "sr_zone": sr_zone,
            "ret_6h_pct": round(ret_6h_pct, 2),
            "rsi_14": round(rsi_14, 1),
            "rsi_regime": rsi_regime,
            "vol_z_12h": round(vol_z, 2),
            "vol_alert": vol_alert,
            "divergence_badge": divergence,
            "pred_n1_price": fc.get("pred_n1_price"),
            "pred_ret_1h_pct": fc.get("pred_ret_1h_pct"),
            "band_low_price": fc.get("band_low_price"),
            "band_high_price": fc.get("band_high_price"),
            "pred_prob_up": fc.get("pred_prob_up"),
            "top_bull_catalyst": _pick_catalyst(sg, "bull"),
            "top_bear_catalyst": _pick_catalyst(sg, "bear"),
        })

    df = pd.DataFrame(rows).sort_values(["exchange", "social_mentions", "weighted_sentiment"], ascending=[True, False, False]).reset_index(drop=True)
    df.to_csv(SUMMARY_CSV, index=False, encoding="utf-8-sig")

    # Clean JSON serialization (convert NaN to null)
    records = json.loads(df.to_json(orient="records"))
    SUMMARY_JSON.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")

    plot_support_resistance(df)

    print("=== PER-TICKER SUMMARY (SORTED BY EXCHANGE & SOCIAL MENTIONS) ===")
    print(df[[
        "exchange", "ticker", "asset_name", "current_price", "pred_n1_price",
        "social_mentions", "weighted_sentiment", "direction", "position",
        "s1", "r1", "sr_zone", "rsi_14", "divergence_badge",
    ]].to_string(index=False))
    print(f"\n[Saved] {SUMMARY_CSV} ({len(df)} tickers)")
    print(f"[Saved] {SUMMARY_JSON}")
    print(f"[Saved] Figure 06 -> {FIG_DIR / '06_support_resistance_levels.png'}")
    return df


def src_breakdown_flag(d: dict) -> bool:
    return bool(d)


def main():
    build_ticker_analytics()


if __name__ == "__main__":
    main()
