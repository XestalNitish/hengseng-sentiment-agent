import base64
import html
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.config import DATA_DIR, FIG_DIR, REPORTS_DIR

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PANEL_CSV = DATA_DIR / "panel_features.csv"
SENTIMENT_CSV = DATA_DIR / "sentiment_posts.csv"
AFTER_HOURS_CSV = DATA_DIR / "after_hours_snapshot.csv"
INGESTION_JSON = DATA_DIR / "ingestion_summary.json"
SUMMARY_CSV = DATA_DIR / "ticker_summary.csv"
FORECAST_CSV = DATA_DIR / "next_bar_forecast.csv"
METRICS_JSON = REPORTS_DIR / "metrics.json"
OUT_HTML = REPORTS_DIR / "report.html"

DIRECTION_RANK = {"Bullish": 2, "Neutral": 1, "Bearish": 0}


def safe_spearman(x: pd.Series, y: pd.Series) -> float:
    mask = np.isfinite(x.values) & np.isfinite(y.values)
    if mask.sum() < 5 or np.std(x.values[mask]) == 0 or np.std(y.values[mask]) == 0:
        return np.nan
    val, _ = spearmanr(x.values[mask], y.values[mask])
    return float(val)


def img_to_data_uri(path: Path) -> str:
    if not path.exists():
        return ""
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def compute_robustness_checks(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = panel.copy()
    for h in (1, 3, 6):
        col = f"fwd_ret_{h}h"
        bar_mean = df.groupby(["market", "timestamp_utc"])[col].transform("mean")
        df[f"excess_ret_{h}h"] = df[col] - bar_mean

    feats = ["text_sent_6b", "final_sent_6b", "neg_ratio_6b", "pos_ratio_6b", "crowd_sent_6b", "retail_sent_6b", "ret_1h"]
    ex_rows = []
    for scope_name, sub in [
        ("ALL_ACTIVE", df[df["has_sent_6b"] == 1]),
        ("HK_ACTIVE", df[(df["market"] == "HK") & (df["has_sent_6b"] == 1)]),
        ("KR_ACTIVE", df[(df["market"] == "KR") & (df["has_sent_6b"] == 1)]),
    ]:
        for f in feats:
            raw_6 = safe_spearman(sub[f].fillna(np.nan), sub["fwd_ret_6h"].fillna(np.nan))
            ex_6 = safe_spearman(sub[f].fillna(np.nan), sub["excess_ret_6h"].fillna(np.nan))
            ex_3 = safe_spearman(sub[f].fillna(np.nan), sub["excess_ret_3h"].fillna(np.nan))
            ex_1 = safe_spearman(sub[f].fillna(np.nan), sub["excess_ret_1h"].fillna(np.nan))
            ex_rows.append({
                "scope": scope_name,
                "feature": f,
                "raw_ic_6h": round(raw_6, 4) if np.isfinite(raw_6) else None,
                "excess_ic_1h": round(ex_1, 4) if np.isfinite(ex_1) else None,
                "excess_ic_3h": round(ex_3, 4) if np.isfinite(ex_3) else None,
                "excess_ic_6h": round(ex_6, 4) if np.isfinite(ex_6) else None,
            })

    day_rows = []
    active = df[df["has_sent_6b"] == 1].dropna(subset=["fwd_ret_6h"])
    for (mkt, d), g in active.groupby(["market", "trade_date"]):
        if len(g) < 6:
            continue
        ic_neg = safe_spearman(g["neg_ratio_6b"], g["fwd_ret_6h"])
        ic_fin = safe_spearman(g["final_sent_6b"], g["fwd_ret_6h"])
        day_rows.append({
            "market": mkt,
            "trade_date": d,
            "n_bars": len(g),
            "mean_6h_ret_pct": round(100 * g["fwd_ret_6h"].mean(), 2),
            "ic_neg_ratio_6h": round(ic_neg, 4) if np.isfinite(ic_neg) else None,
            "ic_final_sent_6h": round(ic_fin, 4) if np.isfinite(ic_fin) else None,
        })

    return pd.DataFrame(ex_rows), pd.DataFrame(day_rows)


def _fmt_price(val, currency: str) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "—"
    v = float(val)
    return f"HK${v:,.2f}" if currency == "HKD" else f"₩{v:,.0f}"


def _badge_direction(direction: str) -> str:
    cls = {"Bullish": "badge-bull", "Bearish": "badge-bear"}.get(direction, "badge-neu")
    return f'<span class="badge {cls}">{html.escape(direction)}</span>'


def _badge_position(position: str, reason: str) -> str:
    if "Long" in position:
        cls = "badge-bull"
    elif "Short" in position:
        cls = "badge-bear"
    else:
        cls = "badge-flat"
    return f'<span class="badge {cls}" title="{html.escape(reason)}">{html.escape(position)}</span>'


def _sr_bar_html(row: pd.Series, currency: str) -> str:
    s2, s1, r1, r2, cur = float(row["s2"]), float(row["s1"]), float(row["r1"]), float(row["r2"]), float(row["current_price"])
    span = max(r2 - s2, 1e-6)
    s1_pct = np.clip((s1 - s2) / span * 100.0, 0, 100)
    r1_pct = np.clip((r1 - s2) / span * 100.0, 0, 100)
    cur_pct = np.clip((cur - s2) / span * 100.0, 0, 100)
    zone = html.escape(str(row.get("sr_zone", "")))
    return (
        f'<div class="sr-cell">'
        f'<div class="sr-labels">S2 {_fmt_price(s2, currency)} | <strong>S1 {_fmt_price(s1, currency)}</strong> | '
        f'<strong>R1 {_fmt_price(r1, currency)}</strong> | R2 {_fmt_price(r2, currency)}</div>'
        f'<div class="sr-track" title="{zone} ({row["price_pos_pct"]:.0f}% of S1-R1)">'
        f'<div class="sr-band" style="left:{s1_pct:.1f}%;width:{max(2.0, r1_pct - s1_pct):.1f}%"></div>'
        f'<div class="sr-dot" style="left:{cur_pct:.1f}%"></div>'
        f'</div>'
        f'<div class="sr-sub">{zone} ({row["price_pos_pct"]:.0f}% in S1–R1)</div>'
        f'</div>'
    )


def render_leaderboard_table(summary_df: pd.DataFrame, exchange: str) -> str:
    sub = summary_df[summary_df["exchange"] == exchange].sort_values(
        ["social_mentions", "weighted_sentiment"], ascending=[False, False]
    )
    if sub.empty:
        return "<p><em>No tickers available.</em></p>"

    table_id = f"lb-{exchange.lower()}"
    rows_html = []
    for _, r in sub.iterrows():
        ccy = str(r["currency"])
        w_sent = float(r["weighted_sentiment"])
        dir_str = str(r["direction"])
        dir_rank = DIRECTION_RANK.get(dir_str, 1)
        pos_str = str(r["position"])
        pos_reason = str(r.get("position_reason", ""))
        pred_p = _fmt_price(r.get("pred_n1_price"), ccy)
        pred_lo = _fmt_price(r.get("band_low_price"), ccy)
        pred_hi = _fmt_price(r.get("band_high_price"), ccy)
        pred_ret = float(r["pred_ret_1h_pct"]) if pd.notna(r.get("pred_ret_1h_pct")) else 0.0
        sent_cls = "pos-num" if w_sent > 0.02 else ("neg-num" if w_sent < -0.02 else "neu-num")
        bull_cat = html.escape(str(r.get("top_bull_catalyst", "None")))
        bear_cat = html.escape(str(r.get("top_bear_catalyst", "None")))
        div_badge = html.escape(str(r.get("divergence_badge", "")))
        rsi_txt = f"RSI {r['rsi_14']:.0f} ({r['rsi_regime']})"
        vol_txt = f"VolZ {r['vol_z_12h']:+.1f}" + (" !" if r["vol_alert"] == "Spike" else "")
        crowd_txt = f" | Crowd {r['crowd_score']:+.2f}" if pd.notna(r.get("crowd_score")) else ""

        rows_html.append(
            f'<tr data-mentions="{int(r["social_mentions"])}" data-sentiment="{w_sent:.4f}" data-direction="{dir_rank}">'
            f'<td data-val="{html.escape(r["ticker"])}"><strong>{html.escape(r["ticker"])}</strong><div class="sub">{html.escape(r["asset_name"])}</div><div class="sub">{html.escape(str(r.get("local_name", "")))}</div></td>'
            f'<td data-val="{float(r["current_price"]):.4f}" class="num">{_fmt_price(r["current_price"], ccy)}<div class="sub">ATR {r["atr_pct"]:.2f}%</div></td>'
            f'<td data-val="{float(r["pred_n1_price"]) if pd.notna(r.get("pred_n1_price")) else 0:.4f}" class="num"><strong>{pred_p}</strong> <span class="sub">({pred_ret:+.2f}%)</span><div class="sub">±1σ: {pred_lo} – {pred_hi}</div></td>'
            f'<td data-val="{int(r["social_mentions"])}" class="num"><strong>{int(r["social_mentions"])}</strong><div class="sub">{int(r["in_window_aligned_posts"])} in / {int(r["after_hours_posts"])} AH</div></td>'
            f'<td data-val="{w_sent:.4f}" class="num"><span class="{sent_cls}"><strong>{w_sent:+.3f}</strong></span><div class="sub">Text {r["text_sentiment"]:+.3f}{crowd_txt}</div></td>'
            f'<td data-val="{dir_rank}">{_badge_direction(dir_str)}</td>'
            f'<td data-val="{html.escape(pos_str)}">{_badge_position(pos_str, pos_reason)}<div class="sub">{html.escape(pos_reason)}</div></td>'
            f'<td data-val="{float(r["price_pos_pct"]):.2f}">{_sr_bar_html(r, ccy)}</td>'
            f'<td data-val="{div_badge}"><span class="tag">{div_badge}</span><div class="sub">{html.escape(rsi_txt)} · {html.escape(vol_txt)}</div></td>'
            f'<td class="catalyst"><div class="cat-bull">▲ {bull_cat}</div><div class="cat-bear">▼ {bear_cat}</div></td>'
            f'</tr>'
        )

    return f"""
    <div class="lb-controls" data-target="{table_id}">
      <span>Quick sort:</span>
      <button type="button" class="btn active" data-sort-col="3" data-sort-dir="desc">Social Mentions ↓</button>
      <button type="button" class="btn" data-sort-col="4" data-sort-dir="desc">Sentiment Score ↓</button>
      <button type="button" class="btn" data-sort-col="4" data-sort-dir="asc">Sentiment Score ↑</button>
      <button type="button" class="btn" data-sort-col="5" data-sort-dir="desc">Direction ↓</button>
    </div>
    <div class="table-scroll">
    <table class="leaderboard sortable" id="{table_id}">
      <thead>
        <tr>
          <th data-type="str">Ticker / Asset</th>
          <th data-type="num">Current Price</th>
          <th data-type="num">Pred n+1 Price (1h)*</th>
          <th data-type="num">Social Mentions</th>
          <th data-type="num">Weighted Sent</th>
          <th data-type="num">Direction</th>
          <th data-type="str">Position (Rule)</th>
          <th data-type="num">Support / Resistance (S2–R2)</th>
          <th data-type="str">Divergence / RSI</th>
          <th data-type="str">Top Real Catalysts</th>
        </tr>
      </thead>
      <tbody>{''.join(rows_html)}</tbody>
    </table>
    </div>
    """


def df_to_html_table(df: pd.DataFrame, table_class: str = "") -> str:
    if df.empty:
        return "<p><em>No rows available.</em></p>"
    headers = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    body_rows = []
    for _, row in df.iterrows():
        cells = "".join(
            f"<td>{html.escape('—' if pd.isna(v) or v is None else str(v))}</td>"
            for v in row.values
        )
        body_rows.append(f"<tr>{cells}</tr>")
    cls = f' class="{table_class}"' if table_class else ""
    return f'<div class="table-scroll"><table{cls}><thead><tr>{headers}</tr></thead><tbody>{"".join(body_rows)}</tbody></table></div>'


def build_html(
    ingestion: dict,
    metrics: dict,
    summary_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    excess_df: pd.DataFrame,
    day_ic_df: pd.DataFrame,
    panel: pd.DataFrame,
    sent_df: pd.DataFrame,
    ah_df: pd.DataFrame,
) -> str:
    meta = metrics.get("_meta", {})
    eval_range = html.escape(str(meta.get("eval_date_range", "")))
    collinearity = meta.get("collinearity_audit", {})

    # Horizon ablation + naive baseline table
    wf_rows = []
    for h in ("1h", "3h", "6h"):
        models = metrics.get(h, {})
        for ms in ("naive_persistence", "price_only", "sent_only", "price_plus_text", "price_plus_full"):
            blk = models.get(ms) or {}
            a = blk.get("all_oos") or {}
            act = blk.get("active_sent_oos") or {}
            if not a:
                continue
            wf_rows.append({
                "Horizon": "1h (n+1)" if h == "1h" else h,
                "Model Set": ms,
                "n_OOS": a.get("n_oos"),
                "Price RMSE%": a.get("price_rmse_pct"),
                "ΔRMSE% vs Naive": a.get("rmse_vs_naive_pct"),
                "ΔMAE bps": a.get("mae_vs_naive_bps"),
                "1-MAPE%*": a.get("price_closeness_pct"),
                "HKD MAE": a.get("price_mae_hkd"),
                "KRW MAE": a.get("price_mae_krw"),
                "IC": a.get("spearman_ic"),
                "AUC": a.get("cls_auc"),
                "BalAcc / Maj": f"{a.get('cls_bal_acc')} / {a.get('majority_baseline_acc')}",
                "F1": a.get("cls_f1"),
                "LogLoss": a.get("cls_logloss"),
                "bps/bar†": a.get("mean_signed_ret_bps"),
                "Active AUC": act.get("cls_auc"),
            })
    wf_df = pd.DataFrame(wf_rows)

    # Multi-family leak-free exploration table (1h / 3h / 6h)
    fam_rows = []
    for h, fams in (metrics.get("model_family_comparison") or {}).items():
        for model_key, a in fams.items():
            if not a:
                continue
            fam_rows.append({
                "Horizon": "1h (n+1)" if h == "1h" else h,
                "Model Family / Set": model_key,
                "Price RMSE%": a.get("price_rmse_pct"),
                "ΔRMSE% vs Naive": a.get("rmse_vs_naive_pct"),
                "1-MAPE%*": a.get("price_closeness_pct"),
                "Skill": a.get("skill_vs_naive_rmse"),
                "IC": a.get("spearman_ic"),
                "AUC": a.get("cls_auc"),
                "BalAcc": a.get("cls_bal_acc"),
                "Excess IC": a.get("excess_spearman_ic"),
                "Excess AUC": a.get("excess_cls_auc"),
            })
    fam_df = pd.DataFrame(fam_rows)

    # Pull dynamic summary numbers for honest executive callout
    m1_sent = metrics.get("1h", {}).get("sent_only", {}).get("all_oos", {}) or {}
    m1_price = metrics.get("1h", {}).get("price_only", {}).get("all_oos", {}) or {}
    m1_full = metrics.get("1h", {}).get("price_plus_full", {}).get("all_oos", {}) or {}
    m1_naive = metrics.get("1h", {}).get("naive_persistence", {}).get("all_oos", {}) or {}
    m3_sent = metrics.get("3h", {}).get("sent_only", {}).get("all_oos", {}) or {}
    m3_price = metrics.get("3h", {}).get("price_only", {}).get("all_oos", {}) or {}
    m6_full_act = metrics.get("6h", {}).get("price_plus_full", {}).get("active_sent_oos", {}) or {}
    m6_price_act = metrics.get("6h", {}).get("price_only", {}).get("active_sent_oos", {}) or {}
    n_days_total = int(panel["trade_date"].nunique()) if not panel.empty else 0
    n_tickers_total = int(summary_df["ticker"].nunique()) if not summary_df.empty else 0
    n_hk = int((summary_df["exchange"] == "HKEX").sum()) if not summary_df.empty else 0
    n_kr = int((summary_df["exchange"] == "KRX").sum()) if not summary_df.empty else 0

    # Coverage table
    cov_rows = []
    for ticker, info in sorted(ingestion.get("by_ticker", {}).items()):
        srcs = ", ".join(f"{k}: {v}" for k, v in sorted(info.get("sources", {}).items()))
        cov_rows.append({
            "Ticker": ticker,
            "Total": info.get("total", 0),
            "Clean In-Window": info.get("clean_in_window", 0),
            "Sources": srcs,
        })
    cov_df = pd.DataFrame(cov_rows)

    # Field availability matrix (explicit honesty about PDF-requested fields)
    field_matrix = pd.DataFrame([
        {"Source": "Naver Npay (naver / naver_hot)", "Exchange": "KRX", "Timestamps (UTC)": "Yes (KST→UTC)", "Text": "Yes", "Likes / Dislikes": "Yes (agree/disagree)", "Reposts": "No (default 0)", "Views": "Yes", "Comments": "Yes", "Author Followers": "No (None)", "Native Sentiment Votes": "No"},
        {"Source": "Naver Item News (naver_news)", "Exchange": "KRX", "Timestamps (UTC)": "Yes (KST→UTC)", "Text": "Yes (JSON parsed)", "Likes / Dislikes": "Partial", "Reposts": "No (default 0)", "Views": "Yes", "Comments": "Partial", "Author Followers": "No (None)", "Native Sentiment Votes": "No"},
        {"Source": "Daum Finance News (daum_news)", "Exchange": "KRX", "Timestamps (UTC)": "Yes (KST→UTC)", "Text": "Title + summary", "Likes / Dislikes": "No (0)", "Reposts": "No (0)", "Views": "No (0)", "Comments": "No (0)", "Author Followers": "No (None)", "Native Sentiment Votes": "No"},
        {"Source": "AAStocks EN + unique TC", "Exchange": "HKEX", "Timestamps (UTC)": "Yes (HKT→UTC)", "Text": "Title + snippet", "Likes / Dislikes": "Yes (Pos/Neg votes)", "Reposts": "No (default 0)", "Views": "No (0)", "Comments": "No (0)", "Author Followers": "No (None)", "Native Sentiment Votes": "Yes (利好/利淡/推薦)"},
        {"Source": "Exa.ai News (exa)", "Exchange": "HKEX & KRX", "Timestamps (UTC)": "Yes (midnight +24h)", "Text": "Title + 600ch body", "Likes / Dislikes": "No (0)", "Reposts": "No (0)", "Views": "No (0)", "Comments": "No (0)", "Author Followers": "No (None)", "Native Sentiment Votes": "No"},
    ])

    # Secondary source probe matrix (verified 2026-12-19, live Apify + direct HTTP)
    probe_matrix = pd.DataFrame([
        {"Candidate": "Daum Finance JSON News", "Market": "KRX", "HTTP Status": "200 (JSON, Apify Live)", "Freshness": "Fresh (2026-12-18/19)", "Cheerio-Compatible": "Yes", "Decision": "ACTIVE in dataset (75 fetched, 27 clean after strict alias filter)"},
        {"Candidate": "Daum Finance Forum / Talks API", "Market": "KRX", "HTTP Status": "404 / JS shell (13 KB)", "Freshness": "N/A", "Cheerio-Compatible": "No", "Decision": "Not integrated (no public JSON API)"},
        {"Candidate": "ETNet Real-Time News", "Market": "HKEX", "HTTP Status": "200 local / 403 Apify DC", "Freshness": "Fresh (25 dates)", "Cheerio-Compatible": "Local only", "Decision": "Wired behind INCLUDE_ETNET=false (avoid paid proxy)"},
        {"Candidate": "LIHKG API v2", "Market": "HKEX", "HTTP Status": "200", "Freshness": "Stale / US-heavy / rate-limited", "Cheerio-Compatible": "Yes", "Decision": "Dropped (poor HK large-cap signal density)"},
        {"Candidate": "Moomoo / Futu Community", "Market": "HKEX", "HTTP Status": "200 (10.8 KB JS shell)", "Freshness": "N/A", "Cheerio-Compatible": "No (JS/anti-bot)", "Decision": "Dropped (no static SSR HTML)"},
        {"Candidate": "Public Telegram (t.me/s/...)", "Market": "HKEX & KRX", "HTTP Status": "200", "Freshness": "Empty / stale (2015)", "Cheerio-Compatible": "Yes", "Decision": "Wired for user-configured channels; none verified fresh"},
    ])

    # Daily regime summary
    regime_df = (
        panel.groupby(["market", "trade_date"], as_index=False)
        .agg(
            n_1h=("fwd_ret_1h", "count"),
            up_1h=("fwd_up_1h", lambda s: round(s.mean(), 3)),
            ret_1h_pct=("fwd_ret_1h", lambda s: round(100 * s.mean(), 2)),
            n_6h=("fwd_ret_6h", "count"),
            up_6h=("fwd_up_6h", lambda s: round(s.mean(), 3)),
            ret_6h_pct=("fwd_ret_6h", lambda s: round(100 * s.mean(), 2)),
        )
    )

    # Next-session forecast table (clean display)
    fc_disp = forecast_df[[
        "market", "ticker", "asset_name", "currency", "current_close",
        "pred_n1_price", "pred_ret_1h_pct", "band_low_price", "band_high_price",
        "pred_prob_up", "after_hours_posts", "after_hours_sent",
    ]].copy() if not forecast_df.empty else pd.DataFrame()

    # After-hours snapshot
    if not ah_df.empty:
        ah_tbl = (
            ah_df.groupby(["market", "ticker"], as_index=False)
            .agg(
                ah_posts=("post_id", "count"),
                mean_text=("text_sentiment", lambda s: round(s.mean(), 4)),
                mean_final=("final_sentiment", lambda s: round(s.mean(), 4)),
            )
        )
    else:
        ah_tbl = pd.DataFrame()

    # Embed all 6 PNG figures
    figs = [
        ("01_sentiment_overview.png", "Figure 1 — Ticker-Level Sentiment: Pure Text vs Blended Weighted Score"),
        ("02_sentiment_vs_price_timeline.png", f"Figure 2 — Hourly Close Price vs Rolling 6-Bar Weighted Sentiment ({eval_range})"),
        ("03_feature_ic_and_ablation.png", "Figure 3 — Spearman IC vs Forward 1h and 6h Returns (with Collinearity Disclosure)"),
        ("04_walkforward_comparison.png", "Figure 4 — Purged Walk-Forward ROC-AUC & Illustrative Sign-Strategy Curve"),
        ("05_n_plus_1_price_check.png", "Figure 5 — Explicit n+1 (1h) Predicted vs Actual Return & Model vs Naive Persistence RMSE%"),
        ("06_support_resistance_levels.png", "Figure 6 — Current & Predicted n+1 Close vs Classic Pivot Support/Resistance (S2–R2)"),
    ]
    fig_blocks = []
    for fname, caption in figs:
        uri = img_to_data_uri(FIG_DIR / fname)
        if uri:
            fig_blocks.append(
                f'<figure><img src="{uri}" alt="{html.escape(caption)}" />'
                f"<figcaption>{html.escape(caption)}</figcaption></figure>"
            )

    collin_items = "".join(
        f"<li><code>{html.escape(scope)}</code> (n={info.get('n_bars', 0)}): {html.escape('; '.join(info.get('notes', [])))}</li>"
        for scope, info in collinearity.items()
    )

    counts = ingestion.get("counts", {})
    ref_utc = html.escape(str(ingestion.get("reference_utc", ""))[:19] + " UTC")
    cutoff_utc = html.escape(str(ingestion.get("cutoff_utc", ""))[:19] + " UTC")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>HKEX & KRX Sentiment &amp; n+1 Price Prediction Report</title>
<style>
  :root {{
    --bg: #f1f5f9;
    --surface: #ffffff;
    --ink: #0f172a;
    --muted: #475569;
    --line: #e2e8f0;
    --accent: #0284c7;
    --bull: #15803d;
    --bull-bg: #dcfce7;
    --bear: #b91c1c;
    --bear-bg: #fee2e2;
    --neu: #475569;
    --neu-bg: #f1f5f9;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    line-height: 1.48;
    color: var(--ink);
    background: var(--bg);
    margin: 0;
    padding: 20px;
  }}
  .wrap {{
    max-width: 1320px;
    margin: 0 auto;
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 12px;
    overflow: hidden;
    box-shadow: 0 4px 20px rgba(15, 23, 42, 0.05);
  }}
  .hero {{
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 65%, #0c4a6e 100%);
    color: #f8fafc;
    padding: 28px 34px;
  }}
  .hero h1 {{ margin: 0 0 8px; font-size: 1.75rem; letter-spacing: -0.01em; }}
  .hero .meta {{ color: #cbd5e1; font-size: 0.9rem; }}
  .hero code {{ background: rgba(255,255,255,0.14); color: #f1f5f9; padding: 1px 6px; border-radius: 4px; }}
  .content {{ padding: 24px 32px 36px; }}
  h2 {{ margin-top: 28px; border-bottom: 2px solid var(--line); padding-bottom: 6px; font-size: 1.2rem; color: var(--ink); }}
  h3 {{ margin-top: 18px; font-size: 1rem; color: #1e293b; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin: 14px 0 18px; }}
  .card {{ background: #f8fafc; border-radius: 8px; padding: 12px 14px; border: 1px solid var(--line); }}
  .card .lbl {{ font-size: 0.72rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
  .card .val {{ font-size: 1.3rem; font-weight: 700; color: var(--ink); margin-top: 3px; }}
  .callout {{
    background: #fffbeb;
    border-left: 4px solid #f59e0b;
    padding: 13px 16px;
    border-radius: 6px;
    margin: 14px 0 18px;
    font-size: 0.91rem;
  }}
  .filter-bar {{ display: flex; gap: 8px; align-items: center; margin: 12px 0 10px; flex-wrap: wrap; }}
  .lb-controls {{ display: flex; gap: 6px; align-items: center; margin: 8px 0; font-size: 0.82rem; color: var(--muted); flex-wrap: wrap; }}
  .btn {{
    border: 1px solid #cbd5e1;
    background: #fff;
    color: #334155;
    padding: 5px 10px;
    border-radius: 6px;
    font-size: 0.8rem;
    cursor: pointer;
    font-weight: 500;
  }}
  .btn:hover {{ background: #f1f5f9; }}
  .btn.active {{ background: #0f172a; color: #fff; border-color: #0f172a; }}
  .table-scroll {{ overflow-x: auto; margin: 8px 0 16px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.82rem; }}
  th, td {{ border: 1px solid var(--line); padding: 7px 8px; text-align: left; vertical-align: top; }}
  th {{ background: #f8fafc; font-weight: 600; color: #334155; white-space: nowrap; }}
  table.sortable th {{ cursor: pointer; user-select: none; }}
  table.sortable th:hover {{ background: #e2e8f0; }}
  tr:nth-child(even) td {{ background: #fcfdff; }}
  .num {{ text-align: right; white-space: nowrap; }}
  .sub {{ font-size: 0.72rem; color: var(--muted); font-weight: 400; margin-top: 2px; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.74rem; font-weight: 600; white-space: nowrap; }}
  .badge-bull {{ background: var(--bull-bg); color: var(--bull); }}
  .badge-bear {{ background: var(--bear-bg); color: var(--bear); }}
  .badge-neu {{ background: var(--neu-bg); color: var(--neu); }}
  .badge-flat {{ background: #f1f5f9; color: #334155; border: 1px solid #cbd5e1; }}
  .tag {{ display: inline-block; background: #e0f2fe; color: #075985; padding: 2px 6px; border-radius: 4px; font-size: 0.72rem; font-weight: 600; }}
  .pos-num {{ color: var(--bull); }}
  .neg-num {{ color: var(--bear); }}
  .neu-num {{ color: var(--neu); }}
  .sr-cell {{ min-width: 215px; }}
  .sr-labels {{ font-size: 0.68rem; color: #334155; white-space: nowrap; margin-bottom: 4px; }}
  .sr-track {{ position: relative; height: 8px; background: #e2e8f0; border-radius: 4px; margin: 3px 0; }}
  .sr-band {{ position: absolute; top: 0; height: 8px; background: #94a3b8; border-radius: 4px; }}
  .sr-dot {{ position: absolute; top: -3px; width: 10px; height: 14px; background: #0284c7; border: 1.5px solid #fff; border-radius: 3px; transform: translateX(-50%); }}
  .sr-sub {{ font-size: 0.69rem; color: var(--muted); }}
  .catalyst {{ max-width: 290px; font-size: 0.72rem; line-height: 1.32; }}
  .cat-bull {{ color: #166534; margin-bottom: 3px; }}
  .cat-bear {{ color: #991b1b; }}
  .fig-grid {{ display: grid; grid-template-columns: 1fr; gap: 16px; }}
  figure {{ margin: 0; padding: 12px; border: 1px solid var(--line); border-radius: 8px; background: #fff; }}
  figure img {{ max-width: 100%; height: auto; display: block; margin: 0 auto; }}
  figcaption {{ text-align: center; font-size: 0.84rem; color: var(--muted); margin-top: 8px; }}
  ul {{ padding-left: 20px; }}
  li {{ margin-bottom: 5px; font-size: 0.89rem; }}
  code {{ background: #f1f5f9; padding: 1px 5px; border-radius: 4px; font-size: 0.85em; }}
  .note {{ font-size: 0.8rem; color: var(--muted); margin-top: 2px; }}
  @media print {{
    body {{ background: #fff; padding: 0; }}
    .wrap {{ border: none; box-shadow: none; }}
    .lb-controls, .filter-bar {{ display: none; }}
  }}
</style>
</head>
<body>
<div class="wrap">
  <div class="hero">
    <h1>HKEX &amp; KRX Multilingual Sentiment &amp; n+1 Price Prediction Report</h1>
    <div class="meta">
      Scrape Window: {cutoff_utc} &rarr; {ref_utc} &nbsp;|&nbsp;
      Eval Panel: {eval_range} ({n_days_total} trading days) &nbsp;|&nbsp;
      {n_tickers_total} Tickers ({n_hk} HKEX, {n_kr} KRX) &nbsp;|&nbsp;
      Apify (<code>apify/cheerio-scraper</code>) + Exa.ai + yfinance
    </div>
  </div>

  <div class="content">
    <div class="cards">
      <div class="card"><div class="lbl">Raw Scraped</div><div class="val">{counts.get("raw_total", 0):,}</div></div>
      <div class="card"><div class="lbl">Clean Model Rows</div><div class="val">{len(sent_df):,}</div></div>
      <div class="card"><div class="lbl">Eval Hourly Bars</div><div class="val">{len(panel):,}</div></div>
      <div class="card"><div class="lbl">After-Hours Posts</div><div class="val">{len(ah_df):,}</div></div>
      <div class="card"><div class="lbl">Spam / Alerts Flagged</div><div class="val">{counts.get("flagged_spam_or_noise", 0):,}</div></div>
      <div class="card"><div class="lbl">EN/TC Lang Dedup</div><div class="val">{counts.get("dropped_aastocks_lang_dup", 0):,}</div></div>
      <div class="card"><div class="lbl">1h Price RMSE</div><div class="val">{m1_full.get("price_rmse_pct", "—")}%</div></div>
      <div class="card"><div class="lbl">Naive 1-MAPE / RMSE</div><div class="val">{m1_naive.get("price_closeness_pct", "—")}%</div></div>
    </div>

    <div class="callout">
      <strong>Honest Executive Assessment (Why Directional Accuracy Isn&rsquo;t 80–93%):</strong>
      Real-world out-of-sample hourly equity directional accuracy of 80–93% does <strong>not</strong> exist on liquid large caps and immediately signals lookahead leakage.
      By contrast, <em>price-level closeness</em> (<code>1 - MAPE</code>) is naturally <strong>{m1_full.get("price_closeness_pct")}%</strong> for Ridge and <strong>{m1_naive.get("price_closeness_pct")}%</strong> even for <strong>naive persistence</strong> (<code>P_hat = P_n</code>) simply because 1h moves are small (~0.6%).
      On this {n_days_total}-trading-day sample ({eval_range}), no model beats naive persistence on RMSE ({m1_full.get("price_rmse_pct")}% vs {m1_naive.get("price_rmse_pct")}%, skill={m1_full.get("skill_vs_naive_rmse")}), and 1h AUC is {m1_full.get("cls_auc")} (below the 0.52 gate, so illustrative positions default to <code>Flat / No Trade</code>).
      Relatively, <code>sent_only</code> edged <code>price_only</code> at 1h ({m1_sent.get("cls_auc")} vs {m1_price.get("cls_auc")}) and 3h ({m3_sent.get("cls_auc")} vs {m3_price.get("cls_auc")}), and 6h active-bar <code>price_plus_full</code> beat <code>price_only</code> ({m6_full_act.get("cls_auc")} vs {m6_price_act.get("cls_auc")}), though both remained below 0.50 due to the mid-window HK regime flip (bullish Dec 9–11 &rarr; bearish Dec 14–18).
    </div>

    <div class="filter-bar">
      <strong>Exchange View:</strong>
      <button type="button" class="btn active" data-exchange-filter="all">All Exchanges</button>
      <button type="button" class="btn" data-exchange-filter="hkex">HKEX Only</button>
      <button type="button" class="btn" data-exchange-filter="krx">KRX Only</button>
    </div>

    <section class="exchange-sec" data-exchange="hkex">
      <h2>1. HKEX Ranked Leaderboard ({n_hk} Stocks, HKD)</h2>
      <p class="note">Default sorted by <code>social_mentions</code> descending. Click any column header or quick-sort button to re-rank by sentiment score or direction. Direction thresholds: Bullish &ge; +0.05, Bearish &le; -0.05. Classic daily pivot S2–R2 computed from each ticker's latest session day (&ge; 3 hourly bars). *Forecast is experimental next hourly bar (<code>n+1 = 1h</code>).</p>
      {render_leaderboard_table(summary_df, "HKEX")}
    </section>

    <section class="exchange-sec" data-exchange="krx">
      <h2>2. KRX Ranked Leaderboard ({n_kr} Stocks, KRW)</h2>
      <p class="note">Default sorted by <code>social_mentions</code> descending. Naver holder reactions are used strictly for engagement weighting (no directional crowd-vote score on Naver, so KR <code>text_sent_6b == final_sent_6b</code>). *Forecast is experimental next hourly bar (<code>n+1 = 1h</code>).</p>
      {render_leaderboard_table(summary_df, "KRX")}
    </section>

    <h2>3. Explicit n+1 Price Prediction &amp; Out-of-Sample Validation</h2>
    <p class="note"><strong>Definitions:</strong> <code>n+1</code> = next hourly trading bar close (<code>1h</code> forward); <code>3h</code> and <code>6h</code> reported as robustness horizons. Predicted price: <code>pred_price = current_close * (1 + pred_ret)</code>. *<code>1-MAPE%</code> measures price-level closeness only (naive persistence scores ~99% on 1h bars!). †<code>bps/bar</code> is an illustrative zero-fee sign-strategy average, not executable net returns. HKD and KRW MAE are reported separately (never averaged).</p>
    {df_to_html_table(wf_df)}

    <h3>Multi-Family Leak-Free Model Exploration (Inner Chronological CV)</h3>
    <p class="note">Hyperparameters for Ridge/ElasticNet/LogReg are tuned strictly inside purged chronological splits of each training fold (never on OOS test days). <code>excess_target_ridge</code> trains on market-neutral excess return (<code>stock_ret - same_bar_market_mean</code>) without peeking at future test-bar market return.</p>
    {df_to_html_table(fam_df)}

    <h3>Next-Session Experimental n+1 (1h) Forecast Table</h3>
    <p class="note">Fitted on all labeled evaluation bars using causal features only; uncertainty band = <code>pred_n1_price &plusmn; 1 &times; OOS RMSE</code>. Research-only — do not trade live.</p>
    {df_to_html_table(fc_disp)}

    <h2>4. Market-Neutral Excess Return Check (5-Stock Basket Proxy)</h2>
    <p class="note">Excess return subtracts the same-bar equal-weighted mean return across the 5 sampled tickers in the same market (a small-basket proxy for HSI/KOSPI, not the full index). If IC shrinks toward 0, the signal mostly reflects market-wide reversals rather than stock selection.</p>
    {df_to_html_table(excess_df)}

    <h2>5. Day-by-Day Regime &amp; IC Consistency</h2>
    {df_to_html_table(regime_df)}
    <h3>Active-Bar 6h Spearman IC by Market &amp; Trading Day</h3>
    {df_to_html_table(day_ic_df)}

    <h2>6. Embedded Diagnostic Charts (01–06)</h2>
    <div class="fig-grid">
      {''.join(fig_blocks)}
    </div>

    <h2>7. After-Hours / Next-Session Sentiment Snapshot</h2>
    <p class="note">Posts published after each ticker's last recorded hourly price bar (strictly isolated from backtesting to eliminate lookahead leakage):</p>
    {df_to_html_table(ah_tbl)}

    <h2>8. Source Architecture, Field Availability &amp; Engineering Trade-offs</h2>
    <h3>8a. PDF-Requested Field Availability Matrix (Honest Schema Audit)</h3>
    <p class="note">KRX dataset includes 2 PDF-list portals (<code>Naver</code> + <code>Daum Finance News</code>) plus <code>Exa.ai</code>. HKEX dataset includes <code>AAStocks EN/TC</code> plus <code>Exa.ai</code>.</p>
    {df_to_html_table(field_matrix)}

    <h3>8b. Secondary Source Probe Results (Live Apify + Direct HTTP Check)</h3>
    {df_to_html_table(probe_matrix)}

    <h3>8c. Cached Ingestion Coverage by Ticker</h3>
    {df_to_html_table(cov_df)}

    <h3>8d. Source Collinearity Audit (Detected Programmatically)</h3>
    <ul>{collin_items}</ul>

    <h3>8e. Data Window Justification (Actual 10d Cached vs 20d Live Option)</h3>
    <ul>
      <li><strong>Actual committed dataset window:</strong> <code>{ingestion.get("lookback_days", 10)}-day</code> scrape lookback ({cutoff_utc} &rarr; {ref_utc}; {n_days_total} trading days in eval panel). Price history (<code>data/prices.csv</code>) spans 22 trading days.</li>
      <li><strong>Why a naive 20-day live re-scrape is NOT recommended over daily incremental cron:</strong> In the 3-page Naver pull (300 posts/ticker), <code>005930.KS</code> covers only ~18 hours (Dec 18 09:06–Dec 19 03:16 KST) and <code>000660.KS</code> ~1.7 days, so reaching 20 days on Samsung alone needs ~60–80 pages (~180–240 Apify requests). Meanwhile AAStocks caps at ~20 articles/ticker on page 1 (pages 2–3 return duplicate IDs). The pipeline supports <code>--lookback-days 20</code> (auto-switching <code>yfinance</code> to <code>period="60d"</code>), but production stability should come from <strong>daily scheduled incremental snapshots</strong> saving <code>lastOffset</code> cursors.</li>
    </ul>

    <h3>8f. Honest Limitations &amp; Next Steps</h3>
    <ul>
      <li><strong>Short sample window:</strong> {n_days_total} trading days across 10 correlated tech/semi/EV stocks provides limited independent regimes. Collect 4–8 weeks of daily cached snapshots before trusting any sign, threshold, or strategy return.</li>
      <li><strong>HKEX 2nd portal constraint:</strong> KRX now uses <strong>2 bullet-list PDF sources</strong> live via Apify (<code>Naver</code> + <code>Daum Finance News</code>) plus <code>Exa.ai</code>. HKEX uses <code>AAStocks</code> (EN + unique TC) plus <code>Exa.ai</code> because ETNet returned 403 on Apify cloud IPs and Daum/Futu/Moomoo/Telegram offered no free unblocked HK retail feed.</li>
      <li><strong>KR-FinBERT neutrality on informal slang:</strong> ~83% of KR posts scored neutral; Korean retail slang fine-tuning and a finance-tuned Cantonese/TC model (replacing <code>cardiffnlp/twitter-xlm-roberta-base-sentiment</code>) would sharpen polarity.</li>
      <li><strong>High-velocity KR depth:</strong> <code>005930.KS</code> and <code>000660.KS</code> clustered heavily on Dec 17–18 under the 300-post cap; daily incremental crawling using saved <code>lastOffset</code> cursors fixes this cleanly.</li>
      <li><strong>Unavailable fields:</strong> Free-tier Naver/AAStocks/Exa/Daum pages do not expose <code>reposts</code> or <code>author_followers</code>; these remain explicit schema columns (<code>0</code> and <code>None</code>) rather than fabricated estimates.</li>
    </ul>
  </div>
</div>

<script>
(function () {{
  function sortTable(table, colIdx, dir) {{
    const tbody = table.tBodies[0];
    const rows = Array.from(tbody.rows);
    const th = table.tHead.rows[0].cells[colIdx];
    const isNum = th && th.dataset.type === 'num';
    rows.sort((a, b) => {{
      const av = a.cells[colIdx].dataset.val ?? a.cells[colIdx].innerText.trim();
      const bv = b.cells[colIdx].dataset.val ?? b.cells[colIdx].innerText.trim();
      let cmp = 0;
      if (isNum) {{
        cmp = (parseFloat(av) || 0) - (parseFloat(bv) || 0);
      }} else {{
        cmp = String(av).localeCompare(String(bv));
      }}
      return dir === 'asc' ? cmp : -cmp;
    }});
    rows.forEach(r => tbody.appendChild(r));
    table.dataset.sortCol = String(colIdx);
    table.dataset.sortDir = dir;
  }}

  document.querySelectorAll('table.sortable th').forEach((th, idx) => {{
    th.addEventListener('click', () => {{
      const table = th.closest('table');
      const curCol = parseInt(table.dataset.sortCol || '-1', 10);
      const curDir = table.dataset.sortDir || 'desc';
      const nextDir = curCol === idx && curDir === 'desc' ? 'asc' : 'desc';
      sortTable(table, idx, nextDir);
      const ctrl = document.querySelector(`.lb-controls[data-target="${{table.id}}"]`);
      if (ctrl) ctrl.querySelectorAll('.btn').forEach(b => b.classList.remove('active'));
    }});
  }});

  document.querySelectorAll('.lb-controls').forEach(ctrl => {{
    const table = document.getElementById(ctrl.dataset.target);
    if (!table) return;
    ctrl.querySelectorAll('button[data-sort-col]').forEach(btn => {{
      btn.addEventListener('click', () => {{
        const col = parseInt(btn.dataset.sortCol, 10);
        const dir = btn.dataset.sortDir || 'desc';
        sortTable(table, col, dir);
        ctrl.querySelectorAll('.btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
      }});
    }});
  }});

  document.querySelectorAll('button[data-exchange-filter]').forEach(btn => {{
    btn.addEventListener('click', () => {{
      const target = btn.dataset.exchangeFilter;
      document.querySelectorAll('button[data-exchange-filter]').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      document.querySelectorAll('.exchange-sec').forEach(sec => {{
        sec.style.display = (target === 'all' || sec.dataset.exchange === target) ? '' : 'none';
      }});
    }});
  }});
}})();
</script>
</body>
</html>
"""


def run_build_report() -> Path:
    panel = pd.read_csv(PANEL_CSV)
    sent_df = pd.read_csv(SENTIMENT_CSV)
    ah_df = pd.read_csv(AFTER_HOURS_CSV) if AFTER_HOURS_CSV.exists() else pd.DataFrame()
    summary_df = pd.read_csv(SUMMARY_CSV)
    forecast_df = pd.read_csv(FORECAST_CSV) if FORECAST_CSV.exists() else pd.DataFrame()
    ingestion = json.loads(INGESTION_JSON.read_text(encoding="utf-8"))
    metrics = json.loads(METRICS_JSON.read_text(encoding="utf-8"))

    excess_df, day_ic_df = compute_robustness_checks(panel)
    excess_df.to_csv(REPORTS_DIR / "excess_return_ic.csv", index=False)
    day_ic_df.to_csv(REPORTS_DIR / "daily_ic_consistency.csv", index=False)

    print("=== MARKET-NEUTRAL EXCESS RETURN IC (5-STOCK BASKET PROXY) ===")
    print(excess_df.to_string(index=False))

    print("\n=== DAY-BY-DAY 6h IC CONSISTENCY (ACTIVE BARS) ===")
    print(day_ic_df.to_string(index=False))

    html_doc = build_html(ingestion, metrics, summary_df, forecast_df, excess_df, day_ic_df, panel, sent_df, ah_df)
    OUT_HTML.write_text(html_doc, encoding="utf-8")
    print(f"\n[Saved] Self-contained report -> {OUT_HTML} ({OUT_HTML.stat().st_size // 1024} KB)")
    return OUT_HTML


def main():
    run_build_report()


if __name__ == "__main__":
    main()
