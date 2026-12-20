# HKEX & KRX Multilingual Sentiment & `n+1` Price Prediction Pipeline

![Python 3.14+](https://img.shields.io/badge/Python-3.14%2B-3776AB?logo=python&logoColor=white)
![Package Manager uv](https://img.shields.io/badge/Package_Manager-uv-DE5FE9)
![Apify Actor](https://img.shields.io/badge/Apify-cheerio--scraper-00A67E)
![Exa.ai](https://img.shields.io/badge/News-Exa.ai-111827)
![Tests](https://img.shields.io/badge/Unit_Tests-9%2F9_PASS-16A34A)
![CPU Friendly](https://img.shields.io/badge/Inference-CPU_Friendly-0284C7)
![Research Only](https://img.shields.io/badge/Status-Research_Only-F59E0B)

An end-to-end, reproducible, **leak-free** multilingual sentiment ingestion, quantitative analytics, and purged walk-forward `n+1` price prediction pipeline covering **10 Asian equities** (**5 HKEX** + **5 KRX**).

Built as the AI Agents Developer internship assessment for **CrowdWisdomTrading** with strict emphasis on **honest out-of-sample evaluation, zero data leakage, credit safety, and single-command reproducibility**.

> **Disclaimer:** Research & engineering assessment deliverable only — **not financial advice**. On the verified 8-trading-day sample (`Dec 9–18, 2026`), edge relative to naive persistence is too small to establish statistical significance, so illustrative trading positions conservatively default to `Flat / No Trade`.

---

## Executive Highlights (Verified Live Run `X1YHbVFhcM7dpINDw`)

| Highlight | Verified Result |
|---|---|
| **Live Apify Run** | `apify/cheerio-scraper` (`X1YHbVFhcM7dpINDw`) — **80 / 80 requests succeeded, 0 failed** (no paid proxies) |
| **KRX Multi-Source Coverage** | **2 PDF-list sources live via Apify:** Naver Finance (`naver`, `naver_hot`, `naver_news`) + **Daum Finance News** (`daum_news`, 75 fetched → 27 clean) + Exa.ai |
| **HKEX Coverage** | AAStocks EN + unique TC (with native Positive / Negative / Recommend crowd votes) + Exa.ai *(ETNet 403 / LIHKG / Moomoo-Futu / Telegram trade-offs documented below)* |
| **Data Hygiene** | `1,972` raw → `1,901` validated → **`1,537` clean in-window rows** (`0` AAStocks duplicate IDs, `71` EN/TC dupes dropped, `156` spam/alerts flagged, `17` text floods flagged, `18` Exa boilerplate titles cleaned before FinBERT) |
| **Anti-Leakage Design** | Explicit KST/HKT → UTC, date-only Exa `+24h` shift, strict causal `merge_asof(direction="forward")`, `300` post-close posts isolated, purged chronological walk-forward CV + inner-CV tuning |
| **Best `1h (n+1)` ML Model** | `excess_target_ridge__sent_only`: **`0.9898%` Price RMSE** vs `0.9897%` naive (Return RMSE **skill `+0.0005`**, `IC = +0.0477`, `AUC = 0.5265`); `excess_target_ridge__price_plus_full` hit **`AUC = 0.5349`** |
| **Best `3h` / `6h` Exploration** | `3h` `rf__price_plus_full`: **`AUC = 0.5619`**; `6h` `excess_target_ridge__price_plus_full`: **`AUC = 0.4995`** (vs raw-return Ridge `0.3507`) |
| **Interactive Deliverable** | Self-contained `reports/report.html` (`1.15 MB`, 6 base64-embedded PNGs, sortable/filterable HKEX & KRX leaderboards — generated locally via `main.py`, gitignored to keep repo language stats 100% Python) |

---

## Table of Contents

- [Why Realistic Hourly Accuracy Is NOT 80–93%](#why-realistic-hourly-accuracy-is-not-8093)
- [Architecture](#architecture)
- [Quickstart (Windows PowerShell + `uv`)](#quickstart-windows-powershell--uv)
- [Configuration & Security](#configuration--security)
- [Repository Structure](#repository-structure)
- [Ticker Universe](#ticker-universe-5-hkex--5-krx)
- [Sources, Live Probe Results & Field Availability](#sources-live-probe-results--field-availability)
- [Methodology](#methodology)
- [Current Per-Ticker Snapshot](#current-per-ticker-snapshot)
- [Experimental `n+1` (1h) Next-Bar Forecast](#experimental-n1-1h-next-bar-forecast)
- [Out-of-Sample Validation Results](#out-of-sample-validation-results)
- [Visual Diagnostics](#visual-diagnostics)
- [Lookback Window Decision (10d Actual vs 20d Live Option)](#lookback-window-decision-10d-actual-vs-20d-live-option)
- [Limitations & Production Roadmap](#limitations--production-roadmap)
- [Troubleshooting & Submission Checklist](#troubleshooting--submission-checklist)

---

## Why Realistic Hourly Accuracy Is NOT 80–93%

In liquid public equities, claiming **80–93% out-of-sample hourly directional accuracy** is a red flag that almost always indicates **data leakage** (shuffled splits, overlapping forward-return windows, post-close news bleed, or test-set threshold tuning).

Two fundamentally different metrics are often conflated:

| Metric | Typical 1h Value | What It Actually Measures |
|---|---:|---|
| **Price-level closeness (`1 - MAPE`)** | **`99.37%–99.39%`** | Scale sanity only — **naive persistence** (`P_hat_{n+1} = P_n`, predicting `0%` return!) scores **`99.3888%`** because hourly stock moves average ~`0.6%`. |
| **Directional skill (`ROC-AUC`, `BalAcc`, `IC`, `ΔRMSE%` vs Naive)** | **`0.48–0.56` AUC** | Actual predictive edge above random chance and the persistence baseline. |

This repository reports **both** side-by-side against `naive_persistence` and `majority_class` baselines under strict purged chronological walk-forward validation.

---

## Architecture

```mermaid
flowchart LR
    subgraph Sources["External Data Sources"]
        A1["Naver Npay JSON API<br/>(holder / hot / news + 100-ID batch)"]
        A2["Daum Finance JSON News<br/>(strict ticker-alias filter)"]
        A3["AAStocks EN + unique TC<br/>(native crowd votes)"]
        E["Exa.ai News<br/>(cashtag + keyword query)"]
        Y["yfinance 1h OHLCV<br/>(1mo / 60d period)"]
    end

    subgraph Pipeline["Single-Command Orchestrator: main.py"]
        S1["1. scraper.py + validator.py<br/>Dedup, Exa cleanup, spam/alert filter,<br/>KST/HKT -> UTC"]
        S2["2. sentiment.py<br/>Sequential CPU transformers:<br/>FinBERT / KR-FinBERT / XLM-R"]
        S3["3. features.py<br/>Exa +24h shift, causal merge_asof,<br/>RSI/ATR/VolZ, AH isolation"]
        S4["4. model.py<br/>Purged walk-forward + inner CV:<br/>Naive, Ridge, ElasticNet, HGB, RF, Excess-Tgt"]
        S5["5. analytics.py<br/>Classic Pivots S2-R2, Divergence,<br/>OOS-gated positions, Catalysts"]
        S6["6. build_report.py<br/>Self-contained HTML report<br/>(6 base64 PNGs + sort/filter JS)"]
    end

    A1 & A2 & A3 -->|"1 batched apify/cheerio-scraper run"| S1
    E & Y --> S1
    S1 --> S2 --> S3 --> S4 --> S5 --> S6
```

**CPU-friendly design:** Transformer models load sequentially (`del` + `gc.collect()` between language buckets) so peak memory stays comfortably within a **16 GB RAM / CPU-only** Windows laptop.

---

## Quickstart (Windows PowerShell + `uv`)

```powershell
# 1. Install locked dependencies
uv sync

# 2. Fast reproducible replay (0 API credits; reuses data/sentiment_posts.csv)
uv run python main.py --mode cached --skip-sentiment

# 3. Full cached replay including CPU transformer sentiment scoring (~3–4 min on CPU)
uv run python main.py --mode cached

# 4. Run unit tests (9 stdlib unittest checks in ~0.04s)
uv run python -m unittest discover -s tests -v

# 5. Live 10-day crawl (requires local .env; spends Apify & Exa credits)
uv run python main.py --mode live --lookback-days 10 --kr-pages 3

# 6. Live 20-day lookback crawl (auto-switches yfinance to period="60d")
uv run python main.py --mode live --lookback-days 20 --kr-pages 5

# 7. Cheap live smoke test (1 ticker per market: 0700.HK & 005930.KS)
uv run python main.py --mode smoke --lookback-days 10

# 8. Open the self-contained interactive visual report
Start-Process reports\report.html
```

### CLI Options (`main.py`)

| Flag | Default | Description |
|---|---|---|
| `--mode` | `cached` | `cached` (0 credits, replays `data/raw_scraped.json`), `live` (all 10 tickers), `smoke` (1 ticker/market) |
| `--skip-sentiment` | `false` | Reuse existing `data/sentiment_posts.csv` for fast iteration |
| `--lookback-days` | `.env` (`10`) | Override rolling lookback window (auto-switches `yfinance` to `60d` when `> 14`) |
| `--kr-pages` | `3` | Max Naver holder pages per KRX ticker in `live` mode (`3 × 100 = 300` posts/ticker) |
| `--batch-size` | `32` | Transformer CPU inference batch size |
| `--single-model` | `false` | Use only XLM-RoBERTa across all languages for faster first download |

---

## Configuration & Security

- **Apify Actor ID:** `apify/cheerio-scraper` (free-tier compatible; **zero** paid Unblocker or residential proxies).
- **Exa.ai SDK:** `exa-py` (`exa.search` with `start_published_date` + `contents={"text": {"max_characters": 600}}`).
- **Environment setup:** Copy `.env.example` to `.env` locally (placeholders only in `.env.example`):

```powershell
Copy-Item .env.example .env
# Edit .env locally and fill in APIFY_TOKEN and EXA_API_KEY
```

Key environment knobs (`.env.example`):

| Variable | Default | Purpose |
|---|---|---|
| `APIFY_ACTOR_ID` | `apify/cheerio-scraper` | Apify actor used in batched crawl |
| `LOOKBACK_DAYS` | `10` | Rolling ingestion & dynamic evaluation window |
| `NAVER_MAX_PAGES` | `3` | Cursor-paginated Naver pages (`100` posts/page) |
| `NAVER_HOLDER_ONLY` | `true` | Restricts Naver discussion feed to verified shareholders |
| `DAUM_NEWS_SIZE` | `15` | Daum Finance JSON news items fetched per KRX ticker |
| `AASTOCKS_EN_PAGES` | `1` | Keeps page 1 only (eliminates the 200 duplicate IDs seen on 3-page crawls) |
| `AASTOCKS_TC_PAGES` | `1` | Unique Traditional Chinese items retained after EN/TC dedup |
| `INCLUDE_ETNET` | `false` | ETNet works locally (`200`) but returns `403` on Apify cloud IPs |
| `EXA_NUM_RESULTS` | `8` | Exa news articles fetched per ticker |

> **Security Rule:** `.env` is strictly excluded via `.gitignore` (verified with `git check-ignore -v .env` and regex secret scan: `0` hits). **NEVER commit `.env` or paste API keys into GitHub, issues, or README.** Share tokens privately in the submission email only.

---

## Repository Structure

```text
hengseng-sentiment-agent/
├── main.py                              # Single-command CLI orchestrator (6 timed stages)
├── pyproject.toml / uv.lock             # Locked Python >=3.14 environment (uv)
├── .env.example                         # Placeholder-only env template
├── .gitignore                           # Ignores .env, .venv/, __pycache__/, *.pdf, *_Interview_Prep/
├── src/
│   ├── config.py                        # Ticker metadata (cashtags, keywords, currency) & credit-safe defaults
│   ├── scraper.py                       # Batched Apify actor call, Daum/Naver/AAStocks/Exa/yfinance ingestion
│   ├── validator.py                     # Pydantic schema, UTC parsers, EN/TC dedup, spam/alert & Exa cleanup
│   ├── sentiment.py                     # Sequential CPU FinBERT / KR-FinBERT / XLM-R + crowd blending
│   ├── features.py                      # Dynamic eval window, Exa +24h shift, causal merge_asof, RSI/ATR/VolZ
│   ├── model.py                         # Purged walk-forward CV, inner-CV tuning, 5 model families, figs 01–05
│   ├── analytics.py                     # Classic Pivot S2–R2, divergence, catalysts, OOS-gated positions, fig 06
│   └── build_report.py                  # Self-contained HTML generator with sort/filter vanilla JS
├── tests/
│   └── test_pipeline.py                 # 9 stdlib unittest checks (timestamps, alignment, dedup, S/R, CV purge)
├── data/
│   ├── raw_scraped.json                 # Cached Apify + Exa payload (reproducible offline replay)
│   ├── prices.csv                       # 22 trading days of 1h OHLCV (1,425 rows, 0 NaNs)
│   ├── validated_posts.jsonl            # 1,901 validated Pydantic records (incl. spam/out-of-window flags)
│   ├── model_posts.csv                  # 1,537 clean in-window rows ready for NLP
│   ├── sentiment_posts.csv              # 1,537 x 27 scored rows (incl. reposts, author_followers, match_type)
│   ├── after_hours_snapshot.csv         # 300 post-close posts isolated from backtesting
│   ├── panel_full.csv / panel_features.csv  # Full 1-month & dynamic eval panel
│   ├── ticker_summary.csv / .json       # Per-ticker dashboard table (10 tickers)
│   ├── next_bar_forecast.csv            # Experimental n+1 (1h) forecast & +/-1x OOS RMSE band
│   └── ingestion_summary.json           # Run audit counts & per-ticker source breakdown
└── reports/
    ├── report.html                      # Generated locally (gitignored to keep GitHub Languages 100% Python)
    ├── metrics.json                     # Full 1h/3h/6h metrics, multi-family comparison, collinearity audit
    ├── feature_ic.csv                   # Univariate Spearman IC (with collinearity annotations)
    ├── excess_return_ic.csv             # Raw vs same-bar 5-stock basket excess return IC
    ├── daily_ic_consistency.csv         # Day-by-day active-bar 6h IC breakdown
    ├── oos_predictions_{1,3,6}h.csv     # Per-bar OOS predictions, predicted prices, naive prices
    └── figures/01..06*.png              # All 6 diagnostic PNG charts
```

---

## Ticker Universe (5 HKEX + 5 KRX)

| Exchange | Ticker | Asset Name | Local | Currency | Example Cashtags | Keywords |
|---|---|---|---|---|---|---|
| HKEX | `0700.HK` | Tencent | 騰訊 | HKD | `$0700.HK`, `$0700`, `$TCEHY` | Tencent Holdings, 騰訊, WeChat AI |
| HKEX | `9988.HK` | Alibaba | 阿里巴巴 | HKD | `$9988.HK`, `$9988`, `$BABA` | Alibaba-W, BABA, Alibaba Cloud |
| HKEX | `3690.HK` | Meituan | 美團 | HKD | `$3690.HK`, `$3690`, `$MPNGY` | Meituan-W, 美團, food delivery China |
| HKEX | `1810.HK` | Xiaomi | 小米 | HKD | `$1810.HK`, `$1810`, `$XIACY` | Xiaomi Group, 小米, SU7 EV |
| HKEX | `1211.HK` | BYD | 比亞迪 | HKD | `$1211.HK`, `$1211`, `$BYDDY` | BYD Company, 比亞迪, EV sales China |
| KRX | `005930.KS` | Samsung Electronics | 삼성전자 | KRW | `$005930.KS`, `$005930`, `$SMSN` | 삼성전자, 삼전, HBM memory |
| KRX | `000660.KS` | SK Hynix | SK하이닉스 | KRW | `$000660.KS`, `$000660` | Hynix, SK하이닉스, HBM4 |
| KRX | `035420.KS` | NAVER | 네이버 | KRW | `$035420.KS`, `$035420` | NAVER Corp, 네이버, HyperCLOVA |
| KRX | `035720.KS` | Kakao | 카카오 | KRW | `$035720.KS`, `$035720` | Kakao Corp, 카카오, KakaoTalk |
| KRX | `005380.KS` | Hyundai Motor | 현대차 | KRW | `$005380.KS`, `$005380`, `$HYMTF` | 현대차, 현대자동차, EV sales |

---

## Sources, Live Probe Results & Field Availability

### Secondary Source Evaluation Matrix (Live Apify + Direct HTTP Check)

| Candidate | Market | Status | Freshness | Free-Tier `cheerio-scraper` | Outcome |
|---|---|---|---|---|---|
| **Naver Npay JSON API** | KRX | `200` (JSON) | Real-time | Yes | **Active** (`naver`: 1,292, `naver_hot`: 15, `naver_news`: 2 clean) |
| **Daum Finance JSON News** | KRX | `200` (JSON, Apify Live) | Fresh (`Dec 18–19`) | Yes | **Active** (`daum_news`: 75 fetched, **27 clean** after strict alias filter) |
| **AAStocks EN + unique TC** | HKEX | `200` (HTML) | Real-time | Yes | **Active** (`aastocks_en`: 96, `aastocks_tc`: 29 unique clean) |
| **Exa.ai News** | HKEX & KRX | API `200` | Real-time | N/A (`exa-py`) | **Active** (`exa`: 39 HK + 37 KR clean) |
| Daum Finance Forum / Talks API | KRX | `404` / 13 KB JS shell | N/A | No | Not exposed via public JSON |
| ETNet Real-Time News | HKEX | `200` local / `403` Apify DC | Fresh (25 dates) | Local only | Wired behind `INCLUDE_ETNET=false` (avoids paid proxies) |
| LIHKG API v2 | HKEX | `200` (JSON) | Stale / US-heavy / rate-limited | Yes | Dropped (poor HK large-cap density) |
| Moomoo / Futu Community | HKEX | `200` (10.8 KB JS shell) | N/A | No (JS/anti-bot) | Dropped |
| Public Telegram (`t.me/s/...`) | HKEX & KRX | `200` (HTML) | Empty / stale (`2015`) | Yes | Wired via `TELEGRAM_CHANNELS` if active channels supplied |

> **Honest status on "min. 2 sources per exchange":** **KRX satisfies 2 PDF-list sources live via Apify** (`Naver` + `Daum Finance News`, plus `Exa.ai`). **HKEX** uses `AAStocks` (EN + unique TC) + `Exa.ai` because `ETNet` blocks Apify datacenter IPs (`403`), `LIHKG` was stale/rate-limited, and `Moomoo/Futu` are JS shells.

### PDF-Requested Field Availability Matrix (Zero Fabrication)

| Source | UTC Timestamp | Text | Likes / Dislikes | Reposts | Views | Comments | Author Followers | Native Votes |
|---|---|---|---|---|---|---|---|---|
| Naver (`naver` / `naver_hot`) | Yes (KST→UTC) | Yes | Yes (agree/disagree) | No (`0`) | Yes | Yes | No (`None`) | No |
| Naver News (`naver_news`) | Yes (KST→UTC) | Yes | Partial | No (`0`) | Yes | Partial | No (`None`) | No |
| Daum News (`daum_news`) | Yes (KST→UTC) | Title + summary | No (`0`) | No (`0`) | No (`0`) | No (`0`) | No (`None`) | No |
| AAStocks EN + unique TC | Yes (HKT→UTC) | Title + snippet | Yes (Pos/Neg votes) | No (`0`) | No (`0`) | No (`0`) | No (`None`) | Yes (`利好`/`利淡`/`推薦`) |
| Exa.ai News (`exa`) | Yes (midnight `+24h`) | Title + 600ch | No (`0`) | No (`0`) | No (`0`) | No (`0`) | No (`None`) | No |

Every validated row records `match_type` (`direct_board: 1,434`, `keyword: 68`, `ticker: 35` in live Run 2). Unavailable fields (`reposts`, `author_followers`) remain explicit schema columns (`0` and `None`) rather than guessed proxies.

---

## Methodology

1. **Data Hygiene & Deduplication (`validator.py`):**
   - Naver 100-ID batched `/reactions` and `/comment-counts` calls (~100x fewer than unbatched per-post calls).
   - AAStocks EN/TC deduplication by `post_id` (keeps English for FinBERT when both exist; retains unique Chinese-only items).
   - Filters: Naver cleanbot failures, religious/bot-spam regex, Naver automated price-move alerts (`5% 이상 상승했어요`), and MD5 copy-paste flood dedup.
   - Exact reconciliation (live Run 2): `1,972` raw − `71` EN/TC dupes = **`1,901` validated**; excluded `364` = `208` `outside_lookback`-only + `43` spam-only + `113` overlapping both (`outside_lookback = 321`, `flagged_spam_or_noise = 156`) → `1,901 − 364 =` **`1,537` clean in-window rows**.
   - Exa cleanup: strips repeated `GMT EIGHT - Latest -`, `# Lates News`, leading date stamps, and trailing quote junk; falls back to opening body sentence when title was purely boilerplate (`18` titles cleaned before scoring).
2. **Multilingual Sentiment (`sentiment.py`):**
   - EN (`aastocks_en`, `exa`): `ProsusAI/finbert`
   - KO (`naver*`, `daum_news`): `snunlp/KR-FinBert-SC`
   - TC (`aastocks_tc`, 29 rows): `cardiffnlp/twitter-xlm-roberta-base-sentiment` *(fallback; not finance-fine-tuned)*
   - **AAStocks directional crowd blend:** `crowd_score = (pos - neg) / (pos + neg + 5.0)` (Laplace smoothing prevents `1-0` from hitting `+1.0`), blended `0.65 * text_sentiment + 0.35 * crowd_score` when votes exist.
   - **Naver reactions:** reflect agreement with the post (not stock direction), so used strictly in `engagement_weight = 1 + log1p(views + 3*(likes+dislikes) + 2*comments)` (× `1.25` verified holder, × `1.30` hot post).
3. **Strict Anti-Leakage Alignment (`features.py`):**
   - Explicit KST (UTC+9) and HKT (UTC+8) → UTC conversion; pandas 3.x unit coercion (`datetime64[ns, UTC]`).
   - Date-only midnight-UTC Exa records shifted conservatively **`+24h`** (`effective_ts`) to avoid same-day lookahead.
   - `pd.merge_asof(..., direction="forward")` aligns every post to the first hourly bar **at or after** `effective_ts`.
   - Posts published after the final Friday hourly bar (`300` rows) are isolated into `data/after_hours_snapshot.csv`.
   - Dynamic evaluation window derived from `LOOKBACK_DAYS` and latest bar/post timestamps (zero hardcoded dates).
4. **Support/Resistance & Creative Quant Signals (`analytics.py`):**
   - Classic Pivot Points from each ticker's latest UTC session day with `>= 3` hourly bars: `P = (H+L+C)/3`, `R1 = 2P-L`, `S1 = 2P-H`, `R2 = P+(H-L)`, `S2 = P-(H-L)` (asserts `S2 ≤ S1 ≤ P ≤ R1 ≤ R2`).
   - Extra real-data signals: ATR-14%, `[S1, R1]` position % & zone, **Sentiment–Price Divergence badge**, AAStocks **Crowd-vs-Text Skew**, RSI-14 regime, 12h Volume Z-score spike alert, sanitized top bullish/bearish real catalysts, and OOS-gated `position` (`Flat / No Trade` when primary `1h AUC < 0.52`).
5. **Purged Walk-Forward Modeling (`model.py`):**
   - Expanding chronological day folds; drops training rows whose `target_end_{h}h` overlaps `test_start`.
   - Hyperparameters (`alpha`) tuned strictly inside **purged inner chronological validation splits** of `train_df` (zero test-set peeking).
   - Evaluates `naive_persistence`, `ridge_logreg`, `elasticnet_logreg`, shallow `hgb` (`max_depth=2`), shallow `rf` (`max_depth=3`), and **market-neutral `excess_target_ridge`** (trains on `stock_ret - same_bar_market_mean` without peeking at test-bar market return).
   - Scale-free `%`/`bps` cross-market metrics + separate `HKD MAE` and `KRW MAE` (never averages HKD with KRW).

---

## Current Per-Ticker Snapshot

Ranked within each exchange by `social_mentions` descending (interactive re-sorting available in locally generated `reports/report.html`):

| Exch | Ticker | Asset | Close | Mentions (`in`/`AH`) | W. Sent | Direction | Position* | S1 / Pivot / R1 | RSI-14 | VolZ | Divergence Badge |
|---|---|---|---:|---:|---:|---|---|---|---:|---:|---|
| HKEX | `1211.HK` | BYD | HK$54.95 | 34 (`32`/`2`) | `+0.223` | Bullish | Flat / No Trade | 54.10 / 55.35 / 56.20 | 40.9 | `+2.65` | Bullish Sent vs Price Dip |
| HKEX | `9988.HK` | Alibaba | HK$81.45 | 34 (`27`/`7`) | `+0.174` | Bullish | Flat / No Trade | 80.27 / 81.73 / 82.92 | 41.3 | `+3.02` | Neutral / Mixed |
| HKEX | `0700.HK` | Tencent | HK$341.00 | 33 (`26`/`7`) | `+0.191` | Bullish | Flat / No Trade | 337.47 / 342.53 / 346.07 | 43.9 | `+2.89` | Bullish Sent vs Price Dip |
| HKEX | `3690.HK` | Meituan | HK$67.35 | 33 (`28`/`5`) | `+0.133` | Bullish | Flat / No Trade | 66.28 / 67.57 / 68.63 | 28.9 | `+2.92` | Bullish Sent vs Price Dip |
| HKEX | `1810.HK` | Xiaomi | HK$24.22 | 30 (`24`/`6`) | `+0.169` | Bullish | Flat / No Trade | 23.98 / 24.38 / 24.62 | 33.8 | `+2.69` | Bullish Sent vs Price Dip |
| KRX | `005930.KS` | Samsung Electronics | ₩176,400 | 318 (`184`/`134`) | `-0.106` | Bearish | Flat / No Trade | 174,767 / 177,833 / 179,467 | 57.3 | `-0.30` | Aligned (Bearish) |
| KRX | `000660.KS` | SK Hynix | ₩1,212,000 | 314 (`243`/`71`) | `-0.048` | Neutral | Flat / No Trade | 1,181,667 / 1,224,333 / 1,254,667 | 57.2 | `-0.58` | Neutral / Mixed |
| KRX | `035420.KS` | NAVER | ₩149,700 | 305 (`265`/`40`) | `-0.016` | Neutral | Flat / No Trade | 148,700 / 150,100 / 151,100 | 54.9 | `-0.27` | Neutral / Mixed |
| KRX | `005380.KS` | Hyundai Motor | ₩274,000 | 221 (`200`/`21`) | `-0.087` | Bearish | Flat / No Trade | 265,500 / 272,000 / 280,500 | 66.1 | `+0.29` | Bearish Sent vs Rally |
| KRX | `035720.KS` | Kakao | ₩29,200 | 215 (`208`/`7`) | `-0.090` | Bearish | Flat / No Trade | 28,850 / 29,200 / 29,550 | 40.5 | `-0.32` | Bearish Sent vs Rally |

*\*Illustrative rule gated on primary `1h` OOS `AUC >= 0.52` (`price_plus_full` = `0.4894`), so all positions conservatively read `Flat / No Trade`.*

---

## Experimental `n+1` (1h) Next-Bar Forecast

Causal `ridge_logreg` (`price_plus_full`) fitted on all labeled evaluation bars; uncertainty band = `pred_n1_price ± 1 × OOS RMSE`. **Experimental / research-only.**

| Market | Ticker | Current Close | Pred `n+1` Close | Pred Ret | `±1×OOS RMSE` Band | `P(up)` | AH Posts | AH Sent |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| HK | `0700.HK` | HK$341.00 | HK$341.33 | `+0.10%` | 337.94 – 344.73 | `0.423` | 7 | `-0.073` |
| HK | `1211.HK` | HK$54.95 | HK$54.90 | `-0.10%` | 54.35 – 55.44 | `0.411` | 2 | `+0.011` |
| HK | `1810.HK` | HK$24.22 | HK$24.17 | `-0.22%` | 23.93 – 24.41 | `0.339` | 6 | `+0.598` |
| HK | `3690.HK` | HK$67.35 | HK$67.17 | `-0.27%` | 66.50 – 67.84 | `0.330` | 5 | `+0.260` |
| HK | `9988.HK` | HK$81.45 | HK$81.40 | `-0.06%` | 80.59 – 82.21 | `0.365` | 7 | `-0.247` |
| KR | `000660.KS` | ₩1,212,000 | ₩1,210,707 | `-0.11%` | 1,198,639 – 1,222,775 | `0.377` | 71 | `-0.108` |
| KR | `005380.KS` | ₩274,000 | ₩273,651 | `-0.13%` | 270,922 – 276,379 | `0.389` | 21 | `+0.156` |
| KR | `005930.KS` | ₩176,400 | ₩176,334 | `-0.04%` | 174,578 – 178,090 | `0.355` | 134 | `-0.074` |
| KR | `035420.KS` | ₩149,700 | ₩149,594 | `-0.07%` | 148,103 – 151,084 | `0.382` | 40 | `-0.024` |
| KR | `035720.KS` | ₩29,200 | ₩29,201 | `+0.00%` | 28,910 – 29,492 | `0.403` | 7 | `-0.115` |

---

## Out-of-Sample Validation Results

Purged chronological walk-forward (`Dec 9–18, 2026`, inner chronological CV tuning, live Run 2 `X1YHbVFhcM7dpINDw`).

> **Metric definition note (transparent comparison):** In both tables below, `Price RMSE %` measures price-level relative error `(pred_price - actual_price) / actual_price`, whereas **`ΔRet RMSE%`**, **`ΔRet MAE bps`**, and **`Skill`** compare **return-level** errors (`rmse_pct - naive_rmse_pct`, `(mae_pct - naive_mae_pct) * 10,000`, and `1 - rmse_pct / naive_rmse_pct`). For example, on `1h` `excess_target_ridge__sent_only`, return RMSE is **`0.9779%`** vs naive **`0.9784%`** (`ΔRet RMSE% = -0.0005`, `Skill = +0.0005`), while price RMSE is **`0.9898%`** vs naive **`0.9897%`** (`+0.0001%`).

### Horizon Ablation (`naive_persistence` vs Inner-CV Tuned `ridge_logreg`)

| Horizon | Model Set | `n_OOS` | Price RMSE % | `ΔRet RMSE%` vs Naive | `ΔRet MAE` bps | `1 - MAPE %` | HKD MAE | KRW MAE | IC | AUC | BalAcc / Maj | Active AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **1h (`n+1`)** | `naive_persistence`* | 315 | **0.9897%** | 0.0000 | 0.00 | **99.3888%** | **0.467** | **3,615.5** | — | 0.4017 | 0.500 / 0.600 | 0.4075 |
| **1h (`n+1`)** | `price_only` | 315 | 1.0020% | +0.0132 | +1.17 | 99.3774% | 0.479 | 3,700.6 | -0.0200 | 0.4974 | 0.500 / 0.600 | **0.5211** |
| **1h (`n+1`)** | `sent_only` | 315 | 1.0000% | +0.0100 | +1.10 | 99.3779% | 0.491 | 3,644.3 | +0.0188 | 0.4937 | 0.488 / 0.600 | 0.4864 |
| **1h (`n+1`)** | `price_plus_full` | 315 | 1.0070% | +0.0173 | +2.18 | 99.3670% | 0.500 | 3,712.3 | -0.0017 | 0.4894 | 0.488 / 0.600 | 0.5093 |
| **3h** | `naive_persistence`* | 295 | **1.7000%** | 0.0000 | 0.00 | **98.7968%** | **0.939** | **6,388.5** | — | 0.4615 | 0.486 / 0.600 | 0.4949 |
| **3h** | `sent_only` | 295 | 1.7954% | +0.0938 | +6.40 | 98.7326% | 1.081 | 6,422.2 | -0.1050 | **0.5395** | **0.534** / 0.600 | **0.5368** |
| **3h** | `price_plus_full` | 295 | 1.8224% | +0.1208 | +10.71 | 98.6891% | 1.094 | 6,837.3 | -0.1083 | 0.5091 | 0.509 / 0.600 | 0.5170 |
| **6h** | `naive_persistence`* | 265 | **2.4523%** | 0.0000 | 0.00 | **98.0867%** | **1.269** | **11,196.7** | — | 0.2720 | 0.292 / 0.698 | 0.2289 |
| **6h** | `price_only` | 265 | 2.6437% | +0.2033 | +16.65 | 97.9238% | 1.381 | 12,550.5 | -0.1923 | 0.3345 | 0.366 / 0.698 | 0.3046 |
| **6h** | `price_plus_full` | 265 | 2.8594% | +0.4008 | +39.67 | 97.6867% | 1.744 | 12,604.5 | -0.2410 | 0.3507 | 0.349 / 0.698 | **0.3635** |

*\*`naive_persistence` forecasts `0%` return (`P_n`) for regression and outputs the expanding training-set up-rate for classification probability — hence AUC drops below `0.50` when the market flips from bullish (`Dec 9–11`) to bearish (`Dec 14–18`).*

### Multi-Family Exploration (All Leak-Free, Purged Walk-Forward)

| Horizon | Model Family / Set | Price RMSE % | `ΔRet RMSE%` vs Naive | `1 - MAPE %` | Skill | IC | AUC | BalAcc | Excess IC / AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **1h (`n+1`)** | `excess_target_ridge__sent_only` | **0.9898%** | **-0.0005** | 99.3858% | **+0.0005** | **+0.0477** | 0.5265 | 0.504 | -0.0271 / 0.5178 |
| **1h (`n+1`)** | `elasticnet_logreg__sent_only` | 0.9910% | +0.0018 | 99.3845% | -0.0018 | -0.0083 | 0.4910 | 0.492 | — |
| **1h (`n+1`)** | `excess_target_ridge__price_plus_full` | 0.9916% | +0.0013 | 99.3837% | -0.0013 | +0.0433 | **0.5349** | 0.515 | -0.0299 / **0.5270** |
| **1h (`n+1`)** | `elasticnet_logreg__price_plus_full` | 0.9919% | +0.0026 | **99.3867%** | -0.0027 | -0.0660 | 0.5011 | 0.520 | — |
| **1h (`n+1`)** | `hgb__price_plus_full` (`max_depth=2`) | 1.0174% | +0.0290 | 99.3505% | -0.0296 | -0.0222 | 0.5126 | **0.541** | — |
| **1h (`n+1`)** | `rf__price_plus_full` (`max_depth=3`) | 1.0187% | +0.0302 | 99.3522% | -0.0308 | -0.0055 | 0.4944 | 0.534 | — |
| **3h** | `rf__price_plus_full` (`max_depth=3`) | 1.8454% | +0.1430 | 98.6562% | -0.0851 | -0.1141 | **0.5619** | **0.537** | — |
| **3h** | `hgb__price_plus_full` (`max_depth=2`) | 1.8541% | +0.1524 | 98.6465% | -0.0908 | -0.0608 | 0.5425 | 0.493 | — |
| **6h** | `excess_target_ridge__price_plus_full` | **2.6323%** | +0.1669 | **97.8957%** | -0.0687 | -0.0238 | **0.4995** | **0.493** | +0.0127 / 0.4638 |

### Market-Neutral Excess Return Check (`6h` Active Bars, 5-Stock Basket Proxy)

`neg_ratio_6b` raw `6h` IC across all active bars was **`+0.2450`**, but subtracting the same-bar equal-weighted 5-stock market mean collapsed it to **`+0.0817`** — proving much of the raw correlation reflects **market-wide reversals** rather than cross-sectional stock selection. In excess space, HK and KR also diverged (`HK final_sent_6b`: **`+0.1212`** vs `KR`: **`-0.2334`**).

### Source Collinearity Audit (Detected Programmatically)

- `HK_ACTIVE`: `news_sent_6b == final_sent_6b` and `retail_sent_6b == 0.0` (no HK retail forum bucket in run).
- `KR_ACTIVE`: `text_sent_6b == final_sent_6b` and `crowd_sent_6b == 0.0` (Naver has no directional crowd vote).

---

## Visual Diagnostics

All 6 charts below are also base64-embedded inside the locally generated, self-contained `reports/report.html`.

| Sentiment Overview | Price vs 6-Bar Sentiment Timeline |
|---|---|
| ![Ticker Sentiment Overview](reports/figures/01_sentiment_overview.png) | ![Price vs Rolling Sentiment](reports/figures/02_sentiment_vs_price_timeline.png) |

| Univariate Spearman IC (HK vs KR) | Purged Walk-Forward Comparison |
|---|---|
| ![Feature IC](reports/figures/03_feature_ic_and_ablation.png) | ![Walk-Forward Comparison](reports/figures/04_walkforward_comparison.png) |

| Explicit `n+1` Price Check vs Naive Baseline | Classic Pivot Support / Resistance (`S2–R2`) |
|---|---|
| ![n+1 Price Check](reports/figures/05_n_plus_1_price_check.png) | ![Support Resistance Levels](reports/figures/06_support_resistance_levels.png) |

---

## Lookback Window Decision (10d Actual vs 20d Live Option)

- **Actual committed dataset:** `10-day` scrape lookback (`2026-12-08T21:28 UTC → 2026-12-18T21:28 UTC`; **`8` trading days** in evaluation panel `Dec 9–18, 2026`; `data/prices.csv` covers **`22` trading days**, `2026-11-19 → 2026-12-18`).
- **Why `--lookback-days 20` is engineered but NOT backfilled in one giant scrape:**
  - High-velocity KRX boards exhaust 300 posts quickly: `005930.KS` (~**18 hours**), `000660.KS` (~**1.7 days**), `035420.KS` (~**2.3 days**), whereas `005380.KS` and `035720.KS` already reach ~**15 days**.
  - Backfilling 20 days on Samsung alone requires ~60–80 Naver pages (~180–240 Apify requests), while **AAStocks still caps page 1 at ~20 articles** (~10–11 days).
- **Recommended approach:** Schedule **daily incremental snapshots** persisting Naver `lastOffset` cursors and seen AAStocks IDs to build 4–8 weeks cleanly on free tier.

---

## Limitations & Production Roadmap

- **Short 8-trading-day sample:** Limited independent regimes across 10 correlated tech/semi/EV stocks; collect 4–8 weeks of daily snapshots before sizing any live position.
- **Korean retail slang neutrality:** `snunlp/KR-FinBert-SC` scores ~**82.3%** of informal Naver posts neutral; fine-tuning on retail slang or cached rubric-based LLM labeling would sharpen polarity.
- **TC fallback model:** `cardiffnlp/twitter-xlm-roberta-base-sentiment` handles the 29 unique TC items but is not finance-fine-tuned.
- **Small-basket benchmark proxy:** Replace the 5-stock equal-weighted mean with full index returns (`^HSI`, `^KS11`) and sector/beta residuals.
- **Time-of-day volume normalization:** All 5 HKEX stocks triggered Friday close `vol_z_12h > 2.6` against the trailing 12h mean (which includes thinner midday hours); intraday seasonal z-scoring fixes this.
- **Execution realism:** Model `bps/bar` excludes commissions, bid-ask spread, HK stamp duty, and KRX transaction taxes (~10–30 bps round-trip).

---

## Troubleshooting & Submission Checklist

- **Windows Unicode output:** All pipeline modules reconfigure `stdout` to UTF-8 automatically; if running standalone scripts in PowerShell, ensure `$env:PYTHONUTF8 = "1"`.
- **Re-running offline weeks later:** Works identically forever — `scraper.py` anchors `reference_utc` to `raw_scraped.json`'s `scraped_at_utc`.
- **Fast iteration without CPU NLP:** Use `--skip-sentiment` (`~43s` total including all 5 model families + 6 PNGs + HTML report).
- **CrowdWisdomTrading Submission Checklist (`gilad@crowdwisdomtrading.com`):**
  - Push repo to GitHub/GitLab and verify `git status` shows **no `.env` and no personal PDFs**.
  - Email repository link + **`APIFY_TOKEN`**, **`EXA_API_KEY`**, and Actor ID **`apify/cheerio-scraper`** privately in the email body *(Tavily not used — used Exa.ai + Apify)*.
  - Optionally attach the locally generated, self-contained `reports/report.html` for one-click review.
