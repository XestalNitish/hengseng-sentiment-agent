import argparse
import json
import re
import sys
from datetime import datetime, timedelta, timezone
from urllib.parse import quote

import pandas as pd
import yfinance as yf
from apify_client import ApifyClient
from exa_py import Exa

from src.config import (
    AASTOCKS_EN_PAGES,
    AASTOCKS_TC_PAGES,
    APIFY_ACTOR_ID,
    APIFY_TOKEN,
    DATA_DIR,
    DAUM_NEWS_SIZE,
    EXA_API_KEY,
    EXA_NUM_RESULTS,
    INCLUDE_ETNET,
    LOOKBACK_DAYS,
    NAVER_HOLDER_ONLY,
    NAVER_MAX_PAGES,
    NAVER_NEWS_SIZE,
    TELEGRAM_CHANNELS,
    TICKERS,
)
from src.validator import (
    parse_compact_int,
    parse_hkt_to_utc,
    parse_iso_to_utc,
    parse_naver_kst_to_utc,
    validate_and_save,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

UTC = timezone.utc
RAW_CACHE_PATH = DATA_DIR / "raw_scraped.json"
PRICES_CSV_PATH = DATA_DIR / "prices.csv"
SUMMARY_PATH = DATA_DIR / "ingestion_summary.json"

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)

BATCH_PAGE_FUNCTION = r"""
async function pageFunction(context) {
    const { request, $, json, body, enqueueRequest, log } = context;
    const meta = request.userData || {};
    const kind = meta.kind || 'unknown';

    const parseJson = () => {
        if (json && typeof json === 'object') return json;
        if (!body) return null;
        const txt = typeof body === 'string' ? body : body.toString('utf8');
        return JSON.parse(txt);
    };

    const extractJsonText = (rawStr) => {
        if (!rawStr) return '';
        try {
            const obj = JSON.parse(rawStr);
            const parts = [];
            const walk = (node) => {
                if (!node) return;
                if (typeof node === 'object') {
                    if (typeof node.value === 'string' && node.value.trim()) {
                        parts.push(node.value.trim());
                    }
                    Object.values(node).forEach(walk);
                } else if (Array.isArray(node)) {
                    node.forEach(walk);
                }
            };
            walk(obj);
            return parts.join(' ').replace(/\s+/g, ' ').trim().slice(0, 600);
        } catch (e) {
            return '';
        }
    };

    const naverHeaders = (code) => ({
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36',
        'Accept': '*/*',
        'Accept-Language': 'ko-KR,ko;q=0.9,en-US;q=0.8',
        'Referer': `https://stock.naver.com/domestic/stock/${code}/discussion?filter=holder`,
    });

    // 1) KR: Naver discussion (holder / hot / item-news)
    if (kind === 'naver_posts' || kind === 'naver_hot' || kind === 'naver_news') {
        const data = parseJson();
        const posts = Array.isArray(data?.posts)
            ? data.posts
            : (Array.isArray(data?.items) ? data.items : (Array.isArray(data) ? data : []));

        const compact = posts.map((p) => {
            let text = p.contentSwReplacedButImg || p.contentSwReplaced || p.content || '';
            if (!text && kind === 'naver_news' && p.contentJsonSwReplaced) {
                text = extractJsonText(p.contentJsonSwReplaced);
            }
            return {
                id: p.id != null ? String(p.id) : '',
                itemCode: p.itemCode || meta.code || '',
                title: p.title || '',
                text,
                writtenAt: p.writtenAt || null,
                recommendCount: p.recommendCount ?? 0,
                notRecommendCount: p.notRecommendCount ?? 0,
                viewCount: p.viewCount ?? 0,
                commentCount: p.commentCount ?? 0,
                isHolderVerified: p.isHolderVerified ?? null,
                isCleanbotPassed: p.isCleanbotPassed ?? null,
                postType: p.postType || 'normal',
                author: p.writer?.nickname || null,
            };
        }).filter((p) => p.id);

        // Verified 100-ID batching for reactions & comment-counts (skip for news alerts)
        if (kind === 'naver_posts' || kind === 'naver_hot') {
            const ids = compact.map((p) => p.id);
            for (let i = 0; i < ids.length; i += 100) {
                const chunk = ids.slice(i, i + 100);
                const encoded = encodeURIComponent(chunk.join(','));
                await enqueueRequest({
                    url: `https://stock.naver.com/api/community/discussion/posts/reactions?postIds=${encoded}`,
                    uniqueKey: `naver_reactions:${meta.ticker}:${kind}:${meta.page || 1}:${chunk[0]}`,
                    headers: naverHeaders(meta.code),
                    userData: { kind: 'naver_reactions', ticker: meta.ticker, code: meta.code, market: 'KR' },
                });
                await enqueueRequest({
                    url: `https://stock.naver.com/api/community/discussion/posts/comment-counts?postIds=${encoded}`,
                    uniqueKey: `naver_comments:${meta.ticker}:${kind}:${meta.page || 1}:${chunk[0]}`,
                    headers: naverHeaders(meta.code),
                    userData: { kind: 'naver_comments', ticker: meta.ticker, code: meta.code, market: 'KR' },
                });
            }
        }

        // Cursor pagination for naver_posts
        if (
            kind === 'naver_posts'
            && (meta.page || 1) < (meta.maxPages || 1)
            && data?.lastOffset
            && String(data.lastOffset) !== String(meta.prevOffset || '')
        ) {
            const nextUrl = new URL(request.url);
            nextUrl.searchParams.set('offset', String(data.lastOffset));
            await enqueueRequest({
                url: nextUrl.toString(),
                uniqueKey: `naver_posts:${meta.ticker}:p${(meta.page || 1) + 1}:${data.lastOffset}`,
                headers: naverHeaders(meta.code),
                userData: {
                    ...meta,
                    page: (meta.page || 1) + 1,
                    prevOffset: String(data.lastOffset),
                },
            });
        }

        log.info(`[${kind}] ${meta.ticker} p${meta.page || 1} -> ${compact.length} posts`);
        return {
            kind,
            ticker: meta.ticker,
            code: meta.code,
            market: 'KR',
            page: meta.page || 1,
            lastOffset: data?.lastOffset || null,
            rows: compact,
        };
    }

    if (kind === 'naver_reactions') {
        const data = parseJson();
        const rows = Array.isArray(data) ? data : (Array.isArray(data?.reactions) ? data.reactions : []);
        return { kind, ticker: meta.ticker, market: 'KR', rows };
    }

    if (kind === 'naver_comments') {
        const data = parseJson();
        const rows = Array.isArray(data?.commentCounts)
            ? data.commentCounts
            : (Array.isArray(data) ? data : []);
        return { kind, ticker: meta.ticker, market: 'KR', rows };
    }

    // 2) KR: Daum Finance JSON news (2nd Korean portal source, HTTP 200 verified)
    if (kind === 'daum_news') {
        const data = parseJson();
        const articles = Array.isArray(data?.data) ? data.data : [];
        const rows = articles.map((a) => ({
            post_id: a.newsId != null ? String(a.newsId) : '',
            title: a.title || '',
            summary: a.summary || '',
            keywords: Array.isArray(a.keywords) ? a.keywords : [],
            author: a.cpKorName || 'Daum Finance',
            createdAt: a.createdAt || a.updatedAt || null,
            url: a.newsId ? `https://v.daum.net/v/${a.newsId}` : null,
        })).filter((r) => r.post_id);
        log.info(`[daum_news] ${meta.ticker} -> ${rows.length} articles`);
        return { kind, market: 'KR', ticker: meta.ticker, code: meta.code, rows };
    }

    // 3) HK: AAStocks EN & TC (with built-in Positive/Negative/Recommend crowd votes)
    if (kind === 'aastocks_en' || kind === 'aastocks_tc') {
        const rows = [];
        const seen = new Set();
        const dateRe = /(\d{4}[-/]\d{2}[-/]\d{2}(?:\s+\d{2}:\d{2})?)/;
        const voteRe = /(?:Recommend|Positive|Negative|推薦|利好|利淡)/i;

        if ($) {
            $('a[href*="stock-aafn-con"]').each((_, el) => {
                const $el = $(el);
                if ($el.closest('.menu2_item').length) return;

                const title = $el.text().replace(/\s+/g, ' ').trim();
                const href = $el.attr('href') || '';
                if (title.length < 8 || !href) return;

                const idMatch = href.match(/(?:NOW|IC)\.\d+|IC\d+/i);
                const postId = idMatch ? idMatch[0].toUpperCase() : href;
                if (seen.has(postId)) return;
                seen.add(postId);

                let voteText = '';
                let dateRaw = null;
                let snippetText = '';
                let box = $el.parent();

                for (let d = 0; d < 4 && box.length; d++) {
                    const txt = box.text().replace(/\s+/g, ' ').trim();
                    if (txt.length > 2200) break;
                    if (!voteText && voteRe.test(txt)) voteText = txt;
                    if (!dateRaw) {
                        const dm = txt.match(dateRe);
                        if (dm) dateRaw = dm[1];
                    }
                    if (!snippetText && txt.length > title.length + 25 && txt.length <= 1800) {
                        snippetText = txt;
                    }
                    box = box.parent();
                }

                const recM = voteText.match(/(?:Recommend|推薦)\s*([0-9,]+(?:\.[0-9]+)?[KMB]?)/i);
                const posM = voteText.match(/(?:Positive|利好)\s*([0-9,]+(?:\.[0-9]+)?[KMB]?)/i);
                const negM = voteText.match(/(?:Negative|利淡)\s*([0-9,]+(?:\.[0-9]+)?[KMB]?)/i);

                let snippet = snippetText
                    .replace(title, '')
                    .replace(/(?:AA\s*AASTOCKS新聞|AASTOCKS Financial News|滙\s*滙港資訊)/gi, '')
                    .replace(/(?:Recommend|Positive|Negative|推薦|利好|利淡)\s*[0-9,.KMB]+/gi, '')
                    .replace(/\s+/g, ' ')
                    .trim()
                    .slice(0, 450);

                const fullUrl = href.startsWith('http') ? href : `https://www.aastocks.com${href}`;
                rows.push({
                    post_id: postId,
                    title,
                    snippet,
                    url: fullUrl,
                    published_raw: dateRaw,
                    recommend: recM ? recM[1] : '0',
                    positive: posM ? posM[1] : '0',
                    negative: negM ? negM[1] : '0',
                });
            });
        }

        log.info(`[${kind}] ${meta.ticker} -> ${rows.length} articles`);
        return { kind, market: 'HK', ticker: meta.ticker, rows };
    }

    // 4) HK: ETNet real-time news (opt-in; HTTP 200 locally, 403 on Apify cloud IPs)
    if (kind === 'etnet') {
        const rows = [];
        const seen = new Set();
        const dmyRe = /(\d{2}\/\d{2}\/\d{4}(?:\s+\d{2}:\d{2})?)/;

        if ($) {
            $('a[href*="quote_news_detail.php"]').each((_, el) => {
                const $el = $(el);
                const title = $el.text().replace(/\s+/g, ' ').trim();
                const href = $el.attr('href') || '';
                if (title.length < 10 || !href) return;

                const idMatch = href.match(/newsid=(\d+)/i);
                const postId = idMatch ? idMatch[1] : href;
                if (seen.has(postId)) return;
                seen.add(postId);

                let dateRaw = null;
                const pText = $el.closest('p').text().replace(/\s+/g, ' ').trim();
                const pm = pText.match(dmyRe);
                if (pm) {
                    dateRaw = pm[1];
                } else {
                    const prevText = $el.parent().text().replace(/\s+/g, ' ').trim();
                    const idx = prevText.indexOf(title);
                    if (idx > 0) {
                        const before = prevText.slice(Math.max(0, idx - 30), idx);
                        const bm = before.match(dmyRe);
                        if (bm) dateRaw = bm[1];
                    }
                }
                if (!dateRaw && idMatch && /^(20\d{2})(\d{2})(\d{2})/.test(idMatch[1])) {
                    const m = idMatch[1].match(/^(20\d{2})(\d{2})(\d{2})/);
                    dateRaw = `${m[1]}-${m[2]}-${m[3]}`;
                }

                const fullUrl = href.startsWith('http')
                    ? href
                    : `https://www.etnet.com.hk/www/eng/stocks/realtime/${href.replace(/^\//, '')}`;
                rows.push({
                    post_id: postId,
                    title,
                    url: fullUrl,
                    published_raw: dateRaw,
                });
            });
        }

        log.info(`[etnet] ${meta.ticker} -> ${rows.length} articles`);
        return { kind, market: 'HK', ticker: meta.ticker, rows };
    }

    // 5) Optional public Telegram channels (t.me/s/<channel>)
    if (kind === 'telegram_channel') {
        const rows = [];
        if ($) {
            $('.tgme_widget_message_wrap').each((_, el) => {
                const msgEl = $(el).find('.tgme_widget_message');
                const dataPost = msgEl.attr('data-post') || '';
                const text = $(el).find('.tgme_widget_message_text').text().trim();
                const dt = $(el).find('time.time').attr('datetime') || null;
                const views = $(el).find('.tgme_widget_message_views').first().text().trim() || '0';
                if (dataPost && text) {
                    rows.push({
                        post_id: dataPost,
                        text,
                        published_utc: dt,
                        views,
                        url: `https://t.me/${dataPost}`,
                    });
                }
            });
        }
        log.info(`[telegram] ${meta.channel} -> ${rows.length} msgs`);
        return { kind, market: meta.market, channel: meta.channel, rows };
    }

    return { kind, url: request.url, note: 'unhandled' };
}
"""


def _get_dataset_id(run) -> str:
    if isinstance(run, dict):
        did = run.get("defaultDatasetId")
    else:
        did = getattr(run, "default_dataset_id", None)
        if not did and hasattr(run, "model_dump"):
            did = run.model_dump(by_alias=True).get("defaultDatasetId")
    if not did:
        raise RuntimeError(f"Apify run returned no defaultDatasetId: {run}")
    return did


def _compile_alias_patterns(market: str) -> dict[str, re.Pattern]:
    patterns = {}
    for item in TICKERS[market]:
        parts = []
        for alias in item["aliases"]:
            if alias.isdigit():
                parts.append(rf"(?<!\d){re.escape(alias)}(?!\d)")
            elif alias.isascii():
                parts.append(rf"\b{re.escape(alias)}\b")
            else:
                parts.append(re.escape(alias))
        patterns[item["ticker"]] = re.compile("|".join(parts), re.IGNORECASE)
    return patterns


def _match_tickers(text: str, market: str, patterns: dict[str, re.Pattern]) -> list[str]:
    matched = [ticker for ticker, pat in patterns.items() if pat.search(text)]
    if matched:
        return matched
    return ["HSI_MARKET" if market == "HK" else "KOSPI_MARKET"]


def build_apify_start_urls(selected_tickers: dict[str, list[dict]], kr_pages: int) -> list[dict]:
    urls = []
    holder_flag = "true" if NAVER_HOLDER_ONLY else "false"


    for item in selected_tickers["KR"]:
        code = item["code"]
        ticker = item["ticker"]
        naver_hdrs = {
            "User-Agent": UA,
            "Accept": "*/*",
            "Accept-Language": "ko-KR,ko;q=0.9,en-US;q=0.8",
            "Referer": f"https://stock.naver.com/domestic/stock/{code}/discussion?filter=holder",
        }
        urls.append({
            "url": (
                "https://stock.naver.com/api/community/discussion/posts/by-item"
                f"?discussionType=domesticStock&itemCode={code}"
                f"&isHolderOnly={holder_flag}&excludesItemNews=true&isItemNewsOnly=false"
                "&isCleanbotPassedOnly=false&pageSize=100"
            ),
            "headers": naver_hdrs,
            "userData": {
                "kind": "naver_posts",
                "ticker": ticker,
                "code": code,
                "page": 1,
                "maxPages": kr_pages,
                "prevOffset": "",
            },
        })
        urls.append({
            "url": f"https://stock.naver.com/api/community/discussion/posts/hot?discussionType=domesticStock&itemCode={code}",
            "headers": naver_hdrs,
            "userData": {"kind": "naver_hot", "ticker": ticker, "code": code, "page": 1},
        })
        urls.append({
            "url": (
                "https://stock.naver.com/api/community/discussion/posts/by-item"
                f"?discussionType=domesticStock&itemCode={code}"
                "&isHolderOnly=false&excludesItemNews=false&isItemNewsOnly=true"
                f"&isCleanbotPassedOnly=false&pageSize={NAVER_NEWS_SIZE}"
            ),
            "headers": naver_hdrs,
            "userData": {"kind": "naver_news", "ticker": ticker, "code": code, "page": 1},
        })
        if DAUM_NEWS_SIZE > 0:
            daum_kw = quote(item["local"])
            urls.append({
                "url": (
                    "https://finance.daum.net/content/news"
                    f"?page=1&perPage={DAUM_NEWS_SIZE}&category=economy"
                    f"&searchType=all&keyword={daum_kw}&pagination=true"
                ),
                "headers": {
                    "User-Agent": UA,
                    "Accept": "application/json, text/plain, */*",
                    "Accept-Language": "ko-KR,ko;q=0.9",
                    "Referer": f"https://finance.daum.net/quotes/A{code}",
                },
                "userData": {"kind": "daum_news", "ticker": ticker, "code": code},
            })

    for item in selected_tickers["HK"]:
        code5 = item["code"].zfill(5)
        ticker = item["ticker"]
        for page in range(1, AASTOCKS_EN_PAGES + 1):
            urls.append({
                "url": f"https://www.aastocks.com/en/stocks/analysis/stock-aafn/{code5}/0/all/{page}",
                "headers": {"User-Agent": UA, "Accept-Language": "en-US,en;q=0.9"},
                "userData": {"kind": "aastocks_en", "ticker": ticker, "code": code5, "page": page},
            })
        for page in range(1, AASTOCKS_TC_PAGES + 1):
            urls.append({
                "url": f"https://www.aastocks.com/tc/stocks/analysis/stock-aafn/{code5}/0/all/{page}",
                "headers": {"User-Agent": UA, "Accept-Language": "zh-HK,zh;q=0.9,en;q=0.8"},
                "userData": {"kind": "aastocks_tc", "ticker": ticker, "code": code5, "page": page},
            })
        if INCLUDE_ETNET:
            urls.append({
                "url": f"https://www.etnet.com.hk/www/eng/stocks/realtime/quote_news.php?code={code5}",
                "headers": {"User-Agent": UA, "Accept-Language": "en-US,en;q=0.9"},
                "userData": {"kind": "etnet", "ticker": ticker, "code": code5},
            })

    # 3) Optional public Telegram channels
    for market, channels in TELEGRAM_CHANNELS.items():
        for ch in channels:
            clean_ch = ch.lstrip("@").strip()
            if clean_ch:
                urls.append({
                    "url": f"https://t.me/s/{clean_ch}",
                    "headers": {"User-Agent": UA, "Accept-Language": "en-US,en;q=0.9"},
                    "userData": {"kind": "telegram_channel", "market": market, "channel": clean_ch},
                })

    return urls


def fetch_via_apify(selected_tickers: dict[str, list[dict]], kr_pages: int) -> list[dict]:
    if not APIFY_TOKEN:
        raise RuntimeError("APIFY_TOKEN missing in .env")

    start_urls = build_apify_start_urls(selected_tickers, kr_pages=kr_pages)
    if not start_urls:
        return []

    max_requests = len(start_urls) + len(selected_tickers["KR"]) * (kr_pages * 3 + 2) + 20
    client = ApifyClient(APIFY_TOKEN)
    run_input = {
        "startUrls": start_urls,
        "pageFunction": BATCH_PAGE_FUNCTION,
        "additionalMimeTypes": ["application/json", "text/plain"],
        "maxConcurrency": 3,
        "maxRequestsPerCrawl": max_requests,
        "maxRequestRetries": 2,
    }
    print(f"[Apify] Launching 1 batched run | actor={APIFY_ACTOR_ID} | startUrls={len(start_urls)} | maxRequests={max_requests}")
    run = client.actor(APIFY_ACTOR_ID).call(run_input=run_input)
    dataset_id = _get_dataset_id(run)
    items = list(client.dataset(dataset_id).iterate_items())
    print(f"[Apify] Done | dataset items={len(items)}")
    return items


def normalize_apify_items(items: list[dict]) -> list[dict]:
    reactions_map: dict[str, dict] = {}
    comments_map: dict[str, int] = {}
    hk_patterns = _compile_alias_patterns("HK")
    kr_patterns = _compile_alias_patterns("KR")

    for it in items:
        if it.get("kind") == "naver_reactions":
            for r in it.get("rows") or []:
                pid = str(r.get("postId", ""))
                if pid:
                    reactions_map[pid] = r
        elif it.get("kind") == "naver_comments":
            for r in it.get("rows") or []:
                pid = str(r.get("postId", ""))
                if pid:
                    comments_map[pid] = int(r.get("commentCount") or 0)

    normalized: list[dict] = []
    for it in items:
        kind = it.get("kind")

        if kind in ("naver_posts", "naver_hot", "naver_news"):
            source = {
                "naver_posts": "naver",
                "naver_hot": "naver_hot",
                "naver_news": "naver_news",
            }[kind]
            ticker = it.get("ticker", "")
            code = it.get("code", "")
            for p in it.get("rows") or []:
                pid = str(p.get("id", ""))
                react = reactions_map.get(pid, {})
                normalized.append({
                    "source": source,
                    "market": "KR",
                    "ticker": ticker,
                    "post_id": pid,
                    "title": p.get("title", ""),
                    "text": p.get("text", ""),
                    "url": f"https://stock.naver.com/domestic/stock/{code}/discussion",
                    "author": p.get("author"),
                    "published_utc": parse_naver_kst_to_utc(p.get("writtenAt")),
                    "likes": react.get("recommendCount", p.get("recommendCount", 0)),
                    "dislikes": react.get("notRecommendCount", p.get("notRecommendCount", 0)),
                    "reposts": 0,
                    "views": react.get("viewCount", p.get("viewCount", 0)),
                    "comments": comments_map.get(pid, p.get("commentCount", 0)),
                    "author_followers": None,
                    "match_type": "direct_board",
                    "is_holder_verified": p.get("isHolderVerified"),
                    "is_cleanbot_passed": p.get("isCleanbotPassed"),
                    "raw_meta": {"postType": p.get("postType"), "page": it.get("page")},
                })

        elif kind == "daum_news":
            ticker = it.get("ticker", "")
            pat = kr_patterns.get(ticker)
            for r in it.get("rows") or []:
                title = r.get("title", "")
                summary = r.get("summary", "")
                kws = " ".join(r.get("keywords") or [])
                hay = f"{title} {summary} {kws}"
                if pat and not pat.search(f"{title} {summary}"):
                    continue
                normalized.append({
                    "source": "daum_news",
                    "market": "KR",
                    "ticker": ticker,
                    "post_id": r.get("post_id", ""),
                    "title": title,
                    "text": f"{title}. {summary}".strip() if summary else title,
                    "url": r.get("url"),
                    "author": r.get("author") or "Daum Finance",
                    "published_utc": parse_naver_kst_to_utc(r.get("createdAt")),
                    "likes": 0,
                    "dislikes": 0,
                    "reposts": 0,
                    "comments": 0,
                    "views": 0,
                    "author_followers": None,
                    "match_type": "keyword",
                    "raw_meta": {"keywords": kws},
                })

        elif kind in ("aastocks_en", "aastocks_tc"):
            ticker = it.get("ticker", "")
            for r in it.get("rows") or []:
                title = r.get("title", "")
                snippet = r.get("snippet", "")
                normalized.append({
                    "source": kind,
                    "market": "HK",
                    "ticker": ticker,
                    "post_id": r.get("post_id", ""),
                    "title": title,
                    "text": f"{title}. {snippet}".strip() if snippet else title,
                    "url": r.get("url"),
                    "author": "AAStocks",
                    "published_utc": parse_hkt_to_utc(r.get("published_raw")),
                    "likes": parse_compact_int(r.get("positive", 0)),
                    "dislikes": parse_compact_int(r.get("negative", 0)),
                    "reposts": 0,
                    "comments": 0,
                    "views": 0,
                    "author_followers": None,
                    "match_type": "direct_board",
                    "raw_meta": {
                        "recommend": parse_compact_int(r.get("recommend", 0)),
                        "published_raw": r.get("published_raw"),
                    },
                })

        elif kind == "etnet":
            ticker = it.get("ticker", "")
            for r in it.get("rows") or []:
                title = r.get("title", "")
                normalized.append({
                    "source": "etnet",
                    "market": "HK",
                    "ticker": ticker,
                    "post_id": r.get("post_id", ""),
                    "title": title,
                    "text": title,
                    "url": r.get("url"),
                    "author": "ETNet",
                    "published_utc": parse_hkt_to_utc(r.get("published_raw")),
                    "reposts": 0,
                    "author_followers": None,
                    "match_type": "direct_board",
                    "raw_meta": {"published_raw": r.get("published_raw")},
                })

        elif kind == "telegram_channel":
            market = it.get("market", "HK")
            patterns = hk_patterns if market == "HK" else kr_patterns
            channel = it.get("channel", "")
            for r in it.get("rows") or []:
                text = r.get("text", "")
                for tgt in _match_tickers(text, market, patterns):
                    normalized.append({
                        "source": "telegram",
                        "market": market,
                        "ticker": tgt,
                        "post_id": r.get("post_id", ""),
                        "title": text[:100],
                        "text": text,
                        "url": r.get("url"),
                        "author": channel,
                        "published_utc": parse_iso_to_utc(r.get("published_utc")),
                        "reposts": 0,
                        "views": r.get("views", 0),
                        "author_followers": None,
                        "match_type": "keyword",
                        "raw_meta": {"channel": channel},
                    })

    return normalized


def fetch_exa_news(selected_tickers: dict[str, list[dict]], lookback_days: int = LOOKBACK_DAYS) -> list[dict]:
    if not EXA_API_KEY:
        print("[Exa] EXA_API_KEY missing, skipping.")
        return []

    exa = Exa(api_key=EXA_API_KEY)
    start_date = (datetime.now(UTC) - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    records = []

    for market, items in selected_tickers.items():
        for item in items:
            cashtag = item["cashtags"][0] if item.get("cashtags") else item["ticker"]
            query = f"{item['name']} {item['code']} {cashtag} stock market news earnings outlook"
            try:
                res = exa.search(
                    query,
                    num_results=EXA_NUM_RESULTS,
                    start_published_date=start_date,
                    contents={"text": {"max_characters": 600}},
                )
            except TypeError:
                res = exa.search(query, num_results=EXA_NUM_RESULTS, start_published_date=start_date)

            results = getattr(res, "results", [])
            for idx, r in enumerate(results):
                url = getattr(r, "url", "") or ""
                title = getattr(r, "title", "") or ""
                body_text = getattr(r, "text", "") or ""
                pub = parse_iso_to_utc(getattr(r, "published_date", None))
                records.append({
                    "source": "exa",
                    "market": market,
                    "ticker": item["ticker"],
                    "post_id": getattr(r, "id", None) or url or f"{item['code']}_{idx}",
                    "title": title,
                    "text": f"{title}. {body_text}".strip(),
                    "url": url,
                    "author": getattr(r, "author", None),
                    "published_utc": pub,
                    "likes": 0,
                    "dislikes": 0,
                    "reposts": 0,
                    "comments": 0,
                    "views": 0,
                    "author_followers": None,
                    "raw_meta": {"query": query},
                })
            print(f"[Exa] {item['ticker']} -> {len(results)} articles (since {start_date})")

    return records


def fetch_prices(selected_tickers: dict[str, list[dict]], lookback_days: int = LOOKBACK_DAYS) -> pd.DataFrame:
    yf_period = "60d" if lookback_days > 14 else "1mo"
    frames = []
    for market, items in selected_tickers.items():
        for item in items:
            ticker = item["ticker"]
            df = yf.download(ticker, period=yf_period, interval="1h", progress=False, auto_adjust=False)
            if df is None or df.empty:
                print(f"[Price] {ticker} -> EMPTY")
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df.reset_index()
            ts_col = df.columns[0]
            ts_utc = pd.to_datetime(df[ts_col], utc=True)
            out = pd.DataFrame({
                "timestamp_utc": ts_utc,
                "market": market,
                "ticker": ticker,
                "open": df["Open"],
                "high": df["High"],
                "low": df["Low"],
                "close": df["Close"],
                "volume": df["Volume"],
            })
            frames.append(out)
            print(f"[Price] {ticker} -> {len(out)} hourly bars (period={yf_period}) | latest={ts_utc.max()}")

    if not frames:
        return pd.DataFrame()
    combined = pd.concat(frames, ignore_index=True).sort_values(["ticker", "timestamp_utc"])
    combined.to_csv(PRICES_CSV_PATH, index=False, encoding="utf-8")
    return combined


def _select_tickers(limit: int | None) -> dict[str, list[dict]]:
    if limit is None:
        return TICKERS
    return {"HK": TICKERS["HK"][:limit], "KR": TICKERS["KR"][:limit]}


def _json_default(obj):
    if isinstance(obj, datetime):
        return obj.isoformat()
    return str(obj)


def run_ingestion(
    live: bool = False,
    limit: int | None = None,
    kr_pages: int = NAVER_MAX_PAGES,
    lookback_days: int = LOOKBACK_DAYS,
    skip_apify: bool = False,
    skip_exa: bool = False,
    skip_prices: bool = False,
) -> dict:
    selected = _select_tickers(limit)
    reference_utc = None

    if live:
        apify_raw_items = []
        exa_records = []

        if not skip_apify:
            apify_raw_items = fetch_via_apify(selected, kr_pages=kr_pages)
        if not skip_exa:
            exa_records = fetch_exa_news(selected, lookback_days=lookback_days)
        if not skip_prices:
            fetch_prices(selected, lookback_days=lookback_days)

        reference_utc = datetime.now(UTC)
        cache_payload = {
            "scraped_at_utc": reference_utc.isoformat(),
            "lookback_days": lookback_days,
            "apify_raw_items": apify_raw_items,
            "exa_records": exa_records,
        }
        RAW_CACHE_PATH.write_text(
            json.dumps(cache_payload, ensure_ascii=False, indent=2, default=_json_default),
            encoding="utf-8",
        )
        print(f"[Cache] Saved -> {RAW_CACHE_PATH}")
    else:
        if not RAW_CACHE_PATH.exists():
            raise SystemExit(f"Cache not found ({RAW_CACHE_PATH}). Run with --live first.")
        cache_payload = json.loads(RAW_CACHE_PATH.read_text(encoding="utf-8"))
        apify_raw_items = cache_payload.get("apify_raw_items", [])
        exa_records = cache_payload.get("exa_records", [])
        reference_utc = parse_iso_to_utc(cache_payload.get("scraped_at_utc"))
        print(
            f"[Cache] Loaded {len(apify_raw_items)} Apify items + {len(exa_records)} Exa records "
            f"(ref={reference_utc.isoformat() if reference_utc else 'now'}, lookback_days={lookback_days}, 0 credits)"
        )

    normalized = normalize_apify_items(apify_raw_items) + exa_records
    _, summary = validate_and_save(normalized, lookback_days=lookback_days, reference_utc=reference_utc)
    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== INGESTION SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description="HK/KR Sentiment Ingestion Pipeline")
    parser.add_argument("--live", action="store_true", help="Call Apify, Exa, and yfinance live")
    parser.add_argument("--limit", type=int, default=None, help="Limit tickers per market")
    parser.add_argument("--kr-pages", type=int, default=NAVER_MAX_PAGES, help="Max Naver holder pages per KR ticker")
    parser.add_argument("--lookback-days", type=int, default=LOOKBACK_DAYS, help="Lookback window in days (e.g., 10 or 20)")
    parser.add_argument("--skip-apify", action="store_true")
    parser.add_argument("--skip-exa", action="store_true")
    parser.add_argument("--skip-prices", action="store_true")
    args = parser.parse_args()
    run_ingestion(
        live=args.live,
        limit=args.limit,
        kr_pages=args.kr_pages,
        lookback_days=args.lookback_days,
        skip_apify=args.skip_apify,
        skip_exa=args.skip_exa,
        skip_prices=args.skip_prices,
    )


if __name__ == "__main__":
    main()
