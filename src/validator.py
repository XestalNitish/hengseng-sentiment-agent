import hashlib
import html
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal, Optional

import pandas as pd
from pydantic import BaseModel, Field

from src.config import DATA_DIR, LOOKBACK_DAYS, TICKER_META

KST = timezone(timedelta(hours=9))  
HKT = timezone(timedelta(hours=8))  
UTC = timezone.utc

HTML_TAG_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"\s+")
COMPACT_NUM_RE = re.compile(r"^([0-9]+(?:\.[0-9]+)?)\s*([KMB]?)$", re.IGNORECASE)
AUTO_PRICE_ALERT_RE = re.compile(r"^\s*\d+%\s*이상\s*(상승|하락)했어요", re.IGNORECASE)
YMD_DT_RE = re.compile(r"(\d{4})[-/](\d{2})[-/](\d{2})(?:\s+(\d{2}):(\d{2}))?")
DMY_DT_RE = re.compile(r"(\d{2})/(\d{2})/(\d{4})(?:\s+(\d{2}):(\d{2}))?")

EXA_PREFIX_RE = re.compile(
    r"^(?:\s*GMT\s*(?:EIGHT|8)\s*[-–—:|]\s*(?:Latest|Flash|Breaking)?\s*[-–—:|]?\s*\.?\s*)+",
    re.IGNORECASE,
)
EXA_BOILERPLATE_RE = re.compile(
    r"(?:#\s*Lates(?:t)?\s+News\s*)+(?:\d{2}/\d{2}/\d{4}\s*)?",
    re.IGNORECASE,
)
EXA_LEADING_DATE_RE = re.compile(r"^\s*\d{2}/\d{2}/\d{4}\s+")
EXA_TRAILING_JUNK_RE = re.compile(
    r"\s*[-–—|]\s*Free Real Time Stock Quote.*$",
    re.IGNORECASE,
)

SPAM_PATTERNS = re.compile(
    r"(그리스도|하나님|ㅎㅏ나님|성경|예수님|십자가|구주|"
    r"무료\s*추천|리딩방|텔레그램\s*입장|카톡\s*문의|수익\s*보장|"
    r"가입\s*링크|오픈채팅)",
    re.IGNORECASE,
)

VALID_SOURCES = {
    "naver", "naver_hot", "naver_news", "daum_news",
    "aastocks_en", "aastocks_tc", "etnet",
    "lihkg", "telegram", "exa",
}

MatchType = Literal["ticker", "cashtag", "keyword", "direct_board"]


class SocialPost(BaseModel):
    source: Literal[
        "naver", "naver_hot", "naver_news", "daum_news",
        "aastocks_en", "aastocks_tc", "etnet",
        "lihkg", "telegram", "exa",
    ]
    market: Literal["HK", "KR"]
    ticker: str
    post_id: str
    title: str = ""
    text: str = ""
    url: Optional[str] = None
    author: Optional[str] = None
    published_utc: Optional[datetime] = None
    last_activity_utc: Optional[datetime] = None
    likes: int = 0                   
    dislikes: int = 0                
    reposts: int = 0                
    comments: int = 0
    views: int = 0
    author_followers: Optional[int] = None  
    match_type: MatchType = "direct_board"
    is_holder_verified: Optional[bool] = None
    is_cleanbot_passed: Optional[bool] = None
    is_spam_or_noise: bool = False
    spam_reason: Optional[str] = None
    in_lookback_window: bool = True
    raw_meta: dict = Field(default_factory=dict)


def clean_text(value: Optional[str]) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    txt = html.unescape(str(value))
    txt = txt.replace("<br>", " ").replace("<br/>", " ").replace("<br />", " ")
    txt = HTML_TAG_RE.sub(" ", txt)
    return WS_RE.sub(" ", txt).strip()


def clean_exa_body(value: Optional[str]) -> str:
    txt = clean_text(value)
    if not txt:
        return ""
    txt = EXA_PREFIX_RE.sub("", txt).strip()
    txt = EXA_BOILERPLATE_RE.sub(" ", txt).strip()
    txt = EXA_PREFIX_RE.sub("", txt).strip()
    txt = EXA_LEADING_DATE_RE.sub("", txt).strip()
    txt = WS_RE.sub(" ", txt).strip(" .-|")
    return txt


def clean_exa_title(title: Optional[str], body: Optional[str] = "") -> str:
    t = clean_text(title)
    t = EXA_PREFIX_RE.sub("", t).strip()
    t = EXA_BOILERPLATE_RE.sub(" ", t).strip()
    t = EXA_LEADING_DATE_RE.sub("", t).strip()
    t = EXA_TRAILING_JUNK_RE.sub("", t).strip()
    t = WS_RE.sub(" ", t).strip(" -–—|:")
    if len(t) >= 4:
        return t
    cleaned_body = clean_exa_body(body)
    if cleaned_body:
        first_sent = re.split(r"(?<=[.!?。！？])\s+", cleaned_body, maxsplit=1)[0].strip()
        candidate = first_sent if 8 <= len(first_sent) <= 130 else cleaned_body[:120].rsplit(" ", 1)[0]
        return candidate.strip(" -–—|:")
    return ""


def infer_match_type(
    source: str,
    ticker: str,
    title: str,
    text: str,
    explicit: Optional[str] = None,
) -> MatchType:
    if explicit in ("ticker", "cashtag", "keyword", "direct_board"):
        return explicit 
    if source in ("naver", "naver_hot", "naver_news", "aastocks_en", "aastocks_tc", "etnet"):
        return "direct_board"
    combined = f"{title} {text}"
    meta = TICKER_META.get(ticker, {})
    for ct in meta.get("cashtags", []):
        if ct.lower() in combined.lower():
            return "cashtag"
    code = meta.get("code", "")
    code5 = code.zfill(5) if code.isdigit() and ticker.endswith(".HK") else code
    if ticker.lower() in combined.lower():
        return "ticker"
    if code and re.search(rf"(?<!\d)(?:{re.escape(code)}|{re.escape(code5)})(?!\d)", combined):
        return "ticker"
    return "keyword"


def parse_naver_kst_to_utc(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    s = str(value).strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=KST)
    return dt.astimezone(UTC)


def parse_hkt_to_utc(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    s = str(value).strip()
    m = YMD_DT_RE.search(s)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        hh = int(m.group(4)) if m.group(4) else 0
        mm = int(m.group(5)) if m.group(5) else 0
        try:
            return datetime(y, mo, d, hh, mm, tzinfo=HKT).astimezone(UTC)
        except ValueError:
            return None
    m = DMY_DT_RE.search(s)
    if m:
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        hh = int(m.group(4)) if m.group(4) else 0
        mm = int(m.group(5)) if m.group(5) else 0
        try:
            return datetime(y, mo, d, hh, mm, tzinfo=HKT).astimezone(UTC)
        except ValueError:
            return None
    return parse_iso_to_utc(s)


def parse_iso_to_utc(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    s = str(value).strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def parse_unix_to_utc(value) -> Optional[datetime]:
    if value is None or value == "":
        return None
    try:
        return datetime.fromtimestamp(int(float(value)), tz=UTC)
    except (ValueError, TypeError, OSError):
        return None


def parse_compact_int(value) -> int:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return 0
    if isinstance(value, (int, float)):
        return max(0, int(value))
    s = str(value).strip().replace(",", "")
    if not s:
        return 0
    m = COMPACT_NUM_RE.match(s)
    if not m:
        digits = re.sub(r"[^\d]", "", s)
        return int(digits) if digits else 0
    num = float(m.group(1))
    mult = {"": 1, "K": 1_000, "M": 1_000_000, "B": 1_000_000_000}[m.group(2).upper()]
    return int(num * mult)


def _check_spam(
    source: str,
    title: str,
    text: str,
    is_cleanbot_passed: Optional[bool],
) -> tuple[bool, Optional[str]]:
    if source == "naver_news" and not text and "새로운 리서치가 있어요" in title:
        return True, "empty_news_alert"
    combined = f"{title} {text}".strip()
    if source == "naver_news" and AUTO_PRICE_ALERT_RE.search(title):
        return True, "auto_price_alert"
    if len(combined) < 2:
        return True, "too_short"
    if is_cleanbot_passed is False:
        return True, "naver_cleanbot"
    if SPAM_PATTERNS.search(combined):
        return True, "spam_or_offtopic_keyword"
    return False, None


def validate_and_save(
    raw_posts: list[dict],
    lookback_days: int = LOOKBACK_DAYS,
    reference_utc: Optional[datetime] = None,
    out_dir: Path = DATA_DIR,
) -> tuple[list[SocialPost], dict]:
    now_utc = reference_utc or datetime.now(UTC)
    cutoff_utc = now_utc - timedelta(days=lookback_days)

    dedup_key_seen: set[tuple[str, str, str]] = set()
    content_hash_seen: set[tuple[str, str]] = set()
    validated: list[SocialPost] = []
    stats = Counter()
    aastocks_en_ids = {
        (str(r.get("ticker", "")).strip(), str(r.get("post_id", "")).strip())
        for r in raw_posts
        if r.get("source") == "aastocks_en"
    }

    for rec in raw_posts:
        stats["raw_total"] += 1
        post_id = str(rec.get("post_id", "")).strip()
        source = rec.get("source")
        market = rec.get("market")
        ticker = str(rec.get("ticker", "")).strip()

        if source == "exa":
            raw_title = rec.get("title")
            raw_text = rec.get("text")
            title = clean_exa_title(raw_title, raw_text)
            text = clean_exa_body(raw_text)
            if title and raw_title and title != clean_text(raw_title):
                stats["exa_titles_cleaned"] += 1
        else:
            title = clean_text(rec.get("title"))
            text = clean_text(rec.get("text"))

        if not post_id or source not in VALID_SOURCES:
            stats["dropped_invalid_id_or_source"] += 1
            continue

        dkey = (source, ticker, post_id)
        if dkey in dedup_key_seen:
            stats["dropped_duplicate_id"] += 1
            continue
        dedup_key_seen.add(dkey)

        if source == "aastocks_tc" and (ticker, post_id) in aastocks_en_ids:
            stats["dropped_aastocks_lang_dup"] += 1
            continue

        is_cleanbot = rec.get("is_cleanbot_passed")
        is_spam, spam_reason = _check_spam(source, title, text, is_cleanbot)

        norm_body = f"{title} {text}".strip().lower()
        chash = hashlib.md5(norm_body.encode("utf-8", errors="ignore")).hexdigest()
        if not is_spam and len(norm_body) >= 8:
            if (ticker, chash) in content_hash_seen:
                is_spam = True
                spam_reason = "duplicate_text_flood"
                stats["flagged_duplicate_text"] += 1
            else:
                content_hash_seen.add((ticker, chash))

        pub = rec.get("published_utc")
        if isinstance(pub, str):
            pub = parse_iso_to_utc(pub)
        last_act = rec.get("last_activity_utc")
        if isinstance(last_act, str):
            last_act = parse_iso_to_utc(last_act)

        anchor_ts = pub or last_act
        in_window = True if anchor_ts is None else (
            (pub is not None and pub >= cutoff_utc)
            or (last_act is not None and last_act >= cutoff_utc)
        )

        if is_spam:
            stats["flagged_spam_or_noise"] += 1
        if not in_window:
            stats["outside_lookback"] += 1

        raw_followers = rec.get("author_followers")
        author_followers = None if raw_followers is None or raw_followers == "" else parse_compact_int(raw_followers)
        match_type = infer_match_type(source, ticker, title, text, rec.get("match_type"))

        try:
            post = SocialPost(
                source=source,
                market=market,
                ticker=ticker,
                post_id=post_id,
                title=title,
                text=text,
                url=rec.get("url"),
                author=clean_text(rec.get("author")) or None,
                published_utc=pub,
                last_activity_utc=last_act,
                likes=parse_compact_int(rec.get("likes")),
                dislikes=parse_compact_int(rec.get("dislikes")),
                reposts=parse_compact_int(rec.get("reposts")),
                comments=parse_compact_int(rec.get("comments")),
                views=parse_compact_int(rec.get("views")),
                author_followers=author_followers,
                match_type=match_type,
                is_holder_verified=rec.get("is_holder_verified"),
                is_cleanbot_passed=is_cleanbot,
                is_spam_or_noise=is_spam,
                spam_reason=spam_reason,
                in_lookback_window=in_window,
                raw_meta=rec.get("raw_meta") or {},
            )
            validated.append(post)
            stats["validated_total"] += 1
        except Exception:
            stats["dropped_pydantic_error"] += 1

    out_dir.mkdir(exist_ok=True)
    jsonl_path = out_dir / "validated_posts.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for p in validated:
            f.write(p.model_dump_json() + "\n")

    model_rows = [
        {
            "source": p.source,
            "market": p.market,
            "ticker": p.ticker,
            "post_id": p.post_id,
            "published_utc": p.published_utc.isoformat() if p.published_utc else "",
            "last_activity_utc": p.last_activity_utc.isoformat() if p.last_activity_utc else "",
            "title": p.title,
            "text": p.text,
            "likes": p.likes,
            "dislikes": p.dislikes,
            "reposts": p.reposts,
            "recommend": parse_compact_int((p.raw_meta or {}).get("recommend", 0)),
            "comments": p.comments,
            "views": p.views,
            "author_followers": p.author_followers if p.author_followers is not None else "",
            "match_type": p.match_type,
            "is_holder_verified": p.is_holder_verified,
            "url": p.url or "",
        }
        for p in validated
        if not p.is_spam_or_noise
        and p.in_lookback_window
        and not p.ticker.endswith("_MARKET")
    ]
    model_csv_path = out_dir / "model_posts.csv"
    pd.DataFrame(model_rows).to_csv(model_csv_path, index=False, encoding="utf-8-sig")

    by_ticker: dict[str, dict] = defaultdict(lambda: {"total": 0, "clean_in_window": 0, "sources": Counter()})
    for p in validated:
        slot = by_ticker[p.ticker]
        slot["total"] += 1
        if not p.is_spam_or_noise and p.in_lookback_window:
            slot["clean_in_window"] += 1
            slot["sources"][p.source] += 1

    summary = {
        "reference_utc": now_utc.isoformat(),
        "cutoff_utc": cutoff_utc.isoformat(),
        "lookback_days": lookback_days,
        "counts": dict(stats),
        "model_csv_rows": len(model_rows),
        "by_ticker": {
            k: {
                "total": v["total"],
                "clean_in_window": v["clean_in_window"],
                "sources": dict(v["sources"]),
            }
            for k, v in sorted(by_ticker.items())
        },
        "files": {
            "validated_jsonl": str(jsonl_path),
            "model_csv": str(model_csv_path),
        },
    }
    return validated, summary
