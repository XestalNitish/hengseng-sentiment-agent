import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(override=True)

APIFY_TOKEN = os.getenv("APIFY_TOKEN", "")
EXA_API_KEY = os.getenv("EXA_API_KEY", "")
APIFY_ACTOR_ID = os.getenv("APIFY_ACTOR_ID", "apify/cheerio-scraper")
LOOKBACK_DAYS = int(os.getenv("LOOKBACK_DAYS", "10"))

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
REPORTS_DIR = Path("reports")
REPORTS_DIR.mkdir(exist_ok=True)
FIG_DIR = REPORTS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

NAVER_MAX_PAGES = int(os.getenv("NAVER_MAX_PAGES", "3"))        
NAVER_HOLDER_ONLY = os.getenv("NAVER_HOLDER_ONLY", "true").lower() == "true"
NAVER_NEWS_SIZE = int(os.getenv("NAVER_NEWS_SIZE", "30"))
DAUM_NEWS_SIZE = int(os.getenv("DAUM_NEWS_SIZE", "15"))          
EXA_NUM_RESULTS = int(os.getenv("EXA_NUM_RESULTS", "8"))
AASTOCKS_EN_PAGES = int(os.getenv("AASTOCKS_EN_PAGES", "1"))    
AASTOCKS_TC_PAGES = int(os.getenv("AASTOCKS_TC_PAGES", "1"))     
INCLUDE_ETNET = os.getenv("INCLUDE_ETNET", "false").lower() == "true" 


TELEGRAM_CHANNELS = {
    "HK": [],
    "KR": [],
}

TICKERS = {
    "HK": [
        {
            "ticker": "0700.HK",
            "code": "0700",
            "name": "Tencent",
            "local": "騰訊",
            "currency": "HKD",
            "cashtags": ["$0700.HK", "$0700", "$700.HK", "$TCEHY"],
            "keywords": ["Tencent", "Tencent Holdings", "騰訊", "腾讯", "WeChat AI"],
            "aliases": ["0700", "700", "tencent", "騰訊", "腾讯"],
        },
        {
            "ticker": "9988.HK",
            "code": "9988",
            "name": "Alibaba",
            "local": "阿里巴巴",
            "currency": "HKD",
            "cashtags": ["$9988.HK", "$9988", "$BABA"],
            "keywords": ["Alibaba", "Alibaba-W", "BABA", "阿里巴巴", "阿里", "Alibaba Cloud"],
            "aliases": ["9988", "alibaba", "baba", "阿里巴巴", "阿里"],
        },
        {
            "ticker": "3690.HK",
            "code": "3690",
            "name": "Meituan",
            "local": "美團",
            "currency": "HKD",
            "cashtags": ["$3690.HK", "$3690", "$MPNGY"],
            "keywords": ["Meituan", "Meituan-W", "美團", "美团", "food delivery China"],
            "aliases": ["3690", "meituan", "美團", "美团"],
        },
        {
            "ticker": "1810.HK",
            "code": "1810",
            "name": "Xiaomi",
            "local": "小米",
            "currency": "HKD",
            "cashtags": ["$1810.HK", "$1810", "$XIACY"],
            "keywords": ["Xiaomi", "Xiaomi Group", "小米", "SU7 EV"],
            "aliases": ["1810", "xiaomi", "小米"],
        },
        {
            "ticker": "1211.HK",
            "code": "1211",
            "name": "BYD",
            "local": "比亞迪",
            "currency": "HKD",
            "cashtags": ["$1211.HK", "$1211", "$BYDDY"],
            "keywords": ["BYD", "BYD Company", "比亞迪", "比亚迪", "EV sales China"],
            "aliases": ["1211", "byd", "比亞迪", "比亚迪"],
        },
    ],
    "KR": [
        {
            "ticker": "005930.KS",
            "code": "005930",
            "name": "Samsung Electronics",
            "local": "삼성전자",
            "currency": "KRW",
            "cashtags": ["$005930.KS", "$005930", "$SMSN"],
            "keywords": ["Samsung Electronics", "삼성전자", "삼전", "HBM memory"],
            "aliases": ["005930", "samsung", "삼성전자", "삼전"],
        },
        {
            "ticker": "000660.KS",
            "code": "000660",
            "name": "SK Hynix",
            "local": "SK하이닉스",
            "currency": "KRW",
            "cashtags": ["$000660.KS", "$000660"],
            "keywords": ["SK Hynix", "Hynix", "SK하이닉스", "하이닉스", "HBM4"],
            "aliases": ["000660", "sk hynix", "hynix", "sk하이닉스", "하이닉스"],
        },
        {
            "ticker": "035420.KS",
            "code": "035420",
            "name": "NAVER",
            "local": "네이버",
            "currency": "KRW",
            "cashtags": ["$035420.KS", "$035420"],
            "keywords": ["NAVER Corp", "NAVER stock", "네이버", "HyperCLOVA"],
            "aliases": ["035420", "naver", "네이버"],
        },
        {
            "ticker": "035720.KS",
            "code": "035720",
            "name": "Kakao",
            "local": "카카오",
            "currency": "KRW",
            "cashtags": ["$035720.KS", "$035720"],
            "keywords": ["Kakao Corp", "Kakao stock", "카카오", "KakaoTalk"],
            "aliases": ["035720", "kakao", "카카오"],
        },
        {
            "ticker": "005380.KS",
            "code": "005380",
            "name": "Hyundai Motor",
            "local": "현대차",
            "currency": "KRW",
            "cashtags": ["$005380.KS", "$005380", "$HYMTF"],
            "keywords": ["Hyundai Motor", "현대차", "현대자동차", "EV sales"],
            "aliases": ["005380", "hyundai", "현대차", "현대자동차"],
        },
    ],
}

TICKER_META = {
    item["ticker"]: {**item, "market": market}
    for market, items in TICKERS.items()
    for item in items
}
