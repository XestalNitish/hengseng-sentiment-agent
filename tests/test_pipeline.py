import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.analytics import compute_pivot_levels
from src.features import align_posts_to_bars, compute_eval_start
from src.model import (
    build_purged_train_slice,
    compute_predicted_price,
    compute_price_closeness,
)
from src.validator import (
    clean_exa_body,
    clean_exa_title,
    parse_hkt_to_utc,
    parse_naver_kst_to_utc,
    validate_and_save,
)


class TestTimestampsAndExaCleaning(unittest.TestCase):
    def test_kst_to_utc_conversion(self):
        dt = parse_naver_kst_to_utc("2026-12-18T15:30:00")
        self.assertIsNotNone(dt)
        self.assertEqual(dt.tzinfo, timezone.utc)
        self.assertEqual((dt.year, dt.month, dt.day, dt.hour, dt.minute), (2026, 12, 18, 6, 30))

        dt_aware = parse_naver_kst_to_utc("2026-12-18T15:30:00+09:00")
        self.assertEqual(dt_aware, dt)

    def test_hkt_to_utc_conversion(self):
        dt_ymd = parse_hkt_to_utc("2026/12/18 16:00")
        self.assertEqual((dt_ymd.year, dt_ymd.month, dt_ymd.day, dt_ymd.hour, dt_ymd.minute), (2026, 12, 18, 8, 0))

        dt_dmy = parse_hkt_to_utc("18/12/2026 09:30")
        self.assertEqual((dt_dmy.year, dt_dmy.month, dt_dmy.day, dt_dmy.hour, dt_dmy.minute), (2026, 12, 18, 1, 30))

        dt_date = parse_hkt_to_utc("2026-12-18")
        self.assertEqual((dt_date.year, dt_date.month, dt_date.day, dt_date.hour), (2026, 12, 17, 16))

    def test_exa_title_and_body_cleanup(self):
        t1 = clean_exa_title('GMT EIGHT - Latest - CICC: Cuts Tencent target to HK$470')
        self.assertEqual(t1, "CICC: Cuts Tencent target to HK$470")

        raw_body = (
            "GMT EIGHT - Latest -. GMT EIGHT - Latest - \n\n# Lates News\n\n19/12/2026\n\n"
            "Morgan Stanley said China's e-commerce industry is losing growth momentum."
        )
        t2 = clean_exa_title("GMT EIGHT - Latest -", raw_body)
        self.assertTrue(t2.startswith("Morgan Stanley said China's e-commerce"))
        b2 = clean_exa_body(raw_body)
        self.assertNotIn("GMT EIGHT", b2)
        self.assertNotIn("# Lates News", b2)


class TestCausalAlignmentAndDynamicWindow(unittest.TestCase):
    def test_date_only_exa_shift_and_no_lookahead(self):
        bars = pd.DataFrame({
            "ticker": ["0700.HK"] * 3,
            "timestamp_utc": pd.to_datetime([
                "2026-12-15 01:30:00+00:00",
                "2026-12-16 01:30:00+00:00",
                "2026-12-17 01:30:00+00:00",
            ], utc=True),
        })
        posts = pd.DataFrame([
            # Midnight Exa -> shifted +24h -> must align to 2026-12-16 01:30, NOT 2026-12-15 01:30
            {"source": "exa", "ticker": "0700.HK", "post_id": "e1", "published_utc": "2026-12-15T00:00:00+00:00"},
            # Timestamped Exa -> NOT shifted -> aligns to next bar strictly >= 01:31 (2026-12-16 01:30)
            {"source": "exa", "ticker": "0700.HK", "post_id": "e2", "published_utc": "2026-12-15T01:31:00+00:00"},
            # Midnight Naver -> NOT shifted -> aligns to 2026-12-15 01:30
            {"source": "naver", "ticker": "0700.HK", "post_id": "n1", "published_utc": "2026-12-15T00:00:00+00:00"},
            # Post-close -> isolated to after_hours
            {"source": "aastocks_en", "ticker": "0700.HK", "post_id": "a1", "published_utc": "2026-12-18T10:00:00+00:00"},
        ])
        in_bt, ah = align_posts_to_bars(posts, bars)
        self.assertEqual(len(in_bt), 3)
        self.assertEqual(len(ah), 1)
        self.assertEqual(ah.iloc[0]["post_id"], "a1")

        by_id = in_bt.set_index("post_id")
        self.assertTrue(bool(by_id.loc["e1", "is_date_only_exa"]))
        self.assertEqual(by_id.loc["e1", "timestamp_utc"], pd.Timestamp("2026-12-16 01:30:00+00:00"))
        self.assertFalse(bool(by_id.loc["e2", "is_date_only_exa"]))
        self.assertEqual(by_id.loc["e2", "timestamp_utc"], pd.Timestamp("2026-12-16 01:30:00+00:00"))
        self.assertFalse(bool(by_id.loc["n1", "is_date_only_exa"]))
        self.assertEqual(by_id.loc["n1", "timestamp_utc"], pd.Timestamp("2026-12-15 01:30:00+00:00"))

        # Strict causal invariant: aligned bar timestamp >= effective_ts
        self.assertTrue((in_bt["timestamp_utc"] >= in_bt["effective_ts"]).all())

    def test_dynamic_eval_start(self):
        panel_full = pd.DataFrame({
            "timestamp_utc": pd.to_datetime(["2026-12-01 01:00:00+00:00", "2026-12-18 07:30:00+00:00"], utc=True)
        })
        posts = pd.DataFrame({
            "published_utc": ["2026-12-08T23:00:00+00:00", "2026-12-18T12:00:00+00:00"]
        })
        start = compute_eval_start(panel_full, posts=posts, lookback_days=10)
        self.assertEqual(start, pd.Timestamp("2026-12-09 00:00:00+00:00"))


class TestValidationDedupSpamAndSchema(unittest.TestCase):
    def test_dedup_spam_alerts_and_schema_columns(self):
        ref = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)
        raw = [
            # AAStocks EN + duplicate TC (TC dropped) + unique TC (kept)
            {"source": "aastocks_en", "market": "HK", "ticker": "0700.HK", "post_id": "NOW.100", "title": "Tencent beats estimates", "text": "Strong quarter", "published_utc": "2026-12-17T08:00:00+00:00", "likes": 10, "dislikes": 2},
            {"source": "aastocks_tc", "market": "HK", "ticker": "0700.HK", "post_id": "NOW.100", "title": "騰訊業績超預期", "text": "強勁表現", "published_utc": "2026-12-17T08:00:00+00:00"},
            {"source": "aastocks_tc", "market": "HK", "ticker": "0700.HK", "post_id": "NOW.200", "title": "騰訊回購股份", "text": "公司公告", "published_utc": "2026-12-17T09:00:00+00:00"},
            # Naver automated price alert (flagged spam)
            {"source": "naver_news", "market": "KR", "ticker": "005930.KS", "post_id": "N1", "title": "5% 이상 상승했어요", "text": "자동 알림", "published_utc": "2026-12-17T05:00:00+00:00"},
            # Religious / bot spam (flagged spam)
            {"source": "naver", "market": "KR", "ticker": "005930.KS", "post_id": "N2", "title": "하나님 말씀", "text": "성경 공부", "published_utc": "2026-12-17T05:00:00+00:00"},
            # Copy-paste flood duplicate body (2nd flagged)
            {"source": "naver", "market": "KR", "ticker": "005930.KS", "post_id": "N3", "title": "삼성전자 실적 기대감 상승중", "text": "반도체 업황 회복 전망", "published_utc": "2026-12-17T06:00:00+00:00"},
            {"source": "naver", "market": "KR", "ticker": "005930.KS", "post_id": "N4", "title": "삼성전자 실적 기대감 상승중", "text": "반도체 업황 회복 전망", "published_utc": "2026-12-17T06:05:00+00:00"},
            # Exa cashtag match
            {"source": "exa", "market": "HK", "ticker": "0700.HK", "post_id": "E1", "title": "GMT EIGHT - Latest - Buy $0700.HK on AI growth", "text": "GMT EIGHT - Latest - Analyst notes upside.", "published_utc": "2026-12-17T10:00:00+00:00"},
        ]
        with tempfile.TemporaryDirectory() as td:
            validated, summary = validate_and_save(raw, lookback_days=10, reference_utc=ref, out_dir=Path(td))
            self.assertEqual(summary["counts"]["dropped_aastocks_lang_dup"], 1)
            self.assertEqual(summary["counts"]["flagged_spam_or_noise"], 3)
            self.assertEqual(summary["counts"]["flagged_duplicate_text"], 1)
            self.assertEqual(summary["counts"]["exa_titles_cleaned"], 1)

            csv_df = pd.read_csv(Path(td) / "model_posts.csv")
            for col in ("reposts", "author_followers", "match_type"):
                self.assertIn(col, csv_df.columns)
            exa_row = csv_df[csv_df["post_id"] == "E1"].iloc[0]
            self.assertEqual(exa_row["match_type"], "cashtag")
            self.assertEqual(exa_row["title"], "Buy $0700.HK on AI growth")
            self.assertEqual(int(exa_row["reposts"]), 0)
            self.assertTrue(pd.isna(exa_row["author_followers"]))


class TestSupportResistanceOrdering(unittest.TestCase):
    def test_classic_pivot_ordering(self):
        cases = [
            (400.0, 380.0, 392.0),
            (180000.0, 175000.0, 175000.0),
            (100.0, 100.0, 100.0),  # Flat session edge case
            (55.5, 48.2, 55.5),
        ]
        for high, low, close in cases:
            piv = compute_pivot_levels(high, low, close)
            self.assertLessEqual(piv["s2"], piv["s1"] + 1e-9)
            self.assertLessEqual(piv["s1"], piv["pivot"] + 1e-9)
            self.assertLessEqual(piv["pivot"], piv["r1"] + 1e-9)
            self.assertLessEqual(piv["r1"], piv["r2"] + 1e-9)
            self.assertTrue(all(np.isfinite(v) for v in piv.values()))


class TestPricePredictionAndPurgedCV(unittest.TestCase):
    def test_predicted_price_and_closeness_arithmetic(self):
        close = np.array([100.0, 200.0])
        pred_ret = np.array([0.02, -0.05])
        pred_price = compute_predicted_price(close, pred_ret)
        np.testing.assert_allclose(pred_price, [102.0, 190.0])

        actual_price = np.array([100.0, 200.0])
        mape, closeness = compute_price_closeness(actual_price, pred_price)
        self.assertAlmostEqual(mape, 3.5, places=6)
        self.assertAlmostEqual(closeness, 96.5, places=6)

        # Naive persistence (0% return) yields 100% closeness if flat
        n_mape, n_close = compute_price_closeness(actual_price, close)
        self.assertAlmostEqual(n_mape, 0.0, places=6)
        self.assertAlmostEqual(n_close, 100.0, places=6)

    def test_purged_train_slice_drops_overlapping_windows(self):
        work = pd.DataFrame({
            "trade_date": ["2026-12-10", "2026-12-10", "2026-12-11"],
            "timestamp_utc": pd.to_datetime([
                "2026-12-10 01:00:00+00:00",
                "2026-12-10 06:00:00+00:00",
                "2026-12-11 01:00:00+00:00",
            ], utc=True),
            "target_end_6h": pd.to_datetime([
                "2026-12-10 07:00:00+00:00",  # Ends BEFORE test_start -> KEPT
                "2026-12-11 02:00:00+00:00",  # Overlaps test_start -> PURGED
                "2026-12-11 07:00:00+00:00",
            ], utc=True),
        })
        test_start = pd.Timestamp("2026-12-11 01:00:00+00:00")
        tr = build_purged_train_slice(work, ["2026-12-10"], test_start, "target_end_6h")
        self.assertEqual(len(tr), 1)
        self.assertEqual(tr.iloc[0]["timestamp_utc"], pd.Timestamp("2026-12-10 01:00:00+00:00"))


if __name__ == "__main__":
    unittest.main()
