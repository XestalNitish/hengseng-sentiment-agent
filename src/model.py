import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import ElasticNet, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import DATA_DIR, FIG_DIR, REPORTS_DIR, TICKER_META

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PANEL_CSV = DATA_DIR / "panel_features.csv"
SENTIMENT_CSV = DATA_DIR / "sentiment_posts.csv"
AFTER_HOURS_CSV = DATA_DIR / "after_hours_snapshot.csv"
FORECAST_CSV = DATA_DIR / "next_bar_forecast.csv"

TICKER_LABELS = {
    t: f"{t} ({m['name'].replace(' Electronics', '').replace(' Motor', '')})"
    for t, m in TICKER_META.items()
}

PRICE_FEATS = [
    "ret_1h", "ret_3h", "ret_6h", "volatility_6h",
    "vol_z_12h", "rsi_14", "hl_spread", "market_is_hk",
]
TEXT_SENT_FEATS = [
    "text_sent_3b", "text_sent_6b", "text_sent_18b", "text_sent_mom",
    "neg_ratio_6b", "pos_ratio_6b", "log_post_vol_6b", "has_sent_6b",
]
FULL_SENT_FEATS = [
    "final_sent_3b", "final_sent_6b", "final_sent_18b", "final_sent_mom",
    "crowd_sent_6b", "news_sent_6b", "retail_sent_6b",
    "neg_ratio_6b", "pos_ratio_6b", "log_post_vol_6b", "has_sent_6b",
]

FEATURE_SETS = {
    "price_only": PRICE_FEATS,
    "sent_only": FULL_SENT_FEATS + ["market_is_hk"],
    "price_plus_text": PRICE_FEATS + TEXT_SENT_FEATS,
    "price_plus_full": PRICE_FEATS + FULL_SENT_FEATS,
}


def safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 5 or np.std(x[mask]) == 0 or np.std(y[mask]) == 0:
        return np.nan
    val, _ = spearmanr(x[mask], y[mask])
    return float(val)


def compute_predicted_price(close: np.ndarray | pd.Series, pred_ret: np.ndarray | pd.Series) -> np.ndarray:
    """Convert predicted forward return into explicit n+h price level."""
    return np.asarray(close, dtype=float) * (1.0 + np.asarray(pred_ret, dtype=float))


def compute_price_closeness(actual_price: np.ndarray, pred_price: np.ndarray) -> tuple[float, float]:
    """Return (MAPE %, 100 - MAPE % closeness). Note: naive persistence also scores ~98-99%."""
    actual = np.asarray(actual_price, dtype=float)
    pred = np.asarray(pred_price, dtype=float)
    mask = np.isfinite(actual) & np.isfinite(pred) & (np.abs(actual) > 0)
    if not mask.any():
        return np.nan, np.nan
    mape = float(np.mean(np.abs((pred[mask] - actual[mask]) / actual[mask])) * 100.0)
    return mape, 100.0 - mape


def build_purged_train_slice(
    work: pd.DataFrame,
    train_dates: list[str],
    test_start: pd.Timestamp,
    end_col: str,
) -> pd.DataFrame:
    """Strictly drop training rows whose forward-return window overlaps test_start."""
    return work[work["trade_date"].isin(train_dates) & (work[end_col] < test_start)].copy()


def format_date_range(timestamps: pd.Series) -> str:
    ts = pd.to_datetime(timestamps, utc=True, errors="coerce").dropna()
    if ts.empty:
        return "N/A"
    start, end = ts.min(), ts.max()
    if start.year == end.year and start.month == end.month:
        return f"{start.strftime('%b')} {start.day}–{end.day}, {end.year}"
    if start.year == end.year:
        return f"{start.strftime('%b')} {start.day}–{end.strftime('%b')} {end.day}, {end.year}"
    return f"{start.strftime('%b %d, %Y')}–{end.strftime('%b %d, %Y')}"


def pick_timeline_tickers(panel: pd.DataFrame, n_per_market: int = 2) -> list[str]:
    """Select top active tickers per market dynamically by total post coverage."""
    chosen: list[str] = []
    if panel.empty:
        return chosen
    counts = panel.groupby(["market", "ticker"], as_index=False)["post_cnt"].sum()
    for mkt in ("KR", "HK"):
        sub = counts[counts["market"] == mkt].sort_values(["post_cnt", "ticker"], ascending=[False, True])
        chosen.extend(sub["ticker"].head(n_per_market).tolist())
    return chosen


def audit_collinearity(df: pd.DataFrame) -> dict:
    audit: dict[str, dict] = {}
    for scope_name, sub in [
        ("HK_ACTIVE", df[(df["market"] == "HK") & (df["has_sent_6b"] == 1)]),
        ("KR_ACTIVE", df[(df["market"] == "KR") & (df["has_sent_6b"] == 1)]),
    ]:
        if sub.empty:
            continue
        notes = []
        max_news_diff = float((sub["news_sent_6b"] - sub["final_sent_6b"]).abs().max())
        max_text_diff = float((sub["text_sent_6b"] - sub["final_sent_6b"]).abs().max())
        max_crowd_abs = float(sub["crowd_sent_6b"].abs().max())
        max_retail_abs = float(sub["retail_sent_6b"].abs().max())
        if max_news_diff < 1e-9:
            notes.append("news_sent_6b == final_sent_6b (collinear: all HK sources classified as news/portal)")
        if max_text_diff < 1e-9:
            notes.append("text_sent_6b == final_sent_6b (collinear: KR has no native directional crowd votes)")
        if max_crowd_abs < 1e-9:
            notes.append("crowd_sent_6b == 0.0 (constant: unavailable on current KR boards)")
        if max_retail_abs < 1e-9:
            notes.append("retail_sent_6b == 0.0 (constant: no HK retail forum bucket in cached run)")
        audit[scope_name] = {
            "n_bars": int(len(sub)),
            "max_abs_news_minus_final": round(max_news_diff, 6),
            "max_abs_text_minus_final": round(max_text_diff, 6),
            "max_abs_crowd": round(max_crowd_abs, 6),
            "max_abs_retail": round(max_retail_abs, 6),
            "notes": notes,
        }
    return audit


def compute_ic_table(df: pd.DataFrame, collinearity: dict) -> pd.DataFrame:
    cand_cols = [
        "text_sent_3b", "text_sent_6b", "final_sent_3b", "final_sent_6b",
        "crowd_sent_6b", "news_sent_6b", "retail_sent_6b",
        "neg_ratio_6b", "pos_ratio_6b", "log_post_vol_6b",
        "final_sent_mom", "ret_1h",
    ]
    rows = []
    for scope_name, sub in [
        ("ALL_ACTIVE", df[df["has_sent_6b"] == 1]),
        ("HK_ACTIVE", df[(df["market"] == "HK") & (df["has_sent_6b"] == 1)]),
        ("KR_ACTIVE", df[(df["market"] == "KR") & (df["has_sent_6b"] == 1)]),
    ]:
        info = collinearity.get(scope_name, {})
        for col in cand_cols:
            note = ""
            if scope_name in ("HK_ACTIVE", "KR_ACTIVE") and not sub.empty:
                if col == "crowd_sent_6b" and info.get("max_abs_crowd", 1.0) < 1e-9:
                    note = "constant_zero"
                elif col == "retail_sent_6b" and info.get("max_abs_retail", 1.0) < 1e-9:
                    note = "constant_zero"
                elif col == "news_sent_6b" and info.get("max_abs_news_minus_final", 1.0) < 1e-9:
                    note = "collinear_with_final_sent_6b"
                elif col == "text_sent_6b" and info.get("max_abs_text_minus_final", 1.0) < 1e-9:
                    note = "collinear_with_final_sent_6b"

            row = {"scope": scope_name, "feature": col, "n_bars": len(sub), "note": note}
            for h in (1, 3, 6):
                target = f"fwd_ret_{h}h"
                valid = sub[[col, target]].dropna()
                ic_val = safe_spearman(valid[col].values, valid[target].values)
                row[f"ic_{h}h"] = round(ic_val, 4) if np.isfinite(ic_val) else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def _inner_tune_linear(
    train_df: pd.DataFrame,
    feat_cols: list[str],
    y_reg_col: str,
    y_cls_col: str,
    end_col: str,
    family: str,
) -> tuple[float, float]:
    """Tune regularization ONLY inside purged chronological splits of train_df (zero test peeking)."""
    inner_dates = sorted(train_df["trade_date"].unique())
    if family == "elasticnet_logreg":
        reg_grid = [0.0005, 0.002, 0.005]
        cls_grid = [5.0, 20.0]
    else:
        reg_grid = [15.0, 50.0, 150.0, 400.0]
        cls_grid = [5.0, 15.0, 40.0]

    if len(inner_dates) < 3:
        return reg_grid[1] if len(reg_grid) > 1 else reg_grid[0], cls_grid[0]

    val_dates = inner_dates[-2:]
    best_reg_alpha, best_rmse = reg_grid[0], np.inf
    for alpha in reg_grid:
        errs = []
        for vd in val_dates:
            idx = inner_dates.index(vd)
            if idx < 1:
                continue
            v_df = train_df[train_df["trade_date"] == vd]
            t_df = build_purged_train_slice(train_df, inner_dates[:idx], v_df["timestamp_utc"].min(), end_col)
            if len(t_df) < 20 or len(v_df) < 3:
                continue
            X_t = t_df[feat_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
            y_t = t_df[y_reg_col].astype(float).values
            X_v = v_df[feat_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
            y_v = v_df[y_reg_col].astype(float).values
            model = ElasticNet(alpha=alpha, l1_ratio=0.3, max_iter=2000, random_state=42) if family == "elasticnet_logreg" else Ridge(alpha=alpha)
            pipe = Pipeline([("scaler", StandardScaler()), ("model", model)])
            pipe.fit(X_t, y_t)
            errs.extend((pipe.predict(X_v) - y_v) ** 2)
        if errs:
            rmse = float(np.sqrt(np.mean(errs)))
            if rmse < best_rmse:
                best_rmse, best_reg_alpha = rmse, alpha

    best_cls_alpha, best_ll = cls_grid[0], np.inf
    for alpha in cls_grid:
        losses = []
        for vd in val_dates:
            idx = inner_dates.index(vd)
            if idx < 1:
                continue
            v_df = train_df[train_df["trade_date"] == vd]
            t_df = build_purged_train_slice(train_df, inner_dates[:idx], v_df["timestamp_utc"].min(), end_col)
            if len(t_df) < 20 or len(v_df) < 3 or t_df[y_cls_col].nunique() < 2:
                continue
            X_t = t_df[feat_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
            y_t = t_df[y_cls_col].astype(int).values
            X_v = v_df[feat_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
            y_v = v_df[y_cls_col].astype(int).values
            if family == "elasticnet_logreg":
                clf = LogisticRegression(alpha=alpha, l1_ratio=0.3, solver="saga", max_iter=1500, random_state=42)
            else:
                clf = LogisticRegression(alpha=alpha, max_iter=1000)
            pipe = Pipeline([("scaler", StandardScaler()), ("model", clf)])
            pipe.fit(X_t, y_t)
            prob = np.clip(pipe.predict_proba(X_v)[:, 1], 1e-6, 1 - 1e-6)
            losses.append(float(log_loss(y_v, prob, labels=[0, 1])))
        if losses:
            ll = float(np.mean(losses))
            if ll < best_ll:
                best_ll, best_cls_alpha = ll, alpha

    return best_reg_alpha, best_cls_alpha


def _fit_family_models(
    train_df: pd.DataFrame,
    feat_cols: list[str],
    y_reg_col: str,
    y_cls_col: str,
    end_col: str,
    family: str,
) -> tuple[object, object, dict]:
    X_tr = train_df[feat_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y_tr_reg = train_df[y_reg_col].astype(float).values
    y_tr_cls = train_df[y_cls_col].astype(int).values
    info = {"family": family}

    if family in ("ridge_logreg", "excess_target_ridge"):
        reg_a, cls_a = _inner_tune_linear(train_df, feat_cols, y_reg_col, y_cls_col, end_col, "ridge_logreg")
        reg = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=reg_a))])
        clf = Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(alpha=cls_a, max_iter=1000))])
        info.update({"reg_alpha": reg_a, "cls_alpha": cls_a})
    elif family == "elasticnet_logreg":
        reg_a, cls_a = _inner_tune_linear(train_df, feat_cols, y_reg_col, y_cls_col, end_col, "elasticnet_logreg")
        reg = Pipeline([("scaler", StandardScaler()), ("model", ElasticNet(alpha=reg_a, l1_ratio=0.3, max_iter=2000, random_state=42))])
        clf = Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(alpha=cls_a, l1_ratio=0.3, solver="saga", max_iter=1500, random_state=42))])
        info.update({"reg_alpha": reg_a, "cls_alpha": cls_a})
    elif family == "hgb":
        reg = HistGradientBoostingRegressor(max_depth=2, min_samples_leaf=25, max_iter=50, learning_rate=0.05, l2_regularization=5.0, random_state=42)
        clf = HistGradientBoostingClassifier(max_depth=2, min_samples_leaf=25, max_iter=50, learning_rate=0.05, l2_regularization=5.0, random_state=42)
    elif family == "rf":
        reg = RandomForestRegressor(n_estimators=80, max_depth=3, min_samples_leaf=20, random_state=42, n_jobs=1)
        clf = RandomForestClassifier(n_estimators=80, max_depth=3, min_samples_leaf=20, random_state=42, n_jobs=1)
    else:
        raise ValueError(f"Unknown model family: {family}")

    reg.fit(X_tr, y_tr_reg)
    clf.fit(X_tr, y_tr_cls)
    return reg, clf, info


def _score_oos_block(sub: pd.DataFrame, horizon: int, is_excess_target: bool = False) -> dict:
    y_reg_col = f"fwd_ret_{horizon}h"
    y_cls_col = f"fwd_up_{horizon}h"
    y_r = sub[y_reg_col].astype(float).values
    p_r = sub["pred_ret"].astype(float).values
    y_c = sub[y_cls_col].astype(int).values
    p_c = sub["pred_up"].astype(int).values
    prob = np.clip(sub["pred_prob_up"].astype(float).values, 1e-6, 1 - 1e-6)

    close = sub["close"].astype(float).values
    actual_price = sub["actual_price"].astype(float).values
    pred_price = sub["pred_price"].astype(float).values
    naive_price = close

    auc = float(roc_auc_score(y_c, prob)) if len(np.unique(y_c)) > 1 else np.nan
    rmse = float(np.sqrt(mean_squared_error(y_r, p_r)))
    mae = float(mean_absolute_error(y_r, p_r))
    naive_rmse = float(np.sqrt(mean_squared_error(y_r, np.zeros_like(y_r))))
    naive_mae = float(mean_absolute_error(y_r, np.zeros_like(y_r)))

    price_mape_pct, price_closeness_pct = compute_price_closeness(actual_price, pred_price)
    naive_price_mape_pct, naive_price_closeness_pct = compute_price_closeness(actual_price, naive_price)

    price_err_pct = (pred_price - actual_price) / np.where(actual_price != 0, actual_price, np.nan)
    naive_err_pct = (naive_price - actual_price) / np.where(actual_price != 0, actual_price, np.nan)
    valid_p = np.isfinite(price_err_pct) & np.isfinite(naive_err_pct)
    price_mae_pct = float(np.mean(np.abs(price_err_pct[valid_p])) * 100.0) if valid_p.any() else np.nan
    price_rmse_pct = float(np.sqrt(np.mean(price_err_pct[valid_p] ** 2)) * 100.0) if valid_p.any() else np.nan
    naive_price_mae_pct = float(np.mean(np.abs(naive_err_pct[valid_p])) * 100.0) if valid_p.any() else np.nan
    naive_price_rmse_pct = float(np.sqrt(np.mean(naive_err_pct[valid_p] ** 2)) * 100.0) if valid_p.any() else np.nan

    hk_mask = (sub["market"] == "HK").values
    kr_mask = (sub["market"] == "KR").values
    mae_hkd = float(np.mean(np.abs(pred_price[hk_mask] - actual_price[hk_mask]))) if hk_mask.any() else None
    naive_mae_hkd = float(np.mean(np.abs(naive_price[hk_mask] - actual_price[hk_mask]))) if hk_mask.any() else None
    mae_krw = float(np.mean(np.abs(pred_price[kr_mask] - actual_price[kr_mask]))) if kr_mask.any() else None
    naive_mae_krw = float(np.mean(np.abs(naive_price[kr_mask] - actual_price[kr_mask]))) if kr_mask.any() else None

    ic = safe_spearman(p_r, y_r)
    hit_reg = float(np.mean(np.sign(p_r) == np.sign(y_r))) if np.any(p_r != 0) else float(np.mean(y_r == 0))
    maj_acc = float(max(y_c.mean(), 1.0 - y_c.mean()))
    ls_ret_bps = float(np.mean(np.where(p_r > 0, 1.0, np.where(p_r < 0, -1.0, 0.0)) * y_r) * 10_000)
    skill_vs_naive = float(1.0 - rmse / naive_rmse) if naive_rmse > 0 else 0.0

    block = {
        "n_oos": int(len(sub)),
        "rmse_pct": round(rmse * 100, 4),
        "mae_pct": round(mae * 100, 4),
        "naive_rmse_pct": round(naive_rmse * 100, 4),
        "naive_mae_pct": round(naive_mae * 100, 4),
        "rmse_vs_naive_pct": round((rmse - naive_rmse) * 100, 4),
        "mae_vs_naive_bps": round((mae - naive_mae) * 10_000, 2),
        "skill_vs_naive_rmse": round(skill_vs_naive, 4),
        "price_mae_pct": round(price_mae_pct, 4) if np.isfinite(price_mae_pct) else None,
        "price_rmse_pct": round(price_rmse_pct, 4) if np.isfinite(price_rmse_pct) else None,
        "price_mape_pct": round(price_mape_pct, 4) if np.isfinite(price_mape_pct) else None,
        "price_closeness_pct": round(price_closeness_pct, 4) if np.isfinite(price_closeness_pct) else None,
        "naive_price_mae_pct": round(naive_price_mae_pct, 4) if np.isfinite(naive_price_mae_pct) else None,
        "naive_price_rmse_pct": round(naive_price_rmse_pct, 4) if np.isfinite(naive_price_rmse_pct) else None,
        "naive_price_mape_pct": round(naive_price_mape_pct, 4) if np.isfinite(naive_price_mape_pct) else None,
        "naive_price_closeness_pct": round(naive_price_closeness_pct, 4) if np.isfinite(naive_price_closeness_pct) else None,
        "price_mae_hkd": round(mae_hkd, 3) if mae_hkd is not None else None,
        "naive_price_mae_hkd": round(naive_mae_hkd, 3) if naive_mae_hkd is not None else None,
        "price_mae_krw": round(mae_krw, 1) if mae_krw is not None else None,
        "naive_price_mae_krw": round(naive_mae_krw, 1) if naive_mae_krw is not None else None,
        "spearman_ic": round(ic, 4) if np.isfinite(ic) else None,
        "reg_hit_rate": round(hit_reg, 4),
        "cls_acc": round(float(accuracy_score(y_c, p_c)), 4),
        "cls_bal_acc": round(float(balanced_accuracy_score(y_c, p_c)), 4),
        "cls_f1": round(float(f1_score(y_c, p_c, zero_division=0)), 4),
        "cls_auc": round(auc, 4) if np.isfinite(auc) else None,
        "cls_logloss": round(float(log_loss(y_c, prob, labels=[0, 1])), 4),
        "majority_baseline_acc": round(maj_acc, 4),
        "mean_signed_ret_bps": round(ls_ret_bps, 2),
    }

    if is_excess_target and f"excess_ret_{horizon}h" in sub.columns:
        ex_y = sub[f"excess_ret_{horizon}h"].astype(float).values
        ex_c = (ex_y > 0).astype(int)
        ex_ic = safe_spearman(p_r, ex_y)
        ex_auc = float(roc_auc_score(ex_c, prob)) if len(np.unique(ex_c)) > 1 else np.nan
        block["excess_spearman_ic"] = round(ex_ic, 4) if np.isfinite(ex_ic) else None
        block["excess_cls_auc"] = round(ex_auc, 4) if np.isfinite(ex_auc) else None
    return block


def run_purged_walk_forward(
    df: pd.DataFrame,
    horizon: int,
    min_train_days: int = 3,
    family: str = "ridge_logreg",
    feature_sets: dict[str, list[str]] | None = None,
) -> tuple[dict, pd.DataFrame]:
    y_reg_col = f"fwd_ret_{horizon}h"
    y_cls_col = f"fwd_up_{horizon}h"
    end_col = f"target_end_{horizon}h"
    fsets = feature_sets or FEATURE_SETS

    work = df.dropna(subset=[y_reg_col, y_cls_col, end_col, "close"]).copy()
    work["timestamp_utc"] = pd.to_datetime(work["timestamp_utc"], utc=True)
    work[end_col] = pd.to_datetime(work[end_col], utc=True)
    bar_mean = work.groupby(["market", "timestamp_utc"])[y_reg_col].transform("mean")
    work[f"excess_ret_{horizon}h"] = work[y_reg_col] - bar_mean
    work[f"excess_up_{horizon}h"] = (work[f"excess_ret_{horizon}h"] > 0).astype(float)

    is_excess = family == "excess_target_ridge"
    fit_y_reg = f"excess_ret_{horizon}h" if is_excess else y_reg_col
    fit_y_cls = f"excess_up_{horizon}h" if is_excess else y_cls_col

    dates = sorted(work["trade_date"].unique())
    if len(dates) <= min_train_days:
        min_train_days = max(1, len(dates) - 2)

    all_preds = []
    results = {}

    for set_name, feat_cols in fsets.items():
        fold_frames = []
        tuned_notes = []
        for i in range(min_train_days, len(dates)):
            test_date = dates[i]
            test_df = work[work["trade_date"] == test_date].copy()
            train_df = build_purged_train_slice(work, dates[:i], test_df["timestamp_utc"].min(), end_col)
            if len(train_df) < 30 or len(test_df) < 5 or train_df[fit_y_cls].nunique() < 2:
                continue

            if family == "naive_persistence":
                pred_ret = np.zeros(len(test_df), dtype=float)
                pred_prob = np.full(len(test_df), float(train_df[y_cls_col].mean()), dtype=float)
                pred_up = np.full(len(test_df), int(train_df[y_cls_col].mean() >= 0.5), dtype=int)
            else:
                reg, clf, fit_info = _fit_family_models(train_df, feat_cols, fit_y_reg, fit_y_cls, end_col, family)
                tuned_notes.append(fit_info)
                X_te = test_df[feat_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
                pred_ret = reg.predict(X_te)
                pred_prob = clf.predict_proba(X_te)[:, 1]
                pred_up = (pred_prob >= 0.5).astype(int)

            out = test_df[[
                "timestamp_utc", "trade_date", "market", "ticker",
                "close", "has_sent_6b", y_reg_col, y_cls_col, f"excess_ret_{horizon}h",
            ]].copy()
            out["model_family"] = family
            out["model_set"] = set_name
            out["pred_ret"] = pred_ret
            out["pred_price"] = compute_predicted_price(out["close"], pred_ret)
            out["actual_price"] = compute_predicted_price(out["close"], out[y_reg_col])
            out["naive_price"] = out["close"].astype(float)
            out["price_abs_pct_err"] = np.abs(out["pred_price"] - out["actual_price"]) / out["actual_price"] * 100.0
            out["pred_prob_up"] = pred_prob
            out["pred_up"] = pred_up
            fold_frames.append(out)

        if not fold_frames:
            continue

        oos = pd.concat(fold_frames, ignore_index=True)
        all_preds.append(oos)

        results[set_name] = {
            "all_oos": _score_oos_block(oos, horizon, is_excess_target=is_excess),
            "active_sent_oos": _score_oos_block(oos[oos["has_sent_6b"] == 1], horizon, is_excess_target=is_excess)
            if (oos["has_sent_6b"] == 1).sum() >= 10
            else None,
            "inner_cv_tuned_last_fold": tuned_notes[-1] if tuned_notes else None,
        }

    pred_df = pd.concat(all_preds, ignore_index=True) if all_preds else pd.DataFrame()
    return results, pred_df


def build_next_bar_forecast(
    panel: pd.DataFrame,
    metrics_1h: dict,
    after_hours: pd.DataFrame,
) -> pd.DataFrame:
    train_df = panel.dropna(subset=["fwd_ret_1h", "fwd_up_1h", "target_end_1h", "close"]).copy()
    if train_df.empty:
        return pd.DataFrame()
    train_df["timestamp_utc"] = pd.to_datetime(train_df["timestamp_utc"], utc=True)
    train_df["target_end_1h"] = pd.to_datetime(train_df["target_end_1h"], utc=True)

    models: dict[str, tuple[object, object, dict]] = {}
    for ms in ("price_plus_full", "sent_only"):
        reg, clf, info = _fit_family_models(
            train_df, FEATURE_SETS[ms], "fwd_ret_1h", "fwd_up_1h", "target_end_1h", "ridge_logreg"
        )
        models[ms] = (reg, clf, info)

    oos_full = metrics_1h.get("price_plus_full", {}).get("all_oos", {}) or {}
    oos_rmse = float(oos_full.get("rmse_pct", 1.0)) / 100.0
    oos_auc = oos_full.get("cls_auc")
    oos_closeness = oos_full.get("price_closeness_pct")
    naive_closeness = oos_full.get("naive_price_closeness_pct")

    ah_map = {}
    if not after_hours.empty:
        for t, g in after_hours.groupby("ticker"):
            ah_map[t] = (int(len(g)), float(g["final_sentiment"].astype(float).mean()))

    rows = []
    for ticker, g in panel.sort_values("timestamp_utc").groupby("ticker"):
        last = g.iloc[-1]
        meta = TICKER_META.get(ticker, {})
        cur_close = float(last["close"])
        atr_pct = float(last["atr_pct"]) if "atr_pct" in last and pd.notna(last["atr_pct"]) else 0.0

        X_full = pd.DataFrame([last[FEATURE_SETS["price_plus_full"]].values], columns=FEATURE_SETS["price_plus_full"]).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        pred_ret = float(models["price_plus_full"][0].predict(X_full)[0])
        pred_prob_up = float(models["price_plus_full"][1].predict_proba(X_full)[0, 1])

        X_sent = pd.DataFrame([last[FEATURE_SETS["sent_only"]].values], columns=FEATURE_SETS["sent_only"]).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        pred_ret_sent = float(models["sent_only"][0].predict(X_sent)[0])

        pred_price = float(compute_predicted_price([cur_close], [pred_ret])[0])
        band_half = cur_close * oos_rmse
        decimals = 2 if meta.get("currency", "HKD") == "HKD" else 0
        ah_cnt, ah_sent = ah_map.get(ticker, (0, np.nan))

        rel_note = (
            f"EXPERIMENTAL (OOS 1h AUC={oos_auc:.3f} < 0.52; 1-MAPE={oos_closeness:.2f}% vs naive {naive_closeness:.2f}%)"
            if oos_auc is not None and oos_closeness is not None and naive_closeness is not None
            else f"EXPERIMENTAL (OOS 1h AUC={oos_auc})"
        )

        rows.append({
            "market": last["market"],
            "ticker": ticker,
            "asset_name": meta.get("name", ticker),
            "currency": meta.get("currency", "HKD" if last["market"] == "HK" else "KRW"),
            "horizon": "1h (n+1)",
            "latest_bar_utc": str(last["timestamp_utc"]),
            "current_close": round(cur_close, decimals),
            "pred_ret_1h_pct": round(pred_ret * 100, 4),
            "pred_n1_price": round(pred_price, decimals),
            "pred_n1_price_sent_only": round(float(compute_predicted_price([cur_close], [pred_ret_sent])[0]), decimals),
            "pred_prob_up": round(pred_prob_up, 4),
            "band_low_price": round(pred_price - band_half, decimals),
            "band_high_price": round(pred_price + band_half, decimals),
            "oos_rmse_pct": round(oos_rmse * 100, 4),
            "atr_14_pct": round(atr_pct * 100, 3),
            "after_hours_posts": ah_cnt,
            "after_hours_sent": round(ah_sent, 4) if np.isfinite(ah_sent) else np.nan,
            "model_reliability_note": rel_note,
        })

    out = pd.DataFrame(rows).sort_values(["market", "ticker"]).reset_index(drop=True)
    out.to_csv(FORECAST_CSV, index=False, encoding="utf-8")
    return out


def plot_sentiment_overview(sent_df: pd.DataFrame):
    summary = (
        sent_df.groupby(["market", "ticker"])
        .apply(
            lambda g: pd.Series({
                "n": len(g),
                "mean_text": g["text_sentiment"].mean(),
                "w_final": np.average(g["final_sentiment"], weights=g["engagement_weight"]),
            }),
            include_groups=False,
        )
        .reset_index()
        .sort_values(["market", "w_final"])
    )

    labels = [TICKER_LABELS.get(t, t) for t in summary["ticker"]]
    y = np.arange(len(labels))
    h = 0.36

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(y - h / 2, summary["mean_text"], height=h, label="Mean Text Sentiment", color="#4C78A8")
    ax.barh(y + h / 2, summary["w_final"], height=h, label="Weighted Final (Text + AAStocks Crowd)", color="#F58518")
    ax.axvline(0, color="#333333", linewidth=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Sentiment Score (-1 Bearish  ->  +1 Bullish)")
    ax.set_title("HK & KR Ticker Sentiment: Pure Text vs Blended Weighted Score")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="x", alpha=0.25)

    for idx, row in summary.reset_index(drop=True).iterrows():
        x_pos = max(row["mean_text"], row["w_final"], 0) + 0.008
        ax.text(x_pos, idx, f"n={int(row['n'])}", va="center", fontsize=8, color="#444444")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "01_sentiment_overview.png", dpi=150)
    plt.close(fig)


def plot_sentiment_vs_price(panel: pd.DataFrame):
    chosen = pick_timeline_tickers(panel, n_per_market=2)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))

    for ax, ticker in zip(axes.flat, chosen):
        sub = panel[panel["ticker"] == ticker].sort_values("timestamp_utc").copy()
        if sub.empty:
            ax.set_visible(False)
            continue
        ts = pd.to_datetime(sub["timestamp_utc"], utc=True)

        ax.plot(ts, sub["close"], color="#1F77B4", linewidth=1.6, label="Close Price")
        ax.set_title(f"{TICKER_LABELS.get(ticker, ticker)} (posts={int(sub['post_cnt'].sum())})", fontsize=10, fontweight="bold")
        ax.set_ylabel("Close", color="#1F77B4", fontsize=8)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
        ax.tick_params(axis="x", labelsize=7, rotation=20)
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(alpha=0.2)

        ax2 = ax.twinx()
        ax2.fill_between(ts, 0, sub["final_sent_6b"], alpha=0.25, color="#FF7F0E", label="6-bar Final Sent")
        ax2.axhline(0, color="#FF7F0E", linewidth=0.6, linestyle="--")
        ax2.set_ylabel("Sent (6b)", color="#D66000", fontsize=8)
        ax2.set_ylim(-0.6, 0.6)
        ax2.tick_params(axis="y", labelsize=7)

    date_span = format_date_range(panel["timestamp_utc"])
    fig.suptitle(f"Hourly Close Price vs Rolling 6-Bar Weighted Sentiment — Top Active Tickers ({date_span})", fontsize=11.5)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(FIG_DIR / "02_sentiment_vs_price_timeline.png", dpi=150)
    plt.close(fig)


def plot_ic_chart(ic_df: pd.DataFrame):
    feats = [
        "text_sent_6b", "final_sent_6b", "crowd_sent_6b",
        "news_sent_6b", "retail_sent_6b", "neg_ratio_6b", "log_post_vol_6b",
    ]
    hk = ic_df[(ic_df["scope"] == "HK_ACTIVE") & (ic_df["feature"].isin(feats))].set_index("feature").reindex(feats)
    kr = ic_df[(ic_df["scope"] == "KR_ACTIVE") & (ic_df["feature"].isin(feats))].set_index("feature").reindex(feats)

    x = np.arange(len(feats))
    w = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)

    for ax, h in zip(axes, (1, 6)):
        col = f"ic_{h}h"
        ax.bar(x - w / 2, hk[col].fillna(0), width=w, label="HK Active", color="#2CA02C")
        ax.bar(x + w / 2, kr[col].fillna(0), width=w, label="KR Active", color="#9467BD")
        ax.axhline(0, color="#333333", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(feats, rotation=30, ha="right", fontsize=8)
        ax.set_title(f"Spearman IC vs Forward {h}h Return")
        ax.set_ylabel("Spearman Rank Correlation (IC)")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Note: HK news_sent_6b == final_sent_6b; KR text_sent_6b == final_sent_6b & crowd_sent_6b == 0",
        fontsize=9, color="#555555",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(FIG_DIR / "03_feature_ic_and_ablation.png", dpi=150)
    plt.close(fig)


def plot_walkforward_curve(pred_1h: pd.DataFrame, metrics_horizons: dict):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    horizons = ["1h", "3h", "6h"]
    model_sets = ["price_only", "sent_only", "price_plus_text", "price_plus_full"]
    labels = ["Price Only", "Sent Only", "Price+Text", "Price+Full"]
    x = np.arange(len(horizons))
    w = 0.19

    for j, (ms, lbl) in enumerate(zip(model_sets, labels)):
        aucs = []
        for h in horizons:
            val = metrics_horizons.get(h, {}).get(ms, {}).get("all_oos", {}).get("cls_auc")
            aucs.append(val if val is not None else np.nan)
        axes[0].bar(x + (j - 1.5) * w, aucs, width=w, label=lbl)

    axes[0].axhline(0.5, color="#333333", linestyle="--", linewidth=0.9, label="Random (0.50)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"Fwd {h}" for h in horizons])
    axes[0].set_ylim(0.25, 0.8)
    axes[0].set_ylabel("OOS ROC-AUC (Purged Walk-Forward)")
    axes[0].set_title("Inner-CV Tuned Ridge/LogReg Ablation by Horizon")
    axes[0].legend(fontsize=7.5)
    axes[0].grid(axis="y", alpha=0.25)

    if not pred_1h.empty:
        for ms, lbl in [("price_only", "Price Only"), ("sent_only", "Sent Only"), ("price_plus_text", "Price+Text"), ("price_plus_full", "Price+Full")]:
            sub = pred_1h[pred_1h["model_set"] == ms].copy()
            if sub.empty:
                continue
            sub["strat_ret"] = np.where(sub["pred_ret"] >= 0, 1.0, -1.0) * sub["fwd_ret_1h"]
            per_day_ticker = (
                sub.groupby(["trade_date", "ticker"])["strat_ret"]
                .apply(lambda s: np.prod(1.0 + s.values) - 1.0)
                .reset_index()
            )
            daily = per_day_ticker.groupby("trade_date")["strat_ret"].mean().sort_index()
            cum = (1.0 + daily).cumprod() - 1.0
            axes[1].plot(daily.index, cum.values * 100, marker="o", label=lbl)

    axes[1].axhline(0, color="#333333", linewidth=0.8)
    axes[1].set_title("Illustrative OOS Sign-Strategy Return (1h, 0 Fees)")
    axes[1].set_ylabel("Cumulative Return (%)")
    axes[1].tick_params(axis="x", rotation=25, labelsize=8)
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "04_walkforward_comparison.png", dpi=150)
    plt.close(fig)


def plot_n_plus_1_price_check(pred_1h: pd.DataFrame, family_comp_1h: dict):
    """05_n_plus_1_price_check.png: Predicted vs Actual P_{n+1}/P_n & All Model Families vs Naive RMSE%."""
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4))

    if not pred_1h.empty:
        sub_full = pred_1h[pred_1h["model_set"] == "price_plus_full"].copy()
        for mkt, color, marker in [("HK", "#0EA5E9", "o"), ("KR", "#8B5CF6", "^")]:
            g = sub_full[sub_full["market"] == mkt]
            if g.empty:
                continue
            axes[0].scatter(
                g["pred_ret"] * 100,
                g["fwd_ret_1h"] * 100,
                alpha=0.65,
                s=28,
                color=color,
                marker=marker,
                label=f"{mkt} OOS bars (n={len(g)})",
            )
        lim = max(
            1.5,
            float(np.nanpercentile(np.abs(sub_full["fwd_ret_1h"].values * 100), 98)) * 1.15
            if not sub_full.empty
            else 3.0,
        )
        axes[0].plot([-lim, lim], [-lim, lim], linestyle="--", color="#334155", linewidth=1.0, label="Perfect (y = x)")
        axes[0].axhline(0, color="#94A3B8", linewidth=0.7)
        axes[0].axvline(0, color="#94A3B8", linewidth=0.7)
        ic_val = safe_spearman(sub_full["pred_ret"].values, sub_full["fwd_ret_1h"].values)
        ridge_blk = family_comp_1h.get("ridge_logreg__price_plus_full", {})
        axes[0].set_title(
            f"OOS 1h (n+1) Predicted vs Actual Return (Ridge Price+Full)\n"
            f"IC={ic_val:.3f} | RMSE={ridge_blk.get('price_rmse_pct')}% | 1-MAPE={ridge_blk.get('price_closeness_pct')}%"
        )
        axes[0].set_xlabel("Predicted Return (P_pred / P_n - 1, %)")
        axes[0].set_ylabel("Actual Return (P_actual / P_n - 1, %)")
        axes[0].set_ylim(-lim, lim)
        axes[0].set_xlim(-lim, lim)
        axes[0].legend(fontsize=8, loc="upper left")
        axes[0].grid(alpha=0.25)

    # Right: All model families at 1h (n+1) Price RMSE (%) vs Naive Persistence
    order = [
        ("naive_persistence", "Naive (P_n)", "#334155"),
        ("ridge_logreg__sent_only", "Ridge SentOnly", "#10B981"),
        ("ridge_logreg__price_only", "Ridge PriceOnly", "#3B82F6"),
        ("ridge_logreg__price_plus_full", "Ridge Full", "#F59E0B"),
        ("elasticnet_logreg__price_plus_full", "ElasticNet Full", "#EC4899"),
        ("hgb__price_plus_full", "HGB (d=2) Full", "#8B5CF6"),
        ("rf__price_plus_full", "RF (d=3) Full", "#06B6D4"),
        ("excess_target_ridge__price_plus_full", "Excess-Tgt Ridge", "#EF4444"),
    ]
    labels, vals, colors = [], [], []
    for key, lbl, clr in order:
        blk = family_comp_1h.get(key)
        if blk and blk.get("price_rmse_pct") is not None:
            labels.append(lbl)
            vals.append(float(blk["price_rmse_pct"]))
            colors.append(clr)

    y = np.arange(len(labels))
    bars = axes[1].barh(y, vals, color=colors, height=0.62)
    naive_v = family_comp_1h.get("naive_persistence", {}).get("price_rmse_pct")
    if naive_v is not None:
        axes[1].axvline(float(naive_v), color="#0F172A", linestyle="--", linewidth=1.1, label=f"Naive ({naive_v:.3f}%)")
    for b, v in zip(bars, vals):
        axes[1].text(v + 0.01, b.get_y() + b.get_height() / 2, f"{v:.3f}%", va="center", fontsize=7.5)
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(labels, fontsize=8.5)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, max(vals) * 1.18 if vals else 1.5)
    axes[1].set_xlabel("OOS 1h (n+1) Price RMSE (%) — Lower Is Better")
    axes[1].set_title("Model Family Comparison vs Naive Persistence (1h)")
    axes[1].legend(fontsize=8, loc="lower right")
    axes[1].grid(axis="x", alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "05_n_plus_1_price_check.png", dpi=150)
    plt.close(fig)


def run_modeling(
    panel_csv: Path = PANEL_CSV,
    sentiment_csv: Path = SENTIMENT_CSV,
    after_hours_csv: Path = AFTER_HOURS_CSV,
) -> tuple[dict, pd.DataFrame]:
    if not panel_csv.exists() or not sentiment_csv.exists():
        raise SystemExit("Run src.features first.")

    panel = pd.read_csv(panel_csv)
    sent_df = pd.read_csv(sentiment_csv)
    after_hours = pd.read_csv(after_hours_csv) if after_hours_csv.exists() else pd.DataFrame()

    collinearity = audit_collinearity(panel)
    print("=== SOURCE COLLINEARITY AUDIT ===")
    for scope, info in collinearity.items():
        print(f"  {scope} (n={info['n_bars']}): {'; '.join(info['notes']) or 'OK (distinct)'}")

    ic_df = compute_ic_table(panel, collinearity)
    ic_df.to_csv(REPORTS_DIR / "feature_ic.csv", index=False)

    print("\n=== UNIVARIATE SPEARMAN IC (ACTIVE 6-BAR SENTIMENT) ===")
    print(ic_df[ic_df["feature"].isin([
        "text_sent_6b", "final_sent_6b", "crowd_sent_6b",
        "news_sent_6b", "retail_sent_6b", "neg_ratio_6b", "log_post_vol_6b",
    ])].to_string(index=False))

    horizons_metrics = {}
    model_family_comparison = {}
    pred_1h = pd.DataFrame()

    for horizon in (1, 3, 6):
        res, pred_df = run_purged_walk_forward(panel, horizon=horizon, min_train_days=3, family="ridge_logreg")
        # Add explicit naive_persistence row
        naive_res, _ = run_purged_walk_forward(
            panel, horizon=horizon, min_train_days=3, family="naive_persistence",
            feature_sets={"naive": PRICE_FEATS},
        )
        res["naive_persistence"] = naive_res.get("naive", {})
        horizons_metrics[f"{horizon}h"] = res

        if not pred_df.empty:
            pred_df.to_csv(REPORTS_DIR / f"oos_predictions_{horizon}h.csv", index=False)
            if horizon == 1:
                pred_1h = pred_df

        # Multi-family leak-free exploration
        fam_comp: dict[str, dict] = {
            "naive_persistence": (naive_res.get("naive", {}).get("all_oos") or {}),
            "ridge_logreg__price_only": (res.get("price_only", {}).get("all_oos") or {}),
            "ridge_logreg__sent_only": (res.get("sent_only", {}).get("all_oos") or {}),
            "ridge_logreg__price_plus_full": (res.get("price_plus_full", {}).get("all_oos") or {}),
        }
        fam_sets = {"price_plus_full": FULL_SENT_FEATS + PRICE_FEATS}
        if horizon == 1:
            fam_sets["sent_only"] = FULL_SENT_FEATS + ["market_is_hk"]

        for fam in ("elasticnet_logreg", "hgb", "rf", "excess_target_ridge"):
            f_res, _ = run_purged_walk_forward(panel, horizon=horizon, min_train_days=3, family=fam, feature_sets=fam_sets)
            for sname, blk in f_res.items():
                fam_comp[f"{fam}__{sname}"] = blk.get("all_oos") or {}
        model_family_comparison[f"{horizon}h"] = fam_comp

        print(f"\n=== PURGED WALK-FORWARD OOS RESULTS ({horizon}h HORIZON) ===")
        rows = []
        for ms in ("naive_persistence", "price_only", "sent_only", "price_plus_text", "price_plus_full"):
            blk = res.get(ms, {})
            a = blk.get("all_oos") or {}
            act = blk.get("active_sent_oos") or {}
            rows.append({
                "model_set": ms,
                "n_oos": a.get("n_oos"),
                "ic": a.get("spearman_ic"),
                "p_rmse%": a.get("price_rmse_pct"),
                "1-MAPE%": a.get("price_closeness_pct"),
                "skill": a.get("skill_vs_naive_rmse"),
                "auc": a.get("cls_auc"),
                "bal_acc": a.get("cls_bal_acc"),
                "maj_acc": a.get("majority_baseline_acc"),
                "bps_1b": a.get("mean_signed_ret_bps"),
                "act_auc": act.get("cls_auc"),
            })
        print(pd.DataFrame(rows).to_string(index=False))

    print("\n=== 1h (n+1) MODEL FAMILY EXPLORATION (INNER CHRONOLOGICAL CV) ===")
    fam_rows = []
    for k, a in model_family_comparison["1h"].items():
        fam_rows.append({
            "model": k,
            "p_rmse%": a.get("price_rmse_pct"),
            "d_rmse%": a.get("rmse_vs_naive_pct"),
            "1-MAPE%": a.get("price_closeness_pct"),
            "ic": a.get("spearman_ic"),
            "auc": a.get("cls_auc"),
            "bal_acc": a.get("cls_bal_acc"),
            "ex_ic": a.get("excess_spearman_ic"),
            "ex_auc": a.get("excess_cls_auc"),
        })
    print(pd.DataFrame(fam_rows).to_string(index=False))

    forecast_df = build_next_bar_forecast(panel, horizons_metrics.get("1h", {}), after_hours)
    print(f"\n=== NEXT-BAR (n+1 = 1h) FORECAST (EXPERIMENTAL) ===")
    print(forecast_df[[
        "ticker", "currency", "current_close", "pred_n1_price", "pred_ret_1h_pct",
        "band_low_price", "band_high_price", "pred_prob_up", "after_hours_posts",
    ]].to_string(index=False))

    payload = {
        **horizons_metrics,
        "model_family_comparison": model_family_comparison,
        "_meta": {
            "eval_date_range": format_date_range(panel["timestamp_utc"]),
            "eval_start_utc": str(pd.to_datetime(panel["timestamp_utc"], utc=True).min()),
            "eval_end_utc": str(pd.to_datetime(panel["timestamp_utc"], utc=True).max()),
            "timeline_tickers_chosen": pick_timeline_tickers(panel, n_per_market=2),
            "n_plus_1_definition": "Next hourly trading bar (1h forward close); 3h and 6h reported as robustness checks.",
            "baseline_definition": "Naive persistence: pred_price = current_close (0% return forecast).",
            "accuracy_realism_note": (
                "Price closeness (1 - MAPE) is naturally ~99% on hourly bars even for naive persistence. "
                "Real-world out-of-sample hourly directional accuracy of 80-93% would indicate severe data leakage."
            ),
            "collinearity_audit": collinearity,
        },
    }
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    plot_sentiment_overview(sent_df)
    plot_sentiment_vs_price(panel)
    plot_ic_chart(ic_df)
    plot_walkforward_curve(pred_1h, horizons_metrics)
    plot_n_plus_1_price_check(pred_1h, model_family_comparison["1h"])
    print(f"\n[Saved] Metrics -> {REPORTS_DIR / 'metrics.json'}")
    print(f"[Saved] Forecast -> {FORECAST_CSV}")
    print(f"[Saved] Figures (01-05) -> {FIG_DIR}")
    return payload, forecast_df


def main():
    run_modeling()


if __name__ == "__main__":
    main()
