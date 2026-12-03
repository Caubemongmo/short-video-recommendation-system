# -*- coding: utf-8 -*-
"""Hằng số và hàm dùng chung (nguồn duy nhất cho scripts/ và prototype/)."""
import re
import numpy as np
import pandas as pd

COLUMNS = ["user_id", "pid", "author_id", "category_id", "category_level", "parent_id", "root_id",
           "exposed_time", "author_fans_count", "watch_time", "duration", "cvm_like", "click", "comment",
           "follow", "collect", "forward", "hate", "tag_name", "title", "p_hour", "p_date", "gender", "age",
           "mod_price", "fre_city", "fre_community_type", "fre_city_level"]
KEY = ["user_id", "pid", "exposed_time"]
ACTIONS = ["cvm_like", "comment", "follow", "collect", "forward", "hate"]
INTERACTION_COLS = ["watch_time", "click"] + ACTIONS + ["p_date", "p_hour", "author_fans_count"]
USER_COLS = ["gender", "age", "mod_price", "fre_city", "fre_community_type", "fre_city_level"]
CAT_COLS = ["pid", "category_id", "category_level", "parent_id", "root_id"]
TZ_HOURS = 8   # exposed_time là Unix time; p_date khớp 100% khi quy về UTC+8

# Tag chiến dịch/sự kiện của nền tảng (heuristic; xem processed/tag_review_top300.csv)
CAMPAIGN_REGEX = "快手|光合|创作者|计划|一夏|大会|暴击|高热|放映室|弹幕|热点|天生我有戏"

def is_campaign_tag(tags):
    return pd.Series(tags).astype(str).str.contains(CAMPAIGN_REGEX, regex=True).values

def hour_features(exposed_time):
    ts = pd.to_datetime(pd.Series(exposed_time), unit="s") + pd.Timedelta(hours=TZ_HOURS)
    return ts.dt.hour.values, ts.dt.weekday.values

AGE_BINS = [0, 12, 18, 25, 35, 50, 65, 200]
AGE_LABELS = ["<=12", "13-18", "19-25", "26-35", "36-50", "51-65", ">65"]

def age_bucket(age):
    return pd.cut(pd.Series(age), bins=AGE_BINS, labels=AGE_LABELS)

# ---- Phép biến đổi watch_time -> phân vị trong nhóm cùng độ dài (khử bias độ dài) ----
def _bin_index(edges, duration):
    b = np.searchsorted(edges, np.asarray(duration, dtype="float64"), side="right") - 1
    return np.clip(b, 0, len(edges) - 2)

def fit_wt_transform(duration, watch_time, n_bins=20):
    """Khớp trên dữ liệu train. Trả về dict có thể pickle."""
    duration = np.asarray(duration, dtype="float64"); watch_time = np.asarray(watch_time, dtype="float64")
    edges = np.unique(np.quantile(duration, np.linspace(0, 1, n_bins + 1)))
    b = _bin_index(edges, duration)
    tables = [np.sort(watch_time[b == i]) for i in range(len(edges) - 1)]
    return {"edges": edges, "tables": tables}

def apply_wt_transform(tf, duration, watch_time):
    """Phân vị (0..1, mid-rank) của watch_time trong phân phối train của cùng nhóm độ dài."""
    duration = np.asarray(duration, dtype="float64"); watch_time = np.asarray(watch_time, dtype="float64")
    b = _bin_index(tf["edges"], duration)
    out = np.full(len(duration), np.nan)
    for i, arr in enumerate(tf["tables"]):
        m = b == i
        if m.any() and len(arr):
            w = watch_time[m]
            out[m] = (np.searchsorted(arr, w, "left") + np.searchsorted(arr, w, "right")) / 2.0 / len(arr)
    return out
