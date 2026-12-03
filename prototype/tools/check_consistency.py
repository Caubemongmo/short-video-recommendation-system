# -*- coding: utf-8 -*-
"""Kiểm tra nhất quán huấn luyện-phục vụ: đặc trưng online phải bằng đặc trưng offline.

Chạy:  python tools/check_consistency.py --processed ../tsinghua_dataset/processed
Kết quả PASS nghĩa là hệ thống phục vụ tính đặc trưng giống hệt lúc huấn luyện (sai số float32).
"""
import argparse, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import recsys_features as rf


def load_table(d, name):
    p = os.path.join(d, f"{name}.parquet")
    return pd.read_parquet(p) if os.path.exists(p) else pd.read_pickle(os.path.join(d, f"{name}.pkl"))


def compare(a, b, name, tol=1e-3):
    a = a[rf.FEATURES].astype("float64"); b = b.loc[a.index, rf.FEATURES].astype("float64")
    nan_mismatch = (a.isna() != b.isna()).sum()
    diff = (a - b).abs().max()
    bad = [c for c in rf.FEATURES if diff[c] > tol or nan_mismatch[c] > 0]
    print(f"[{name}] số dòng so sánh: {len(a):,} | đặc trưng lệch: {len(bad)}/{len(rf.FEATURES)}")
    for c in bad[:15]:
        print(f"    {c}: lệch lớn nhất {diff[c]:.5f}, số NaN không khớp {int(nan_mismatch[c])}")
    return not bad


def main(processed, n=3000, seed=0):
    inter = load_table(processed, "interactions"); videos = load_table(processed, "videos")
    users = load_table(processed, "users"); vtags = load_table(processed, "video_tags")
    main_ = inter[~inter["fmt_lower"]] if "fmt_lower" in inter.columns else inter
    df, ENC = rf.prepare_df(main_, videos, users)
    VT, _ = rf.make_vt(vtags, df.pid.unique())
    days = sorted(df.day_idx.unique()); day = days[-1]
    rng = np.random.default_rng(seed)
    empty = pd.DataFrame({c: pd.Series(dtype="float64") for c in rf.NEW_COLS})
    empty["user_only"] = empty["user_only"].astype(bool)

    # --- Kiểm tra 1: chỉ có thống kê lịch sử -------------------------------------------------
    T = df[df.day_idx == day]
    T = T.loc[rng.choice(T.index, min(n, len(T)), replace=False)]
    off = rf.build_features(df, VT, day, T=T)
    base = rf.BaseStats(df[df.day_idx < day], VT)
    on = rf.online_features(base, empty, T, day)
    ok1 = compare(on, off, "1. chỉ lịch sử")

    # --- Kiểm tra 2: cộng thêm sự kiện mới trong ngày (cập nhật trực tuyến) ------------------
    d = df.copy(); d["day_idx"] = d.day_idx.astype("float64")
    rows_day = d[d.day_idx == day].sort_values("exposed_time")
    half = len(rows_day) // 2
    first, second = rows_day.iloc[:half], rows_day.iloc[half:]
    d.loc[first.index, "day_idx"] = day - 0.5                  # sự kiện sớm trong ngày coi như "mới"
    T2 = second.loc[rng.choice(second.index, min(n, len(second)), replace=False)]
    off2 = rf.build_features(d, VT, day, T=T2)
    base2 = rf.BaseStats(d[d.day_idx < day - 0.5], VT)
    new = d.loc[first.index, rf.NEW_COLS[:-1]].copy(); new["user_only"] = False
    on2 = rf.online_features(base2, new, T2, day)
    ok2 = compare(on2, off2, "2. lịch sử + sự kiện mới")
    print("PASS" if ok1 and ok2 else "FAIL: có đặc trưng lệch, xem danh sách trên")
    return ok1 and ok2


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--processed", required=True)
    ap.add_argument("--n", type=int, default=3000)
    args = ap.parse_args()
    sys.exit(0 if main(args.processed, args.n) else 1)
