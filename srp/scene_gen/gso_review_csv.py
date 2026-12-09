#!/usr/bin/env python3
"""gso_review_csv.py — 產生逐一目視用的 srp/scene_gen/gso/gso_review.csv（SPEC_gso_review.md；使用者 2026-12-09）。★ 新檔。
來源：gso_candidates_kept.csv（194 個，順序不變；idx 從 1 起）。欄位：idx, name, description, group, d1_m, d2_m, d3_m, fuel_page, use（留空 y/n）, note（留空）。
UTF-8 with BOM（LibreOffice／Excel 開中文不亂碼）。已存在 raise（使用者會在上面填寫，絕不覆蓋）。
Webots 看法：webots worlds/gso_review.wbt，N 下一個、P 上一個（GSO_REVIEW_START=<idx> 指定起始）。
"""
import csv
from pathlib import Path
D = Path(__file__).resolve().parent / "gso"
out = D / "gso_review.csv"
if out.exists():
    raise SystemExit(f"[FAIL] {out} 已存在（不覆蓋使用者填寫內容）")
rows = list(csv.DictReader(open(D / "gso_candidates_kept.csv", encoding="utf-8")))
assert len(rows) == 194
with open(out, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f); w.writerow(["idx", "name", "description", "group", "d1_m", "d2_m", "d3_m", "fuel_page", "use", "note"])
    for i, r in enumerate(rows, 1):
        w.writerow([i, r["name"], r["description"], r["group"], r["d1_m"], r["d2_m"], r["d3_m"],
                    f"https://app.gazebosim.org/GoogleResearch/fuel/models/{r['name']}", "", ""])
print(out, len(rows))
