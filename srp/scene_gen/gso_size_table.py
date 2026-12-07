#!/usr/bin/env python3
"""gso_size_table.py — Google Scanned Objects(GSO)1,033 個模型的外框尺寸表,與現有 38 個可搬 YCB 物品對照。

★ 新檔(2026-12-07,使用者同意:「好」)。用途:下游新場景要加入訓練沒出現的物品,先看 GSO 尺寸再挑候選。
拿什麼:
  GSO 模型列表:Gazebo Fuel API https://fuel.gazebosim.org/1.0/GoogleResearch/models?per_page=100&page=1..11(名稱、描述、授權、檔案大小)
  GSO 網格:https://fuel.gazebosim.org/1.0/GoogleResearch/models/<名稱>/tip/files/meshes/model.obj(只下載這個檔,算完即刪,不落地)
  品牌:同目錄 metadata.pbtxt 的 annotations brand(GSO 的 metadata/model.sdf 沒有尺寸;categories 欄位為空,2026-12-07 抽查)
  YCB 可搬 38 種:webots_program_arm/.../formal_pool.py 的 MOVABLE(此處複製名單並斷言 38 個);網格 urdfs/ycb_assets/<名>/google_16k/textured.obj
做什麼:讀 OBJ 的 v 頂點,算模型座標系下的軸對齊外框三邊長(由小到大排序 d1≤d2≤d3)與外框體積;單位照檔案(抽查為公尺,是否實際尺寸待驗證)。
輸出(已存在 raise):srp/scene_gen/gso/{gso_size_table.csv, ycb_movable_size.csv, gso_size_table_meta.json}
一致性:列表 1,033 筆且名稱不重複;每個模型都要有結果,失敗者重試 3 次後仍失敗則記入 meta.failed 並以非 0 結束。
"""
import csv, json, re, sys, time, urllib.request, urllib.parse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[2]; OUT = REPO / "srp" / "scene_gen" / "gso"
API = "https://fuel.gazebosim.org/1.0/GoogleResearch/models"
MOVABLE = ("003_cracker_box", "004_sugar_box", "008_pudding_box", "009_gelatin_box", "036_wood_block", "061_foam_brick", "077_rubiks_cube",
           "026_sponge", "002_master_chef_can", "005_tomato_soup_can", "007_tuna_fish_can", "010_potted_meat_can", "006_mustard_bottle",
           "021_bleach_cleanser", "011_banana", "012_strawberry", "013_apple", "014_lemon", "015_peach", "016_pear", "017_orange", "018_plum",
           "054_softball", "055_baseball", "056_tennis_ball", "057_racquetball", "058_golf_ball", "025_mug") + tuple(f"065-{c}_cups" for c in "abcdefghij")
assert len(MOVABLE) == 38 and len(set(MOVABLE)) == 38


def get(url, tries=3):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "gso-size-table"}), timeout=120) as r:
                return r.read()
        except Exception as e:
            if k == tries - 1:
                raise
            time.sleep(2 * (k + 1))


def bbox(obj_bytes):
    V = np.array([l.split()[1:4] for l in obj_bytes.decode("utf-8", "ignore").splitlines() if l.startswith("v ")], float)
    if len(V) == 0:
        raise ValueError("無頂點")
    e = np.sort(V.max(0) - V.min(0)); return e, len(V)


def one(m):
    n = m["name"]; q = urllib.parse.quote(n)
    e, nv = bbox(get(f"{API}/{q}/tip/files/meshes/model.obj"))
    meta = get(f"{API}/{q}/tip/files/metadata.pbtxt").decode("utf-8", "ignore")
    b = re.search(r'key:\s*"brand"\s*value:\s*"([^"]*)"', meta)
    return dict(name=n, description=(m.get("description") or "").split("\n")[0], brand=b.group(1) if b else "",
                d1_m=round(float(e[0]), 4), d2_m=round(float(e[1]), 4), d3_m=round(float(e[2]), 4), bbox_vol_l=round(float(np.prod(e)) * 1000, 3),
                n_vertices=nv, fuel_filesize_mb=round(m["filesize"] / 1e6, 2), license=m["license_name"])


def main():
    outs = [OUT / "gso_size_table.csv", OUT / "ycb_movable_size.csv", OUT / "gso_size_table_meta.json"]
    for f in outs:
        if f.exists():
            raise SystemExit(f"[FAIL] {f} 已存在")
    OUT.mkdir(parents=True, exist_ok=True)
    M = []
    for p in range(1, 20):
        try:
            d = json.loads(get(f"{API}?per_page=100&page={p}"))
        except Exception:
            break
        if not isinstance(d, list) or not d:
            break
        M += d
    names = [m["name"] for m in M]
    if len(M) != 1033 or len(set(names)) != len(names):
        raise SystemExit(f"[FAIL] 列表 {len(M)} 筆、不重複 {len(set(names))}(預期 1033)")
    rows, failed = [], []
    with ThreadPoolExecutor(4) as ex:
        futs = {ex.submit(one, m): m["name"] for m in M}
        for i, (f, n) in enumerate(futs.items()):
            try:
                rows.append(f.result())
            except Exception as e:
                failed.append(dict(name=n, error=repr(e)[:200]))
            if (i + 1) % 100 == 0:
                print(f"  {i+1}/{len(M)}", flush=True)
    rows.sort(key=lambda r: r["name"])
    with open(outs[0], "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    yr = []
    for n in MOVABLE:
        e, nv = bbox((REPO / "urdfs" / "ycb_assets" / n / "google_16k" / "textured.obj").read_bytes())
        yr.append(dict(name=n, d1_m=round(float(e[0]), 4), d2_m=round(float(e[1]), 4), d3_m=round(float(e[2]), 4), bbox_vol_l=round(float(np.prod(e)) * 1000, 3), n_vertices=nv))
    with open(outs[1], "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(yr[0])); w.writeheader(); w.writerows(yr)
    outs[2].write_text(json.dumps(dict(script="srp/scene_gen/gso_size_table.py", when=datetime.now().isoformat(timespec="seconds"), source_api=API,
                                       n_listed=len(M), n_ok=len(rows), failed=failed, ycb_mesh="urdfs/ycb_assets/<名>/google_16k/textured.obj",
                                       bbox="模型座標系軸對齊外框,三邊由小到大;單位照 OBJ(抽查為公尺,是否實際尺寸待驗證)"), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"GSO {len(rows)}/{len(M)} 成功,失敗 {len(failed)};YCB {len(yr)}", flush=True)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
