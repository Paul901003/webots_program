#!/usr/bin/env python3
"""gso_fetch.py — 下載 GSO 候選模型（SPEC srp/scene_gen/gso/SPEC_gso_review.md；使用者 2026-12-09「好」）。★ 新檔。
拿什麼：srp/scene_gen/gso/gso_candidates_kept.csv（194 個）；每個從 Gazebo Fuel 下載 3 檔（保持原目錄結構）：
  meshes/model.obj、meshes/model.mtl、materials/textures/texture.png
  URL＝https://fuel.gazebosim.org/1.0/GoogleResearch/models/<name>/tip/files/<path>
輸出：data/assets/gso/<name>/<path>（data 不進 git）；data/assets/gso/fetch_meta.json（每檔 URL、位元組、sha256；時間；失敗清單）。
已存在的檔不重下（記為 skipped，仍算 sha256）。失敗重試 3 次，仍失敗記入 failed 並以非 0 結束。
用法：gso_fetch.py [--limit N]（只下前 N 個，依 CSV 順序；先小子集檢查用）
"""
import argparse, csv, datetime, hashlib, json, sys, time, urllib.parse, urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
KEPT = REPO / "srp" / "scene_gen" / "gso" / "gso_candidates_kept.csv"
OUT = REPO / "data" / "assets" / "gso"
FILES = ["meshes/model.obj", "meshes/model.mtl", "materials/textures/texture.png"]
API = "https://fuel.gazebosim.org/1.0/GoogleResearch/models"


def fetch(url, tries=3):
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            err = e; time.sleep(2 * (k + 1))
    raise RuntimeError(f"{url}: {err}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=None); a = ap.parse_args()
    names = [r["name"] for r in csv.DictReader(open(KEPT, encoding="utf-8"))]
    assert len(names) == 194 and len(set(names)) == 194, len(names)
    if a.limit:
        names = names[:a.limit]
    meta = dict(script=str(Path(__file__).resolve()), spec="srp/scene_gen/gso/SPEC_gso_review.md", source=str(KEPT), api=API,
                started=datetime.datetime.now().isoformat(timespec="seconds"), limit=a.limit, files={}, failed=[])
    t0 = time.time(); nbytes = 0
    for i, n in enumerate(names):
        for p in FILES:
            dst = OUT / n / p; url = f"{API}/{urllib.parse.quote(n)}/tip/files/{p}"
            try:
                if dst.exists():
                    b = dst.read_bytes(); st = "skipped"
                else:
                    b = fetch(url); dst.parent.mkdir(parents=True, exist_ok=True); dst.write_bytes(b); st = "downloaded"; nbytes += len(b)
                meta["files"][f"{n}/{p}"] = dict(url=url, bytes=len(b), sha256=hashlib.sha256(b).hexdigest(), status=st)
            except Exception as e:  # noqa: BLE001
                meta["failed"].append(dict(name=n, path=p, err=str(e)))
        el = time.time() - t0
        print(f"[{i + 1}/{len(names)}] {n}  累計下載 {nbytes / 1e6:.1f} MB  {el:.1f}s", flush=True)
    meta["finished"] = datetime.datetime.now().isoformat(timespec="seconds"); meta["seconds"] = round(time.time() - t0, 1)
    meta["downloaded_mb"] = round(nbytes / 1e6, 2)
    OUT.mkdir(parents=True, exist_ok=True)
    mp = OUT / (f"fetch_meta_limit{a.limit}.json" if a.limit else "fetch_meta.json")
    mp.write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    print(f"→ {mp}；失敗 {len(meta['failed'])}")
    sys.exit(1 if meta["failed"] else 0)


if __name__ == "__main__":
    main()
