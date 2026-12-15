#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""viewpoints.py — 讀 A-3 挑選結果 → view 名集合(Stage 1/2 共用,單一來源)。

視角挑選一律走 A-3(select_counts.py:天頂→中心→群組 A/B→最遠點補滿),
下游只讀其產出的 selected_viewpoints_multi_n{N}_{x_tag}.json,**不在此另訂挑選邏輯**。
view 名用 el/az 還原成與拍攝一致的命名(el90→view_el90;否則 view_el{el}_az{az%360})。
"""
import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
VIEWPOINTS_DIR = REPO / "data" / "viewpoints"
X_TAG = os.environ.get("SELECT_X_TAG", "x+035")   # A-3 挑選檔的 x_offset 標籤
# ★ 2026-10-01:視角數的 env 覆寫。有些下游把 selected_view_names(12) 的 12 寫死
#   (merge_div_guard.py、build_vis_index*.py),改用非 12 視角的資料集時無法指定。
#   設了才生效,不設時行為與以前完全相同。與 SELECT_X_TAG 搭配使用。
N_OVERRIDE = os.environ.get("SELECT_N_VIEWS")


def selected_view_names(num_views, x_tag=None):
    """回傳 A-3 selected_n{N} 挑的 view 名集合(set)。找不到檔就報錯提示先跑 select_counts。"""
    if N_OVERRIDE:
        num_views = int(N_OVERRIDE)
    x_tag = x_tag or X_TAG
    f = VIEWPOINTS_DIR / f"selected_viewpoints_multi_n{num_views}_{x_tag}.json"
    if not f.is_file():
        raise FileNotFoundError(
            f"找不到 A-3 挑選檔 {f.name};請先跑 "
            f"select_counts.py --multi --x-offset 0.35 --only-latest --counts {num_views}")
    want = set()
    for v in json.loads(f.read_text(encoding="utf-8"))["selected"]:
        m = v.get("meta", {})
        el = round(abs(float(m.get("elevation_deg", 90))))
        # ★ 2026-10-01:補零成 el{:02d}/az{:03d},與拍攝端 gen_multicam_world.el_az_name 一致。
        #   既有 12 視角的方位角都 ≥100(105~255),補零後字串不變 → 對既有資料零影響(已驗證)。
        #   不補零時 az=90 會產生 view_el20_az90,但拍攝端寫的是 view_el20_az090,下游找不到檔。
        want.add("view_el90" if el == 90
                 else f"view_el{el:02d}_az{round(float(m.get('azimuth_deg', 0))) % 360:03d}")
    return want
