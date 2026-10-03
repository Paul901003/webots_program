#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""gen_nonkinematic_viewpoints.py — 產【不符合機器人學】的視角檔,供 movingcam 自由相機瞬移拍攝。

★★★ 警告:本檔產生的視角【不做 IK、不檢碰撞、手臂到不了】。★★★
  用途:**診斷性實驗** —— 驗證「低仰角影像不足」是否為矮堆疊物(上物 <3cm)分不開的原因。
  不可用於任何需要可部署性的結論,不可與機器人可達的 A-3 12 視角資料混為同一資料集。

為什麼可行:`gen_multicam_world.camera_R_world(joint_deg, axis)` 在 joint_deg 為空時
  改用 `R_from_axis(axis)`(roll=0),所以只要給 origin + axis 就能定相機位姿,不需關節角。

為什麼需要它(查證結果):
  A-2 的驗證檔 `validated_viewpoints_multi_el20_30_45_60_75_90_az24_r065_x+035.json` 顯示
  各仰角通過率 el20 **0/1**、el30 6/6、el45 6/7、el60 10/11、el75 11/11、el90 1/1
  → **el30 是機器人能到的最低仰角**,要測 el20 只能跳出運動學限制。
  另 A-2 驗證的方位角範圍是 105–255,本檔用的 az90 / az270 也在範圍外。

座標慣例(與 gen_multicam_world 一致):
  el = asin(dz/dist),從【水平面】起算;el90 = 正上方(檔名無方位角)
  az = atan2(dy,dx) % 360
  origin = target + r*(cos(el)cos(az), cos(el)sin(az), sin(el))
  axis   = 單位向量 (target - origin),即光軸指向物體中心

輸出 data/viewpoints/<--out>.json,格式與 validated_* 相容(load_viewpoints 吃 ray.ray_origin_m
  與 ray.ray_axis_world),並在 meta 寫入 NONKINEMATIC 警告。

用法:
  ./gen_nonkinematic_viewpoints.py --els 20 45 60 --azs 90 135 225 270 --zenith \
      --out NONKINEMATIC_el20_az90_135_225_270.json
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
VPDIR = REPO / "data" / "viewpoints"

WARNING = ("這些視角【不符合機器人學】—— 未做 IK、未檢碰撞,手臂到不了"
           "(el20 經 A-2 驗證 0/1 通過;az90/az270 在已驗證的方位角範圍 105-255 之外)。"
           "僅供驗證『低仰角影像不足是否為矮堆疊物分不開的原因』。"
           "不可用於任何需要可部署性的結論,不可與機器人可達的 A-3 12 視角資料混為同一資料集。")


def el_az_name(origin, target):
    """與 gen_multicam_world.el_az_name 相同算法,複製於此以免 import Webots 相依。"""
    d = np.asarray(origin, float) - np.asarray(target, float)
    dist = float(np.linalg.norm(d))
    el = round(math.degrees(math.asin(max(-1.0, min(1.0, d[2] / max(dist, 1e-9))))))
    if el >= 88:
        return "view_el90"
    az = round(math.degrees(math.atan2(d[1], d[0])) % 360)
    return f"view_el{el:02d}_az{az:03d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--els", type=float, nargs="+", required=True, help="仰角(度),從水平面起算")
    ap.add_argument("--azs", type=float, nargs="+", required=True, help="方位角(度)")
    ap.add_argument("--zenith", action="store_true", help="額外加一個 el90 天頂視角")
    ap.add_argument("--radius", type=float, default=0.65, help="球半徑 m(現有資料集用 0.65)")
    ap.add_argument("--target", type=float, nargs=3, default=[0.35, 0.0, 0.0],
                    help="拍攝中心 m(現有資料集用 0.35,0,0)")
    ap.add_argument("--out", required=True, help="輸出檔名(放 data/viewpoints/)")
    a = ap.parse_args()

    t = np.asarray(a.target, float)
    vps = []
    pairs = [(el, az) for el in a.els for az in a.azs]
    if a.zenith:
        pairs.append((90.0, 0.0))
    for i, (el, az) in enumerate(pairs, 1):
        e, z = math.radians(el), math.radians(az)
        org = t + a.radius * np.array([math.cos(e) * math.cos(z),
                                       math.cos(e) * math.sin(z),
                                       math.sin(e)])
        ax = t - org
        ax = ax / np.linalg.norm(ax)
        name = el_az_name(org, t)
        vps.append({"id": i, "ok": True, "joint_deg": None,     # ★ 無關節角 → roll=0,不需 IK
                    "view_name_expected": name,
                    "ray": {"ray_origin_m": [float(x) for x in org],
                            "ray_axis_world": [float(x) for x in ax]}})
    names = [v["view_name_expected"] for v in vps]
    if len(set(names)) != len(names):
        raise SystemExit(f"[錯誤] 視角檔名重複:{sorted(names)}")      # fail loud

    out = VPDIR / a.out
    out.write_text(json.dumps({
        "NONKINEMATIC": True,
        "purpose": "diagnostic only",
        "warning": WARNING,
        "generator": "gen_nonkinematic_viewpoints.py",
        "els_deg": a.els, "azs_deg": a.azs, "zenith": a.zenith,
        "radius_m": a.radius, "target_m": [float(x) for x in t],
        "validated_count": len(vps),
        "validated": vps,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[存檔] {out}  {len(vps)} 視角")
    for v in vps:
        o = v["ray"]["ray_origin_m"]
        print(f"   {v['view_name_expected']:20s} origin=({o[0]:+.3f},{o[1]:+.3f},{o[2]:+.3f})")


if __name__ == "__main__":
    main()
