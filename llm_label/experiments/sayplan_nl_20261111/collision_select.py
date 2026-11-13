#!/usr/bin/env python3
"""collision_select.py — 每物體在「單一貼合旋轉 Box」與「多 Box 組合」間選碰撞體（2026-11-12 使用者選 1）。
規則：比較 collision_mbox.json 的幾何指標「多出厚度最大值」（Box 外表面取樣點到實物網格表面最大距離）：
  多 Box 的 excess_max_mm < 單 Box 的 obb_excess_max_mm → 用多 Box（mbox），否則用單 Box（obb）。只看幾何，不看夾取結果。
輸入：collision_obb.json、collision_mbox.json（同 24 物體）。
輸出：同資料夾 collision_select.json {"collision": {name: {"kind":"obb", size, translation, theta} | {"kind":"mbox", boxes:[...]}}}；
  供 grasp_phys_ros2.py --collision 使用。
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    obb = json.loads((HERE / "collision_obb.json").read_text())["obb"]
    mb = json.loads((HERE / "collision_mbox.json").read_text())["mbox"]
    if set(obb) != set(mb):
        raise RuntimeError("collision_obb 與 collision_mbox 物體不一致")
    out = {}
    for n in sorted(obb):
        m = mb[n]
        if m["excess_max_mm"] < m["obb_excess_max_mm"]:
            out[n] = dict(kind="mbox", boxes=m["boxes"], excess_max_mm=m["excess_max_mm"], other_excess_max_mm=m["obb_excess_max_mm"])
        else:
            out[n] = dict(kind="obb", **{k: obb[n][k] for k in ("size", "translation", "theta")},
                          excess_max_mm=m["obb_excess_max_mm"], other_excess_max_mm=m["excess_max_mm"])
        print(n, out[n]["kind"], out[n]["excess_max_mm"], "（另一種", out[n]["other_excess_max_mm"], "）")
    (HERE / "collision_select.json").write_text(json.dumps(dict(build_meta=dict(script=Path(__file__).name, rule="min excess_max_mm",
                                                                                 inputs=["collision_obb.json", "collision_mbox.json"]),
                                                                 collision=out), indent=1))


if __name__ == "__main__":
    main()
