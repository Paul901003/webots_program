#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""export_plan_traj.py — 把 plan_grasp_moveit.py 的 MoveIt 路徑匯出成 Webots 軌跡檢視器（controllers/llm_label_traj_viewer）的軌跡檔

事件（全部用檢視器既有的 line 類型＝逐點 setPosition，不需改檢視器）：
  line(MoveIt 規劃 home→預備點) → gripper open → line(MoveIt 笛卡兒下探) → gripper close → line(MoveIt 笛卡兒抬起)
輸入：data/eval/llm_label_geo_stkb3/<scene>/plan_<Oi>_<tag>.json（ok 為 False 者跳過並印出）
輸出：同目錄 traj_moveit_<Oi>_<tag>.json（已存在則 raise）
用法：llm_label/exec/export_plan_traj.py stkb3_scene0001 --tag v2_bullet_acm --objects O0 O1 O2
"""
import argparse
import datetime
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "data" / "eval" / "llm_label_geo_stkb3"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--objects", nargs="+", required=True)
    a = ap.parse_args()
    for oid in a.objects:
        src = ROOT / a.scene / f"plan_{oid}_{a.tag}.json"
        d = json.loads(src.read_text())
        if not d["ok"]:
            print(f"{oid}：規劃未全部成功，跳過"); continue
        out = ROOT / a.scene / f"traj_moveit_{oid}_{a.tag}.json"
        if out.exists():
            raise FileExistsError(f"{out} 已存在，不覆蓋")
        t = f"pick({oid} {d['name']})"
        ev = [dict(type="line", label=f"{t} MoveIt 規劃 home→預備點", qs=d["to_prep"]["points"]),
              dict(type="gripper", label=f"{t} 打開夾爪", state="open"),
              dict(type="line", label=f"{t} MoveIt 直線下探", qs=d["descend"]["points"]),
              dict(type="gripper", label=f"{t} 合起夾爪", state="close"),
              dict(type="line", label=f"{t} MoveIt 直線抬起", qs=d["lift"]["points"])]
        out.write_text(json.dumps(dict(scene=a.scene, target=oid, events=ev, build_meta=dict(
            script="llm_label/exec/export_plan_traj.py", built=datetime.datetime.now().isoformat(timespec="seconds"),
            source=str(src.relative_to(ROOT.parents[2])), source_build_meta=d["build_meta"])), indent=1, ensure_ascii=False))
        print(f"寫入 {out}（規劃 {len(ev[0]['qs'])}、下探 {len(ev[2]['qs'])}、抬起 {len(ev[4]['qs'])} 點）")


if __name__ == "__main__":
    main()
