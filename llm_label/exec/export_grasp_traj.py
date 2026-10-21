#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""export_grasp_traj.py — 把 grasp_gen 選中候選匯出成 Webots 軌跡檢視器（controllers/llm_label_traj_viewer）可執行的軌跡檔

用途（2026-10-21）：在 Webots 目視 grasp_gen 選中的夾取（夾爪是否撞桌/撞物、相機是否朝上）。每個物體各一個檔，
  皆從初始場景出發（不接續其他物體的動作）。
事件：move(預備點 q_prep) → gripper open → line(下探 descend_qs) → gripper close → line(抬起 lift_qs)
  ⚠ home → 預備點的 move 是關節空間直接移動，未經碰撞檢查；下探/抬起每段已由 grasp_gen 以 MoveIt 檢查過（不含抬起時手上物體）。
輸入：data/eval/llm_label_geo_stkb3/<scene>/grasp_cands_<tag>.json
輸出：同目錄 traj_<Oi>_<tag>.json（已存在則 raise）；無選中候選的物體跳過並印出。
用法：llm_label/exec/export_grasp_traj.py stkb3_scene0001 --tag v2_bullet_acm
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
    a = ap.parse_args()
    src = ROOT / a.scene / f"grasp_cands_{a.tag}.json"
    d = json.loads(src.read_text())
    for oid, v in d["objects"].items():
        c = v["chosen"]
        if c is None:
            print(f"{oid} {v['name']}：無選中候選，跳過"); continue
        out = ROOT / a.scene / f"traj_{oid}_{a.tag}.json"
        if out.exists():
            raise FileExistsError(f"{out} 已存在，不覆蓋")
        tag = f"pick({oid} {v['name']} {c['axis']} θ={c['theta']:.0f})"
        ev = [dict(type="move", label=f"{tag} 移到預備點", q=c["q_prep"]),
              dict(type="gripper", label=f"{tag} 打開夾爪", state="open"),
              dict(type="line", label=f"{tag} 直線下探", qs=c["descend_qs"]),
              dict(type="gripper", label=f"{tag} 合起夾爪", state="close"),
              dict(type="line", label=f"{tag} 直線抬起", qs=c["lift_qs"])]
        out.write_text(json.dumps(dict(scene=a.scene, target=oid, events=ev, build_meta=dict(
            script="llm_label/exec/export_grasp_traj.py", built=datetime.datetime.now().isoformat(timespec="seconds"),
            source=str(src.relative_to(ROOT.parents[2])), source_build_meta=d["build_meta"],
            note="home→預備點為關節空間直接移動，未經碰撞檢查")), indent=1, ensure_ascii=False))
        print(f"寫入 {out}（下探 {len(c['descend_qs'])} 點、抬起 {len(c['lift_qs'])} 點）")


if __name__ == "__main__":
    main()
