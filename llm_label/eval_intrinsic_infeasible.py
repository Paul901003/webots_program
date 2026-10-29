#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""eval_intrinsic_infeasible.py — 評分用（不改規劃流程）：判定哪些題「無論怎麼規劃都做不到」（夾爪限制的不可行任務）。

使用者 2026-10-29 確認：目標本身夾不起來是夾爪物理限制、不是規劃問題，不算規劃失敗；單獨列為「不可行任務」，規劃成功率分母扣除。
判定：對候選題的目標做一次 grasp 幾何檢查（exec/grasp_oracle_g12.py，同正式結果所用 oracle），場上只留「目標＋其下方支撐物」
  （支撐物＝GT on[目標][z]=1 的 z；目標疊在其上，不可移除），其餘物體全部移除；on 只保留目標→支撐物。仍不可夾 → 不可行任務。
候選＝兩個正式結果（final_8b、final_qwen）中失敗且「該題所有輪次目標的 grasp 檢查皆不可夾」的題之聯集。
輸出：data/eval/llm_label_plan_intrinsic_infeasible/result.json（每題 graspable、summary、present、build_meta）；已存在則 raise。
需求：move_group 已啟動（ROS_DOMAIN_ID=58 Bullet + camfix）、shell 已 source ROS2。
"""
import datetime
import glob
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "llm_label"))
import plan_check_g11 as PC                   # noqa: E402

ORACLE = REPO / "llm_label" / "exec" / "grasp_oracle_g12.py"
ROOTS = ("final_8b", "final_qwen")
OUT = REPO / "data" / "eval" / "llm_label_plan_intrinsic_infeasible" / "result.json"


def candidates():
    c = {}
    for m in ROOTS:
        for f in sorted(glob.glob(str(REPO / "data" / "eval" / f"llm_label_plan_stkb[3456]_{m}" / "*" / "plans.json"))):
            d = json.load(open(f))
            for T in d["tasks"]:
                if T["result"] == "規劃成功":
                    continue
                g = [o for o in T["oracle_llm"] if o.get("cmd") == "grasp" and o["target"] == T["target"]]
                if g and not any(o["graspable"] for o in g):
                    c.setdefault((d["scene"], T["target"]), []).append(m)
    return c


def main():
    if OUT.exists():
        raise FileExistsError(f"{OUT} 已存在，不覆蓋")
    cand = candidates()
    proc = PC.OracleProc(ORACLE)
    res = []
    try:
        for (sc, x), ms in sorted(cand.items()):
            sg = json.load(open(REPO / "data" / "eval" / "llm_label_sg_perview" / sc / "scene_graph.json"))
            N = len(sg["nodes"])
            sup = [z for z in range(N) if sg["on"][x][z]]
            present = sorted([x] + sup)
            r = proc.ask(cmd="grasp", scene=sc, target=x, present=present, moved={}, on=[[x, z] for z in sup])
            res.append(dict(scene=sc, target=x, gt_name=sg["nodes"][x]["name"], supports=sup, present=present, from_models=ms,
                            graspable=r["graspable"], summary=r["summary"], chosen=r["chosen"]))
            print(f"{sc} O{x} {sg['nodes'][x]['name']} 支撐{sup} 可夾={r['graspable']} "
                  f"{(r['summary'] or {}).get('cand_outcomes')}", flush=True)
    finally:
        proc.close()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(dict(results=res, build_meta=dict(
        script="llm_label/eval_intrinsic_infeasible.py", built=datetime.datetime.now().isoformat(timespec="seconds"),
        oracle=str(ORACLE.relative_to(REPO)), candidate_roots=ROOTS, n_candidates=len(res),
        rule="present = 目標＋GT 支撐物；其餘移除；on 只留目標→支撐物；仍不可夾 → 不可行任務")), indent=1, ensure_ascii=False))
    print(f"寫入 {OUT}；候選 {len(res)}；不可行 {sum(not r['graspable'] for r in res)}", flush=True)


if __name__ == "__main__":
    main()
