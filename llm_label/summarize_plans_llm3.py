#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""summarize_plans_llm3.py — 彙總 plan_llava_llm3.py（g5）的 plans.json；附 g4 逐題對照

只讀，不寫 data。使用者 2026-10-27 要求「結果跟迭代數量還有耗費時間都要記錄」。
分母 = 全部題（每節點一個「拿起 O<i>」任務），排除項：無。
目標類型（scene_graph on）：被壓（有物體 on 在目標上）/ 疊在別的物體上 / 單獨。
結果三類：規劃成功 / LLM 回答無法完成 / 規劃失敗（6 輪皆不可行）。
每題：生成次數、各輪 fail_kind、oracle 呼叫數、MoveIt 碰撞檢查數、RRT 次數與總秒數、笛卡兒次數、Σt_gen、Σt_check、t_total；
  失敗題另列：目標的 pick 是否送到 oracle、oracle 的候選結果（cand_outcomes）——作失敗歸因。
用法：llm_label/summarize_plans_llm3.py --groups 3 4 5 6 [--per-task] [--root-fmt llm_label_plan_stkb{k}_g6 --ref-fmt llm_label_plan_stkb{k}_llm3] [--scenes ...]
  （欄名 g4 指 --ref-fmt 的對照組）
"""
import argparse
import collections
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SG_ROOT = REPO / "data" / "eval" / "llm_label_sg_perview"
TYPES = ("被壓", "疊在別的物體上", "單獨")


def ttype(sg, x):
    N = len(sg["nodes"])
    if any(sg["on"][z][x] for z in range(N)):
        return "被壓"
    return "疊在別的物體上" if any(sg["on"][x][z] for z in range(N)) else "單獨"


def load(root):
    out = {}
    files = sorted((REPO / "data" / "eval" / root).glob("*/plans.json"))
    for f in files:
        d = json.loads(f.read_text())
        for t in d["tasks"]:
            out[(d["scene"], t["target"])] = t
    return out, len(files)


def row(sc, t, sg):
    rs = t["rounds"]; ol = t["oracle_llm"]
    tgt = [o for o in ol if o["target"] == t["target"]]
    attr = "—"
    if not t["feasible"]:
        if not tgt:
            attr = "目標 pick 未送 oracle"
        elif any(o["graspable"] for o in tgt):
            attr = "目標曾可夾"
        else:
            attr = "目標不可夾：" + "、".join(f"{k}×{v}" for k, v in sorted(collections.Counter(
                k2 for o in tgt for k2, v2 in o["summary"]["cand_outcomes"].items() for _ in range(v2)).items()))
    return dict(scene=sc, tgt=f"O{t['target']}", name=t["gt_name"], type=ttype(sg, t["target"]), result=t["result"],
                first=t["first_feasible"], n_gen=t["n_rounds"], kinds=[r["check"]["fail_kind"] or "OK" for r in rs],
                n_oracle=len(ol), n_checks=t["n_checks_llm"], n_rrt=sum(len(o["t_plan_joint"]) for o in ol),
                t_rrt=sum(sum(o["t_plan_joint"]) for o in ol), n_cart=sum(len(o["t_cartesian"]) for o in ol),
                t_gen=sum(r["t_gen"] for r in rs), t_chk=sum(r["t_check"] for r in rs), t_tot=t["t_total"], attr=attr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", nargs="+", type=int, default=[3, 4, 5, 6])
    ap.add_argument("--per-task", action="store_true")
    ap.add_argument("--root-fmt", default="llm_label_plan_stkb{k}_llm3", help="受測 root（{k}=組）；預設 g5")
    ap.add_argument("--ref-fmt", default="llm_label_plan_stkb{k}_geo_g4", help="對照 root；預設 g4")
    ap.add_argument("--scenes", nargs="*", help="只取這些場景（子集）；預設全部")
    a = ap.parse_args()
    allrows = []
    for k in a.groups:
        g5, n5 = load(a.root_fmt.format(k=k))
        g4, _ = load(a.ref_fmt.format(k=k))
        if a.scenes:
            g5 = {key: v for key, v in g5.items() if key[0] in a.scenes}
            n5 = len({key[0] for key in g5})
        if not g5:
            raise FileNotFoundError(f"stkb{k} {a.root_fmt} 0 筆")
        miss = set(g5) - set(g4)
        if miss:
            raise ValueError(f"stkb{k}: g4 缺 {sorted(miss)}")
        rows = []
        for (sc, x), t in sorted(g5.items()):
            sg = json.loads((SG_ROOT / sc / "scene_graph.json").read_text())
            r = row(sc, t, sg); o = g4[(sc, x)]
            r.update(g4=("規劃成功" if o["feasible"] else "規劃失敗"), g4_gen=o["n_rounds"], g4_tot=o["t_total"], group=k)
            rows.append(r)
        allrows += rows
        print(f"\n### stkb{k}（{n5} 場、{len(rows)} 題；排除項：無）")
        print("| 目標類型 | 題數 | 第一輪可行 | 規劃成功 | LLM 回答無法完成 | 規劃失敗（6 輪） | 平均生成次數 | t_total 平均 / 最大 s | g4 規劃成功 |")
        print("|---|---|---|---|---|---|---|---|---|")
        for ty in TYPES + ("ALL",):
            rr = [r for r in rows if ty == "ALL" or r["type"] == ty]
            if not rr:
                continue
            c = collections.Counter(r["result"] for r in rr)
            print(f"| {ty} | {len(rr)} | {sum(r['first'] for r in rr)} | {c['規劃成功']} | {c['LLM 回答無法完成']} | "
                  f"{c['規劃失敗（6 輪皆不可行）']} | {sum(r['n_gen'] for r in rr) / len(rr):.2f} | "
                  f"{sum(r['t_tot'] for r in rr) / len(rr):.1f} / {max(r['t_tot'] for r in rr):.1f} | "
                  f"{sum(r['g4'] == '規劃成功' for r in rr)} |")
        kinds = collections.Counter(kd for r in rows for kd in r["kinds"] if kd != "OK")
        tr = collections.Counter(("成功" if r["g4"] == "規劃成功" else "失敗") + "→" + ("成功" if r["result"] == "規劃成功" else "失敗")
                                 for r in rows)
        print("不可行輪次原因：", dict(kinds.most_common()), "；g4→g5 逐題：", dict(tr))
        print(f"耗時合計 {sum(r['t_tot'] for r in rows):.0f} s；Σt_gen {sum(r['t_gen'] for r in rows):.0f} s；Σt_check {sum(r['t_chk'] for r in rows):.0f} s；"
              f"RRT {sum(r['n_rrt'] for r in rows)} 次 {sum(r['t_rrt'] for r in rows):.0f} s；MoveIt 檢查 {sum(r['n_checks'] for r in rows)}")
    if a.per_task:
        print("\n| 組 | 場景 | 目標 | GT 名 | 類型 | g5 結果 | 第一輪可行 | 生成次數 | 各輪結果 | oracle 呼叫 | MoveIt 檢查 | RRT 次數 | RRT s | "
              "Σt_gen s | Σt_check s | t_total s | 失敗歸因 | g4 結果 | g4 生成次數 | g4 t_total s |")
        print("|" + "---|" * 20)
        for r in allrows:
            print(f"| stkb{r['group']} | {r['scene'][-4:]} | {r['tgt']} | {r['name']} | {r['type']} | {r['result']} | {'是' if r['first'] else '否'} | "
                  f"{r['n_gen']} | {'、'.join(r['kinds'])} | {r['n_oracle']} | {r['n_checks']} | {r['n_rrt']} | {r['t_rrt']:.1f} | "
                  f"{r['t_gen']:.1f} | {r['t_chk']:.1f} | {r['t_tot']:.1f} | {r['attr']} | {r['g4']} | {r['g4_gen']} | {r['g4_tot']:.1f} |")


if __name__ == "__main__":
    sys.exit(main())
