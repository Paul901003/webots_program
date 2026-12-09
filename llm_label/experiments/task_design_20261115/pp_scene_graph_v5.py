#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""pp_scene_graph_v5.py — ＝pp_scene_graph.py 複本，只改題目檔＝llm_label_tasks_formal_k10_v5（新題 29 場沒有 P-P 資料；使用者 2026-11-24「好」）；輸出同一 root（只新增場景，已存在 raise）。★ 新檔。
原說明：pp_scene_graph.py — P-P 用場景圖：預測場景圖 v6a 轉成檢查器（plan_check_prim.load_sg／oracle）讀得懂的格式（使用者 2026-11-19「可以」）。★ 新檔。
來源：llm_label_sg_pred_c4pbnlr1e4_v6a（新 GNN OOF 實例）。nodes 的 id、centroid_m、on、front_back、left_right 照抄。
補欄位（檢查器必讀）：views＝A-3 的 12 視角名（同 GT 場景圖）；blocks_access＝每視角 N×N 全 0（§12 #1 不使用 blocks_access）。
name：暫填 "pp_node{id:02d}"（只給 oracle log 用；規劃時的名稱由 CLIP 對齊另外給，見第 4 項）。
另存 gt_map（只供評估，不給檢查器／LLM）：每個 GT 物體 → 預測代表群節點 id（objmap_v2 obj(k) 的 rep；GT 沒找到→None），與節點 role（rep／frag／no_surface）。
輸出：data/eval/llm_label_pp_sg_c4/<scene>/scene_graph.json（已存在 raise）。
用法：pp_scene_graph.py <scene ...> | --all
"""
import argparse
import datetime
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sg_pred_common_c4 as C4    # noqa: E402
import objmap_v2 as OM            # noqa: E402

EVAL = C4.EVAL
PRED = "llm_label_sg_pred_c4pbnlr1e4_v6a"
OUT = "llm_label_pp_sg_c4"
TASKS = EVAL / "llm_label_tasks_formal_k10_v5" / "tasks.json"   # v5：題目場景改 k10_v5（只補 k20_v3 沒有的 29 場）


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("scenes", nargs="*"); ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    by = sorted({t["scene"] for t in json.loads(TASKS.read_text())["tasks"]})
    allsc = C4.scenes()
    scs = by if a.all else a.scenes
    if not scs or set(scs) - set(by):
        raise ValueError(f"不在題目場景內：{set(scs) - set(by)}")
    for i, sc in enumerate(scs):
        out = EVAL / OUT / sc / "scene_graph.json"
        if out.exists():
            raise FileExistsError(out)
        sub = allsc[sc]; ir = C4.INST_ROOTS[sub]
        p = json.loads((EVAL / PRED / sc / "scene_graph.json").read_text())
        g = json.loads((EVAL / "llm_label_sg_gt_v2" / sc / "scene_graph.json").read_text())
        N = len(p["nodes"])
        om = OM.objmap(ir, C4.HULL_ROOT, sc)
        role = {n["id"]: om["inst"][n["label"]]["role"] for n in p["nodes"]}
        gt_map = {}
        for gn in g["nodes"]:
            reps = [n["id"] for n in p["nodes"] if om["inst"][n["label"]]["obj"] == gn["name"] and om["inst"][n["label"]]["role"] == "rep"]
            if len(reps) > 1:
                raise RuntimeError(f"{sc}: {gn['name']} 有多個代表群")
            gt_map[gn["name"]] = reps[0] if reps else None
        views = list(g.get("views") or [])
        if not views:
            views = json.loads((EVAL / "llm_label_sg_stkb_world" / "stkb3_scene0001" / "scene_graph.json").read_text())["views"]
        if len(views) != 12:
            raise RuntimeError(f"{sc}: 視角數 {len(views)}")
        res = dict(scene=sc, nodes=[dict(id=n["id"], name=f"pp_node{n['id']:02d}", label=n["label"], centroid_m=n["centroid_m"]) for n in p["nodes"]],
                   views=views, on=p["on"], front_back=p["front_back"], left_right=p["left_right"],
                   blocks_access={v: [[0] * N for _ in range(N)] for v in views}, legend=p.get("legend"),
                   gt_map=gt_map, node_role=role, build_meta=dict(
                       script="llm_label/experiments/task_design_20261115/pp_scene_graph_v5.py", built=datetime.datetime.now().isoformat(timespec="seconds"),
                       source=f"data/eval/{PRED}/{sc}/scene_graph.json", source_meta=p.get("build_meta"), inst_root=ir,
                       blocks_access="全 0（§12 #1 不使用）", gt_map="objmap_v2 代表群（只供評估）"))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
        print(f"[{i + 1}/{len(scs)}] {sc} 節點 {N} GT 沒找到 {sum(v is None for v in gt_map.values())}", flush=True)


if __name__ == "__main__":
    main()
