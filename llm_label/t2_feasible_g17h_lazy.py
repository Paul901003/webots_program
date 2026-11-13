#!/home/cho/.pyenv/versions/llava/bin/python3
"""t2_feasible_g17h_lazy.py — 用 g17h_lazy 檢查器（g17c 放置區＋使用者 2026-11-09 夾取：夾取姿態純計算（bbox＋夾爪網格求不碰最深深度、指墊表求合爪角）、候選依 θ 由正上方往斜排序（θ90→75→60→45，同 θ 依面積；依 θ 分組逐組計算，正上方成功就不算斜的））跑每題參考解，篩出做得到的 T2 題目（g17c/g17e/g17f 不改）。

輸入：data/eval/llm_label_tasks_t2_g17/tasks.json（t2_tasks_g17.py，331 題；不改）。
參考解：t2_tasks_g17.ref_plan（由上往下把 A、B 上面的東西搬到桌上，再 pick A、place(A, B)）。
檢查：plan_check_g17h_lazy（oracle exec/grasp_oracle_g17h_lazy.py；FCL＋nodup，ROS_DOMAIN_ID=59），起始姿態 HOME。
輸出：data/eval/llm_label_tasks_t2_g17h_lazy_feasible/tasks.json（已存在則 raise）：
  tasks＝參考解可行的題（正式題目，含 ref_check 摘要）；excluded＝不可行的題（含卡在哪一步、回饋、fail_kind）；build_meta。
  進度逐題寫 progress.jsonl（同目錄）。每題另存 oracle_steps（每次 pick 的夾法、合爪角、接觸指墊 link／n_pads；每次 place 的格），
  使用者 2026-11-09：合爪任一邊指墊碰到就停，記錄一邊或兩邊，之後物理模擬對照。
限制：參考解只是一種解法（擋路物放到第一個通過運動檢查的放置區格、第一個可行夾法），參考解失敗不代表所有解法都失敗。
用法：ROS_DOMAIN_ID=59 llm_label/t2_feasible_g17h_lazy.py
"""
import datetime
import json
import sys
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "llm_label"))
import plan_check_g17h_lazy as PC                  # noqa: E402

SG_ROOT = REPO / "data" / "eval" / "llm_label_sg_perview"
SRC = REPO / "data" / "eval" / "llm_label_tasks_t2_g17" / "tasks.json"
OUT = REPO / "data" / "eval" / "llm_label_tasks_t2_g17h_lazy_feasible" / "tasks.json"


GRASP_KEYS = ("axis", "theta", "h_sign", "sign", "delta", "depth", "depth_plan", "depth_limited", "limit_f", "depth_centroid", "bbox_len_u",
              "fc_bbox", "close_finger", "contact_finger", "contact_links", "area", "area_max", "tip_past_centroid", "moveit_check")


def steps_log(log):
    """每次 oracle 呼叫的摘要（使用者 2026-11-09：記錄每次夾取是一邊還是兩邊指墊碰到，之後物理模擬對照）。
    grasp：graspable＋選中夾法欄位（contact_links＝合爪第一次接觸目標的指墊 link；n_pads 1＝一邊、2＝兩邊）；
    不可夾時 cand_gates＝每個候選（×±a）的關卡與各 IK 解停在哪（2026-11-09 加：回饋文字不顯示幾何關卡）；place：ok/gate/slot/attempts。"""
    out = []
    for L in log:
        d = dict(cmd=L["cmd"], target=L["target"])
        if "error" in L:
            d["error"] = L["error"]
        elif L["cmd"] == "grasp":
            ch = L.get("chosen")
            d["graspable"] = L.get("graspable")
            if ch:
                d.update({k: ch[k] for k in GRASP_KEYS}); d["n_pads"] = len(ch["contact_links"])
            else:                                                       # 不可夾：每個候選（×±a）停在哪（含回饋文字不顯示的幾何關卡）
                d["cand_gates"] = [dict(axis=c.get("axis"), theta=c.get("theta"), sign=c.get("sign"),
                                        gate="skipped" if c.get("skipped") else c["gate"],
                                        attempts=[a.get("gate") + (":" + a["stage"] if a.get("stage") else "") +
                                                  (":" + ",".join(a["objs"]) if a.get("objs") else "") +
                                                  (":" + ",".join(a["links"]) if a.get("links") else "")
                                                  for a in c.get("attempts", [])]) for c in L.get("candidates", [])]
        else:
            d.update(dest=L.get("dest"), ok=L.get("ok"), gate=L.get("gate"), slot=L.get("slot"),
                     slots_tried=L.get("slots_tried"), attempts=[{k: v for k, v in a.items() if k != "contacts"} for a in L.get("attempts", [])])
        out.append(d)
    return out


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    T = json.loads(SRC.read_text())
    OUT.parent.mkdir(parents=True, exist_ok=False)
    prog = open(OUT.parent / "progress.jsonl", "w")
    proc = PC.OracleProc()
    keep, excl = [], []
    t_start = time.perf_counter()
    try:
        home = proc.ask(cmd="home")["q"]
        sgs = {}
        for i, t in enumerate(T["tasks"]):
            sc = t["scene"]
            if sc not in sgs:
                sgs[sc] = PC.load(SG_ROOT / sc / "scene_graph.json", home)
            sg, s0 = sgs[sc]
            T0 = time.perf_counter()
            o = PC.Oracle(proc, sc, len(sg["nodes"]))
            ck = PC.check(t["ref_plan"], sg, s0, (t["a"], t["b"]), o)
            dt = time.perf_counter() - T0
            ref = {k: v for k, v in ck.items() if k != "trajectory"}
            rec = dict(t, ref_check=ref, t_ref=dt, oracle_steps=steps_log(o.log))
            if ck["feasible"]:
                keep.append(rec)
            else:
                st = t["ref_plan"][ref["fail_step"]] if ref["fail_step"] is not None and ref["fail_step"] < len(t["ref_plan"]) else None
                rec["fail_action"] = None if st is None else st["action"]
                excl.append(rec)
            prog.write(json.dumps(dict(i=i, scene=sc, a=t["a"], b=t["b"], feasible=ck["feasible"], fail_kind=ref["fail_kind"],
                                       feedback=ref["feedback"], t=round(dt, 1), oracle_steps=rec["oracle_steps"])) + "\n"); prog.flush()
            print(f"[{i + 1}/{len(T['tasks'])}] {sc} O{t['a']}→O{t['b']} {t['condition']} feasible={ck['feasible']} "
                  f"{ref['fail_kind']} {ref['feedback']} ({dt:.1f}s)", flush=True)
    finally:
        proc.close(); prog.close()
    cnt = lambda L, k: dict(Counter(x[k] for x in L))
    meta = dict(script="llm_label/t2_feasible_g17h_lazy.py", built=datetime.datetime.now().isoformat(timespec="seconds"),
                source=str(SRC.relative_to(REPO)), source_meta=T["build_meta"], home_deg=home,
                checker="llm_label/plan_check_g17h_lazy.py", oracle="llm_label/exec/grasp_oracle_g17h_lazy.py（FCL＋nodup，ROS_DOMAIN_ID=59）",
                n_source=len(T["tasks"]), n_feasible=len(keep), n_excluded=len(excl),
                feasible_by_condition=cnt(keep, "condition"), excluded_by_condition=cnt(excl, "condition"),
                excluded_by_fail_kind=cnt([dict(k=e["ref_check"]["fail_kind"]) for e in excl], "k"),
                t_total=round(time.perf_counter() - t_start, 1),
                limit="參考解只是一種解法；失敗不代表所有解法都失敗（同 g12 篩法的限制）")
    OUT.write_text(json.dumps(dict(build_meta=meta, tasks=keep, excluded=excl), indent=1, ensure_ascii=False))
    print(json.dumps({k: meta[k] for k in ("n_source", "n_feasible", "n_excluded", "feasible_by_condition", "excluded_by_condition",
                                           "excluded_by_fail_kind", "t_total")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
