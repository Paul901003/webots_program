#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""summarize_blocker_feedback.py — SPEC_blocker_feedback_stats.md 彙總（使用者 2026-12-09「都跑」）。★ 新檔，只讀。
輸入：RESULT_blocker_feedback_A.json、_B1.json、_B2.json＋244 題原紀錄（合併同 stats_blocker_feedback.py）。
B1 的「cartesian_lift（未知）」候選以 B2（同請求重跑、結果一致）的 lift 診斷碰撞對取代。
同一題不同輪會重送相同請求（plan_check 每輪各自查）→ 另以 (scene,target,present,moved,on,q) 去重。輸出 RESULT_blocker_feedback.md（已存在 raise）。
"""
import json, sys, collections, datetime
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import summarize_range0p2 as SR   # noqa: E402
import summarize_pp_final_maxw1285 as PF   # noqa: E402
OUT = HERE / "RESULT_blocker_feedback.md"
if OUT.exists():
    raise FileExistsError(OUT)
A = json.loads((HERE / "RESULT_blocker_feedback_A.json").read_text())
B1 = json.loads((HERE / "RESULT_blocker_feedback_B1.json").read_text()); B2 = json.loads((HERE / "RESULT_blocker_feedback_B2.json").read_text())
EV = HERE.parents[2] / "data" / "eval"
S = set(SR.S4350.read_text().split()); K = {k for k, t in SR.load("llm_label_plan_formal_gg_v5b").items() if t["scene"] in S}
pn = SR.load("llm_label_plan_formal_pp_bbox_mpdp005_range0p2"); pm = SR.load("llm_label_plan_formal_pp_bbox_mpdp005_range0p2_maxw1285")
if len(K) != 244 or set(pn) != K or sorted(k[:10] for k in pm) != sorted(PF.NEW):
    raise RuntimeError("題目不符")
T = {k: (pm[k] if k in pm else pn[k]) for k in K}
lift = {}
for r in B2["results"]:
    if not r["consistent"]:
        raise RuntimeError("B2 不一致")
    t = r["target"]
    lift[json.dumps(r["request"], sort_keys=True)] = sorted({c[0] if c[1] == f"O{t}" else c[1] for x in r["diag"] for s in x["steps"]
                                                            if s.get("ik") and not s["valid"] for c in s["contacts"]})
req_by_key = collections.defaultdict(list)
for k, t in T.items():
    for o in t["oracle_llm"]:
        if o["cmd"] == "grasp" and o.get("graspable") is False:
            req_by_key[k[:10]].append(json.dumps({x: o[x] for x in ("cmd", "scene", "target", "present", "moved", "on", "q")}, sort_keys=True))
b1_by_key = collections.defaultdict(list)
for r in B1["grasp_records"]:
    b1_by_key[r["key"]].append(r)
if {k: len(v) for k, v in req_by_key.items()} != {k: len(v) for k, v in b1_by_key.items()} or sum(map(len, b1_by_key.values())) != 61:
    raise RuntimeError("B1 與原紀錄筆數不符")
U = {}
for k in b1_by_key:
    for rq, r in zip(req_by_key[k], b1_by_key[k]):
        if json.loads(rq)["scene"] != r["scene"] or f"O{json.loads(rq)['target']}" != r["target"]:
            raise RuntimeError("B1 與原紀錄順序不符")
        cl = []
        for c in r["cands"]:
            if "未知" in c["cls"]:
                if rq not in lift:
                    raise RuntimeError(f"{k} lift 未診斷")
                cl.append(("lift_collision(其他物體)" if lift[rq] else "lift(無其他物體)", lift[rq]))
            else:
                cl.append((c["cls"], c["objs"]))
        if rq in U:
            if U[rq]["cls"] != cl:
                raise RuntimeError("同請求判定不同")
            U[rq]["keys"].add(k); U[rq]["n_rec"] += 1; continue
        U[rq] = dict(scene=r["scene"], target=r["target"], cls=cl, keys={k}, n_rec=1)
cc = collections.Counter(); rc = collections.Counter(); rt = collections.defaultdict(set)
for u in U.values():
    for c, _ in u["cls"]:
        cc[c] += 1
    a = [bool(o) for _, o in u["cls"]]
    u["lab"] = "每個候選都有其他物體參與" if all(a) else ("部分候選有其他物體參與" if any(a) else "沒有其他物體參與")
    rc[u["lab"]] += 1; rt[u["lab"]] |= u["keys"]
L = ["# P-P 幾何失敗：被別的物體擋住有多少、回饋有沒有點名（2026-12-09）", "",
     f"- 規格：SPEC_blocker_feedback_stats.md；使用者 2026-12-09「都跑」。產生：{Path(__file__).name}（{datetime.datetime.now().isoformat(timespec='seconds')}）。",
     "- 題目：P-P 正式 244 題（range0p2 238＋maxw1285 6，同 summarize_pp_final_maxw1285）；預測場景圖 occmalisBCEmpdp005p9_drop50；LLM Qwen2.5-14B。",
     "- 「其他物體」＝O 編號且 ≠ 目標、∉ 該次請求的支撐物（supports，來自預測場景圖 on）。夾爪對其他物體留 3 cm 餘裕、對支撐物／桌子 5 mm（oracle 原規則），所以「參與」包含「在 3 cm 內」，不一定是實際相碰。",
     "", "## 1. 回饋文字（A，每輪）", "",
     f"分母：244 題共 {A['n_rounds']} 輪；幾何失敗輪 geo {A['geo_rounds']['geo']}＋geo_place {A['geo_rounds']['geo_place']}＝{sum(A['geo_rounds'].values())}。", "",
     "| 類 | 回饋原因句 | 輪數 | 題數 |", "|---|---|---|---|"]
L += [f"| {r['kind']} | {r['reason']} | {r['rounds']} | {r['tasks']} |" for r in A["reasons"]]
L += ["", f"- 點名物體的回饋：{len(A['named_rounds'])} 輪（放置）；夾取 0 輪。", ""]
for n in A["named_rounds"]:
    L.append(f"  - {n['scene']}（{n['key']}）第 {n['round']} 輪：{n['feedback']} → 下一輪第一個 pick＝{n['next_first_pick']}，下一輪失敗類別＝{n['next_fail_kind']}。")
L += ["", "每題最後一輪結果：", "", "| 最後一輪 | 題數 |", "|---|---|"] + [f"| {k} | {v} |" for k, v in sorted(A["last_round_fail_kind"].items(), key=lambda x: -x[1])]
L += ["", "## 2. 夾取失敗是誰擋住（B1 讀原紀錄＋B2 重跑 lift）", "",
      f"- 不可夾 grasp 紀錄 {B1['grasp_fail_records']} 筆（{B1['grasp_fail_tasks']} 題）；同一題不同輪重送相同請求，去重後 **{len(U)} 個不同查詢**（{len(set().union(*[u['keys'] for u in U.values()]))} 題）。",
      f"- B2：lift 失敗的 {B2['n_queries']} 個查詢用同一 oracle、同 move_group 設定重跑，候選與關卡序列和原紀錄逐筆相同（一致性斷言通過），再在停下處往上 2 mm 做 MoveIt 碰撞檢查。", "",
      "候選層級（去重後；一個查詢有多個候選，全部失敗才算不可夾）：", "", "| 候選失敗類別 | 意義 | 候選數 |", "|---|---|---|"]
MEAN = {"too_wide": "物體比夾爪開口寬（跳過）", "no_ik(無其他物體)": "夾取姿態 IK 無解，下降時只被目標／支撐物／桌子擋",
        "no_ik(被其他物體抬高)": "夾取姿態 IK 無解；下降時被其他物體（3 cm 餘裕）擋住而停在較高處",
        "no_contact_angle(其他物體)": "被其他物體擋住停在高處，合爪碰不到目標", "no_contact_angle(目標/支撐/桌)": "合爪碰不到目標，停下原因是目標／支撐物／桌子",
        "prep_no_ik(prep_by=min)": "接近起點（退 10 cm）IK 無解，退開距離沒有受物體限制＝可達性", "prep_no_ik(其他物體)": "接近起點 IK 無解，退開距離被其他物體拉長",
        "lift_collision(其他物體)": "夾起往上 2 mm 內，被夾物碰到其他物體"}
L += [f"| {c} | {MEAN.get(c, '')} | {v} |" for c, v in sorted(cc.items(), key=lambda x: -x[1])]
L += ["", "查詢層級：", "", "| 類別 | 查詢數 | 題數 |", "|---|---|---|"] + [f"| {k} | {rc[k]} | {len(rt[k])} |" for k in ("每個候選都有其他物體參與", "部分候選有其他物體參與", "沒有其他物體參與")]
L += ["", "有其他物體參與的查詢明細：", "", "| 場景 | 目標 | 題 | 各候選（類別：物體） |", "|---|---|---|---|"]
for u in U.values():
    if u["lab"] != "沒有其他物體參與":
        L.append(f"| {u['scene']} | {u['target']} | {', '.join(sorted(u['keys']))} | {'；'.join(c + '：' + (','.join(o) or '-') for c, o in u['cls'])} |")
L += ["", "## 3. 放置失敗（geo_place）", "", f"失敗 place 紀錄 {B1['place_fail_records']} 筆。", "", "| attempt 類別 | 次數 |", "|---|---|"]
L += [f"| {k} | {v} |" for k, v in sorted(B1["place_attempt_classes"].items(), key=lambda x: -x[1])]
L += ["", "（prep_no_ik 的回饋句是 \"no collision-free trajectory is found\"，但實際是退開 10 cm 的位置 IK 無解、沒有物體限制。）", ""]
OUT.write_text("\n".join(L) + "\n")
print("\n".join(L))
