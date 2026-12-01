#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""gen_error_scenes_3methods.py — 三種方法(c4、BCE+MALIS、BCE+MALIS+訊息傳遞層 dropout,皆 seed 0)最終實例的錯誤場景整理,附 Webots 指令。

★ 新檔(2026-12-01,使用者要求)。唯讀;寫本目錄 RESULT_error_scenes_3methods.md 與 error_scenes_3methods.csv。
最終實例:c4 = 長框後(srp_hull_predbboxgrow_c4p9;c4 上游進網路前已併掉 <50 群,長框後無 <50 實例);
  新兩種 = 清掉 <50 後重長框(…p9_drop50)。逐段記錄來源 data/eval/srp_stage_records_mvssurf/{C_bbox_c4p9, C2_bbox_drop50_occmalisBCE, C2_bbox_drop50_occmalisBCEmpdp005}。
錯誤(物體以 GT 網格歸屬多數決;接觸面不算任何物體;寬鬆找到定義 = 使用者 11-29 定):
  沒找到 = 沒有任何實例以它為主(列出名稱與洩漏到哪個物體);碎片節點 = 同物體第 2 個以後的實例;全鬼影節點 = 沒有任何真實 voxel 的實例。
有任何一種方法出現任何一種錯誤的場景都列出。
"""
import csv
from collections import defaultdict
from datetime import datetime
from pathlib import Path
H = Path(__file__).resolve().parent; R = H.parents[2]; D = R / "data" / "eval" / "srp_stage_records_mvssurf"
M = [("c4", "C_bbox_c4p9"), ("BCE+MALIS", "C2_bbox_drop50_occmalisBCE"), ("BCE+MALIS+MP dropout", "C2_bbox_drop50_occmalisBCEmpdp005")]
PRE = {"c4": {"stkb": "srp_hull_divB_t101_c4pbnlr1e490", "occb": "srp_hull_divB_t101_occbc4pbnlr1e490", "nb": "srp_hull_divB_t101_nbc4pbnlr1e490"},
       "BCE+MALIS": {g: f"srp_hull_divB_t101_occmalisBCEp9_{g}" for g in ("stkb", "occb", "nb")},
       "BCE+MALIS+MP dropout": {g: f"srp_hull_divB_t101_occmalisBCEmpdp005p9_{g}" for g in ("stkb", "occb", "nb")}}
POST = {"c4": {g: f"srp_hull_predbboxgrow_c4p9_{g}" for g in ("stkb", "occb", "nb")},
        "BCE+MALIS": {g: f"srp_hull_predbboxgrow_occmalisBCEp9_drop50_{g}" for g in ("stkb", "occb", "nb")},
        "BCE+MALIS+MP dropout": {g: f"srp_hull_predbboxgrow_occmalisBCEmpdp005p9_drop50_{g}" for g in ("stkb", "occb", "nb")}}
E = defaultdict(lambda: defaultdict(dict)); GRP = {}
for nm, k in M:
    for r in csv.DictReader(open(D / f"{k}.csv")):
        sc = r["scene"]; GRP[sc] = r["group"]; e = E[sc][nm]
        e.setdefault("nf", []); e.setdefault("frag", 0); e.setdefault("ghost", 0)
        if r["found"] == "0": e["nf"].append(f"{r['obj_name']}→{r['leak_to'] or '無'}")
        e["frag"] += max(int(r["n_parts"]) - 1, 0)
    for r in csv.DictReader(open(D / f"{k}_groups.csv")):
        if int(r["n_real"]) == 0: E[r["scene"]][nm]["ghost"] = E[r["scene"]][nm].get("ghost", 0) + 1
bad = [sc for sc in E if any(E[sc][nm]["nf"] or E[sc][nm]["frag"] or E[sc][nm].get("ghost", 0) for nm, _ in M)]
order = {"stkb": 0, "occb": 1, "nb": 2}; bad.sort(key=lambda s: (order[GRP[s]], s))
with open(H / "error_scenes_3methods.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["scene", "group"] + [f"{nm}_{c}" for nm, _ in M for c in ("沒找到", "碎片節點", "全鬼影節點")])
    for sc in bad: w.writerow([sc, GRP[sc]] + [x for nm, _ in M for x in (";".join(E[sc][nm]["nf"]), E[sc][nm]["frag"], E[sc][nm].get("ghost", 0))])
cnt = defaultdict(lambda: defaultdict(int))
for sc in E:
    for nm, _ in M:
        e = E[sc][nm]; g = GRP[sc]
        cnt[(nm, g)]["場"] += 1; cnt[(nm, g)]["沒找到物體"] += len(e["nf"]); cnt[(nm, g)]["碎片節點"] += e["frag"]; cnt[(nm, g)]["全鬼影節點"] += e.get("ghost", 0)
        cnt[(nm, g)]["有錯誤的場"] += int(bool(e["nf"] or e["frag"] or e.get("ghost", 0)))
L = ["# 三種方法(seed 0)最終實例的錯誤場景\n",
     f"- 產生:`srp/stage5_gnn/eval_mk/gen_error_scenes_3methods.py`,{datetime.now().isoformat(timespec='seconds')};4,350 場;逐場明細 `error_scenes_3methods.csv`。",
     "- 方法:c4(舊管線,長框後);BCE+MALIS(新管線,清掉 <50 後重長框);BCE+MALIS+訊息傳遞層 dropout 0.05(現行正式設定,同上)。",
     "- 物體以 GT 網格歸屬多數決;接觸面不算任何物體;「找到」用寬鬆定義(使用者 11-29 定)。沒找到欄格式:物體→洩漏最多到哪個物體。\n",
     "## 1. 總數\n", "| 方法 | 組 | 場 | 有錯誤的場 | 沒找到物體 | 碎片節點 | 全鬼影節點 |", "|---|---|---|---|---|---|---|"]
for g in ("stkb", "occb", "nb"):
    for nm, _ in M:
        c = cnt[(nm, g)]; L.append(f"| {nm} | {g} | {c['場']} | {c['有錯誤的場']} | {c['沒找到物體']} | {c['碎片節點']} | {c['全鬼影節點']} |")
L += ["\n## 2. Webots 指令\n", "先完全關閉 Webots,在 `/home/cho/webots_program` 執行:", "```",
      'cd /home/cho/webots_program && SRP_VIZ_ARGS="<場> 1 <root> cubes[ bboxlab]" webots /home/cho/webots_program/worlds/hull_viz.wbt', "```",
      "- `<root>` 依方法與組別如下表;長框後的 root 要加 `bboxlab`(重疊深灰、邊界黑,不當實例)。不要加 grayfill(修正殼有一部分在 hull 內部,會被灰色蓋住)。\n",
      "| 方法 | 組 | 長框前(合併結果) | 長框後(c4 = 長框;新兩種 = 清掉 <50 後重長框) |", "|---|---|---|---|"]
for nm, _ in M:
    for g in ("stkb", "occb", "nb"): L.append(f"| {nm} | {g} | `{PRE[nm][g]}` | `{POST[nm][g]}` |")
EX = "stkb6_scene0409"   # 範例:新方法清掉最多 <50 實例(16 個)且重長框後無錯誤的 stkb 場之一
cmd = lambda r, extra="": f'cd /home/cho/webots_program && SRP_VIZ_ARGS="{EX} 1 {r} cubes{extra}" webots /home/cho/webots_program/worlds/hull_viz.wbt'
L += [f"\n### 範例場景 {EX}(GT 6 個物體):看小碎片在重長框後被併走\n",
      f"- 逐場錯誤:c4 碎片節點 {E[EX]['c4']['frag']}、BCE+MALIS {E[EX]['BCE+MALIS']['frag']}、BCE+MALIS+MP dropout {E[EX]['BCE+MALIS+MP dropout']['frag']};三者皆無沒找到、無全鬼影。",
      "- 實例數:c4 合併 8 → 長框 8;BCE+MALIS 合併 25 → 第一次長框 25 → 重長框 7;BCE+MALIS+MP dropout 合併 22 → 第一次長框 22 → 重長框 6。\n",
      "| 方法 | 階段 | 指令 |", "|---|---|---|",
      f"| c4 | 長框前(合併) | `{cmd(PRE['c4']['stkb'])}` |", f"| c4 | 長框後 | `{cmd(POST['c4']['stkb'], ' bboxlab')}` |"]
for nm, t in (("BCE+MALIS", "occmalisBCE"), ("BCE+MALIS+MP dropout", "occmalisBCEmpdp005")):
    L += [f"| {nm} | 長框前(合併) | `{cmd(PRE[nm]['stkb'])}` |", f"| {nm} | 第一次長框(小碎片還在) | `{cmd(f'srp_hull_predbboxgrow_{t}p9_stkb', ' bboxlab')}` |",
          f"| {nm} | 清掉 <50 後重長框(小碎片被併走) | `{cmd(POST[nm]['stkb'], ' bboxlab')}` |"]
L += [f"\n## 3. 錯誤場景逐場({len(bad)} 場)\n", "| 場景 | 組 | " + " | ".join(f"{nm} 沒找到 | {nm} 碎片 | {nm} 鬼影" for nm, _ in M) + " |", "|---|---|" + "---|---|---|" * len(M)]
for sc in bad:
    L.append(f"| {sc} | {GRP[sc]} | " + " | ".join(f"{'; '.join(E[sc][nm]['nf']) or '—'} | {E[sc][nm]['frag']} | {E[sc][nm].get('ghost', 0)}" for nm, _ in M) + " |")
(H / "RESULT_error_scenes_3methods.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print(f"錯誤場景 {len(bad)}")
print("\n".join(L[:20]))
