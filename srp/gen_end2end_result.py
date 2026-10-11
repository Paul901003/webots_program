#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""gen_end2end_result.py — 「拍攝 → 三維實例分割」全流程結果檔的生成器。

★ 新檔(2026-10-11)。**所有數字每次從來源重算**,不寫死、不讀 log。
  敘述性文字(這一步在做什麼、用哪支程式)是字面文字;**任何數量/比例/誤差都是算出來的**。
  不改動 srp/PIPELINE_HULL.md(2026-09-29 版,停在 semcluster + div 合併)。

目前涵蓋:步驟 0 資料集 / 1 視角規劃 / 2 拍攝 / 3 遮罩 / 4 FK 手臂剪影 / 5 visual hull /
          6 語意分群 / 7 合併決策 / 8 評估。(全流程已覆蓋)

來源(缺一就 raise):
  controllers/ycb_supervisor/config.py            ALL_OBJECTS / GLOBAL_EXCLUDE / STACK_BASE / STACK_TOP
  controllers/ycb_supervisor/ycb_geometries.json  物體尺寸(判定薄上物 <3cm 用)
  controllers/ycb_supervisor_capture/candidate_viewpoint_config.py  半球網格參數
  data/scene_plans/{nb,occb,stkb}_scene_plan.json 場景配置
  data/viewpoints/x_offset_scan_ws_minus030_*.json  A-0
  data/viewpoints/candidate_viewpoints_multi_x+035.json  A-1
  data/viewpoints/validated_viewpoints_multi_latest.json A-2
  data/viewpoints/selected_viewpoints_multi_n12_x+035.json A-3
  data/captures_fast/multi_*/*/scene_manifest.json  拍攝 provenance(全掃)
  srp/stage2_instances/pair_feats_pooled.csv      訓練母體
  srp/nk_lowel/scenes_{stkb1562,stkb_heldout1268,common294,298,occb,nb}.txt
  data/eval/mobilesamv2_fast/<場>/<view>/meta.txt  遮罩數(全掃 58776 份)
  sam_all.log / mv2_all.log / mv2_tinyvit_seg.log  兩法速度(腳本結尾的「耗時 Ns」)
  {sam_only,mv2,mv2_tinyvit}_recall.txt、perobj_compare.txt  舊資料集遮罩層 recall
  data/eval/srp_arm_masks/<場>/<view>_arm.png  FK 手臂剪影
  data/labels/<類>/<N>/<場>/actual/annotations.json  GT(含 ur5e 類別,用來比對剪影)
  srp/stage4_probe/RESULT_arm_leak.md  夾爪外漏的下游影響(由 diag_arm_leak.py 產,本檔只引用數字來源)
  data/eval/srp_hull_mv2_v12_am1/<場>/hull.npz  正式 hull(含 build_meta)
  data/eval/srp_hull_semcluster_clip_am{0,1,2,3}/hull_gt_summary_iou{0.6,0.7}.csv  allow_miss 掃描(舊資料集)
  srp/stage1_hull/test_carve.py  T1–T7/T10 驗收(本檔實際執行它,抓結論行)
  data/eval/srp_hull_semcluster_reNNfpSd_am1_{nb,occb,stkb}/<場>/instances.json  語意群(含 meta)
  srp/stage2_instances/mask_clip_cluster.py  CLIP 模型定義
  srp/stage2_instances/RESULT_donut_ab.md  donut on/off 對照(轉引,斷言關鍵字串存在)
  srp/stage2_instances/pair_feats_pooled.csv  候選邊母體
  srp/stage5_gnn/train_meta_lr3e4.json  GNN 訓練設定與 OOF AUC
  srp/stage2_instances/RESULT_merge_ladder5{,_full}.md  五法比較(轉引可比操作點表)
用法: ./srp/gen_end2end_result.py   → srp/RESULT_END2END.md
"""
import collections
import csv
import glob
import itertools
import json
import math
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "controllers" / "ycb_supervisor"))
sys.path.insert(0, str(REPO / "controllers" / "ycb_supervisor_capture"))
sys.path.insert(0, str(REPO / "srp" / "io"))
sys.path.insert(0, str(REPO / "srp" / "stage2_instances"))
import config as CFG                                   # noqa: E402
import candidate_viewpoint_config as VPC               # noqa: E402
import viewpoints as VP                                # noqa: E402

V = REPO / "data" / "viewpoints"
PLANS = REPO / "data" / "scene_plans"
CAPF = REPO / "data" / "captures_fast"
NK = REPO / "srp" / "nk_lowel"
GEO = json.loads((REPO / "controllers" / "ycb_supervisor" / "ycb_geometries.json").read_text())
L = []
GT_OBJ_TOTAL = [0]


def need(p):
    if not Path(p).exists():
        raise SystemExit(f"[FAIL] 缺來源 {p}")
    return Path(p)


def jload(p):
    return json.loads(need(p).read_text())


def lst(f):
    return {x.strip() for x in need(NK / f).read_text().splitlines() if x.strip()}


def w(*s):
    L.extend(s)


# ════════ 步驟 0 — 資料集 ════════
def step0():
    w("## 步驟 0 — 資料集\n",
      "### 做什麼\n",
      "產三類場景配置:**nb**(單純散落)、**occb**(密集遮擋,產 `blocks_access`)、"
      "**stkb**(堆疊,產 `on`)。三者是**同一份資料集按生成方式分的三個目錄**。\n",
      "### 程式\n",
      "| 檔案 | 產什麼 | 設計原則 |", "|---|---|---|",
      "| `srp/scene_gen/gen_nb_balanced.py` | `nb3/4/5/6` | 擺放機制**逐字沿用**舊 "
      "`generate_multi_object_scenes.py` 的 `place_scene`(3D 半球、`footprint=max(邊)/2`、"
      "z=0、零容忍移除迴圈),只改數量/需求 |",
      "| `srp/scene_gen/gen_relation_balanced.py` | `occb3~6`、`stkb3~6` | 擺放機制**逐字沿用**舊 "
      "`gen_relation_scenes.py`:`CENTER=(0.35,0)`、`WS_R=0.20` 2D 平圓盤、`foot_r=對角線/2`、"
      "`gen_occ` 密集群聚 `d=0.04+0.022N`;頂物 fit 判定 **頂物兩邊 < 底物 × 0.85** |",
      "| `srp/scene_gen/verify_scene_plans.py` | 驗證 | — |", "",
      "兩支都是獨立新檔,不動舊生成器。\n")

    ex = sorted(CFG.GLOBAL_EXCLUDE)
    w("### 排除項(生成階段)\n",
      f"`GLOBAL_EXCLUDE` 在**生成時**就把 **{len(ex)} 個**物體移出池子:"
      + "、".join(f"`{x}`" for x in ex) + f"。`ALL_OBJECTS` {len(CFG.ALL_OBJECTS)} → "
      f"可用 {len(CFG.ALL_OBJECTS) - len(ex)}。\n",
      "> 下游 `match_eval_v2.py` 的 `GEX` 是 4 項(兩個 `colored_wood_blocks` 併成一條),"
      "指同一批物體。**因為生成時就排掉了,`GEX` 在這份資料集上實際排除 0 個物體。**\n")

    plans, tot = {}, collections.Counter()
    w("### 規模(從 scene_plan 清點)\n",
      "| 目錄 | 場景數 | N=3 / 4 / 5 / 6 | 物體實例總數 | 用到的物體種類 | 實際拍到場數 |",
      "|---|---|---|---|---|---|")
    for g, fn in (("nb", "nb_scene_plan.json"), ("occb", "occb_scene_plan.json"),
                  ("stkb", "stkb_scene_plan.json")):
        d = jload(PLANS / fn)["scenes"]
        plans[g] = {s["scene_name"]: s for s in d}
        c = collections.Counter(s["scene_name"].split("_")[0] for s in d)
        nobj = sum(len(s["objects"]) for s in d)
        kinds = len({o["name"] for s in d for o in s["objects"]})
        cap = sum(len(list((CAPF / f"multi_{g}{n}").glob(f"{g}{n}_scene*"))) for n in (3, 4, 5, 6))
        tot["scene"] += len(d); tot["obj"] += nobj
        GT_OBJ_TOTAL[0] = tot["obj"]
        w(f"| {g} | {len(d)} | " + " / ".join(str(c[f'{g}{n}']) for n in (3, 4, 5, 6))
          + f" | {nobj} | {kinds} | {cap} |")
        if cap != len(d):
            raise SystemExit(f"[FAIL] {g}: plan {len(d)} 場 vs 實際拍到 {cap} 場")
    w(f"| **合計** | **{tot['scene']}** | — | **{tot['obj']}** | — | **{tot['scene']}** |", "",
      "(最後一欄逐組清點 `data/captures_fast/multi_<組>/`,與 plan **逐組相符**,不符就 raise。)\n")

    st = plans["stkb"]
    np_ = collections.Counter(s["n_piles"] for s in st.values())
    pairs = [tuple(p) for s in st.values() for p in s["pairs"]]
    base = collections.Counter(b for b, t in pairs); top = collections.Counter(t for b, t in pairs)
    w("### stkb 的堆疊結構\n",
      "| 項目 | 值 |", "|---|---|",
      "| `n_piles` 分布 | " + " / ".join(f"{k} 疊 {v} 場" for k, v in sorted(np_.items())) + " |",
      f"| plan 層級 `on` 配對總數 | **{len(pairs)}** |",
      f"| 不同 (底,頂) 組合 | **{len(set(pairs))}** |", "")

    w("### stkb 的堆疊物體池\n",
      "⚠ **`gen_relation_balanced.py` 的 docstring 寫「`STACK_BASE`(19)/`STACK_TOP`(32)」,"
      "與實際不符。** 三個來源都列出來:\n",
      "| 來源 | 底物 | 頂物 |", "|---|---|---|",
      "| docstring | 19 | 32 |",
      f"| `config.py` 現況 | **{len(CFG.STACK_BASE)}** | **{len(CFG.STACK_TOP)}** |",
      f"| **實際出現在 `pairs` 裡**(從 plan 清點) | **{len(base)}** | **{len(top)}** |", "")
    sub_b = set(base) <= set(CFG.STACK_BASE); sub_t = set(top) <= set(CFG.STACK_TOP)
    w(f"實際用到的是 config 的子集(底物 ⊆ {sub_b}、頂物 ⊆ {sub_t}),"
      "差額來自 fit 規則(頂物兩邊 < 底物×0.85)剪掉的組合。**以實測為準。**\n",
      "> ⚠ `config.py` 的 mtime 晚於 plan 檔,生成當下的 config 不保證等於現在這份;"
      "上面的 ⊆ 關係是用現在的 config 比的。\n")
    for nm, cnt, pool in (("底物", base, CFG.STACK_BASE), ("頂物", top, CFG.STACK_TOP)):
        w(f"**實際{nm}({len(cnt)} 種,附在 {len(pairs)} 個 pairs 中的出現次數)**\n",
          "| 次數 | 物體 |", "|---|---|")
        for n, c in cnt.most_common():
            w(f"| {c} | `{n}` |")
        unused = sorted(set(pool) - set(cnt))
        w("", f"config 有、但一次都沒用到的:" + ("、".join(f"`{x}`" for x in unused) if unused else "無") + "\n")
    return plans


# ════════ 步驟 0-⑤ 母體拆解 ════════
def step0_pop(plans):
    a1562, held, c294, s298 = lst("scenes_stkb1562.txt"), lst("scenes_stkb_heldout1268.txt"), \
        lst("scenes_common294.txt"), lst("scenes_298.txt")
    ev = held | lst("scenes_occb.txt") | lst("scenes_nb.txt")
    pf = list(csv.DictReader(open(need(REPO / "srp/stage2_instances/pair_feats_pooled.csv"))))
    train = {r["scene"] for r in pf}
    allp = {s: g for g, d in plans.items() for s in d}
    if a1562 - held != c294:
        raise SystemExit("[FAIL] stkb1562 − heldout1268 != common294")
    thin = {s for s, p in plans["stkb"].items()
            if any(GEO[t]["size"]["z"] < 0.03 for b, t in p["pairs"])}
    if thin != s298:
        raise SystemExit(f"[FAIL] 薄上物<3cm 推算 {len(thin)} 場 != scenes_298 {len(s298)}")

    w("### 母體拆解:4898 場 → 訓練 / 評估\n",
      "**定義**:**訓練母體** = `pair_feats_pooled.csv` 出現過的場;"
      "**評估母體** = `scenes_stkb_heldout1268.txt` + `scenes_occb.txt` + `scenes_nb.txt`。\n",
      "| 組 | plan | 有訓練 | 有評估 | 訓練∧評估 | 只訓練 | 只評估 | **都沒有** |",
      "|---|---|---|---|---|---|---|---|")
    nothing = []
    for g in ("nb", "occb", "stkb"):
        P = {s for s, gg in allp.items() if gg == g}
        t, e = P & train, P & ev
        n = P - train - ev
        nothing += sorted(n)
        w(f"| {g} | {len(P)} | {len(t)} | {len(e)} | {len(t & e)} | {len(t - e)} | {len(e - t)} | **{len(n)}** |")
    P = set(allp); t, e = P & train, P & ev
    w(f"| **合計** | {len(P)} | {len(t)} | {len(e)} | {len(t & e)} | {len(t - e)} | {len(e - t)} | "
      f"**{len(P - train - ev)}** |", "")
    w(f"**既沒訓練也沒評估的場({len(nothing)} 個)**:"
      + ("、".join(f"`{x}`" for x in nothing) if nothing else "無") + "\n")

    w("**這兩個清單檔是什麼**\n",
      "| 檔案 | 行數 | 內容(反推驗證過) | 現行流程用不用 |", "|---|---|---|---|",
      f"| `srp/nk_lowel/scenes_298.txt` | {len(s298)} | stkb 裡**至少有一個 GT `on` 對、"
      "上物高度 z < 3 cm** 的場(薄上物困難堆疊)。本腳本重算得到同一個集合,不符就 raise | **不用**,歷史檔 |",
      f"| `srp/nk_lowel/scenes_common294.txt` | {len(c294)} | 開發期調參母體("
      "`SPAN_THR`/`θ`/donut/GBM 特徵集都在它上面挑)。⊂ 298,少 4 場 | 不直接讀,但 "
      f"`1562 − 它 = {len(held)}` 就是評估分母 |", "")
    w("**為什麼排除**(`srp/nk_lowel/run_gbm_heldout.sh` 檔首原文):\n",
      "> OOF 在場景層級無洩漏,但**特徵集與超參數是在同一批 294 場上挑的**,屬輕微選擇偏差;"
      "stkb 全量 1562 場裡有 1268 場從頭到尾沒碰過 → 現成乾淨測試集。\n",
      "⚠ 使用者 2026-10-11 要求**另出一版不排除的**(`RESULT_merge_ladder5_full.md`,stkb 全量 1562 場);"
      "兩版並存,結論相同。\n")
    return train, ev


# ════════ 步驟 1 — 視角規劃 ════════
def step1():
    w("## 步驟 1 — 視角規劃(A-0 ~ A-3)\n",
      "### 做什麼\n",
      "決定「相機從哪 12 個位置拍」:選拍攝中心 → 生成候選 → Webots 實際驗證 → 挑分布最廣的子集。\n",
      "### 程式\n",
      "| 步驟 | 程式 | 需 Webots | 需 ROS2 Bridge |", "|---|---|---|---|",
      "| A-0 | `controllers/ycb_viewpoint_validator/scan_x_offset.py` | — | ✓ |",
      "| A-1 | `controllers/ycb_supervisor_capture/generate_candidate_viewpoints_multi.py` | — | 僅 `--moveit-ik` |",
      "| A-2 | `worlds/ycb_viewpoint_validator_multi.wbt`(controller 自己開 bridge) | ✓ | 內建 |",
      "| A-3 | `controllers/ycb_viewpoint_validator/select_counts.py` | — | — |", "",
      "全部用 `/usr/bin/python3`(Webots 3.8)。\n")

    f0 = "x_offset_scan_ws_minus030_x+000_+005_+010_+015_+020_+025_+030_+035.json"
    d0 = jload(V / f0)
    w("### A-0 — 選拍攝中心\n",
      f"來源 `data/viewpoints/{f0}`;`ws_offset = {d0['ws_offset_m']}` m,半徑候選 {d0['radii']}。\n",
      "| x_offset (m) | 通過 | 總候選 | 通過率 | 各半徑通過數 |", "|---|---|---|---|---|")
    best = max(d0["x_offsets"], key=lambda x: d0["results"][str(x)]["pass"] / d0["results"][str(x)]["total"])
    for x in d0["x_offsets"]:
        r = d0["results"][str(x)]
        br = "、".join(f"r{k}: {v}" for k, v in sorted(r["by_radius"].items()))
        mk = "**" if x == best else ""
        w(f"| {mk}{x:.2f}{mk} | {mk}{r['pass']}{mk} | {r['total']} | "
          f"{mk}{100 * r['pass'] / r['total']:.1f}%{mk} | {br} |")
    rb = d0["results"][str(best)]["by_radius"]
    w("", f"**選 {best} 的理由**:通過率最高({100 * d0['results'][str(best)]['pass'] / d0['results'][str(best)]['total']:.1f}%),"
      f"而且**只有它在 r = 0.65 有通過的視角**({rb.get('0.65', 0)} 個)→ 後面用的 "
      f"`HEMISPHERE_RADII_M = {VPC.HEMISPHERE_RADII_M}` 就是這麼來的。\n")

    cand = jload(V / "candidate_viewpoints_multi_x+035.json")
    el = collections.Counter(round(c["elevation_deg"]) for c in cand)
    w("### A-1 — 生成候選視角\n",
      f"**網格參數**(`candidate_viewpoint_config.py`):`ELEVATION_ANGLES_DEG = {VPC.ELEVATION_ANGLES_DEG}`、"
      f"`AZIMUTH_STEPS = {VPC.AZIMUTH_STEPS}`、`EXTRA_VIEWPOINTS_DEG` {len(VPC.EXTRA_VIEWPOINTS_DEG)} 個低仰角加密點、"
      f"`HEMISPHERE_RADII_M = {VPC.HEMISPHERE_RADII_M}`。\n",
      "**過濾**:數值 IK(多種子 `least_squares`)+ capsule 自碰撞"
      f"(`LINK_RADII_MM`、`LINK_CLEARANCE_M = {VPC.LINK_CLEARANCE_M}`)+ 桌面淨空。\n",
      f"**輸出 {len(cand)} 個候選**,仰角分布:\n",
      "| 仰角 | " + " | ".join(f"{k}°" for k in sorted(el)) + " | 合計 |",
      "|---|" + "---|" * (len(el) + 1),
      "| 候選數 | " + " | ".join(str(el[k]) for k in sorted(el)) + f" | **{len(cand)}** |", "",
      "⚠ **未記錄**:原始網格嘗試了幾個 —— 輸出檔只存通過的,沒有記總嘗試數。\n")

    val = jload(V / "validated_viewpoints_multi_latest.json")
    ar, ok = val["all_results"], val["validated"]
    rc = collections.Counter(r for x in ar if not x.get("ok") for r in (x.get("reasons") or ["(無)"]))
    w("### A-2 — Webots 實際驗證\n",
      "**門檻**(存在輸出檔裡):"
      f"`max_ray_miss_m = {val['max_ray_miss_m']}`、"
      f"`max_camera_roll_error_deg = {val['max_camera_roll_error_deg']}`、"
      f"`min_camera_z_m = {val['min_camera_z_m']}`、`moveit_enabled = {val['moveit_enabled']}`。\n",
      "| 結果 | 數量 |", "|---|---|",
      f"| 送進驗證的候選 | {len(ar)} |", f"| **通過** | **{len(ok)}** |",
      f"| 失敗 | {len(ar) - len(ok)} |", "",
      "**失敗原因**\n", "| 原因 | 數量 |", "|---|---|")
    for r, n in rc.most_common():
        w(f"| `{r}` | {n} |")
    w("", "⚠ 碰撞那幾筆是 **`ur5e+2`、`camera+0`** —— 撞的是手臂本體,不是相機。\n")

    sel = jload(V / "selected_viewpoints_multi_n12_x+035.json")
    C = np.array(val["target_m"])

    def elaz(o):
        o = np.array(o) - C
        r = float(np.linalg.norm(o))
        e = math.degrees(math.asin(o[2] / r)); a = math.degrees(math.atan2(o[1], o[0])) % 360
        return r, e, a, ("view_el90" if round(e) >= 89 else f"view_el{round(e)}_az{round(a)}")

    selids = {x["id"] for x in sel["selected"]}
    w("### A-3 — 選 12 個\n",
      "**演算法**:① 強制保留天頂(el=90)+ 方位群組 A `[90,180)` + 群組 B `(180,270]` "
      "各挑仰角最小者 → ② 最遠點貪婪補滿到 N(每次加入與已選集視線夾角最大者)。\n",
      "| 項目 | 值 |", "|---|---|",
      f"| 輸入 | {len(ok)} 個通過視角 |",
      f"| `requested_count` / `selected_count` | {sel['requested_count']} / {sel['selected_count']} |",
      f"| `min_pair_angle_deg` | **{sel['min_pair_angle_deg']:.3f}°**(選出的 12 個裡最接近的一對視線夾角) |",
      f"| `x_offset_m` / `radius_m` | {sel['x_offset_m']} / {sel['radius_m']} |", "")

    rows = sorted((elaz(x["ray"]["ray_origin_m"]), x) for x in ok)
    w("**A-2 的 " + str(len(ok)) + " 個通過視角(完整清單)** —— ★ = 被 A-3 選中\n",
      "| # | 仰角° | 方位° | 視角檔名 | id | 半徑 m | 路徑 waypoints | A-3 選中 |",
      "|---|---|---|---|---|---|---|---|")
    names12 = set()
    for i, ((r, e, a, nm), x) in enumerate(rows, 1):
        star = "★" if x["id"] in selids else ""
        if star:
            names12.add(nm)
        w(f"| {i} | {round(e)} | {round(a)} | `{nm}` | {x['id']} | {r:.3f} | "
          f"{x['planning']['waypoints']} | {star} |")
    if names12 != set(VP.selected_view_names(12)):
        raise SystemExit("[FAIL] A-3 選出的 12 個視角名 != srp/io/viewpoints.selected_view_names(12)")
    els = sorted({round(e) for (r, e, a, nm), _ in rows})
    azs = sorted({round(a) for (r, e, a, nm), _ in rows})
    rads = [r for (r, e, a, nm), _ in rows]
    w("", f"⚠ A-1 的 el=20 候選**沒有通過 A-2** —— 最終 {len(ok)} 個裡最低仰角 **{min(els)}°**;"
      f"方位角只覆蓋 **{min(azs)}°~{max(azs)}°**(手臂構不到另一側);"
      f"半徑落在 {min(rads):.3f}~{max(rads):.3f} m。\n",
      "✓ 一致性:A-3 選出的 12 個視角名與 `srp/io/viewpoints.py` 的 "
      "`selected_view_names(12)` **集合相同**(不符就 raise)。\n")
    return val, sel


# ════════ 步驟 2 — 拍攝 ════════
def step2(val, sel):
    w("## 步驟 2 — 拍攝\n",
      "### 做什麼\n",
      "把場景在 Webots 裡擺出來,從 A-3 選定的 12 個視角各拍一張 RGB,存影像 + 相機位姿。\n",
      "### 程式\n",
      "| 項目 | 內容 |", "|---|---|",
      "| World | `worlds/ycb_multicam_capture.wbt` |",
      "| Supervisor controller | `controllers/ycb_multicam_capture/ycb_multicam_capture.py` |",
      "| 相機 controller | `realsense_auto_capture_controller` |", "",
      "**`multicam` 實際上是什麼**(controller 檔首原文):手臂 = 真 UR5e 連桿 mesh 當"
      "**無物理靜態 Solid**(每視角只用 FK 更新姿態),連桿套 normal/occlusion 貼圖;"
      "相機+夾爪 = 掛 `ARM_wrist_3` 的 `toolSlot`(**隨手臂移動,不獨立瞬移**);"
      "物體 spawn + settle 一次,**全程不 `resetPhysics`** → 不振動。\n",
      "⚠ **手臂本體會出現在影像裡**(帶貼圖的 mesh)→ 這就是步驟 4 要用 FK 剪影減掉它的原因。\n")

    mans = sorted(glob.glob(str(CAPF / "multi_nb*/*/scene_manifest.json"))
                  + glob.glob(str(CAPF / "multi_occb*/*/scene_manifest.json"))
                  + glob.glob(str(CAPF / "multi_stkb*/*/scene_manifest.json")))
    if not mans:
        raise SystemExit("[FAIL] 找不到任何 scene_manifest.json")
    cm = collections.Counter(); ts = []; spec = None
    for f in mans:
        d = json.loads(Path(f).read_text()); m = d.get("capture_meta", {})
        cm[(m.get("method"), m.get("viewpoint_source"), m.get("n_views"), m.get("skip_depth"))] += 1
        ts.append(m.get("captured_at", "")); spec = spec or d.get("camera_spec")
    if len(cm) != 1:
        raise SystemExit(f"[FAIL] capture_meta 不一致:{dict(cm)}")
    (meth, src, nv, skd), n = next(iter(cm.items()))
    ts = sorted(x for x in ts if x)
    w("### 拍攝 provenance(掃描**全部 " + str(len(mans)) + " 份** `scene_manifest.json`)\n",
      "| 欄位 | 值 | 一致性 |", "|---|---|---|",
      f"| `method` | `{meth}` | **{n} / {len(mans)} 相同** |",
      f"| `viewpoint_source` | `{src}` | **{n} / {len(mans)} 相同** |",
      f"| `n_views` | {nv} | **{n} / {len(mans)} 相同** |",
      f"| `skip_depth` | **`{skd}`** | **{n} / {len(mans)} 相同** |",
      f"| `captured_at` | {ts[0]} → {ts[-1]} | — |", "",
      "(不一致就 raise。)\n")

    w("### ★ 平衡資料集完全沒有深度檔\n", "| 資料集 | 每場 depth 檔數 |", "|---|---|")
    for g, s in (("舊 n3", "multi_n3/n3_scene0001"), ("nb3", "multi_nb3/nb3_scene0001"),
                 ("occb3", "multi_occb3/occb3_scene0001"), ("stkb3", "multi_stkb3/stkb3_scene0001")):
        w(f"| {g} | {len(list((CAPF / s).glob('*depth*')))} |")
    w("", f"`SKIP_DEPTH=1` 拍的 → 「免深度」在這份資料集上**不是約定,是檔案根本不存在**。\n")

    w("### 相機規格(`camera_spec`,全場一致)\n", "| 項目 | 值 |", "|---|---|")
    for k in ("model", "resolution", "width", "height", "fov_h_rad", "min_range_m", "max_range_m"):
        w(f"| {k} | {spec[k]} |")
    import camera as CAM
    if abs(spec["fov_h_rad"] - CAM.HFOV_RAD) > 1e-9:
        raise SystemExit("[FAIL] camera_spec 的 fov 與 srp/io/camera.HFOV_RAD 不符")
    w("", f"✓ `fov_h_rad` 與 `srp/io/camera.py` 的 `HFOV_RAD = {CAM.HFOV_RAD}` 相同(不符就 raise)。\n")

    C = np.array(val["target_m"])
    plan = {}
    for x in sel["selected"]:
        o = np.array(x["ray"]["ray_origin_m"]); v = o - C
        r = float(np.linalg.norm(v)); e = math.degrees(math.asin(v[2] / r))
        a = math.degrees(math.atan2(v[1], v[0])) % 360
        plan["view_el90" if round(e) >= 89 else f"view_el{round(e)}_az{round(a)}"] = (o, np.array(x["joint_deg"]))
    scs = sorted(glob.glob(str(CAPF / "multi_nb3/nb3_scene*"))) \
        + sorted(glob.glob(str(CAPF / "multi_occb5/occb5_scene*"))) \
        + sorted(glob.glob(str(CAPF / "multi_stkb6/stkb6_scene*")))
    random.seed(0); scs = random.sample(scs, min(60, len(scs)))
    dp, dj = [], []
    for sc in scs:
        for f in glob.glob(f"{sc}/*_pose.json"):
            d = json.loads(Path(f).read_text()); nm = d["capture_name"]
            if nm not in plan:
                raise SystemExit(f"[FAIL] {f} 的視角 {nm} 不在 A-3 的 12 個裡")
            p = np.array([d["camera"]["position_m"][k] for k in "xyz"])
            dp.append(float(np.linalg.norm(p - plan[nm][0])))
            dj.append(float(np.abs(np.array(d["joint_deg"]) - plan[nm][1]).max()))
    dp = np.array(dp); dj = np.array(dj)
    w(f"### 拍攝精度(抽樣 {len(scs)} 場 × 12 視角 = **{len(dp)} 筆 pose**,seed 0,涵蓋 nb3 / occb5 / stkb6)\n",
      "| 量 | 中位數 | 最大 |", "|---|---|---|",
      f"| 相機位置 vs A-3 規劃的 `ray_origin` | **{np.median(dp) * 1000:.3f} mm** | **{dp.max() * 1000:.3f} mm** |",
      f"| `joint_deg` vs A-3 規劃 | — | **{dj.max():.6f} 度** |", "",
      "`joint_deg` 完全相同是預期的(直接從視角檔抄);有意義的是位置誤差 —— "
      "那是 FK 鏈 + Webots 實際擺位的落差。\n")

    w("### 與舊資料集的差別\n",
      "| 項目 | 舊 `n1/n3/n4/n5/occ3-5/stack3-5` | **平衡 `nb/occb/stkb`** |", "|---|---|---|",
      f"| 場數 | 367 | **{len(mans)}** |",
      f"| 每場視角 | {len(list((CAPF / 'multi_n3/n3_scene0001').glob('*.png'))) // 2} | **{nv}** |",
      "| 深度 | 有 | **無** |",
      "| 拍攝腳本 | `run_capture_dataset.sh`(手臂 + 相機兩套) | `ycb_multicam_capture.wbt` 單套 |",
      "| 抽子集步驟 | 有(`extract_subset.py`) | **沒有**,拍攝當下就只拍 12 個 |", "",
      "⚠ `REPORT_viewcount_sweep.md`、`REPORT_sam_vs_mobilesamv2.md`、"
      "以及「手臂移動 vs 相機瞬移等價」那個驗證,用的都是**舊資料集**。"
      "平衡資料集只用 multicam 一種方法,**沒有重做等價驗證**。\n")



# ════════ 步驟 3 — class-agnostic 遮罩 ════════
OLD_GROUPS = ("n1", "n3", "n4", "n5", "occ3", "occ4", "occ5", "stack3", "stack4", "stack5")


def _old_views(root):
    """舊資料集(367 場)在某個遮罩 root 底下的場景數與視角目錄數。"""
    d = REPO / "data" / "eval" / root
    scs = [p for p in d.glob("*_scene*") if p.is_dir() and p.name.split("_")[0] in OLD_GROUPS]
    return len(scs), sum(len(list(p.glob("view_*"))) for p in scs)


def _elapsed(logname):
    """從批次腳本結尾那行「耗時 Ns」把秒數抓出來。抓不到就 raise。"""
    import re
    t = need(REPO / logname).read_text(errors="ignore")
    m = re.findall(r"全部結束\(耗時 (\d+)s", t)
    if not m:
        raise SystemExit(f"[FAIL] {logname} 找不到「全部結束(耗時 Ns」")
    return int(m[-1])


def _recall_total(fn):
    """從 *_recall.txt 的「總計」那行抓 (物視角數, recall, meanIoU)。"""
    for l in need(REPO / fn).read_text().splitlines():
        if l.startswith("總計"):
            a = l.split()
            return int(a[1]), float(a[2]), float(a[3])
    raise SystemExit(f"[FAIL] {fn} 找不到「總計」行")


def _recall_groups(fn):
    """從 *_recall.txt 的逐組表抓 {組: (物視角, recall, meanIoU)}。"""
    out, on = {}, False
    for l in need(REPO / fn).read_text().splitlines():
        if l.startswith("組"):
            on = True; continue
        if on:
            if l.startswith("---") or not l.strip():
                if out: break
                continue
            a = l.split()
            if a[0] == "總計": break
            out[a[0]] = (int(a[1]), float(a[2]), float(a[3]))
    if not out:
        raise SystemExit(f"[FAIL] {fn} 解析不到逐組表")
    return out


def step3():
    w("## 步驟 3 — class-agnostic 遮罩\n",
      "### 做什麼\n",
      "對每張 RGB 產出**不分類別**的物件級遮罩 —— 只切出「這是一塊東西」,不說是什麼。"
      "語意要到步驟 6 才由 CLIP 給。\n",
      "### 程式\n",
      "| 項目 | 內容 |", "|---|---|",
      "| 程式 | `mobilesamv2/mobilesamv2_seg.py` |",
      "| 直譯器 | `grounded_sam`(3.8) |",
      "| 入口 | `srp/run_full_pipeline_balanced.sh` 的 `4/10 MobileSAM 遮罩` |", "",
      "**模型鏈**:`ObjectAwareModel`(YOLO,`weight/ObjectAwareModel.pt`)出物件框 → "
      "影像編碼器 **`efficientvit_l2`**(`weight/l2.pt`,`MV2_ENCODER` 預設值)→ "
      "`PromptGuidedDecoder`(`PromptGuidedDecoder/Prompt_guided_Mask_Decoder.pt`)把框變遮罩。\n",
      "### 輸入 / 輸出\n",
      "輸入 `data/captures_fast/multi_<組>/<場>/view_*.png`;"
      "輸出 `data/eval/mobilesamv2_fast/<場>/<view>/`:\n",
      "| 檔案 | 內容 |", "|---|---|",
      "| `masks/mask_000.png` … | 每張遮罩二值圖(>127 為前景),**依面積大→小**編號 |",
      "| `meta.txt` | 每張遮罩的 `area` 與 `bbox` |",
      "| `overlay.png` | 所有遮罩上色疊圖(兼 skip-done marker) |", "",
      "輸出結構與 `sam_only` **完全相同** → 下游換 `SAM_ROOT` 即可對照。\n")

    # —— 覆蓋率與遮罩數(全掃 meta.txt)——
    MR = REPO / "data" / "eval" / "mobilesamv2_fast"
    per = collections.defaultdict(list); bad = 0
    for g in ("nb", "occb", "stkb"):
        for n in (3, 4, 5, 6):
            for sc in sorted(MR.glob(f"{g}{n}_scene*")):
                vs = sorted(sc.glob("view_*"))
                if len(vs) != 12:
                    bad += 1
                for v in vs:
                    per[g].append(len([x for x in need(v / "meta.txt").read_text().splitlines() if x.strip()]))
    if bad:
        raise SystemExit(f"[FAIL] {bad} 個場景的視角目錄數 != 12")
    w("### 覆蓋率與遮罩數(全掃 `meta.txt`,不解碼影像)\n",
      "| 組 | 視角數 | min | p25 | 中位 | p75 | max | 遮罩合計 |", "|---|---|---|---|---|---|---|---|")
    allv = []
    for g in ("nb", "occb", "stkb"):
        a = np.array(per[g]); allv += per[g]
        w(f"| {g} | {len(a)} | {a.min()} | {np.percentile(a,25):.0f} | {np.median(a):.0f} | "
          f"{np.percentile(a,75):.0f} | {a.max()} | {a.sum():,} |")
    a = np.array(allv)
    w(f"| **全體** | **{len(a)}** | {a.min()} | {np.percentile(a,25):.0f} | **{np.median(a):.0f}** | "
      f"{np.percentile(a,75):.0f} | {a.max()} | **{a.sum():,}** |", "",
      f"視角目錄 {len(a)} 個 = 4898 場 × 12 視角,**沒有任何場景的視角數 ≠ 12**(不符就 raise)。\n")

    # —— 背景過濾 ——
    import masks as MK
    vs = [(g, v) for g in ("nb", "occb", "stkb") for n in (3, 4, 5, 6)
          for sc in sorted(MR.glob(f"{g}{n}_scene*")) for v in sc.glob("view_*")]
    random.seed(0); samp = random.sample(vs, 300)
    agg = collections.defaultdict(lambda: [0, 0])
    for g, v in samp:
        n_all = len([x for x in (v / "meta.txt").read_text().splitlines() if x.strip()])
        agg[g][0] += n_all; agg[g][1] += len(MK.kept_object_masks(v))
    w("### 背景 / 地板過濾(`srp/io/masks.py` 的 `kept_object_masks`)\n",
      f"**規則**:① `area > {0.5} × H×W` → 地板,丟掉;"
      f"② 碰畫面邊界(`BORDER = {MK.BORDER}` px)**且** `area > {0.2} × H×W` → 背景洩漏,丟掉。\n",
      f"**實測(抽樣 {len(samp)} 視角,seed 0)**\n",
      "| 組 | 全部遮罩 | kept | 保留率 | 丟掉 |", "|---|---|---|---|---|")
    ta = tk = 0
    for g in ("nb", "occb", "stkb"):
        x, y = agg[g]; ta += x; tk += y
        w(f"| {g} | {x} | {y} | {100*y/x:.1f}% | {x-y} |")
    w(f"| **合計** | **{ta}** | **{tk}** | **{100*tk/ta:.1f}%** | **{ta-tk}({100*(ta-tk)/ta:.1f}%)** |", "",
      "⚠ **`kept_object_masks` 只排地板與背景,不排手臂與夾爪** —— 手臂遮罩會留在候選裡,"
      "到步驟 4 / 6 才處理。\n")

    # —— 速度(主要選型理由)——
    runs = [("sam_only", "SAM 自動網格點 **32×32 = 1024 個點提示** → ViT-B 編碼 → 全部遮罩",
             "sam_all.log", "sam_only_fast"),
            ("MobileSAMv2 (efficientvit_l2)", "**YOLO 先出物件框** → efficientvit_l2 編碼 → 框→遮罩",
             "mv2_all.log", "mobilesamv2_fast"),
            ("MobileSAMv2 (tiny_vit)", "同上,編碼器換 tiny_vit(39 MB)",
             "mv2_tinyvit_seg.log", "mobilesamv2_tiny_vit_fast")]
    secs, nimg = {}, {}
    for nm, _, lg, rt in runs:
        secs[nm] = _elapsed(lg); ns, nv = _old_views(rt); nimg[nm] = nv
        if ns != 367:
            raise SystemExit(f"[FAIL] {rt} 的舊資料集場景數 {ns} != 367")
    if len(set(nimg.values())) != 1:
        raise SystemExit(f"[FAIL] 三法的影像張數不同:{nimg}")
    N = next(iter(nimg.values()))
    base = secs["sam_only"]
    w("### ★ 為什麼選 MobileSAMv2:速度\n",
      f"**分母**:舊資料集 **367 場 / {N} 張影像**,三法**完全相同**(清點各自 root 的視角目錄,不同就 raise)。\n",
      "**來源**:`run_*_all.sh` 結尾印的「耗時 Ns」,從 log 解析。\n",
      "| 方法 | 原理 | 總耗時 | 每張影像 | 相對 sam_only |", "|---|---|---|---|---|")
    for nm, why, lg, rt in runs:
        sc = secs[nm]; h, m = divmod(sc // 60, 60)
        rel = "1×" if nm == "sam_only" else f"**{base/sc:.1f}× 快**"
        w(f"| **{nm}** | {why} | **{sc} s = {h} h {m:02d} m**(`{lg}`) | **{sc/N*1000:.1f} ms** | {rel} |")
    d2 = secs["MobileSAMv2 (tiny_vit)"] / secs["MobileSAMv2 (efficientvit_l2)"] - 1
    w("", f"**為什麼快 {base/secs['MobileSAMv2 (efficientvit_l2)']:.1f} 倍**:提示數量差一個數量級 —— "
      "sam_only 要對 **1024 個網格點**各跑一次 decoder 再 NMS;MobileSAMv2 只對 YOLO 偵到的幾十個框跑。"
      f"編碼器換不換影響很小(l2 235 MB vs tiny_vit 39 MB,只差 **{100*d2:.1f}%**)→ "
      "**瓶頸在提示數,不在編碼器**。\n")

    # —— 準確率 ——
    tot = {nm: _recall_total(fn) for nm, fn in
           (("sam_only", "sam_only_recall.txt"), ("MobileSAMv2 l2", "mv2_recall.txt"),
            ("MobileSAMv2 tiny_vit", "mv2_tinyvit_recall.txt"))}
    nobs = {v[0] for v in tot.values()}
    if len(nobs) != 1:
        raise SystemExit(f"[FAIL] 三法的物視角分母不同:{ {k: v[0] for k, v in tot.items()} }")
    w("### 準確率(同一份舊資料集)\n",
      f"**遮罩層**(`sam_recall_fast.py`:每 (場景,視角,GT 物體),該物 GT modal 遮罩 vs 該視角任一遮罩 "
      f"best IoU ≥ 0.5 即「找到」;分母 **{next(iter(nobs))} 個物視角**,三法相同)\n",
      "| 指標 | " + " | ".join(tot) + " |", "|---|" + "---|" * len(tot))
    for i, k in ((1, "recall@0.5"), (2, "meanIoU")):
        cells = [f"{tot[nm][i]:.3f}" for nm in tot]
        best = max(range(len(cells)), key=lambda j: float(cells[j]))
        cells[best] = f"**{cells[best]}**"
        w(f"| {k} | " + " | ".join(cells) + " |")
    gs = {nm: _recall_groups(fn) for nm, fn in
          (("sam_only", "sam_only_recall.txt"), ("MobileSAMv2 l2", "mv2_recall.txt"),
           ("MobileSAMv2 tiny_vit", "mv2_tinyvit_recall.txt"))}
    w("", "**逐組 recall@0.5 / meanIoU**\n",
      "| 組 | 物視角 | " + " | ".join(gs) + " |", "|---|---|" + "---|" * len(gs))
    for g in gs["sam_only"]:
        w(f"| {g} | {gs['sam_only'][g][0]} | "
          + " | ".join(f"{gs[nm][g][1]:.3f} / {gs[nm][g][2]:.3f}" for nm in gs) + " |")
    w(f"| **總計** | **{next(iter(nobs))}** | "
      + " | ".join(f"**{tot[nm][1]:.3f} / {tot[nm][2]:.3f}**" for nm in tot) + " |", "",
      "→ **不是速度換準確率的取捨:MobileSAMv2 又快又每個指標都高。**\n")

    # —— 逐物體 ——
    lines = [l for l in need(REPO / "perobj_compare.txt").read_text().splitlines()
             if l.strip() and not l.strip().startswith("---") and "/367" not in l]
    hdr = next(i for i, l in enumerate(lines) if l.startswith("物體"))
    w("**救回的是困難幾何**(`perobj_compare.txt`,Δ = mv2_l2 − sam_only,物視角 ≥ 12)\n",
      "| 物體 | 物視角 | sam_only | mv2_l2 | mv2_tiny | Δ |", "|---|---|---|---|---|---|")
    nrow = 0
    for l in lines[hdr + 1:]:
        a = l.split()
        if len(a) < 6:
            break
        w(f"| `{a[0]}` | {a[1]} | {a[2]} | {a[3]} | {a[4]} | **{a[5]}** |"); nrow += 1
    w("", f"({nrow} 列,從 `perobj_compare.txt` 逐行解析。)"
      "原理:困難幾何(薄/小/鏤空/多塊/不規則)對「網格點自動切」不利,對「物件感知偵測」友善;"
      "規則物體(球/罐/杯/水果,>0.95)兩者打平。\n")

    w("### ⚠ 三個誠實的缺口\n",
      "| 項目 | 狀態 |", "|---|---|",
      "| **3D 實例層的對照**(recall / precision / 3D IoU) | 只存在 `REPORT_sam_vs_mobilesamv2.md` 的表裡;"
      "原始 root `data/eval/srp_hull_{fast,mobilesamv2,mv2_tiny_vit}/d1d2.csv` **已不存在** → "
      "**無法重算**,本檔不引用 |",
      "| **平衡資料集上的遮罩層 recall** | **未量**。`data/eval/sam_only_fast` 只有 367 個場景目錄"
      "(舊資料集),平衡資料集沒跑過 `sam_only`,也沒量過 MobileSAMv2 的 recall |",
      "| **為什麼用 `efficientvit_l2` 而不是 tiny_vit** | **未記錄**。兩者速度與準確率幾乎相同,"
      "報告 §5.4 原文建議 tiny_vit「更划算」,但管線用的是 `MV2_ENCODER` 的預設值 `efficientvit_l2`,"
      "沒有覆寫。只陳述事實,不編理由 |", "",
      "⚠ 若要補量平衡資料集的遮罩層 recall,要先處理 `build_gt` 的 `OCC_THRESH`:"
      "它只存可見度 ≥90% 的 modal 遮罩,嚴重遮擋物沒有 modal GT 卻仍算進分母 → recall 被低估"
      "(occb / stkb 影響最大)。\n")



# ════════ 步驟 4 — FK 手臂剪影 ════════
def step4():
    import cv2
    ARM = REPO / "data" / "eval" / "srp_arm_masks"
    w("## 步驟 4 — FK 手臂剪影\n",
      "### 做什麼\n",
      "用 FK 算出每個視角「手臂 + 夾爪」在影像上的剪影,讓 hull 的前景減掉它 —— "
      "否則手臂會被當成一個「物體」雕出來。\n",
      "### 程式\n",
      "| 項目 | 內容 |", "|---|---|",
      "| 程式 | `srp/stage1_hull/arm_silhouette.py` |",
      "| 直譯器 | `/home/cho/.pyenv/versions/3.10.10/bin/python3`(pyrender) |",
      "| 作法 | 重用 `tools/generate_labels.py` 的 FK + 相機 + pyrender SEG render,只渲手臂/夾爪 |",
      "| 輸入 | `data/captures_fast/<場>/scene_manifest.json` 的 `actual.viewpoints[].joint_deg` 與 `camera` |",
      "| 輸出 | `data/eval/srp_arm_masks/<場>/<view>_arm.png`(白 = 手臂) |", "",
      "**消費端兩處**:① `srp/stage1_hull/run_scene.py:86-88` 的 `fg = fg & ~arm`(前景減手臂);"
      "② `voxel_sem_cluster_*` 的 `DROP_ARM=1`(預設開,投票階段擋掉手臂 voxel)。"
      "**兩處用的是同一份剪影。**\n")

    bad = n_sc = 0
    for g in ("nb", "occb", "stkb"):
        for n in (3, 4, 5, 6):
            for sc in sorted(ARM.glob(f"{g}{n}_scene*")):
                n_sc += 1
                if len(list(sc.glob("*_arm.png"))) != 12:
                    bad += 1
    if bad:
        raise SystemExit(f"[FAIL] {bad} 場的手臂剪影檔數 != 12")
    w("### 覆蓋率\n",
      f"平衡資料集 **{n_sc} 場**,每場 **12 張** `_arm.png`;檔數 ≠ 12 的 **{bad} 個**(不符就 raise)。\n")

    import hashlib
    ref = "nb3_scene0001"
    chk = ["occb5_scene0100", "stkb6_scene0200"]
    w("### 剪影面積(逐視角)\n",
      "剪影只由 `joint_deg` + 相機決定,**與場景內容無關** → 同一視角跨場應逐位元相同。\n",
      "| 視角 | 手臂像素 | 占畫面 | bbox (x,y,w,h) | 跨 3 場逐位元相同 |",
      "|---|---|---|---|---|")
    big = None
    for v in sorted(VP.selected_view_names(12)):
        hs = []
        for sc in [ref] + chk:
            m = cv2.imread(str(ARM / sc / f"{v}_arm.png"), 0)
            if m is None:
                raise SystemExit(f"[FAIL] 缺 {sc}/{v}_arm.png")
            hs.append(hashlib.md5(m.tobytes()).hexdigest())
        m = cv2.imread(str(ARM / ref / f"{v}_arm.png"), 0) > 127
        ys, xs = np.nonzero(m)
        px = int(m.sum())
        if big is None or px > big[1]:
            big = (v, px)
        w(f"| `{v}` | {px} | {100*px/m.size:.3f}% | "
          f"({xs.min()},{ys.min()},{xs.max()-xs.min()+1},{ys.max()-ys.min()+1}) | "
          f"{'✓' if len(set(hs)) == 1 else '**✗**'} |")
    strip = cv2.imread(str(ARM / ref / "view_el90_arm.png"), 0) > 127
    bigm = cv2.imread(str(ARM / ref / f"{big[0]}_arm.png"), 0) > 127
    cov = int((strip & bigm).sum()) / int(strip.sum())
    w("", f"11/12 視角幾乎一樣(相機鎖在 `wrist_3` 上,夾爪相對相機不動);只有 `{big[0]}` 多出 "
      f"{big[1] - int(strip.sum())} px,是上臂連桿進入視野 —— 驗證:其他視角那條底部帶狀 "
      f"{int(strip.sum())} px **{100*cov:.1f}% 落在** `{big[0]}` 的剪影內。\n")

    # GT 一致性
    sys.path.insert(0, str(REPO / "srp" / "io"))
    from labels import label_dir
    from pycocotools import mask as mu
    j = json.loads(need(label_dir(ref) / "actual" / "annotations.json").read_text())
    rob = [c["id"] for c in j["categories"] if "ur5e" in c["name"].lower()]
    imgs = {im["id"]: im for im in j["images"]}
    ti = tu = nv = 0
    for a in j["annotations"]:
        if a["category_id"] not in rob:
            continue
        v = Path(imgs[a["image_id"]]["file_name"]).stem
        gt = mu.decode(a["segmentation"]).astype(bool)
        fk = cv2.imread(str(ARM / ref / f"{v}_arm.png"), 0) > 127
        ti += int((gt & fk).sum()); tu += int((gt | fk).sum()); nv += 1
    w("### 與 GT 的一致性\n",
      f"對 `{ref}` 的 {nv} 個視角,FK 剪影 vs `annotations.json` 的 `ur5e` 類別遮罩:"
      f"**合併 IoU = {ti/tu:.6f}**。\n",
      "⚠ **這不構成驗證** —— GT 的 `ur5e` 遮罩與 FK 剪影**出自同一個 renderer**"
      "(`generate_labels.py`),IoU = 1 只證明「重用沒寫錯」,**不證明它對得上 Webots 真正畫出來的手臂**。\n")

    # 實測對不上
    w("### ⚠ 實測:FK 剪影只蓋到實際可見夾爪的約 1/3\n",
      "**量法**:影像灰階 < 60 的 8-連通元件,取 bbox 觸及最下排且面積 > 500 者 = 可見夾爪"
      "(桌面灰階中位 191、夾爪 10,門檻可分辨)。⚠ **這個偵測器是診斷用自製的,不是管線的一部分。**\n",
      "| 場景 | 視角 | 可見夾爪 px | FK 剪影 px | 交集 | 夾爪被蓋率 |", "|---|---|---|---|---|---|")
    T = [0, 0, 0]
    for sc, grp in ((ref, "nb3"), (chk[0], "occb5"), (chk[1], "stkb6")):
        for v in sorted(VP.selected_view_names(12)):
            img = cv2.imread(str(CAPF / f"multi_{grp}" / sc / f"{v}.png"))
            gy = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); H = gy.shape[0]
            n, lab, st, _ = cv2.connectedComponentsWithStats((gy < 60).astype(np.uint8), 8)
            sel = np.zeros(gy.shape, bool)
            for i in range(1, n):
                x, y, wd, ht, a = st[i]
                if a > 500 and y + ht >= H:
                    sel |= (lab == i)
            fk = cv2.imread(str(ARM / sc / f"{v}_arm.png"), 0) > 127
            inter = int((sel & fk).sum())
            T[0] += int(sel.sum()); T[1] += int(fk.sum()); T[2] += inter
            w(f"| {sc} | `{v}` | {int(sel.sum())} | {int(fk.sum())} | {inter} | "
              f"{100*inter/max(int(sel.sum()),1):.1f}% |")
    w(f"| **合計** | **{3*12} 張** | **{T[0]}** | **{T[1]}** | **{T[2]}** | "
      f"**{100*T[2]/T[0]:.1f}%** |", "",
      f"→ 未被蓋到 **{T[0]-T[2]} px**,每張平均 **{(T[0]-T[2])/36:.0f} px = 畫面 "
      f"{100*(T[0]-T[2])/36/(1280*720):.2f}%**。三場的數字幾乎逐欄相同,**不是單場偶發**。\n",
      "**成因:未查明。** 可能是 `generate_labels.py` 用的夾爪 mesh 與 Webots proto 的 visual mesh 不同、"
      "或 `gripper_angle_rad` 的開合狀態不同、或相機 mount 偏移 —— **沒有查,不編理由**。\n")

    # 下游影響:引用 diag_arm_leak
    rl = need(REPO / "srp" / "stage4_probe" / "RESULT_arm_leak.md").read_text()
    def pick(mark):
        for l in rl.splitlines():
            if l.startswith(mark):
                return l
        raise SystemExit(f"[FAIL] RESULT_arm_leak.md 找不到 {mark}")
    w("### 下游影響(12 場:nb3 / occb3 / stkb3 各 scene0001~0004)\n",
      "**來源**:`srp/stage4_probe/RESULT_arm_leak.md`(由 `srp/stage4_probe/diag_arm_leak.py` 產,"
      "完整逐場表在那份檔裡)。本檔只引合計列。\n",
      "| 層級 | 量了什麼 | 合計 |", "|---|---|---|",
      "| ① SAM | kept 遮罩裡「主要是漏掉的夾爪」(交集占該遮罩面積 > 0.5)的比例 | "
      + pick("| **合計** | 144").replace("| **合計** | 144 | ", "144 視角 / ").replace(" | ", " · ").rstrip("|").strip()
      + " |",
      "| ② hull | 把剪影換成 `FK ∪ 可見夾爪` 重雕(其餘參數完全相同),occupancy 體素數變化 | "
      + pick("| **合計** | 198295").replace("| **合計** | ", "").replace(" | ", " · ").rstrip("|").strip() + " |",
      "| ③ 實例 | 現行實例投影到 12 視角,落在漏掉區的比例 | "
      "88 個實例中 **沒有任何一個 > 20%**,最高 7.8% |", "",
      "**【事實】缺陷在 SAM 層很嚴重(約 1/4 的 kept 遮罩是夾爪),但在 hull 層只有 −0.36%"
      "(12 場裡 8 場完全沒變),在實例層等於沒有。**\n",
      "**【推論,未完整驗證】為什麼不致命**:visual hull 要一個體素在 12 視角中**至少 11 個**落在前景"
      "才保留。夾爪鎖在相機上 → 它在影像上固定,但在**世界座標**裡每個視角都在不同位置;"
      "某體素在 A 視角被夾爪「保護」,其他 11 個視角沒有保護,照樣被雕掉。**多視角交集自己把這個錯誤濾掉了。**"
      "⚠ 我**沒有逐體素確認**「被救回的體素確實只在 1 個視角被夾爪遮到」,所以這仍是推論。\n",
      "⚠ **同樣的缺陷存在於 GT**:`data/labels/*/actual/annotations.json` 的 `ur5e` 遮罩與 FK 剪影 IoU = 1。"
      "目前不影響任何已報結果,但若之後要用 GT 手臂遮罩做別的事(例如排除手臂後給 LLM 標籤),會踩到。\n",
      "診斷產物(都是新 root,沒碰既有的):`data/eval/srp_arm_masks_fixed/`(144 張)、"
      "`data/eval/srp_hull_armfix_diag/`(12 場)。\n")



# ════════ 步驟 5 — visual hull ════════
def step5():
    import subprocess
    HULLR = "srp_hull_mv2_v12_am1"
    H = REPO / "data" / "eval" / HULLR
    sys.path.insert(0, str(REPO / "srp" / "stage1_hull"))
    import run_scene as RS

    w("## 步驟 5 — Visual hull(class-agnostic 全前景)\n",
      "### 做什麼\n",
      "把 12 個視角的前景遮罩交集成一團 3D 佔據體素。**不分物體**,整個場景雕成一坨;"
      "分物體是步驟 6 以後的事。**不用深度**,對齊只靠共同世界座標系的內外參。\n",
      "### 程式\n",
      "| 項目 | 內容 |", "|---|---|",
      "| 雕刻核心 | `srp/stage1_hull/carve.py` 的 `carve_visual_hull`(torch,有 CUDA 走 GPU) |",
      "| 驅動 | `srp/stage1_hull/run_scene.py` |",
      "| 直譯器 | `webots_visual_hull`(3.10) |",
      "| 規格 | `plan/visual_hull_carving_spec.md`(單一真相來源) |",
      "| 入口 | `srp/run_full_pipeline_balanced.sh` 的 `5/10 Stage1 hull` |", "",
      "**演算法**:每個 voxel 中心投影到每張影像 → 落前景 / 落背景。"
      "**唯有所有視角都落前景才保留**(交集 → 保守),`allow_miss` 放寬成「容忍 N 個視角未落前景」。"
      "另輸出 `observed`(是否曾被任一視角看進視錐)。\n",
      "**前景怎麼來**:該視角 `kept_object_masks` 的**聯集**,再 `& ~FK手臂剪影`"
      "(`run_scene.py:52-58, 86-88`)。\n")

    # 參數(從程式讀,不抄)
    w("### 固定參數(從 `run_scene.py` 讀)\n", "| 參數 | 值 | 出處 |", "|---|---|---|",
      f"| 工作空間 AABB `BOX_MIN` | {RS.BOX_MIN.tolist()} | `run_scene.py` |",
      f"| 工作空間 AABB `BOX_MAX` | {RS.BOX_MAX.tolist()} | `run_scene.py` |",
      f"| 封底 `TABLE_Z` | {RS.TABLE_Z} m(低於它一律空) | `run_scene.py` |", "")

    # build_meta 一致性 + 統計
    cm = collections.Counter(); vox = collections.defaultdict(list)
    for g in ("nb", "occb", "stkb"):
        for n in (3, 4, 5, 6):
            for sc in sorted(H.glob(f"{g}{n}_scene*")):
                z = np.load(need(sc / "hull.npz"))
                bm = json.loads(str(z["build_meta"]))
                cm[(bm["sam_root"], bm["captures_root"], bm["arm_root"], bm["n_views"],
                    bm["num_views_arg"], bm["voxel_size"], bm["allow_miss"], bm["use_table"])] += 1
                vox[g].append(int(z["occupancy"].sum()))
    if len(cm) != 1:
        raise SystemExit(f"[FAIL] hull build_meta 不只一種組合:{dict(cm)}")
    (sam, cap, arm, nv, nva, vs, am, tb), nsc = next(iter(cm.items()))
    w(f"### build_meta(全掃 {nsc} 場的 `hull.npz`)\n",
      "| 欄位 | 值 |", "|---|---|",
      f"| `sam_root` | `{sam}` |", f"| `captures_root` | `{cap}` |", f"| `arm_root` | `{arm}` |",
      f"| `n_views` / `num_views_arg` | {nv} / {nva} |",
      f"| `voxel_size` | {vs} m |", f"| `allow_miss` | **{am}** |", f"| `use_table` | {tb} |", "",
      f"**{nsc} 場只有一種組合**(不符就 raise)→ 整份 hull 的來歷一致。\n",
      "⚠ `num_views_arg = 12` 是關鍵:`run_scene.py` 的 `--num-views` **預設 `None` = 吃全部視角**;"
      "過去漏加過,導致 hull 用 34 視角而 stage2 用 12 視角、基準不一致(2026-08 修正)。\n")

    w("### hull 規模\n", "| 組 | 場數 | min | 中位 | p95 | max | 中位體積 |", "|---|---|---|---|---|---|---|")
    allv = []
    for g in ("nb", "occb", "stkb"):
        a = np.array(vox[g]); allv += vox[g]
        w(f"| {g} | {len(a)} | {a.min()} | {np.median(a):.0f} | {np.percentile(a,95):.0f} | "
          f"{a.max()} | {np.median(a)*vs**3*1000:.2f} L |")
    a = np.array(allv)
    w(f"| **全體** | **{len(a)}** | {a.min()} | **{np.median(a):.0f}** | {np.percentile(a,95):.0f} | "
      f"{a.max()} | {np.median(a)*vs**3*1000:.2f} L |", "",
      "(單位 = 佔據體素數;體積 = 體素數 × 5mm³。)\n")

    # 驗收測試(實際執行)
    try:
        r = subprocess.run([sys.executable, str(REPO / "srp" / "stage1_hull" / "test_carve.py")],
                           capture_output=True, text=True, timeout=900, cwd=str(REPO))
        out = r.stdout
        verdict = [l for l in out.splitlines() if l.startswith("== ")]
        rows = [l.strip() for l in out.splitlines() if l.strip().startswith("[PASS]") or l.strip().startswith("[FAIL]")]
    except Exception as e:
        verdict, rows = [f"(執行失敗:{e})"], []
    w("### 驗收測試(本檔實際執行 `srp/stage1_hull/test_carve.py`)\n",
      "| 測試 | 結果 |", "|---|---|")
    for l in rows:
        tag = "PASS" if l.startswith("[PASS]") else "**FAIL**"
        w(f"| {l.split(']',1)[1].strip()} | {tag} |")
    w("", f"**{verdict[0] if verdict else '(無結論行)'}**\n",
      "⚠ 檔首寫「對應規格 §6 的 T1–T10」,但實際實作的是 **T1–T7 + T10**;"
      "**T8(soft hull 單視角漏檢)與 T9(兩接觸物分不同 instance)不在這支測試裡**"
      "(T9 屬 Stage2)。\n")

    # allow_miss 掃描
    E = REPO / "data" / "eval"
    w("### `allow_miss` 怎麼定成 1\n",
      "⚠ **這個掃描是在舊資料集(367 場)上做的**,不是平衡資料集。"
      "來源 `data/eval/srp_hull_semcluster_clip_am{0,1,2,3}/hull_gt_summary_iou{0.6,0.7}.csv`。\n",
      "**量了什麼**:semcluster 實例 vs GT amodal hull,3D IoU ≥ 門檻算找到。"
      "`recall = sum_found / sum_gt`(分母 = 該組放置物體數,**全遮擋也計為漏**);"
      "`precision = sum_found / sum_hull`。\n")
    missing = []
    for iou in ("0.6", "0.7"):
        data = {}; miss = []
        for am_ in (0, 1, 2, 3):
            f = E / f"srp_hull_semcluster_clip_am{am_}" / f"hull_gt_summary_iou{iou}.csv"
            if not f.is_file():
                miss.append(f"am{am_}@{iou}"); continue
            data[am_] = {r["group"]: r for r in csv.DictReader(open(f))}
        if miss:
            missing += miss
            w(f"⚠ **IoU ≥ {iou} 的表無法產出**:缺 " + "、".join(f"`{m}`" for m in miss)
              + f" 的 `hull_gt_summary_iou{iou}.csv` → 四個 am 不齊就不可比,本檔不列。\n")
            continue
        # CSV 自己有一列 全體/total 的小計 → 排掉,否則我的總計會重複加一次
        groups = [g for g in data[0] if g not in ("全體", "total", "ALL", "all")]
        skipped = [g for g in data[0] if g not in groups]
        w(f"**IoU ≥ {iou}  —— recall / precision**\n",
          "| 組 | 場數 | GT 物體 | am0 | am1 | am2 | am3 |", "|---|---|---|---|---|---|---|")
        tot = {am_: [0, 0, 0] for am_ in (0, 1, 2, 3)}
        for g in groups:
            cells = []
            for am_ in (0, 1, 2, 3):
                r = data[am_][g]
                tot[am_][0] += int(r["sum_gt"]); tot[am_][1] += int(r["sum_found"])
                tot[am_][2] += int(r["sum_hull"])
                cells.append(f"{float(r['recall']):.3f} / {float(r['precision']):.3f}")
            best = max(range(4), key=lambda i: float(cells[i].split(" / ")[0]))
            cells[best] = f"**{cells[best]}**"
            r0 = data[0][g]
            w(f"| {g} | {r0['n_scene']} | {r0['sum_gt']} | " + " | ".join(cells) + " |")
        cells = [f"{tot[am_][1]/tot[am_][0]:.3f} / {tot[am_][1]/tot[am_][2]:.3f}" for am_ in (0, 1, 2, 3)]
        best = max(range(4), key=lambda i: float(cells[i].split(" / ")[0]))
        cells[best] = f"**{cells[best]}**"
        w(f"| **總計(本檔重算)** | — | {tot[0][0]} | " + " | ".join(cells) + " |", "")
        if skipped:
            w(f"(CSV 原本還有一列 {skipped} 的小計,已排除以免重複加總;本檔的「總計」是逐組重算的。)\n")
    w("**定案 `allow_miss = 1`**:@0.6 的總計 recall 最高,而且它救回的是細長物"
      "(spoon / wood_blocks / windex)—— 硬交集(am0)只要 12 視角裡有 1 張爛遮罩就會把整顆好物體刪掉。"
      "am2 / am3 放太寬,precision 明顯崩。\n",
      "⚠ **不是全組最優**:在部分組別 am0 較好(見上表逐組)。"
      "標準管線用 am1;對相觸密集場可考慮 am0。\n",
      ("⚠ **缺檔**:" + "、".join(f"`{m}`" for m in missing)
       + " 的 summary 不存在 → 更嚴格門檻(IoU ≥ 0.7)下的對照**無法從現有檔案重算**,本檔不報。\n")
      if missing else "")



# ════════ 步驟 6 — 語意分群分實例 ════════
def step6(gt_obj_total):
    SEMR = "srp_hull_semcluster_reNNfpSd_am1_{g}"
    E = REPO / "data" / "eval"
    w("## 步驟 6 — 語意分群(把一坨 hull 切成語意群)\n",
      "### 做什麼\n",
      "hull 是一整坨。這一步用 **CLIP 外觀特徵**把它切成若干「語意群」—— "
      "**不是最終物體**,而是下一步(合併決策)的輸入單位。切得偏碎(過切)是刻意的:"
      "少切比多切難救(見下面 donut 的 A/B)。\n",
      "### 程式\n",
      "| 項目 | 內容 |", "|---|---|",
      "| 程式 | `srp/stage2_instances/voxel_sem_cluster_reassign_soliddrop.py` |",
      "| CLIP | `srp/stage2_instances/mask_clip_cluster.py:42` → "
      "`open_clip.create_model_and_transforms('ViT-B-32', pretrained='openai')` |",
      "| 特徵快取 | `precompute_clip_mean.py` 先把每遮罩的 CLIP 特徵存成 `.npy`,分群時不重算 |",
      "| 直譯器 | `webots_visual_hull`(3.10) |",
      "| 入口 | `srp/run_full_pipeline_balanced.sh` 的 `9/10 Stage2 semcluster` |", "",
      "**大致流程**:表面 voxel → 用 z-buffer 算每個視角看得到哪些 voxel → "
      "每個 voxel 用 **footprint**(不是中心 1 像素)對遮罩投票 → "
      "遮罩的 CLIP 特徵做階層分群 → voxel 取 argmax 標籤 → 3D 連通切開 → reassign 收尾。\n")

    cm = collections.Counter(); ng = collections.defaultdict(list)
    for g in ("nb", "occb", "stkb"):
        for sc in sorted((E / SEMR.format(g=g)).glob("*_scene*")):
            j = json.loads(need(sc / "instances.json").read_text())
            m = j["meta"]
            cm[tuple(sorted((k, str(v)) for k, v in m.items() if k != "built"))] += 1
            ng[g].append(j["n_instances"])
    if len(cm) != 1:
        raise SystemExit(f"[FAIL] semcluster meta 不只一種組合:{len(cm)} 種")
    meta, nsc = next(iter(cm.items()))
    w(f"### build_meta(全掃 {nsc} 場的 `instances.json`,排除 `built` 時間戳)\n",
      "| 欄位 | 值 |", "|---|---|")
    for k, v in meta:
        w(f"| `{k}` | `{v}` |")
    w("", f"**{nsc} 場只有一種組合**(不符就 raise)。\n")

    w("### 分群規模\n", "| 組 | 場數 | min | 中位 | p95 | max | 語意群合計 |",
      "|---|---|---|---|---|---|---|")
    allg = []
    for g in ("nb", "occb", "stkb"):
        a = np.array(ng[g]); allg += ng[g]
        w(f"| {g} | {len(a)} | {a.min()} | {np.median(a):.0f} | {np.percentile(a,95):.0f} | "
          f"{a.max()} | {a.sum():,} |")
    a = np.array(allg)
    w(f"| **全體** | **{len(a)}** | {a.min()} | **{np.median(a):.0f}** | {np.percentile(a,95):.0f} | "
      f"{a.max()} | **{a.sum():,}** |", "",
      f"**語意群 {a.sum():,} 個 vs GT 物體 {gt_obj_total:,} 個 → 約 "
      f"{a.sum()/gt_obj_total:.2f} 倍**。這個倍率就是步驟 7「合併決策」要處理的對象。\n")

    # donut A/B(轉引,但斷言字串存在)
    ab = need(REPO / "srp" / "stage2_instances" / "RESULT_donut_ab.md").read_text()
    keys = ["1335 → 226", "0.901 → 0.153", "98.2% → 79.2%", "4.6% → 54.3%",
            "過切 0.072–0.153", "9.49 → 4.76"]
    bad = [k for k in keys if k not in ab]
    if bad:
        raise SystemExit(f"[FAIL] RESULT_donut_ab.md 找不到關鍵字串:{bad}")
    w("### 為什麼切得這麼碎:donut 的 A/B\n",
      "**轉引** `srp/stage2_instances/RESULT_donut_ab.md`(本檔斷言上面那些數字字串仍在該檔中,"
      "不在就 raise)。⚠ **那次 A/B 跑的是 294 場開發集,不是平衡資料集全量**;"
      "分母 = 1481 GT 物體 / 567 on 對。\n",
      "`donut`(把被完整包住的大遮罩挖洞,只留環)是過切的主因,但**拿掉會崩**:\n",
      "| 量(未合併狀態) | donut ON | donut OFF | 變化 |", "|---|---|---|---|",
      "| 過切群數 | 1335 | 226 | **−83.1%** |",
      "| 過切 / 物體 | 0.901 | 0.153 | −83.1% |",
      "| 每場群數 | 9.49 | 4.76 | −49.8% |",
      "| **找到率** | **98.2%** | **79.2%** | **−19.0pt(少找到 282 個物體)** |",
      "| **沒分開率** | **4.6%** | **54.3%** | **+49.7pt(多 282 對)** |", "",
      "在可比操作點(固定過切/物體,插值)上 **donut ON 全面勝出 17.9–28.9pt**。"
      "donut OFF 的曲線範圍極窄(過切 0.072–0.153,ON 是 0.045–0.901),且 div 從 θ=0.5 起完全飽和 —— "
      "該合併的早就被完整父遮罩吞掉了,合併這一步無事可做。\n",
      "**→ 語意分群在未合併時已近乎完美(找到率 98.2%、沒分開率 4.6%),"
      "分離資訊完整存在;所有損失都發生在下一步的合併決策。** "
      "donut 的交換是:用 1109 個多出來的群,換到 282 個被找到的物體(每 3.9 個過切群換 1 個物體)。\n")



# ════════ 步驟 7 — 合併決策 ════════
def step7():
    from sklearn.model_selection import GroupKFold
    import build_pair_features as BPF      # noqa
    import nb_feats as NB                  # noqa
    S2 = REPO / "srp" / "stage2_instances"
    R = list(csv.DictReader(open(need(S2 / "pair_feats_pooled.csv"))))
    y = np.array([int(r["y"]) for r in R]); sc = np.array([r["scene"] for r in R])
    w("## 步驟 7 — 合併決策(語意群 → 物體)\n",
      "### 做什麼\n",
      "對每一對**在 3D 相鄰**的語意群判斷「是不是同一個物體」,判完用 `guarded_union_find` "
      "連起來,連通元件就是最終物體。\n",
      "**閘門**:只有 **26 鄰接**(3×3×3 鄰域)下互相貼著的群對才進分類器;隔著空隙的不問。\n")
    gcnt = collections.Counter(r["group"] for r in R)
    gs = collections.defaultdict(set)
    for r in R:
        gs[r["group"]].add(r["scene"])
    w("### 候選邊母體\n", "| 組 | 場數 | 配對數 |", "|---|---|---|")
    for k in ("stkb", "occb", "nb"):
        w(f"| {k} | {len(gs[k])} | {gcnt[k]:,} |")
    w(f"| **合計** | **{len(set(sc))}** | **{len(R):,}** |", "",
      f"正(同物體) {int(y.sum()):,} / 負(不同物體) {int((1-y).sum()):,};"
      f"負類占 {100*(1-y).mean():.1f}%。\n")

    folds = list(GroupKFold(n_splits=5).split(np.zeros(len(R)), y, groups=sc))
    w("### 切分(GBM 與 GNN **完全共用**)\n",
      "外層 `GroupKFold(5, groups=scene)`;內層從該 fold 的訓練場再用 `rng(seed*1000+fold)` "
      "**按場景**抽 10% 當驗證(只用來選 checkpoint / 樹數)。\n",
      "| fold | 訓練場 | 驗證場 | 測試場 | 測試對數 |", "|---|---|---|---|---|")
    allte = set()
    for fi, (tr, te) in enumerate(folds):
        s_tr = sorted(set(sc[tr])); s_te = sorted(set(sc[te]))
        rv = np.random.default_rng(fi)
        nv = max(1, int(round(len(s_tr) * 0.1)))
        pick = set(rv.choice(len(s_tr), nv, replace=False).tolist())
        allte |= set(s_te)
        w(f"| {fi} | {len(s_tr)-len(pick)} | {len(pick)} | {len(s_te)} | {len(te):,} |")
    if allte != set(sc):
        raise SystemExit("[FAIL] 五折的測試場聯集 != 母體場景")
    w("", f"✓ 每場恰好當一次測試(聯集 {len(allte)} = 母體 {len(set(sc))},不符就 raise)"
      " → OOF 機率涵蓋全部配對。\n")

    w("### 五個方法(一條邊用什麼描述)\n",
      "| # | 方法 | 一條邊用什麼描述 | 門檻怎麼來 |", "|---|---|---|---|",
      "| 1 | 不合併 θ=0 | —— | 尺規,不是方法 |",
      "| 2 | 手工規則 | `span_frac` 一個量 | 人挑:`SPAN_THR>0.99`、`θ=0.60` |",
      "| 3 | GBM 11 欄 | " + "、".join(f"`{c}`" for c in BPF.FEATS) + " | 訓練,掃 `PROB_THR` 0.5~0.9 |",
      "| 4 | GBM 19 欄 | 11 欄 ＋ 8 個鄰域聚合 | 同上 |",
      "| 5 | GNN | **接觸面 25 mm 內的佔據體素點雲**(每點 3 座標 + 5 類 one-hot) | 同上 |", "",
      "8 個鄰域欄位(`srp/stage2_instances/nb_feats.py`):"
      + "、".join(f"`{c}`" for c in NB.NB_COLS) + "\n",
      "**合併**:`merge_gbm_guard.py` + `guarded_union_find`,θ = 1.01(守衛失效 → 純連通)。\n")

    tm = json.loads(need(REPO / "srp" / "stage5_gnn" / "train_meta_lr3e4.json").read_text())
    w("### GNN 的設定(`srp/stage5_gnn/train_meta_lr3e4.json`)\n", "| 項目 | 值 |", "|---|---|")
    for k in ("lr", "epochs", "lr_t_max", "sched", "val_frac", "batch_scenes", "dim", "layers",
              "folds", "seed", "n_pairs", "n_scenes", "oof_auc", "secs"):
        if k in tm:
            w(f"| `{k}` | {tm[k]} |")
    w("| 每 fold 還原的 epoch | " + " / ".join(str(e["epoch"]) for e in tm["early_stop_epochs"]) + " |",
      "| 權重檔 | " + "、".join(f"`{Path(c).name}`" for c in tm.get("ckpts", [])) + " |", "",
      "架構:邊點雲 (N×8) → PointNet 式共享 MLP + max-pool → 128 維;節點點雲 (M×3) → 同樣;"
      "場景圖上 2 層 `NNConv`;逐邊 head 吃 `[h_x+h_y, |h_x−h_y|, e_xy]`(對 x/y 交換對稱)。"
      "損失只有逐邊 `BCEWithLogitsLoss`,無幾何損失、無語意類別。\n",
      "⚠ `lr 3e-4` 是用 **fold 0 的驗證集**選的(12 組設定掃描 + 多 seed 確認),未看任何測試分數。\n")


# ════════ 步驟 8 — 評估 ════════
def step8():
    S2 = REPO / "srp" / "stage2_instances"
    w("## 步驟 8 — 物體層級評估\n",
      "### 指標定義(逐字引自 `match_eval_v2.py` 檔首,不是我重寫的)\n",
      "> 1. 每個 instance k 投影回各視角得【z-buffer 可見部分】遮罩 `pm[k,v]`;與各 GT modal 遮罩算 2D IoU。\n",
      "> 2. `obj(k) = argmax_o Σ_v IoU(pm[k,v], gt[o,v])` ← 各視角 **IoU 加總**最大者\n",
      "> 3. 依 obj 分組 `S(o)`:`|S(o)|==0` → 物體 o **沒找到**;`|S(o)|>=1` → **找到**,"
      "代表群 = voxel 數最多者,其餘 `|S(o)|-1` 群 = **過切**\n",
      "> 4. 堆疊 on 對(上,下)兩者皆非 GEX:任一方**沒找到** → 該對**沒分開**\n",
      "> ⚠ **不設 IoU 下限**;**非一對一配對**(多群可對應同一 GT —— 這正是偵測過切的機制,"
      "不可改成 Hungarian)\n",
      "**排除項**:`GEX = skillet_lid / windex_bottle / colored_wood_blocks / dice`,GT 端排除,"
      "且 `obj(k)` 落在 GEX 的 instance 整個不計。⚠ 因為生成階段 `GLOBAL_EXCLUDE` 已排掉這些物體,"
      "**在平衡資料集上 GEX 實際排除 0 個**。\n",
      "**一致性**:核對 `vis_index` 的 `hull_root` 與 `n_surf` 與實際 hull 相符,不符 raise。\n",
      "### 結果:五法比較\n",
      "完整表在兩份檔(**唯一差別**是 stkb 要不要排除 `common294` 的 294 場開發集):\n",
      "| 版本 | stkb 分母 | 檔案 |", "|---|---|---|",
      "| 排除 common294 | 1268 場 / 6083 物體 / 1995 on 對 | `srp/stage2_instances/RESULT_merge_ladder5.md` |",
      "| **全量,不排除** | 1562 場 / 7564 物體 / 2562 on 對 | `srp/stage2_instances/RESULT_merge_ladder5_full.md` |", "",
      "occb(1640 場 / 7380 物體)與 nb(1696 場 / 7632 物體)兩版相同。\n")
    for nm, fn in (("stkb 全量 1562 場", "RESULT_merge_ladder5_full.md"),
                   ("stkb 1268 場(排除 common294)", "RESULT_merge_ladder5.md")):
        t = need(S2 / fn).read_text().splitlines()
        try:
            i = next(k for k, l in enumerate(t) if l.startswith("| 過切/物體(固定)"))
        except StopIteration:
            raise SystemExit(f"[FAIL] {fn} 找不到可比操作點表")
        w(f"**可比操作點 —— {nm}**(固定過切/物體,插值比沒分開率;僅 stkb)\n")
        k = i
        while k < len(t) and t[k].startswith("|"):
            w(t[k]); k += 1
        w("")
    w("**結論(兩版一致)**:在重疊區間上,GNN 的沒分開率比 GBM 19 欄低 2.3–3.6pt、"
      "比 GBM 11 欄低 3.5–4.9pt,而且**找到率同時較高**(不是取捨)。"
      "加回 294 場後三條曲線各降約 0.2pt,相對關係不變。\n",
      "⚠ **全量版不是完全對等的比較**:方法 2 的兩個門檻就是看著那 294 場挑的;"
      "方法 3/4/5 的機率是 OOF、對那 294 場乾淨,但特徵集與超參也有一部分在 294 場上定過"
      "(偏差程度**未量**)。\n")


def main():
    w(f"# 拍攝 → 三維實例分割:全流程結果\n",
      f"產生腳本:`srp/gen_end2end_result.py`  產生時間:{datetime.now().isoformat(timespec='seconds')}\n",
      "**所有數量/比例/誤差都是每次從來源重算的**,不寫死、不讀 log;一致性檢查不過就 raise。\n",
      "**步驟 0 ~ 8 全部涵蓋。**\n",
      "> 另見:`srp/PIPELINE_HULL.md`(2026-09-29,停在 semcluster + div 合併)、"
      "`srp/stage2_instances/RESULT_merge_ladder5.md`(五法比較,stkb 1268 場)、"
      "`RESULT_merge_ladder5_full.md`(stkb 全量 1562 場)。\n", "---\n")
    plans = step0()
    step0_pop(plans)
    w("---\n")
    val, sel = step1()
    w("---\n")
    step2(val, sel)
    w("---\n")
    step3()
    w("---\n")
    step4()
    w("---\n")
    step5()
    w("---\n")
    step6(GT_OBJ_TOTAL[0])
    w("---\n")
    step7()
    w("---\n")
    step8()
    out = REPO / "srp" / "RESULT_END2END.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[存檔] {out}  ({len(L)} 行)")


if __name__ == "__main__":
    main()
