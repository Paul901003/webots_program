#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""diag_infeasible_height.py — 診斷（不改流程）：不可行任務中扁平物與 cracker_box 的各候選，以 oracle 同一套公式（grasp_gen.pad_min_z、TABLE_CLEAR、MIN_OVERLAP、D_STEP）
離線算「連續上抬下是否存在合法指墊高度」與「5 mm 步進後指墊最低點是否落在範圍內」。不呼叫 MoveIt。使用者 2026-10-30 確認。"""
import json,sys,collections
from pathlib import Path
import numpy as np
REPO=Path("/home/cho/webots_program_arm"); sys.path.insert(0,str(REPO/"llm_label/exec"))
import grasp_gen as GG, grasp_gen_v3 as GG3, stage1d_shortside as D
R=json.load(open(REPO/"data/eval/llm_label_plan_intrinsic_infeasible/result.json"))
FLAT={"030_fork","040_large_marker","031_spoon","042_adjustable_wrench","032_knife","003_cracker_box"}
cache={}
for r in R["results"]:
    if r["graspable"] or r["gt_name"] not in FLAT: continue
    sc,x=r["scene"],r["target"]
    if sc not in cache: cache[sc]=GG3.load_scene(sc)
    sg,meshes,names=cache[sc]; m=meshes[x]; c=np.array(sg["nodes"][x]["centroid_m"])
    top=float(m.vertices[:,2].max()); bot=float(m.vertices[:,2].min())
    cands,_=GG.candidates(m,c)
    print(f"== {sc} O{x} {r['gt_name']} 場景中 z 範圍 {bot*100:.2f}~{top*100:.2f} cm；oracle 結果 {r['summary']['cand_outcomes']}")
    for cd in cands:
        if "skipped" in cd: print(f"   {cd['axis']} 寬 {cd['width']*100:.1f} cm 略過"); continue
        u,a=cd["u"],cd["a"]
        e=D.entry_point(m.convex_hull,c,u); g0=e+float(min(GG.PAD_HALF,np.linalg.norm(c-e)))*u
        pz=lambda d: GG.pad_min_z(g0+np.array([0,0,d]),u,a)
        # 連續上抬下的合法區間（pad_min_z 隨 d 線性）
        z0=pz(0.0); lo=GG.TABLE_CLEAR; hi=top-GG.MIN_OVERLAP
        dmin=max(0.0,lo-z0); dmax=hi-z0
        exists=dmax>=dmin
        # oracle 實際步進
        d=0.0
        while pz(d)<GG.TABLE_CLEAR: d+=GG.D_STEP
        step_ok=pz(d)<=hi
        print(f"   {cd['axis']} θ={cd['theta']:.0f} h{cd['h_sign']:+d}：指墊最低點允許 {lo*1000:.1f}~{hi*1000:.1f} mm；"
              f"連續上抬有合法高度={'是' if exists else '否'}；oracle 5mm 步進後指墊最低點 {pz(d)*1000:.1f} mm → {'在範圍內' if step_ok else '超出(判找不到高度)'}")
