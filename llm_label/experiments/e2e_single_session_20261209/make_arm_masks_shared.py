#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""make_arm_masks_shared.py — 把「新平衡資料集共用的 12 視角手臂剪影」存成一份正式產物。★ 新檔（2026-12-09，SPEC_stage4_runtime_flow.md 一、資料分類）。
來源：data/eval/srp_arm_masks/<場>/view_*_arm.png（arm_silhouette.py 每場各存一份）。
先驗證：nb／occb／stkb 全部場景（2026-12-09 盤點 4898 場）每場恰好 12 張、檔名集合相同、同一視角 md5 全部相同 → 才寫出；任何不符就停止。
輸出：data/eval/srp_arm_masks_shared_balanced_n12/view_*_arm.png ＋ build_meta.json（來源場數、md5、代表場）。
用途：單次開啟流程不再渲染剪影，直接讀這份（同現行管線讀到的內容）。"""
import hashlib, json, re, shutil
from datetime import datetime
from pathlib import Path

REPO = Path("/home/cho/webots_program_arm")
SRC = REPO / "data" / "eval" / "srp_arm_masks"
OUT = REPO / "data" / "eval" / "srp_arm_masks_shared_balanced_n12"
if OUT.exists():
    raise FileExistsError(OUT)
scenes = sorted(p for p in SRC.iterdir() if re.fullmatch(r"(nb|occb|stkb)\d_scene\d+", p.name))
names, md5 = None, {}
for s in scenes:
    fs = sorted(f.name for f in s.glob("view_*_arm.png"))
    if len(fs) != 12:
        raise SystemExit(f"{s.name} 有 {len(fs)} 張")
    if names is None:
        names = fs
    elif fs != names:
        raise SystemExit(f"{s.name} 檔名集合不同")
    for f in fs:
        h = hashlib.md5((s / f).read_bytes()).hexdigest()
        if md5.setdefault(f, h) != h:
            raise SystemExit(f"{s.name}/{f} md5 不同")
OUT.mkdir(parents=True)
ref = scenes[0]
for f in names:
    shutil.copy2(ref / f, OUT / f)
(OUT / "build_meta.json").write_text(json.dumps(dict(
    script="llm_label/experiments/e2e_single_session_20261209/make_arm_masks_shared.py", built=datetime.now().isoformat(timespec="seconds"),
    source=str(SRC.relative_to(REPO)), n_scenes_checked=len(scenes), groups="nb/occb/stkb（新平衡資料集）", copied_from=ref.name,
    rule="每場 12 張、檔名相同、同視角 md5 全同才寫出", md5=md5, views=names), indent=1, ensure_ascii=False))
print(f"驗證 {len(scenes)} 場 × 12 視角 md5 全同 → {OUT}")
