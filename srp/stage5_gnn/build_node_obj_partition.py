#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""build_node_obj_partition.py — 複製自 build_node_obj.py(原檔不改),唯一差別:GT = srp_hull_gtbboxgrow_bgonly_am1(新 hull 上的長框)。★ 新檔(2026-12-18,使用者同意規格)。
--- 原 docstring ---
build_node_obj.py — 每個圖節點(群)的訓練用物體編號(GT 長框多數決),供 MALIS 損失的節點對標籤使用。

★ 新檔(2026-11-29,使用者同意 MALIS 規格)。不改圖檔;寫 data/eval/<圖目錄>_nodeobj/<場>.npz(已存在 raise)。
定義與 build_graph_v3/_mvssurf 的 e_y 相同:群 voxel 在 srp_hull_gtbboxgrow_am1 標籤 1..N 的多數決 → 物體編號;
  沒有長框標籤 → −1;物體為 GEX(skillet_lid/windex_bottle/colored_wood_blocks/dice)→ −2。
一致性(raise):每條 e_y ∈ {0,1} 的邊,e_y 必須 == (兩端物體編號相同);−1/−2 的邊兩端至少一個 −1/−2。
用法:build_node_obj.py <圖目錄名> <群 root 前綴(接 _<g>)> <場...>
"""
import json, re, sys
from datetime import datetime
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]; EV = R / "data" / "eval"
GDIR, BASE = sys.argv[1], sys.argv[2]; OUT = EV / f"{GDIR}_nodeobj"; OUT.mkdir(exist_ok=True)
GEX = {"skillet_lid", "windex_bottle", "colored_wood_blocks", "dice"}
for sc in sys.argv[3:]:
    out = OUT / f"{sc}.npz"
    if out.exists(): raise FileExistsError(out)
    g = re.match(r"([a-z]+)\d_", sc).group(1)
    G = np.load(EV / GDIR / f"{sc}.npz"); gid = G["n_gid"]
    lab = np.load(EV / f"{BASE}_{g}" / sc / "instances.npz")["labels"]
    gz = np.load(EV / "srp_hull_gtbboxgrow_bgonly_am1" / sc / "instances.npz"); i2n = {int(k): v for k, v in json.loads(str(gz["build_meta"]))["labelmap"].items()}; N = len(i2n); gl = gz["labels"]
    obj = []
    for k in gid:
        t = gl[lab == int(k)]; t = t[(t >= 1) & (t <= N)]
        if not t.size: obj.append(-1); continue
        o = int(np.bincount(t).argmax()); obj.append(-2 if i2n[o].split("_", 1)[-1] in GEX else o)
    obj = np.array(obj, np.int32)
    for a, b, y in zip(G["e_src"], G["e_dst"], G["e_y"]):
        oa, ob = obj[a], obj[b]
        if y in (0, 1):
            if oa < 0 or ob < 0 or int(oa == ob) != int(y): raise AssertionError(f"{sc}: e_y {y} 與節點物體 {oa},{ob} 不符")
        elif oa >= 0 and ob >= 0: raise AssertionError(f"{sc}: e_y {y} 但兩端都有物體")
    np.savez_compressed(out, n_obj=obj, n_gid=gid, build_meta=json.dumps(dict(script="srp/stage5_gnn/build_node_obj_partition.py", when=datetime.now().isoformat(timespec="seconds"),
                        graph=GDIR, base=BASE, gt="srp_hull_gtbboxgrow_bgonly_am1", rule="長框多數決;−1 無;−2 GEX"), ensure_ascii=False))
    print(sc, len(gid), flush=True)
