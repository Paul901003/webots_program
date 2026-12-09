"""gso_review_sup — GSO 候選逐一目視（srp/scene_gen/gso/SPEC_gso_review.md；2026-12-09）。★ 新檔。
讀 srp/scene_gen/gso/gso_review.csv 的順序；模型 data/assets/gso/<name>/meshes/model.obj＋materials/textures/texture.png（gso_fetch.py 下載）。
物體：Solid＋Shape（PBRAppearance baseColorMap＋Mesh，同 srp_hull_viz.ycb_vrml 寫法），放 (0.35, 0, -minz)（OBJ 頂點最低點貼地、不轉向）；無 Physics。
參考：YCB 005_tomato_soup_can 放 (0.35, 0.25)，同樣底貼地。
鍵盤（先點一下 3D 畫面）：N 下一個、P 上一個。起始 idx＝環境變數 GSO_REVIEW_START（預設 1）。畫面左上顯示 idx／名稱／描述／分組／三邊。
模型檔不存在就顯示「未下載」，不 raise（還沒下載完也能看已下載的）。
"""
import csv
import os
from pathlib import Path

from controller import Supervisor

REPO = Path(__file__).resolve().parents[2]
CSV = REPO / "srp" / "scene_gen" / "gso" / "gso_review.csv"
ASSET = REPO / "data" / "assets" / "gso"
YCB = REPO / "urdfs" / "ycb_assets" / "005_tomato_soup_can" / "google_16k"
CENTER = (0.35, 0.0)


def minz(obj):
    m = None
    with open(obj, "rb") as f:
        for line in f:
            if line.startswith(b"v "):
                z = float(line.split()[3]); m = z if m is None or z < m else m
    return m


def solid(name, x, y, obj, tex):
    z = -minz(obj)
    return (f'DEF {name} Solid {{ translation {x} {y} {z:.5f} name "{name}" children [ Shape {{ '
            f'appearance PBRAppearance {{ baseColorMap ImageTexture {{ url [ "{tex}" ] }} roughness 1 metalness 0 }} '
            f'geometry Mesh {{ url [ "{obj}" ] }} }} ] }}')


sv = Supervisor(); ts = int(sv.getBasicTimeStep())
rows = list(csv.DictReader(open(CSV, encoding="utf-8-sig")))
root = sv.getRoot().getField("children")
root.importMFNodeFromString(-1, solid("YCB_REF", CENTER[0], 0.25, YCB / "textured.obj", YCB / "texture_map.png"))
kb = sv.getKeyboard(); kb.enable(ts)
i = max(0, min(len(rows) - 1, int(os.environ.get("GSO_REVIEW_START", "1")) - 1))


def show(i):
    old = sv.getFromDef("GSO_OBJ")
    if old is not None:
        old.remove()
    r = rows[i]; obj = ASSET / r["name"] / "meshes" / "model.obj"; tex = ASSET / r["name"] / "materials" / "textures" / "texture.png"
    head = f'[{r["idx"]}/{len(rows)}] {r["name"]}'
    if obj.exists() and tex.exists():
        root.importMFNodeFromString(-1, solid("GSO_OBJ", CENTER[0], CENTER[1], obj, tex)); st = ""
    else:
        st = "  （未下載）"
    txt = (f'{head}{st}\n{r["description"]}\n{r["group"]}  三邊 {float(r["d1_m"])*100:.1f} × {float(r["d2_m"])*100:.1f} × {float(r["d3_m"])*100:.1f} cm\n'
           f'N 下一個 / P 上一個（先點 3D 畫面）；右邊罐頭＝YCB 番茄湯罐')
    sv.setLabel(0, txt, 0.01, 0.01, 0.07, 0xFFFF00, 0.0, "Arial")
    print(head + st, flush=True)


show(i); prev = -1
while sv.step(ts) != -1:
    k = kb.getKey()
    if k == prev:
        continue
    prev = k
    if k in (ord("N"), ord("P")):
        i = (i + (1 if k == ord("N") else -1)) % len(rows); show(i)
