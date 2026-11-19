"""formal_pool.py — 正式出題的物體池與場景池（TASK_SPEC.md §1、§2，使用者 2026-11-15 定案）。
場景池規則：annotations.json 的 ycb 類別（supercategory == "ycb"）∪ gt.json objects_full 全部 ∈ 可搬 ∪ 旁觀。
兩者不一致的場景（2026-11-16 實測只有 nb6_scene0111：racquetball 只在 annotations）若被留下就 raise（該場含 power_drill，本就排除）。
重算後斷言等於 §2 表格（EXPECT），不符就 raise。
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "srp" / "io"))
from labels import label_dir  # noqa: E402

MOVABLE = (
    "003_cracker_box", "004_sugar_box", "008_pudding_box", "009_gelatin_box", "036_wood_block", "061_foam_brick", "077_rubiks_cube",
    "026_sponge",
    "002_master_chef_can", "005_tomato_soup_can", "007_tuna_fish_can", "010_potted_meat_can", "006_mustard_bottle", "021_bleach_cleanser",
    "011_banana", "012_strawberry", "013_apple", "014_lemon", "015_peach", "016_pear", "017_orange", "018_plum",
    "054_softball", "055_baseball", "056_tennis_ball", "057_racquetball", "058_golf_ball",
    "025_mug",) + tuple(f"065-{c}_cups" for c in "abcdefghij")
BYSTANDER = ("024_bowl", "029_plate", "053_mini_soccer_ball", "071_nine_hole_peg_test")
# STACK_BASE ∩（可搬∪旁觀）（TASK_SPEC §4；STACK_BASE 來源 controllers/ycb_supervisor/config.py）
B_TYPES = ("002_master_chef_can", "003_cracker_box", "004_sugar_box", "005_tomato_soup_can", "007_tuna_fish_can", "008_pudding_box",
           "009_gelatin_box", "010_potted_meat_can", "026_sponge", "036_wood_block", "061_foam_brick", "071_nine_hole_peg_test",
           "077_rubiks_cube")
EXPECT = {"nb": {3: 193, 4: 148, 5: 107, 6: 67}, "occb": {3: 327, 4: 298, 5: 277, 6: 255}, "stkb": {3: 133, 4: 254, 5: 170, 6: 264}}

assert len(MOVABLE) == 38 and len(set(MOVABLE)) == 38 and len(BYSTANDER) == 4 and len(B_TYPES) == 13


def check_b_types():
    sys.path.insert(0, str(REPO / "controllers" / "ycb_supervisor"))
    import config  # noqa: E402
    sb = {k for k in config.STACK_BASE}
    got = tuple(sorted(n for n in sb if n in MOVABLE or n in BYSTANDER))
    if got != tuple(sorted(B_TYPES)):
        raise RuntimeError(f"STACK_BASE∩池 {got} != B_TYPES")


def scene_pool(group):
    pool = set(MOVABLE) | set(BYSTANDER)
    out = {}
    for n in (3, 4, 5, 6):
        d = REPO / "data" / "labels" / group / str(n)
        kept = []
        for p in sorted(x for x in d.iterdir() if x.is_dir()):
            sc = p.name
            ann = json.loads((label_dir(sc) / "actual" / "annotations.json").read_text())
            objs = {c["name"] for c in ann["categories"] if c["supercategory"] == "ycb"}
            full = set(json.loads((label_dir(sc) / "scene_graph_gt" / "gt.json").read_text())["objects_full"])
            if (objs | full) <= pool:
                if objs != full:
                    raise RuntimeError(f"{sc}: annotations ycb {sorted(objs)} != objects_full {sorted(full)}，且被留在場景池")
                kept.append(sc)
        if len(kept) != EXPECT[group][n]:
            raise RuntimeError(f"{group} N{n}: {len(kept)} != {EXPECT[group][n]}")
        out[n] = kept
    return out
