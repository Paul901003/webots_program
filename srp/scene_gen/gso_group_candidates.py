#!/usr/bin/env python3
"""gso_group_candidates.py — 把尺寸落在 38 個可搬 YCB 外框範圍內的 GSO 模型,依名稱分組,供使用者決定哪些組排除。

★ 新檔(2026-12-07,使用者同意分組)。分組只依名稱/描述的關鍵字(下方 RULES,按順序第一個命中者為組),是 Claude 的判斷,不是官方類別(GSO metadata categories 為空)。
輸入:srp/scene_gen/gso/gso_size_table.csv、ycb_movable_size.csv(gso_size_table.py 產)
尺寸條件:三邊排序後 d1、d2、d3 各自落在 38 個可搬 YCB 的 [最小, 最大] 內(來自資料,不另訂門檻)。
輸出(已存在 raise):srp/scene_gen/gso/gso_candidates_grouped.csv(name, description, group, d1_m, d2_m, d3_m)
"""
import csv, re
from pathlib import Path
D = Path(__file__).resolve().parent / "gso"
RULES = [
    ("鞋子", r"tieks|boat_shoe|reebok|asics|sandal|chukka|bahama|angelfish|ballet_flats"),
    ("墨水匣/標籤帶", r"ink_cartridge|ink_ink|labelworks|chromalife|pixma|remanufactured"),
    ("布料/軟質/充氣", r"washcloth|towels|neck_rest|armband|plush|pencil_case"),
    ("保健品瓶", r"dophilus|coq10|lutein|glucosamine|tyrosine|lactoferrin|mastic|theanine|inositol|quercetin|krill|folic|germanium|nattomax|^mk7$|^5_htp|beta_glucan|bifidus|blackcurrant|borage|hyaluronic|phosphomega|prostate|sleep_optimizer|same_200|qabsorb|qhpomegranate|jarrosil|saccharomyces|twinlab|xyli|dim_cdg|womens_multi|elderberry|supplements|phillips"),
    ("保養/化妝/美髮", r"perricone|perricoen|marc_anthony|just_for_men|kotex"),
    ("食品/飲料包裝", r"nestl|nescafe|nips|crunch|kcup|coffee_medium|cloud_cakes|herring|fondant|sprinkles|weston|orbit|fruit_snacks|crackers|raisinets|coffeecake|nesquik|don_francisco|swiss_miss|diaper"),
    ("餐具/廚具/花盆", r"mug|bowl|ramekin|saucer|butter_dish|soap_dish|spoon_rest|ecoforms|planter|flower_pot|electric_pot|toothbrush_holder|spatula|can_opener|snack_catcher|squirt_strain|bundt"),
    ("電子產品/配件", r"3dsxl|2ds|hard_drive|storage|hdd|mouse(?!_pw)|speaker|nikon|flashlight|cable|alarm_clock|instax|light_bulbs|wall_mount|wireless_plus"),
    ("遊戲卡匣/光碟/書/盒裝軟體", r"nintendo_64|nintendo_3ds|3ds_game|super_nintendo|dvd|sony_acid|sony_downloadable|eat_to_live|card_game|invitation_kit"),
    ("文具/膠帶/美勞", r"crayola|tape|antislip|letter_holder"),
    ("玩具/公仔/模型", r"dollhouse|figure|schleich|turtles|ninja|lego|thomas|dino|racer|rattle|car|train|boat|helicopter|airplane|truck|engine|doll|grandfather|grandmother|zoo|farm_animal|roller|lacing|ladybug|maraca|whistle|stacking|puppy|squirrel|squirtin|wiggle|rolling_lion|baby_car|rescue_crew|construction|reef|shark|horse|pets_accessories|kong|fruity_friends|tricycle|abc|vegetable_set|sandwich_meal|steak_set|bagel|measuring_tape|moving_mouse|mini_roller|toysmith|triceratops|android"),
]


def main():
    out = D / "gso_candidates_grouped.csv"
    if out.exists():
        raise SystemExit(f"[FAIL] {out} 已存在")
    G = list(csv.DictReader(open(D / "gso_size_table.csv"))); Y = list(csv.DictReader(open(D / "ycb_movable_size.csv")))
    ks = ("d1_m", "d2_m", "d3_m"); lo = {k: min(float(r[k]) for r in Y) for k in ks}; hi = {k: max(float(r[k]) for r in Y) for k in ks}
    C = [r for r in G if all(lo[k] <= float(r[k]) <= hi[k] for k in ks)]
    rows = []
    for r in C:
        n = r["name"].lower(); g = next((name for name, pat in RULES if re.search(pat, n)), "未分組")
        rows.append(dict(name=r["name"], description=r["description"], group=g, d1_m=r["d1_m"], d2_m=r["d2_m"], d3_m=r["d3_m"]))
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(sorted(rows, key=lambda x: (x["group"], x["name"])))
    print(len(C), "個尺寸合格")


if __name__ == "__main__":
    main()
