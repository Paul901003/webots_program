"""ycb_multicam_capture_empty — = ycb_multicam_capture,唯一差別:load_all_scenes 多讀 data/scene_plans/empty_scene_plan.json。
★ 新檔(2026-12-17):拍空場景(無物體)供背景相減。原 controller 不改;world 用 worlds/ycb_multicam_capture_empty.wbt
(= ycb_multicam_capture.wbt 只改 controller 名)。用法同 run_capture_balanced.sh:
  MULTICAM_VIEWPOINTS=selected_viewpoints_multi_n12_x+035.json MULTICAM_SCENE=empty_scene0001 \
  MULTICAM_ROOT=$PWD/data/captures_fast SKIP_DEPTH=1 webots --batch --minimize --stdout --stderr worlds/ycb_multicam_capture_empty.wbt
"""
import json, os, sys
ORIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ycb_multicam_capture")
sys.path.insert(0, ORIG)
import ycb_multicam_capture as MC   # noqa: E402

_orig_load = MC.load_all_scenes


def load_all_scenes():
    scenes = _orig_load()
    pf = os.path.join(MC.DATA_DIR, "scene_plans", "empty_scene_plan.json")
    for sc in json.load(open(pf, encoding="utf-8"))["scenes"]:
        if sc["scene_name"] in scenes:
            raise RuntimeError(f"場景名重複: {sc['scene_name']}")
        scenes[sc["scene_name"]] = sc
    return scenes


MC.load_all_scenes = load_all_scenes
if __name__ == "__main__":
    MC.main()
