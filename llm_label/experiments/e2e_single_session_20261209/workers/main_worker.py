#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""main_worker.py — 主計算常駐程序（★ 新檔 2026-12-09，SPEC_stage4_runtime_flow.md）。webots_visual_hull 環境。
啟動（init，拍照同時進行）：
  1. 環境變數：每一步照上一版該步子程序的 env（基本 env＋該步額外 env，STEP_ENV），步驟結束還原（包裝檔自己改的 env 也還原）。
  2. 共用手臂剪影（data/eval/srp_arm_masks_shared_balanced_n12，make_arm_masks_shared.py 產、驗 4898 場 md5 全同）
     複製到 run/data/eval/srp_arm_masks/<場>/ → 取代上一版第 2 步渲染。
  3. 預載 torch／CUDA、CLIP ViT-B-32 openai（所有步驟用的都是這一個；open_clip.create_model_and_transforms 加快取，回傳同一份模型）。
指令 {"cmd":"step","name":…}：在本程序內以 runpy 執行與上一版相同的原程式／包裝檔、相同參數（STEPS）；
  ★ 每步開始前把專案模組（檔案在 /home/cho/webots_program*，本目錄 workers/ 除外）從 sys.modules 清掉 → 等同上一版每步新程序重新 import；
    只有第三方函式庫（torch、open_clip…）與已載入的 CLIP 模型保留。（2026-12-09 c1 第一次：不清時第 12 步 import 的 pp_bbox_build 吃到
    第 10 步改過的 build_sg_pred_bbox.EVAL，TASKS 指到 run 目錄，第 13 步找不到題目檔。）
  執行時暫時把腳本所在目錄放在 sys.path[0]（同「python 腳本」啟動）、cwd＝/home/cho/webots_program（同上一版）。
  第 9 步上一版設 OMP_NUM_THREADS=2 → 這裡在該步期間以 threadpoolctl＋torch.set_num_threads 限 2 執行緒，結束還原。
{"cmd":"modules"}：回傳目前已載入的專案模組檔案路徑（備查）。"""
import os, runpy, shutil, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _proto  # noqa: E402

WP = Path("/home/cho/webots_program")
HERE = Path(__file__).resolve().parents[1]
WRAP = HERE / "wrap"
ARM_SHARED = Path("/home/cho/webots_program_arm/data/eval/srp_arm_masks_shared_balanced_n12")
TAG = "occmalisBCEmpdp005"


def base_env(run):   # 同 e2e_perception.py 給每步子程序的 env
    return dict(E2E_RUN=str(run), CUDACXX="/usr/local/cuda-12.6/bin/nvcc", PYTHONUNBUFFERED="1")


def step_env(run, name):   # 同 e2e_perception.py 的各步額外 env（只有 3a 有）
    ev = run / "data" / "eval"
    if name == "3a_hull":
        return dict(SAM_ROOT=str(ev / "mobilesamv2_fast"), CAPTURES_ROOT=str(run / "data" / "captures_fast"), ARM_MASK_ROOT=str(ev / "srp_arm_masks"))
    return {}


def steps(run, sc):
    hull = str(run / "data" / "eval" / "srp_hull_mv2_v12_am1")
    return {
        "3a_hull": (WP / "srp/stage1_hull/run_scene.py", [sc, "--num-views", "12", "--allow-miss", "1", "--root", hull]),
        "3b_surface": (WP / "srp/stage2_instances/add_surface_mask.py", [sc, "--root", hull]),
        "5_mvs_surface": (WRAP / "w_mvs_surface_hull.py", [sc]),
        "6_sem_cluster": (WRAP / "w_voxel_sem_cluster_mvssurf.py", [sc]),
        "7_graph": (WRAP / "w_build_graph_mvssurf_occ.py", [sc]),
        "8_score": (HERE / "e2e_score_edges.py", [sc]),
        "9_merge_bbox": (WRAP / "w_merge_bbox.py", [sc]),
        "10_scene_graph": (WRAP / "w_build_sg_pred_bbox.py", [sc]),
        "11_export_inst_masks": (WRAP / "w_export_inst_masks.py", [sc]),
        "12_pp_bbox_build": (WRAP / "w_pp_bbox_build.py", [sc]),
        "13_clipnames": (WRAP / "w_clipnames_bbox.py", [sc]),
    }


def init():
    run = Path(os.environ["E2E_RUN"]).resolve(); sc = os.environ["E2E_SCENE"]
    for k in ("FORCE", "FORCE_FEAT", "MIN_VOX", "NEST_THR", "DROP_ARM", "ARM_DROP_THR", "DEBIAS", "VOTE", "OUT_ROOT", "IN_ROOT", "IN_ROOT_MAP", "OMP_NUM_THREADS"):
        if k in os.environ:
            raise RuntimeError(f"不接受外部 env {k}")
    os.environ.update(base_env(run)); os.chdir(WP)
    dst = run / "data" / "eval" / "srp_arm_masks" / sc
    dst.mkdir(parents=True, exist_ok=False)
    views = sorted(f for f in ARM_SHARED.glob("view_*_arm.png"))
    if len(views) != 12:
        raise RuntimeError(f"共用剪影 {len(views)} 張")
    for f in views:
        shutil.copy2(f, dst / f.name)
    import torch
    import open_clip
    torch.zeros(1, device="cuda")
    cache, orig = {}, open_clip.create_model_and_transforms

    def cached(arch, pretrained=None, **kw):
        key = (arch, pretrained, tuple(sorted(kw.items())))
        if key not in cache:
            m, a, b = orig(arch, pretrained=pretrained, **kw); cache[key] = (m.to("cuda").eval(), a, b)
        return cache[key]
    open_clip.create_model_and_transforms = cached
    cached("ViT-B-32", pretrained="openai")
    return dict(run=run, sc=sc, steps=steps(run, sc), cache=cache, done=[])


def step(st, d):
    name = d["name"]; path, args = st["steps"][name]
    if name in st["done"]:
        raise RuntimeError(f"{name} 已執行過")
    import torch
    for k in [k for k, m in list(sys.modules.items()) if str(getattr(m, "__file__", "") or "").startswith("/home/cho/webots_program")
              and not str(m.__file__).startswith(str(Path(__file__).resolve().parent))]:
        del sys.modules[k]
    old_env = dict(os.environ); os.environ.update(step_env(st["run"], name))
    old_argv, old_path0, nthr = sys.argv, list(sys.path), torch.get_num_threads()
    sys.argv = [str(path)] + args; sys.path.insert(0, str(path.parent))
    lim = None
    try:
        if name == "9_merge_bbox":
            from threadpoolctl import threadpool_limits
            lim = threadpool_limits(2); torch.set_num_threads(2); os.environ["OMP_NUM_THREADS"] = "2"
        try:
            runpy.run_path(str(path), run_name="__main__")
        except SystemExit as e:
            if e.code not in (None, 0):
                raise RuntimeError(f"{name} SystemExit({e.code})")
    finally:
        if lim is not None:
            lim.restore_original_limits(); torch.set_num_threads(nthr)
        sys.argv = old_argv; sys.path[:] = old_path0
        os.environ.clear(); os.environ.update(old_env)
    if name == "3a_hull" and not (st["run"] / "data/eval/srp_hull_mv2_v12_am1" / st["sc"] / "hull.npz").is_file():
        raise RuntimeError("hull 沒有輸出（run_scene.main 會吞例外，這裡 fail loud）")
    st["done"].append(name)
    return dict(name=name)


def modules(st, d):
    return dict(modules={k: getattr(m, "__file__", None) for k, m in list(sys.modules.items())
                         if getattr(m, "__file__", None) and str(m.__file__).startswith("/home/cho/webots_program")})


if __name__ == "__main__":
    _proto.serve(init, dict(step=step, modules=modules), _proto.torch_gpu)
