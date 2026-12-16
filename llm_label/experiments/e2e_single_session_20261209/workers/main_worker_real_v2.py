#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""main_worker_real_v2.py — SPEC_R8b_overlap_timeline.md §2.2。★ 新檔（2026-12-16）。＝main_worker_real.py（import 它，步驟與 K 包裝全沿用），唯一差別：
init 不複製 12 張手臂剪影（照片還沒拍）——只建空的 <run>/data/eval/srp_arm_masks/<場>/，由 e2e_session_r8b 每張照片到時複製該張剪影；
其餘照抄 main_worker.init（main_worker.py:56–80：外部 env 檢查、base_env、chdir、CLIP ViT-B-32 預載與快取）。
（main_worker_real.init 在 t0 斷言 12 張剪影 → 本機模擬 r8b_sim_004440 啟動失敗「實機夾爪遮罩 0 張」。）"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _proto  # noqa: E402
import main_worker_real as MR  # noqa: E402  （import 時已套好 MW.runpy／MW.steps 的實機替換）
MW = MR.MW


def init():
    if "REAL_K_JSON" not in os.environ:
        raise RuntimeError("REAL_K_JSON 未設定")
    run = Path(os.environ["E2E_RUN"]).resolve(); sc = os.environ["E2E_SCENE"]
    for k in ("FORCE", "FORCE_FEAT", "MIN_VOX", "NEST_THR", "DROP_ARM", "ARM_DROP_THR", "DEBIAS", "VOTE", "OUT_ROOT", "IN_ROOT", "IN_ROOT_MAP", "OMP_NUM_THREADS"):
        if k in os.environ:
            raise RuntimeError(f"不接受外部 env {k}")
    os.environ.update(MW.base_env(run)); os.chdir(MW.WP)
    (run / "data" / "eval" / "srp_arm_masks" / sc).mkdir(parents=True, exist_ok=False)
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
    return dict(run=run, sc=sc, steps=MW.steps(run, sc), cache=cache, done=[])


if __name__ == "__main__":
    _proto.serve(init, dict(step=MR.step, modules=MW.modules), _proto.torch_gpu)
