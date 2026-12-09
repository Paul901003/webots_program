#!/home/cho/.pyenv/versions/grounded_sam/bin/python3
"""sam_worker.py — MobileSAMv2 常駐程序（★ 新檔 2026-12-09，SPEC_stage4_runtime_flow.md）。
載入一次 mobilesamv2_seg.create_model（/home/cho/webots_program 版，同上一版第 1 步）；每拍一張送 {"cmd":"seg","img":…,"out":…}，
呼叫原檔 process_image(…, alpha=0.55)（同原 main 預設），輸出結構與原程式相同。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _proto  # noqa: E402

WP = Path("/home/cho/webots_program")


def init():
    sys.path.insert(0, str(WP / "mobilesamv2"))
    import torch
    import mobilesamv2_seg as S
    dev = torch.device("cuda")
    model, obj = S.create_model(dev)
    return dict(S=S, model=model, obj=obj, pred=S.SamPredictor(model), dev=dev)


def seg(st, d):
    n = st["S"].process_image(st["model"], st["obj"], st["pred"], Path(d["img"]), Path(d["out"]), 0.55, st["dev"])
    if n < 0:
        raise RuntimeError(f"讀不到 {d['img']}")
    return dict(n_masks=n, view=Path(d["img"]).stem)


if __name__ == "__main__":
    _proto.serve(init, dict(seg=seg), _proto.torch_gpu)
