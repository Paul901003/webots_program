#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""w_oracle_pp.py — 第 14 步的 oracle 子程序包裝：＝exec/grasp_oracle_pp_bbox_rangemax_maxw1285.py（P-P 最終設定 oracle）原樣執行。★ 新檔（2026-12-09，SPEC_stage3_plan_exec.md）。
唯一差別：grasp_oracle_pp_bbox 的場景圖／形狀路徑（SG、SH 兩行，寫死 S1.REPO/data/eval）換成 E2E_RUN/data/eval。
做法：在 sys.meta_path 裝一個載入器，只在「原本鏈條 import grasp_oracle_pp_bbox 的那一刻」讀原始碼、斷言兩行各恰好一次、替換後執行
（不提前 import 任何 oracle 模組 → 模組載入順序與原 oracle 完全相同；12-08 曾因載入順序改變出現「apply：不知道場景」）。"""
import importlib.abc, importlib.util, os, runpy, sys
from pathlib import Path
RUN = Path(os.environ["E2E_RUN"]).resolve()
EXEC = Path("/home/cho/webots_program_arm/llm_label/exec")
SRC = EXEC / "grasp_oracle_pp_bbox.py"
OLD = ['SG = S1.REPO / "data" / "eval" / f"llm_label_pp_sg_bbox_{TAG}"', 'SH = S1.REPO / "data" / "eval" / f"llm_label_pp_shapes_bbox_{TAG}"']
NEW = [f'SG = Path({str(RUN)!r}) / "data" / "eval" / f"llm_label_pp_sg_bbox_{{TAG}}"', f'SH = Path({str(RUN)!r}) / "data" / "eval" / f"llm_label_pp_shapes_bbox_{{TAG}}"']


class _L(importlib.abc.Loader):
    def create_module(self, spec):
        return None

    def exec_module(self, m):
        s = SRC.read_text()
        for o, n in zip(OLD, NEW):
            if s.count(o) != 1:
                raise RuntimeError(f"grasp_oracle_pp_bbox.py 路徑行不符：{o}")
            s = s.replace(o, n)
        m.__file__ = str(SRC); exec(compile(s, str(SRC), "exec"), m.__dict__)
        print(f"[w_oracle_pp] SG={m.SG} SH={m.SH}", file=sys.stderr, flush=True)


class _F(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name == "grasp_oracle_pp_bbox":
            return importlib.util.spec_from_loader(name, _L(), origin=str(SRC))
        return None


if "grasp_oracle_pp_bbox" in sys.modules:
    raise RuntimeError("grasp_oracle_pp_bbox 已載入")
sys.meta_path.insert(0, _F())
sys.argv = [str(EXEC / "grasp_oracle_pp_bbox_rangemax_maxw1285.py")]
runpy.run_path(sys.argv[0], run_name="__main__")
