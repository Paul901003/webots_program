#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""w_oracle_pp_real.py — 實機版 P-P oracle 包裝（SPEC_R6b_session_real.md §3）。★ 新檔（2026-12-14）。w_oracle_pp.py 與 oracle 鏈不改。
＝ w_oracle_pp.py（原樣 exec），另外：在 grasp_oracle_g17c 載入後把它的 main 包一層；main 開始前（整條鏈 import 完、尚未處理請求）把底座換成實機位置：
  stage1c_moveit.BASE[:]（＝C.BASE）、generate_candidate_viewpoints.ROBOT_BASE_M[:]（＝WBT_MOUNTS["robot_base_m"]）、candidate_viewpoint_config.ROBOT_BASE_M、
  原始碼含「TABLE_C = np.asarray(C.BASE, float)」的已載入模組的 TABLE_C／TABLE_BOX（同原公式重算）、原始碼含「Z_TOP = float(C.BASE[2])」的已載入模組的 Z_TOP。
  換完掃描全部專案模組：不得再有含 −0.4 的小陣列／list、−0.4 浮點、舊桌面方塊角點 (−1.9, −1.5, −0.1)；有就 raise。結果印到 stderr（[w_oracle_pp_real]）。
實機底座＝環境變數 REAL_BASE_WORLD（JSON 3 元素，real_r6_to_pipeline_v4 的 base_world）。模組載入順序不變（只多一個 meta_path finder，不提前 import）。"""
import importlib.abc, importlib.machinery, json, os, sys
from pathlib import Path
import numpy as np

NEW = np.array(json.loads(os.environ["REAL_BASE_WORLD"]), float)
if NEW.shape != (3,):
    raise SystemExit("REAL_BASE_WORLD 需 3 元素")
OLD = np.array([-0.4, 0.0, 0.0])


def _src_has(m, s):
    f = getattr(m, "__file__", None)
    return bool(f) and f.endswith(".py") and s in Path(f).read_text()


def patch():
    C = sys.modules["stage1c_moveit"]
    if not np.allclose(C.BASE, OLD):
        raise RuntimeError(f"C.BASE 不是 {OLD}：{C.BASE}")
    C.BASE[:] = NEW; done = ["stage1c_moveit.BASE"]
    G = sys.modules["generate_candidate_viewpoints"]
    if G.WBT_MOUNTS["robot_base_m"] is not G.ROBOT_BASE_M or not np.allclose(G.ROBOT_BASE_M, OLD):
        raise RuntimeError("generate_candidate_viewpoints.ROBOT_BASE_M 非預期")
    G.ROBOT_BASE_M[:] = NEW; done.append("generate_candidate_viewpoints.ROBOT_BASE_M")
    cfg = sys.modules["candidate_viewpoint_config"]
    if not np.allclose(cfg.ROBOT_BASE_M, OLD):
        raise RuntimeError("candidate_viewpoint_config.ROBOT_BASE_M 非預期")
    cfg.ROBOT_BASE_M = NEW.tolist(); done.append("candidate_viewpoint_config.ROBOT_BASE_M")
    for n, m in list(sys.modules.items()):
        if _src_has(m, "TABLE_C = np.asarray(C.BASE, float)"):
            if not np.allclose(m.TABLE_C, OLD + [0, 0, -0.05]):
                raise RuntimeError(f"{n}.TABLE_C 非預期")
            m.TABLE_C = NEW + np.array([0.0, 0.0, -0.05])
            m.TABLE_BOX = (np.eye(3), m.TABLE_C - np.array([1.5, 1.5, 0.05]), m.TABLE_C + np.array([1.5, 1.5, 0.05])); done.append(f"{n}.TABLE_C/TABLE_BOX")
        if _src_has(m, "Z_TOP = float(C.BASE[2])"):
            if m.Z_TOP != float(OLD[2]):
                raise RuntimeError(f"{n}.Z_TOP 非預期")
            m.Z_TOP = float(NEW[2]); done.append(f"{n}.Z_TOP")
    bad = []
    for n, m in list(sys.modules.items()):
        if not (getattr(m, "__file__", None) or "").startswith("/home/cho/webots_program"):
            continue
        for k, v in list(vars(m).items()):
            vals = []
            if isinstance(v, np.ndarray) and v.dtype.kind == "f" and 0 < v.size <= 64:
                vals = [v]
            elif isinstance(v, (list, tuple)) and 0 < len(v) <= 64 and all(isinstance(x, (int, float)) for x in v):
                vals = [np.array(v, float)]
            elif isinstance(v, tuple):
                vals = [x for x in v if isinstance(x, np.ndarray) and x.dtype.kind == "f" and 0 < x.size <= 64]
            elif isinstance(v, float) and abs(v + 0.4) < 1e-9:
                bad.append(f"{n}.{k}")
            if any(np.isclose(x, -0.4).any() or np.allclose(x.ravel()[:3], [-1.9, -1.5, -0.1]) for x in vals if x.size >= 3) and not np.isclose(NEW, -0.4).any():
                bad.append(f"{n}.{k}")
    print(f"[w_oracle_pp_real] 底座 {OLD.tolist()} → {NEW.round(5).tolist()}；改了 {done}；殘留 {bad}", file=sys.stderr, flush=True)
    if bad:
        raise RuntimeError(f"底座替換後仍有舊值：{bad}")


class _F(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != "grasp_oracle_g17c":
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        orig = spec.loader.exec_module

        def exec_module(m):
            orig(m); main0 = m.main

            def main(*a, **k):
                patch(); return main0(*a, **k)
            m.main = main
        spec.loader.exec_module = exec_module
        return spec


sys.meta_path.insert(0, _F())
W = Path(__file__).resolve().parent / "w_oracle_pp.py"
exec(compile(W.read_text(), str(W), "exec"), {"__name__": "__main__", "__file__": str(W)})
