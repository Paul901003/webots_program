#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""w_oracle_pp_real_r8d.py — R8d（SPEC_R8c_home_return.md §7.2）。★ 新檔（2026-12-16）。w_oracle_pp_real_r8c.py 與 oracle 鏈不改。
＝ w_oracle_pp_real_r8c.py 原樣 exec，另加兩件事，讓 oracle 可在感知完成前就啟動（import 鏈、夾爪標定、READY），場景之後才載入：
  1. grasp_oracle_g17h_lazy_mm2_sgw_fast_box 載入時（meta_path 載入器，不改 import 順序）：原始碼「_PRE 空就 raise」兩行換成不 raise（斷言恰好一次）；
     並記下「該模組 import 當下的 GG3.load_scene」為 _R8D_LOADER（＝原本預載用的同一個函式）。ORACLE_PRELOAD 須為空（不在啟動時載入任何場景）。
  2. stdin 再包一層 _Load（在 r8c 的 _Home 之內、鏈上 OFF._Stdin 之內）：新指令 {"cmd":"load_scene","scene":sc} → BOX._PRE[sc] = BOX._R8D_LOADER(sc)
     （同原預載；同一場景只能載一次）；回 {ok, scene, n_nodes, t}。其餘指令原樣往下。
"""
import importlib.abc, importlib.util, json, os, sys, time
from pathlib import Path

BOXN = "grasp_oracle_g17h_lazy_mm2_sgw_fast_box"
EXEC = Path("/home/cho/webots_program_arm/llm_label/exec")
if os.environ.get("ORACLE_PRELOAD"):
    raise SystemExit(f"R8d oracle 不在啟動時預載，ORACLE_PRELOAD 須為空（現在 {os.environ['ORACLE_PRELOAD']!r}）")
OLD = '_PRE = {sc: GG3.load_scene(sc) for sc in filter(None, os.environ.get("ORACLE_PRELOAD", "").split(","))}\nif not _PRE:\n    raise RuntimeError("ORACLE_PRELOAD 未設定（固定資料須在啟動時載入）")\n'
NEW = ('_PRE = {sc: GG3.load_scene(sc) for sc in filter(None, os.environ.get("ORACLE_PRELOAD", "").split(","))}\n'
       '_R8D_LOADER = GG3.load_scene   # R8d：場景改由 load_scene 指令延後填入 _PRE（w_oracle_pp_real_r8d）\n')


class _L(importlib.abc.Loader):
    def create_module(self, spec):
        return None

    def exec_module(self, m):
        f = EXEC / f"{BOXN}.py"; s = f.read_text()
        if s.count(OLD) != 1:
            raise RuntimeError(f"{BOXN}.py 預載行不符")
        m.__file__ = str(f); exec(compile(s.replace(OLD, NEW), str(f), "exec"), m.__dict__)
        print(f"[w_oracle_pp_real_r8d] {BOXN} 已載入（不預載）；_R8D_LOADER={m._R8D_LOADER.__module__}.{m._R8D_LOADER.__name__}", file=sys.stderr, flush=True)


class _F(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name == BOXN:
            return importlib.util.spec_from_loader(name, _L(), origin=str(EXEC / f"{BOXN}.py"))
        return None


class _Load:
    def __init__(self, src):
        self.src = src

    def __iter__(self):
        for line in self.src:
            s = line.strip()
            if s:
                d = json.loads(s)
                if d.get("cmd") == "load_scene":
                    try:
                        B = sys.modules[BOXN]; sc = d["scene"]
                        if sc in B._PRE:
                            raise RuntimeError(f"{sc} 已載入過")
                        t0 = time.perf_counter(); B._PRE[sc] = B._R8D_LOADER(sc)
                        r = dict(ok=True, scene=sc, n_nodes=len(B._PRE[sc][1]), t=round(time.perf_counter() - t0, 3))
                    except Exception as e:
                        r = dict(error=f"{type(e).__name__}: {e}")
                    print(json.dumps(r), flush=True); continue
            yield line


if BOXN in sys.modules:
    raise RuntimeError(f"{BOXN} 已載入")
sys.meta_path.insert(0, _F())
sys.stdin = _Load(sys.stdin)
W = Path(__file__).resolve().parent / "w_oracle_pp_real_r8c.py"
exec(compile(W.read_text(), str(W), "exec"), {"__name__": "__main__", "__file__": str(W)})
