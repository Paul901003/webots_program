#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""w_oracle_pp_real_r8c.py — R8c（SPEC_R8c_home_return.md §1.1）。★ 新檔（2026-12-16）。w_oracle_pp_real.py 與整條 oracle 鏈不改。
＝ w_oracle_pp_real.py 原樣 exec，exec 前先把 sys.stdin 包一層 _Home（鏈尾 …_exact_bbox.py:51 的 OFF._Stdin 會包在外面 → 每行先經 _Home）。
_Home 只攔三個指令，其餘原樣交下去：
  home       → 回 REAL_HOME_DEG（環境變數，JSON 6 角度；實機拍照 HOME），取代模擬 HOME（grasp_oracle_g17c.py:69–70）。
  home_check → 暫時把 OFF.S1.HOME_DEG 換成 REAL_HOME_DEG 呼叫原 OFF.home_check（3 cm 圓角方塊檢查 HOME 姿勢），結束換回。
  go_home    → {scene, present, moved, on, q}：場景載入／搬移同 grasp_oracle_g17c.main:75–80（取模組上目前的函式，含鏈上替換）
               → G17.setup → S.ctx＝空 → G17._rpc plan_joint（start q、finger 0、goal REAL_HOME、PLAN_TIME／PLAN_ATTEMPTS 同放置 RRT）→ S.clear。
               回 {ok:true, traj:[{kind:"rrt", finger:0.0, points, times}]}；失敗 {ok:false, error_code, precheck, contacts}。
"""
import json, os, sys, time
from pathlib import Path

REAL_HOME = [float(v) for v in json.loads(os.environ["REAL_HOME_DEG"])]
if len(REAL_HOME) != 6:
    raise SystemExit("REAL_HOME_DEG 需 6 個角度")
OFF_NAME = "grasp_oracle_g17h_lazy_mm2_sgw_fast_round_official"
print(f"[w_oracle_pp_real_r8c] REAL_HOME_DEG={REAL_HOME}", file=sys.stderr, flush=True)


def _home_check(sc):
    OFF = sys.modules[OFF_NAME]
    old = OFF.S1.HOME_DEG
    OFF.S1.HOME_DEG = list(REAL_HOME)
    try:
        r = OFF.home_check(sc)
    finally:
        OFF.S1.HOME_DEG = old
    return dict(r, home_deg=REAL_HOME)


def _go_home(d):
    OFF = sys.modules[OFF_NAME]; O17c = sys.modules["grasp_oracle_g17c"]; G17 = sys.modules["grasp_g17"]
    S = OFF._ST["S"]
    sc = d["scene"]; present = sorted(set(map(int, d["present"])))
    moved = {int(k): v for k, v in d["moved"].items()}; on = {(int(a), int(b)) for a, b in d["on"]}
    sg, meshes, _ = O17c.GG3.load_scene(sc)
    sg2, m2 = O17c.O11.apply(sg, meshes, moved, on)
    objs = {i: O17c.F.obj_msg(f"O{i}", m2[i], O17c.C.BASE) for i in m2}
    T = dict(plan_joint=[], cartesian=[]); t0 = time.perf_counter()
    try:
        G17.setup(S, present, objs)
        S.ctx = set()
        pj = G17._rpc(S, T, "plan_joint", cmd="plan_joint", start=dict(q=[float(v) for v in d["q"]], finger=0.0), goal_deg=REAL_HOME,
                      planning_time=G17.PLAN_TIME, attempts=G17.PLAN_ATTEMPTS)
    finally:
        S.clear()
    base = dict(goal_deg=REAL_HOME, q_start=d["q"], t=round(time.perf_counter() - t0, 3))
    if not pj["ok"]:
        return dict(base, ok=False, error_code=pj.get("error_code"), precheck=pj.get("precheck"), contacts=(pj.get("contacts") or [])[:6])
    return dict(base, ok=True, traj=[dict(kind="rrt", finger=0.0, **G17.seg(pj))])


class _Home:
    def __init__(self, src):
        self.src = src

    def __iter__(self):
        for line in self.src:
            s = line.strip()
            if s:
                d = json.loads(s); c = d.get("cmd")
                if c in ("home", "home_check", "go_home"):
                    try:
                        r = dict(q=list(REAL_HOME)) if c == "home" else _home_check(d["scene"]) if c == "home_check" else _go_home(d)
                    except Exception as e:
                        r = dict(error=f"{type(e).__name__}: {e}")
                    print(json.dumps(r), flush=True); continue
            yield line


sys.stdin = _Home(sys.stdin)
W = Path(__file__).resolve().parent / "w_oracle_pp_real.py"
exec(compile(W.read_text(), str(W), "exec"), {"__name__": "__main__", "__file__": str(W)})
