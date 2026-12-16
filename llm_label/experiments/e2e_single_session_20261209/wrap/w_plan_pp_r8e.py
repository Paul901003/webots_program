#!/home/cho/.pyenv/versions/llava/bin/python3
"""w_plan_pp_r8e.py — ＝w_plan_pp_r8d.py，唯一差別：move_group 參數檢查（screen_formal.check_mg，2 次 ros2 param get）在預熱時先做，
收到 GO 後 main 呼叫 check_mg 直接回傳同一份結果（同一 move_group 程序，參數啟動後不變）。★ 新檔 2026-12-16（SPEC_R8c_home_return.md §7.15），r8d 不改。
依據：r8_20261216_064041 規劃 log「選 1 題」45.244 → load_scene 47.067，中間 main 只做 check_mg／header／tokenizer（已預載）／LC.info；預熱時記錄 check_mg 實際秒數。
做法：讀 w_plan_pp_r8d.py 原文，在 _r8d_hook 的「tokenizer 已載」之後插入預先檢查（斷言恰好一次），其餘逐字（log 前綴維持 [w_plan_pp_r8d]，session 的 log 標記清單不用改）。"""
from pathlib import Path
D = Path(__file__).resolve().parent / "w_plan_pp_r8d.py"
s = D.read_text()
old = '    log("tokenizer 已載")\n'
new = ('    log("tokenizer 已載")\n'
       '    _t = time.perf_counter(); _pv = P.SCR.check_mg(); log(f"move_group 參數檢查（預先做）{time.perf_counter() - _t:.2f} s：{_pv}")\n'
       '    P.SCR.check_mg = lambda: _pv\n')
if s.count(old) != 1:
    raise SystemExit("w_plan_pp_r8d.py 找不到恰好一處 tokenizer 已載")
s = s.replace(old, new)
exec(compile(s, str(D), "exec"), {"__name__": "__main__", "__file__": str(D)})
