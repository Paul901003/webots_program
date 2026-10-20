#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""export_traj.py — 把 stage1b.json 的計畫展開成 Webots 可逐步執行的關節軌跡（含夾爪開合事件）

用途（2026-10-20，使用者要求在 Webots 看一段完整夾取路徑）。
輸入：data/eval/llm_label_exec_stkb3/<scene>/O<t>/stage1b.json（第 1 階段修訂版：預備點沿視線退 0.1 m、直線逐段 IK、
      放置保持抓取姿態、落點考慮可達性）。直線的中間關節點 stage1b 未存，此處用同一組輸入（預備點/終點 TCP、接近軸、
      閉合軸（place 沿用該物體 pick 時的閉合軸）× prep_ik.close_sign、起點關節 = prep_ik.joint_deg）以 stage1c_moveit.line_qs（與 stage1b.line 同演算法：1 cm 一段、
      local IK 種子 = 前一段）重算，並斷言終點與 stage1b 記錄的 q_end 差 < 0.5°。
軌跡事件（依序）：
  每個 pick：move(預備點) → gripper open → line(下探) → gripper close → line(抬起，= 下探倒序)
  每個 place：move(放置預備點) → line(下探) → gripper open → line(抬起)
  move = 關節空間直接移動（不是 MoveIt 規劃路徑；MoveIt 對這些姿態判定自碰撞，見 exec_stage2 RESULT）。
⚠ 這是「看得到的展示軌跡」，未經任何碰撞檢查保證可執行。
輸出：同目錄 traj_webots.json（已存在則 raise）
用法：llm_label/exec/export_traj.py stkb3_scene0001 0
"""
import argparse
import datetime
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage1_poses_ik as S1                  # noqa: E402
import stage1c_moveit as C                    # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene"); ap.add_argument("target", type=int)
    a = ap.parse_args()
    d1 = S1.OUT_ROOT / a.scene / f"O{a.target}"
    out = d1 / "traj_webots.json"
    if out.exists():
        raise FileExistsError(f"{out} 已存在，不覆蓋")
    s1b = json.loads((d1 / "stage1b.json").read_text())
    if not s1b["all_ok"]:
        raise ValueError("stage1b 未全通過")
    events, grasp_k = [], {}
    for st in s1b["steps"]:
        act, tgt = st["action"]["action"], st["action"]["target"]
        info = st["info"]
        u = np.array(info["approach_dir"])
        if act == "pick":
            grasp_k[tgt] = np.array(info["close_axis"])      # 未乘正負號（同 stage1b held[x]["k"]）
        elif tgt not in grasp_k:
            raise ValueError(f"place({tgt}) 之前沒有 pick({tgt})")
        k = grasp_k[tgt] * st["prep_ik"]["close_sign"]      # stage1b：place 用抓取時的 k，正負號由 place 自己的 try_seg 選
        p_pre = np.array(info["prep"])
        p_obj = np.array(info["centroid"] if act == "pick" else info["release_tcp"])
        q_pre = st["prep_ik"]["joint_deg"]
        qs, err = C.line_qs(p_pre, p_obj, u, k, q_pre)
        if err:
            raise RuntimeError(f"{act}({tgt}) 直線重算失敗：{err}")
        dq = float(np.max(np.abs(np.array(qs[-1]) - np.array(st["descend_line"]["q_end"]))))
        if dq > 0.5:
            raise RuntimeError(f"{act}({tgt}) 重算終點與 stage1b 差 {dq:.2f}°")
        tag = f"{act}({tgt})"
        events.append(dict(type="move", label=f"{tag} 移到預備點", q=q_pre))
        if act == "pick":
            events += [dict(type="gripper", label=f"{tag} 打開夾爪", state="open"),
                       dict(type="line", label=f"{tag} 直線下探", qs=qs[1:]),
                       dict(type="gripper", label=f"{tag} 合起夾爪", state="close"),
                       dict(type="line", label=f"{tag} 直線抬回預備點", qs=qs[::-1][1:])]
        else:
            events += [dict(type="line", label=f"{tag} 直線下探到放置點", qs=qs[1:]),
                       dict(type="gripper", label=f"{tag} 打開夾爪放下", state="open"),
                       dict(type="line", label=f"{tag} 直線抬回", qs=qs[::-1][1:])]
        print(f"{tag}: 直線 {len(qs) - 1} 段，重算終點差 {dq:.3f}°")
    out.write_text(json.dumps(dict(scene=a.scene, target=a.target, events=events,
                                   build_meta=dict(script="llm_label/exec/export_traj.py",
                                                   built=datetime.datetime.now().isoformat(timespec="seconds"),
                                                   source=str((d1 / "stage1b.json").relative_to(S1.REPO)),
                                                   move="joint-space direct (not MoveIt-planned)",
                                                   collision_checked=False)), indent=1, ensure_ascii=False))
    print(f"寫入 {out}，事件 {len(events)} 個")


if __name__ == "__main__":
    main()
