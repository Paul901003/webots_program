#!/usr/bin/env python3
"""diag_gripper_bo_variants.py — 診斷：產生 Robotiq2f140Gripper.proto 的「拿掉某組碰撞外形」變體與對應 Webots world，
用於找出 selfCollision TRUE 時夾爪張開停在 0.317 rad 是哪些零件的 boundingObject 互擋（2026-10-21）。

做法：官方 R2025a proto（與 repo protos/ 內容相同，排除註解 diff 為空）→ 把指定 DEF 的 boundingObject 換成
  「DEF 同名 Pose { translation 0 0 5, Box 0.001 }」（USE 處自動跟著換，等同拿掉）；no_base 換掉夾爪根 Solid 的 boundingObject。
  world = worlds/llm_label_gripper_test.wbt 只把夾爪 EXTERNPROTO 指到變體檔；controllers/protos/meshes 以 symlink 指回 repo。
  執行（xvfb）：OUT_FILE=<out>/<v>.json POSES_JSON='[["home",[0,-90,90,-90,-90,0]]]'
    xvfb-run -a webots --batch --mode=fast --no-rendering --stdout --stderr --minimize <dir>/proj/worlds/grip_<v>.wbt
用法：diag_gripper_bo_variants.py <輸出資料夾>（需先下載官方 proto 至 <輸出資料夾>/official/ 與 meshes 至 <輸出資料夾>/meshes/）
"""
import os
import sys

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
S = os.path.abspath(sys.argv[1])
src = open(os.path.join(S, "official", "Robotiq2f140Gripper.proto")).read()
TINY = "Pose { translation 0 0 5 children [ Box { size 0.001 0.001 0.001 } ] }"


def block_end(s, i):
    j = s.index("{", i); d = 0
    for k in range(j, len(s)):
        d += {"{": 1, "}": -1}.get(s[k], 0)
        if d == 0:
            return k + 1


def kill(s, defname):
    i = s.index("boundingObject DEF %s" % defname)
    return s[:i] + "boundingObject DEF %s %s" % (defname, TINY) + s[block_end(s, i):]


def kill_base(s):
    i = s.index("    boundingObject Group {")
    return s[:i] + "    boundingObject " + TINY + s[block_end(s, i):]


DEFS = ["INNER_FINGER_PAD_BO", "INNER_FINGER_BO", "OUTER_FINGER_BO", "OUTER_KNUCKLE_BO", "INNER_KNUCKLE_BO"]
V = {"baseline": src, "no_pad": kill(src, DEFS[0]), "no_inner_finger": kill(src, DEFS[1]), "no_outer_finger": kill(src, DEFS[2]),
     "no_outer_knuckle": kill(src, DEFS[3]), "no_inner_knuckle": kill(src, DEFS[4]), "no_base": kill_base(src)}
a = src
for d in DEFS:
    a = kill(a, d)
V["no_all_gripper"] = kill_base(a)
os.makedirs(os.path.join(S, "proj", "worlds"), exist_ok=True)
for d in ("controllers", "protos", "meshes"):
    if not os.path.exists(os.path.join(S, "proj", d)):
        os.symlink(os.path.join(R, d), os.path.join(S, "proj", d))
w0 = open(os.path.join(R, "worlds", "llm_label_gripper_test.wbt")).read()
url = "https://raw.githubusercontent.com/cyberbotics/webots/R2025a/projects/devices/robotiq/protos/Robotiq2f140Gripper.proto"
assert w0.count(url) == 1
for k, s in V.items():
    os.makedirs(os.path.join(S, k), exist_ok=True)
    open(os.path.join(S, k, "Robotiq2f140Gripper.proto"), "w").write(s)
    if not os.path.exists(os.path.join(S, k, "meshes")):
        os.symlink("../meshes", os.path.join(S, k, "meshes"))
    open(os.path.join(S, "proj", "worlds", "grip_%s.wbt" % k), "w").write(w0.replace(url, os.path.join(S, k, "Robotiq2f140Gripper.proto")))
    print(k)
