import json, glob, sys, numpy as np, cv2
sys.argv=['x']; import real_calib_auto_v6 as C
ctx = C.Ctx("runs/calib/d435_factory_intrinsics.json")
Xh = np.array(json.load(open("runs/calib/history/full_20261210_194256.json"))["X_flange_cam"])
Xn = np.array(json.load(open(sorted(glob.glob('/tmp/claude-1000/s/660531438908/scratchpad/c5test/hist6f/*.json'))[-1]))["X_flange_cam"])
def load(sess, flip=()):
    out=[]
    for f in sorted(glob.glob(f"runs/calib/{sess}/shot_*.json")):
        J=json.load(open(f)); c=np.array(J["corners_px"],np.float32).reshape(-1,1,2) if J.get("corners_px") else None
        if c is None: continue
        if any(f.endswith(x) for x in flip): c=np.ascontiguousarray(c[::-1])
        out.append((np.array(J["q_rad"]),c))
    return out
for sess,flip in (("f1210h",()),("f1214b",("shot_03.json","shot_05.json","shot_07.json"))):
    S=load(sess,flip)
    for name,X in (("X_f1210h",Xh),("X_f1214b",Xn)):
        P=np.array([(C.fk(q)@X@ctx.pnp(c)[0])[:3,3] for q,c in S])
        print(f"{sess} 用 {name}: n={len(P)} 板子位置 std mm {np.round(P.std(0)*1000,2).tolist()} 平均 z {P[:,2].mean()*100:.2f} cm")
