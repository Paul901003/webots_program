"""凸包 vs 原始網格：凸包表面取樣點到原始網格表面的距離（＝凸包比真實網格多出來的厚度）。只印出。"""
import json, glob, os, sys, collections, subprocess, xml.etree.ElementTree as ET
import numpy as np, trimesh
sys.path.insert(0, "/home/cho/webots_program_arm/llm_label/exec")
import faithful as F
first = {}
for f in sorted(glob.glob("/home/cho/webots_program_arm/data/eval/llm_label_plan_stkb*_final_8b/*/plans.json")):
    s = f.split("/")[-2]
    g = json.load(open(f"/home/cho/webots_program_arm/data/eval/llm_label_sg_perview/{s}/scene_graph.json"))
    for i, n in enumerate(g["nodes"]):
        first.setdefault(n["name"], (s, i))
def gap(m, n=4000, seed=0):
    h = m.convex_hull
    p, _ = trimesh.sample.sample_surface(h, n, seed=seed)
    _, d, _ = trimesh.proximity.closest_point(m, p)
    vm = abs(m.volume) if m.is_watertight else float("nan")
    return float(np.percentile(d, 95) * 1000), float(d.max() * 1000), float(h.volume), vm
rows = []
cache = {}
for name, (s, i) in sorted(first.items()):
    if s not in cache:
        cache[s] = F.scene_meshes(s)[0]
    p95, mx, vh, vm = gap(cache[s][i])
    rows.append((name, s, p95, mx, vm / vh if vm == vm else float("nan")))
rows.sort(key=lambda r: -r[3])
print("| 物體 | 取自場景 | 凸包多出厚度 p95 (mm) | 最大 (mm) | 網格體積/凸包體積 |")
for r in rows:
    print(f"| {r[0]} | {r[1]} | {r[2]:.1f} | {r[3]:.1f} | {r[4]:.2f} |")
def pkg(fn):
    p, rest = fn[len("package://"):].split("/", 1)
    return subprocess.run(["ros2", "pkg", "prefix", p], capture_output=True, text=True, check=True).stdout.strip() + "/share/" + p + "/" + rest
print("\n| 機器人連桿 | 凸包多出厚度 p95 (mm) | 最大 (mm) |")
for l in ET.parse(os.environ["CLAUDE_JOB_DIR"] + "/tmp/robot.urdf").getroot().findall("link"):
    for c in l.findall("collision"):
        g = c.find("geometry")[0]
        if g.tag == "mesh":
            p95, mx, _, _ = gap(trimesh.load(pkg(g.get("filename")), force="mesh"))
            print(f"| {l.get('name')} | {p95:.1f} | {mx:.1f} |")
