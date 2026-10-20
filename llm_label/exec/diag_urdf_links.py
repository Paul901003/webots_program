#!/usr/bin/python3.12
# diag_urdf_links.py — 診斷：取 move_group 的 robot_description，輸出各 link 的 collision 幾何（JSON 到 stdout）。只印不存。
# python3.12：解析 move_group 的 URDF，列出有 collision 的 link 及其幾何（JSON）
import sys, json, subprocess, xml.etree.ElementTree as ET
s = subprocess.run(["ros2","param","get","/move_group","robot_description"],capture_output=True,text=True).stdout
s = s[s.index("<?xml"):]
root = ET.fromstring(s.encode())
out = {}
for link in root.findall("link"):
    cols = []
    for c in link.findall("collision"):
        o = c.find("origin"); xyz = [float(v) for v in (o.get("xyz","0 0 0") if o is not None else "0 0 0").split()]
        rpy = [float(v) for v in (o.get("rpy","0 0 0") if o is not None else "0 0 0").split()]
        g = c.find("geometry")[0]
        cols.append(dict(xyz=xyz, rpy=rpy, type=g.tag, attrib=dict(g.attrib)))
    if cols: out[link.get("name")] = cols
print(json.dumps(out))
