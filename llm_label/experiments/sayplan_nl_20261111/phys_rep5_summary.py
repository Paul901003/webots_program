#!/usr/bin/env python3
"""phys_rep5_summary.py — 341 題 × 5 輪同步版重跑（phys_rep5_run.py）的每題成功次數彙整（使用者 2026-11-15「好」）。
輸入：plan_exec_phys_round_official_sync_r{0..4}_report.json（plan_exec_phys_report.py 正式規則：completed ∧ A–B 接觸點重合 ∧ cenz(A)>cenz(B)）
      plan_exec_phys_round_official_report.json（原本非同步版跑一次，對照用）。
輸出：stdout（markdown）。一致性檢查：5 輪與原本題目集合（scene, task_index）完全相同、各 341 列，否則 raise。
⚠ 題目設計不夠嚴謹，暫時驗證。"""
import json
from collections import Counter

R = [json.load(open(f"plan_exec_phys_round_official_sync_r{k}_report.json")) for k in range(5)]
O = json.load(open("plan_exec_phys_round_official_report.json"))
for d in R:
    assert d["build_meta"]["success_rule"] == O["build_meta"]["success_rule"], "成功規則不一致"
key = lambda r: (r["scene"], r["task_index"])
rows = [{key(r): r for r in d["rows"]} for d in R]
orig = {key(r): r for r in O["rows"]}
for m in rows:
    if len(m) != 341 or set(m) != set(orig):
        raise RuntimeError("題目集合不一致")
K = sorted(orig)
print("| 輪 | 題數 | 執行完 | 成功 |\n|---|---|---|---|")
print(f"| 原本（非同步，1 次） | {len(K)} | {sum(orig[k]['completed'] for k in K)} | {sum(orig[k]['success'] for k in K)} |")
for i, m in enumerate(rows):
    print(f"| 同步 r{i} | {len(K)} | {sum(m[k]['completed'] for k in K)} | {sum(m[k]['success'] for k in K)} |")
ns = {k: sum(m[k]["success"] for m in rows) for k in K}
nc = {k: sum(m[k]["completed"] for m in rows) for k in K}
c = Counter(ns.values())
print("\n| 5 次中成功次數 | 題數 |\n|---|---|")
for v in range(5, -1, -1):
    print(f"| {v}/5 | {c.get(v, 0)} |")
print(f"\n穩定成功(5/5) {c.get(5,0)}；穩定失敗(0/5) {c.get(0,0)}；不穩(1–4/5) {sum(c.get(v,0) for v in range(1,5))}")
print(f"每題成功比例平均 {sum(ns.values())/5/len(K):.4f}（= {sum(ns.values())}/{5*len(K)}）")
print("\n非 5/5 的題（全部列出）：\n| 場景#題 | A → B | 同步 5 次成功 | 同步 5 次執行完 | 各輪成功 r0..r4 | 各輪停止原因 r0..r4 | 原本執行完 | 原本成功 | 原本 stop |\n|---|---|---|---|---|---|---|---|---|")
for k in K:
    if ns[k] == 5:
        continue
    o = orig[k]
    print(f"| {k[0]}#{k[1]} | {o['A']} → {o['B']} | {ns[k]}/5 | {nc[k]}/5 | {''.join('O' if m[k]['success'] else 'X' for m in rows)} | "
          f"{' / '.join(str(m[k]['stop']) for m in rows)} | {'是' if o['completed'] else '否'} | {'是' if o['success'] else '否'} | {o['stop']} |")
fl = [k for k in K if ns[k] == 5 and not orig[k]["success"]]
print(f"\n原本失敗但同步 5/5 成功：{len(fl)} 題 {[f'{a}#{b}' for a,b in fl]}")
