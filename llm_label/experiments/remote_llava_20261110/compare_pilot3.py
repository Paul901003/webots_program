#!/home/cho/.pyenv/versions/llava/bin/python3
"""compare_pilot3.py — 遠端 LLaVA（RTX 5090，torch 2.7.1+cu128）與本機試跑 3 輸出逐字比對（使用者 2026-11-10）。
資料：data/eval/llm_label_plan_stkb_g17_8b_pilot3/*/plans.json（本機 RTX，torch 2.6.0+cu124，同模型 snapshot、4bit nf4、greedy、max_new 800）。
每一輪 prompt 由該輪記錄重建：build_meta.header＋examples＋task instruction＋build_meta.scene_graph_text＋trace_text(rounds[r].trace_in)，
包 plan_llava.chat（同 plan_llava_g17.prompt_body / wrap）。檢查：本機 tokenizer 算出的 token 數＝記錄的 prompt_tokens（重建正確），
遠端回傳 prompt_tokens 亦相等；再比 raw（生成文字）是否逐字相同。只呼叫遠端生成，不跑檢查器、不寫 data/。
"""
import glob
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "llm_label")); sys.path.insert(0, str(REPO / "llm_label" / "remote"))
import plan_llava as PL                       # noqa: E402
import plan_llava_g8 as G8                    # noqa: E402
import llava_client as LC                     # noqa: E402
from transformers import AutoProcessor        # noqa: E402

tok = AutoProcessor.from_pretrained(PL.MODEL, local_files_only=True).tokenizer
print("remote", json.dumps(LC.info()))
rows = []
for f in sorted(glob.glob(str(REPO / "data/eval/llm_label_plan_stkb_g17_8b_pilot3/*/plans.json"))):
    D = json.loads(Path(f).read_text()); m = D["build_meta"]
    for t in D["tasks"]:
        for r, rd in enumerate(t["rounds"]):
            body = (m["header"] + "\n\n" + "\n\n".join(f"Example {k + 1}:\n{e}" for k, e in enumerate(m["examples"]))
                    + f"\n\nNow solve the new task.\nInstruction: {t['instruction']}\n3D Scene Graph: {m['scene_graph_text']}"
                    f"\nThe trace is: {G8.trace_text(rd['trace_in'])}").rstrip("\n")
            text = PL.chat([("user", body)])
            Lt = int(tok(text, return_tensors="pt", add_special_tokens=True)["input_ids"].shape[1])
            if Lt != rd["prompt_tokens"]:
                raise RuntimeError(f"{D['scene']} O{t['a']}→O{t['b']} r{r + 1}: 重建 prompt {Lt} tokens != 記錄 {rd['prompt_tokens']}")
            t0 = time.perf_counter(); g = LC.generate(text, json.loads(m["decode"])["max_new_tokens"]); dt = time.perf_counter() - t0
            if g["prompt_tokens"] != Lt:
                raise RuntimeError(f"遠端 prompt_tokens {g['prompt_tokens']} != 本機 {Lt}")
            same = g["raw"] == rd["raw"]
            k = next((i for i, (x, y) in enumerate(zip(g["raw"], rd["raw"])) if x != y), min(len(g["raw"]), len(rd["raw"])))
            rows.append(dict(scene=D["scene"], task=f"O{t['a']}→O{t['b']}", round=r + 1, same=same, out_local=rd["out_tokens"],
                             out_remote=g["out_tokens"], first_diff_char=None if same else k, t=round(dt, 1)))
            print(D["scene"], f"O{t['a']}→O{t['b']}", f"r{r + 1}", "相同" if same else f"不同（第 {k} 字起）",
                  f"out 本機 {rd['out_tokens']} 遠端 {g['out_tokens']}", f"{dt:.1f}s", flush=True)
            if not same:
                print("   本機:", repr(rd["raw"][max(0, k - 60):k + 80])); print("   遠端:", repr(g["raw"][max(0, k - 60):k + 80]))
print(f"\n逐字相同 {sum(r['same'] for r in rows)}/{len(rows)} 輪")
