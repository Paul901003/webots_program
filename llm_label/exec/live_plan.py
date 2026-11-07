#!/home/cho/.pyenv/versions/llava/bin/python3
"""live_plan.py — live_demo.py 的規劃端（llava 環境：transformers 有 LlavaNext；執行端 webots_visual_hull 沒有）。

與正式結果 g12（plan_llava_g12.py，final_8b：8B LLaVA、--lenient-json、repetition_penalty 1.0、GT 場景圖、最多 6 輪、
檢查器 plan_check_g11 + grasp_oracle_g12）同一套 prompt / 範例 / 解碼 / 檢查；逐輪印出完整 prompt、LLM 原始回應、解析計畫、檢查結果。
最後一行印 "@@PLAN@@ <通過的計畫 JSON 或 null>" 給 live_demo.py 讀；不存檔。
用法：live_plan.py <scene> <target>（通常由 live_demo.py 呼叫）
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
BAR = "=" * 100
PLAN_TAG = "@@PLAN@@ "


def plan_live(scene, target):
    """g12 規劃（同 plan_llava_g12.main 的單題迴圈，參數同正式結果 final_8b），逐輪印出；回傳通過的計畫或 None。"""
    import torch
    from transformers import AutoProcessor, BitsAndBytesConfig, LlavaNextForConditionalGeneration
    import plan_check_g11 as PC
    import plan_llava as PL
    import plan_llava_g12 as G12
    sg, s0 = PC.load_sg(PL.SG_ROOT / scene / "scene_graph.json")
    n = sg["nodes"][target]
    task = G12.TASK_TMPL.format(i=target, noun=PL.gt_noun(n["name"]))
    tok = AutoProcessor.from_pretrained(PL.MODEL, local_files_only=True).tokenizer
    wrap = lambda txt: PL.chat([("user", txt)])
    gen_kw = dict(max_new_tokens=G12.MAX_NEW, do_sample=False, repetition_penalty=1.0)
    ex, _, _ = G12.build_examples()
    print(f"載入模型 {PL.MODEL}（4bit nf4）…", flush=True)
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
    model = LlavaNextForConditionalGeneration.from_pretrained(PL.MODEL, local_files_only=True, quantization_config=q, device_map="cuda:0").eval()
    proc = PC.OracleProc(G12.ORACLE)
    try:
        orc = PC.Oracle(proc, scene, len(sg["nodes"]))
        fbs = []
        for r in range(PL.MAX_ROUNDS):
            prompt = wrap(G12.prompt_body(ex, task, sg, fbs))
            print(f"\n{BAR}\n第 {r + 1} 輪 prompt（chat 包裝後，原樣送進模型）\n{BAR}\n{prompt}", flush=True)
            inp = tok(prompt, return_tensors="pt", add_special_tokens=True).to("cuda:0")
            Lt = int(inp["input_ids"].shape[1])
            if Lt + G12.MAX_NEW > PL.CTX_LIMIT:
                raise ValueError(f"prompt {Lt} + {G12.MAX_NEW} > {PL.CTX_LIMIT}")
            T = time.perf_counter()
            with torch.inference_mode():
                g = model.generate(**inp, **gen_kw)
            raw = tok.decode(g[0, Lt:], skip_special_tokens=True).strip()
            print(f"\n{BAR}\n第 {r + 1} 輪 LLM 回應（{int(g.shape[1] - Lt)} tokens，{time.perf_counter() - T:.1f} s）\n{BAR}\n{raw}", flush=True)
            plan, lenient = G12.parse_lenient(raw)
            print(f"\n解析出的計畫{'（用了 lenient JSON）' if lenient else ''}：{json.dumps(plan, ensure_ascii=False)}", flush=True)
            ck = PC.check(plan, sg, s0, target, orc)
            print(f"檢查器：{'通過' if ck['feasible'] else '不通過'}；類型={ck['fail_kind']}；回饋={ck['feedback']}", flush=True)
            if ck["feasible"]:
                return plan
            fbs.append(ck["feedback"])
        return None
    finally:
        proc.close()
        del model; torch.cuda.empty_cache()


if __name__ == "__main__":
    print(PLAN_TAG + json.dumps(plan_live(sys.argv[1], int(sys.argv[2]))), flush=True)
