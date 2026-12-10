"""SP3：3070 上的生成速度和显存（贪心，一条请求，带 KV 缓存，和 chat.py 同一条路 tuna/infer.stream）。

用法：uv run python scripts/gen_speed.py <模型.pt> <tokenizer.json> --out x.json [--loops R]
"""
import argparse, json, os, statistics, sys, time

import torch
from tokenizers import Tokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tuna.infer import stream  # noqa: E402
from tuna.loop import load  # noqa: E402

PROMPT = "问：为什么天空是蓝色的？\n答："


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("tokenizer")
    p.add_argument("--out", required=True)
    p.add_argument("--loops", type=int)
    p.add_argument("--new", type=int, default=256)
    a = p.parse_args()
    tok = Tokenizer.from_file(a.tokenizer)
    model, _ = load(a.model, loops=a.loops)
    model.eval()
    ids = tok.encode(PROMPT).ids
    end = tok.token_to_id("<|im_end|>")
    calls = [0]
    model.register_forward_hook(lambda *_: calls.__setitem__(0, calls[0] + 1))   # 每生成一个 token 前向一次
    runs = []
    torch.cuda.reset_peak_memory_stats()
    for i in range(4):                                   # 第 1 次热身，不算
        torch.cuda.synchronize()
        t0 = time.time()
        calls[0] = 0
        for _ in stream(model, tok, ids, max_new=a.new, temperature=0, rep=1.0):
            pass
        torch.cuda.synchronize()
        n = calls[0] - 1                                 # 减去读题（prefill）那一次
        if i:
            runs.append(n / (time.time() - t0))
    res = {"model": a.model, "loops": getattr(model, "infer_loops", None),
           "tok_s": round(statistics.median(runs), 1), "runs": [round(r, 1) for r in runs],
           "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
           "file_mb": round(os.path.getsize(a.model) / 2**20, 1)}
    json.dump(res, open(a.out, "w"))
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
