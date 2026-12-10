"""SP3 统一口径验证损失：把完整 val.bin 按顺序切成不重叠的 512 token 块，逐块算平均损失。

没有随机抽样；三个模型（56M、Tuna-Loop、272M）用同一组块，逐块对齐，可做配对比较。
用法：
  uv run python scripts/val_full.py <模型.pt> --val ~/tuna-data/pretrain/val.bin --out x.json [--loops R]
输出：均值、标准误、每块损失（配对比较用）。
"""
import argparse, json, math, os, sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tuna.loop import load  # noqa: E402


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--val", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--loops", type=int)
    p.add_argument("--seq", type=int, default=512)
    p.add_argument("--batch", type=int, default=32)
    a = p.parse_args()
    model, _ = load(a.model, loops=a.loops)
    model.eval()
    data = np.memmap(a.val, dtype=np.uint16, mode="r")
    n = (len(data) - 1) // a.seq                 # 第 i 块：输入 [i*seq, (i+1)*seq)，答案右移一位
    losses = []
    for s in range(0, n, a.batch):
        idx = range(s, min(n, s + a.batch))
        chunk = np.stack([data[i * a.seq:(i + 1) * a.seq + 1] for i in idx]).astype(np.int64)
        t = torch.from_numpy(chunk).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(t[:, :-1]).float()
        l = F.cross_entropy(logits.transpose(1, 2), t[:, 1:], reduction="none").mean(1)
        losses += l.tolist()
    x = np.array(losses)
    res = {"model": a.model, "loops": getattr(model, "infer_loops", None), "blocks": n, "tokens": n * a.seq,
           "loss": float(x.mean()), "se": float(x.std(ddof=1) / math.sqrt(n)),
           "ppl": float(math.exp(x.mean())), "per_block": [round(v, 5) for v in losses]}
    json.dump(res, open(a.out, "w"))
    print(f"{a.model} loops={res['loops']}: {n} 块，loss {res['loss']:.4f} ± {res['se']:.4f}（困惑度 {res['ppl']:.3f}）")


if __name__ == "__main__":
    main()
