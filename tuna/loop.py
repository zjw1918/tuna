"""Tuna-Loop：同一副 12 层骨架，中间几层多走几遍（循环 Transformer）。

前奏（prelude 层，走 1 遍）→ 核心（core 层，同一套权重走 loops 遍）→ 收尾（其余层，走 1 遍）。
第 1 遍核心从前奏的输出 e 出发；之后每一遍：x = e + 门 ⊙ RMSNorm(上一遍的输出)。
门 = sigmoid(gate)，每个通道一个数，所有遍共用；gate 初值 -2（约开 12%）。
每走过一层就留一份自己的 KV 缓存：3 + 6×3 + 3 = 24 份。
"""
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from tuna.model import Tuna, TunaConfig


@dataclass
class LoopConfig(TunaConfig):
    prelude: int = 3        # 前奏几层
    core: int = 6           # 核心几层（剩下的是收尾）
    loops: int = 3          # 核心走几遍
    gate_init: float = -2.0


def parse_loop(spec):
    """'3,6x3,3' → (前奏 3, 核心 6, 走 3 遍, 收尾 3)。"""
    pre, mid, coda = spec.split(",")
    core, loops = mid.split("x")
    return int(pre), int(core), int(loops), int(coda)


class TunaLoop(Tuna):
    def __init__(self, cfg: LoopConfig):
        super().__init__(cfg)
        assert cfg.prelude + cfg.core < cfg.n_layers
        self.inject_norm = nn.RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.gate = nn.Parameter(torch.full((cfg.dim,), cfg.gate_init))
        self.infer_loops = cfg.loops            # 推理时走几遍，可以随时改
        self.ckpt_from = 4                      # 训练时走到 4 遍以上，核心层不存中间结果、反传时重算（省显存，结果不变）
        depth = cfg.n_layers + cfg.core * (cfg.loops - 1)   # 一个 token 实际经过几层
        for name, p in self.named_parameters():             # 残差出口按实际深度缩小
            if name.endswith(("wo.weight", "w2.weight")):
                nn.init.normal_(p, std=0.02 / (2 * depth) ** 0.5)

    def visits(self, loops=None):
        """一个 token 依次经过的层号，例如 [0,1,2, 3..8, 3..8, 3..8, 9,10,11]。"""
        c = self.cfg
        loops = loops or self.infer_loops
        core = list(range(c.prelude, c.prelude + c.core))
        return list(range(c.prelude)) + core * loops + list(range(c.prelude + c.core, c.n_layers))

    def make_caches(self, loops=None):
        return [{} for _ in self.visits(loops)]

    def forward(self, tokens, targets=None, caches=None, start=0, embeds=None, loops=None):
        c = self.cfg
        loops = loops or self.infer_loops
        if caches is not None and len(caches) < len(self.visits(loops)):   # 每一次经过各要一份
            caches.extend({} for _ in range(len(self.visits(loops)) - len(caches)))
        x = self.embed(tokens) if embeds is None else embeds
        T = x.shape[1]
        cos, sin = self.rope_cos[start:start + T], self.rope_sin[start:start + T]
        gate = torch.sigmoid(self.gate)
        for k, i in enumerate(self.visits(loops)):     # k：第几次经过；i：哪一层
            if k == c.prelude:
                e = x                                  # 前奏走完：这就是「原稿」
            elif i == c.prelude and k > c.prelude:     # 电梯回到核心第一层：开始新的一遍
                x = e + gate * self.inject_norm(x)     # 夹上原稿，门决定上一遍放进来多少
            if caches is None and self.training and loops >= self.ckpt_from and c.prelude <= i < c.prelude + c.core:
                x = checkpoint(self.layers[i], x, cos, sin, use_reentrant=False)
            else:
                x = self.layers[i](x, cos, sin, None if caches is None else caches[k])
        logits = self.output(self.norm(x))
        if targets is None:
            return logits
        loss = nn.functional.cross_entropy(logits.float().view(-1, logits.size(-1)),
                                           targets.reshape(-1), ignore_index=-100)
        return logits, loss


def load(path, device="cuda", loops=None):
    """认得出两种检查点：普通 Tuna 和 Tuna-Loop。loops 改推理时走几遍。"""
    ck = torch.load(path, map_location=device, weights_only=False)
    if "loops" in ck["config"]:
        model = TunaLoop(LoopConfig(**ck["config"])).to(device)
    else:
        model = Tuna(TunaConfig(**ck["config"])).to(device)
    sd = {k.removeprefix("_orig_mod."): v for k, v in ck["model"].items()}
    model.load_state_dict(sd)
    if loops and isinstance(model, TunaLoop):
        model.infer_loops = loops
    return model, ck
