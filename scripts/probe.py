"""探针：比考卷更细的两把尺子（特别篇3）。

1. 计算题 300 道（脚本按固定种子生成，6 级各 50 道）：一位数加法、不进位两位数、进位两位数、三位数、
   「树上有几只鸟」减法、星期推算。每道题前放 3 道同级例题，基座模型照着格式续写。
   两个分数：贪心解码答对率；正确答案的平均负对数似然（nll，越小越好，0% 对 0% 时也能看出进步）。
2. 常识对照组 80 题（data/probe_knowledge.jsonl）：四选一，看模型给哪个选项的分最高（不用生成）。
   也报正确选项的 nll。

用法：python scripts/probe.py <模型.pt> <tokenizer.json> [--loops R] [--out 结果.json]
"""
import argparse, json, math, os, random, re, sys

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tuna.infer import stream  # noqa: E402
from tuna.loop import load  # noqa: E402

KNOW = os.path.join(os.path.dirname(__file__), "..", "data", "probe_knowledge.jsonl")
WEEK = "一二三四五六日"


def make_calc(seed=15):
    """返回 {级别: [(题, 答案), ...]}；每级先抽 3 道当例题，再抽 50 道不重复的考题。"""
    rnd = random.Random(seed)

    def add1():
        a, b = rnd.randint(1, 9), rnd.randint(1, 9)
        return f"{a}加{b}等于几？", str(a + b)

    def add2():                          # 两位数，个位、十位都不进位
        while True:
            a, b = rnd.randint(10, 89), rnd.randint(10, 89)
            if a % 10 + b % 10 < 10 and a // 10 + b // 10 < 10:
                return f"{a}加{b}等于几？", str(a + b)

    def add2c():                         # 两位数，个位进位，和小于 100
        while True:
            a, b = rnd.randint(10, 89), rnd.randint(10, 89)
            if a % 10 + b % 10 >= 10 and a + b < 100:
                return f"{a}加{b}等于几？", str(a + b)

    def add3():
        a, b = rnd.randint(100, 899), rnd.randint(100, 899)
        return f"{a}加{b}等于几？", str(a + b)

    def birds():
        a = rnd.randint(5, 20)
        b = rnd.randint(1, a - 1)
        return f"树上有{a}只鸟，飞走了{b}只，还剩几只？", str(a - b)

    def week():
        d, n = rnd.randint(0, 6), rnd.randint(1, 20)   # 7 × 20 = 140 种，够抽 53 道不重复
        return f"今天是星期{WEEK[d]}，再过{n}天是星期几？", f"星期{WEEK[(d + n) % 7]}"

    out = {}
    for name, f in [("一位数加法", add1), ("两位数不进位", add2), ("两位数进位", add2c),
                    ("三位数加法", add3), ("减法应用题", birds), ("星期推算", week)]:
        seen, items = set(), []
        while len(items) < 53:
            q, ans = f()
            if q not in seen:
                seen.add(q)
                items.append((q, ans))
        out[name] = {"shots": items[:3], "items": items[3:]}
    return out


@torch.no_grad()
def nll(model, tok, prefix, answer):
    """在 prefix 之后，模型给 answer 的负对数似然，按 answer 的 UTF-8 字节数平均。
    按字节而不按 token：一个汉字被分词切成 1 个还是 3 个 token，概率之积都一样，
    按 token 平均会偏袒被切碎的选项。"""
    p, a = tok.encode(prefix).ids, tok.encode(answer).ids
    assert p + a == tok.encode(prefix + answer).ids, f"分词在边界处合并了：{answer!r}"
    x = torch.tensor([p + a], device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(x[:, :-1]).float()
    lp = F.log_softmax(logits[0, len(p) - 1:], -1)
    return -lp.gather(1, torch.tensor(a, device="cuda")[:, None]).sum().item() / len(answer.encode())


def greedy(model, tok, prefix, max_new=12):
    torch.manual_seed(0)
    text = ""
    for piece in stream(model, tok, tok.encode(prefix).ids, max_new=max_new, temperature=0, rep=1.0):
        text += piece
        if "\n" in text:
            break
    return text.split("\n")[0].strip()


def judge(ans, gold):
    if gold.startswith("星期"):
        days = re.findall(r"星期[一二三四五六日]", ans.replace("星期天", "星期日"))
        if not days:
            return False
        return (days[-1] if "今天" in ans else days[0]) == gold   # 复述了「今天是星期几」就看最后一个
    # 复述了题目（「8加4等于12」「…还剩2只」）就取「等于 / 剩 / 是」后面的数字，否则取句首的数字
    ans = re.split(r"[。？！?!]", ans)[0]          # 只看第一句，不让后面续写的题目混进来
    m = re.search(r"(?:等于|剩下?|是)\D{0,2}?(\d+)", ans)
    if m:
        return m.group(1) == gold
    m = re.match(r"\d+", ans)
    return bool(m) and m.group() == gold


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("tokenizer")
    p.add_argument("--loops", type=int)
    p.add_argument("--out")
    a = p.parse_args()
    tok = Tokenizer.from_file(a.tokenizer)
    model, _ = load(a.model, loops=a.loops)
    model.eval()
    report = {"model": a.model, "loops": getattr(model, "infer_loops", None), "calc": {}, "items": []}

    for name, lv in make_calc().items():
        shots = "".join(f"问：{q}\n答：{ans}\n\n" for q, ans in lv["shots"])
        ok, nlls = 0, []
        for q, gold in lv["items"]:
            prefix = f"{shots}问：{q}\n答："
            ans = greedy(model, tok, prefix)
            good = judge(ans, gold)
            ok += good
            nlls.append(nll(model, tok, prefix, gold))
            report["items"].append({"level": name, "q": q, "gold": gold, "answer": ans, "ok": good,
                                    "nll": round(nlls[-1], 4)})
        report["calc"][name] = {"acc": ok / len(lv["items"]), "nll": sum(nlls) / len(nlls)}
        print(f"{name}：答对 {ok}/{len(lv['items'])}  nll {report['calc'][name]['nll']:.3f}")

    ok, nlls = 0, []
    for line in open(KNOW):
        it = json.loads(line)
        prefix = f"问：{it['q']}\n答："
        opts = [it["a"]] + it["x"]
        scores = [nll(model, tok, prefix, o) for o in opts]
        good = min(range(4), key=lambda i: scores[i]) == 0
        ok += good
        nlls.append(scores[0])
        report["items"].append({"level": "常识", "q": it["q"], "gold": it["a"], "ok": good,
                                "scores": [round(s, 3) for s in scores]})
    n = sum(1 for _ in open(KNOW))
    report["know"] = {"acc": ok / n, "nll": sum(nlls) / n}
    print(f"常识对照组：四选一答对 {ok}/{n}  正确选项 nll {report['know']['nll']:.3f}")
    calc = report["calc"]
    report["calc_all"] = {"acc": sum(v["acc"] for v in calc.values()) / len(calc),
                          "nll": sum(v["nll"] for v in calc.values()) / len(calc)}
    print(f"计算题合计：答对率 {report['calc_all']['acc']:.1%}  nll {report['calc_all']['nll']:.3f}")
    if a.out:
        json.dump(report, open(a.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
