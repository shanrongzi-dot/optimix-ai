"""LLM layer for OptiMix: explanation + Q&A (free-form and what-if).

Two kinds of work, as decided 2026-12-23:
1. Translate numbers into plain language: explain(budget, allocation).
2. Q&A: answer(question, budget, allocation).
   - What-if (e.g. "budget 砍半呢"): parse the new budget, call the
     /optimize API to recompute, then explain old vs new. The LLM never
     does the arithmetic itself.
   - Free-form: answer only from the current budget/allocation. If the
     result does not contain the answer (e.g. ROI), say so plainly
     instead of inventing it.

Uses Gemini (free tier) when GEMINI_API_KEY is set; falls back to
rule-based templates when the key is missing or the call fails, so the
Streamlit page never breaks because of this layer.
"""

import os
import re

CHANNELS = ["channel_1", "channel_2", "channel_3"]
MODEL = "gemini-3.5-flash-lite"
API = "https://optimix-ai.duckdns.org/optimize"


def _shares(allocation):
    total = sum(allocation)
    return [v / total * 100 if total else 0 for v in allocation]


def _template(budget, allocation):
    parts = [
        f"{name} 分配 {value:.2f}（占 {share:.1f}%）"
        for name, value, share in zip(CHANNELS, allocation, _shares(allocation))
    ]
    top = CHANNELS[allocation.index(max(allocation))]
    return (
        f"总预算 {budget} 的最优分配：" + "；".join(parts) + "。"
        f"投入最高的是 {top}，建议优先保障该渠道，同时保留其余渠道的覆盖。"
    )


def _llm(prompt):
    """Return Gemini text, or None when unavailable/failing."""
    if not os.environ.get("GEMINI_API_KEY"):
        return None
    try:
        from google import genai

        client = genai.Client()  # reads GEMINI_API_KEY from env
        response = client.models.generate_content(model=MODEL, contents=prompt)
        return (response.text or "").strip() or None
    except Exception:
        return None


def explain(budget, allocation):
    prompt = (
        "你是营销预算顾问。只依据下面数字，用中文写 3 句解释："
        "第一句报各渠道占比，第二句指出投入最高和最低的渠道，"
        "第三句给一条预算执行建议。不要编造 ROI 或数字之外的信息。"
        "allocation 之和与 budget 不是同一量纲，不要写合计等于总预算。\n"
        f"budget={budget}, allocation={dict(zip(CHANNELS, allocation))}, "
        f"shares_percent={[round(s, 1) for s in _shares(allocation)]}（占比已算好，直接用，不要自己算）"
    )
    return _llm(prompt) or _template(budget, allocation)


def parse_new_budget(question, budget):
    """Return the what-if budget implied by the question, or None."""
    q = question.lower()
    m = re.search(r"(?:改成|改为|设为|变成|to|=)\s*(\d+(?:\.\d+)?)", q)
    if m and ("budget" in q or "预算" in q):
        return float(m.group(1))
    if any(w in q for w in ["砍半", "减半", "一半", "half"]):
        return budget / 2
    if any(w in q for w in ["加倍", "翻倍", "double", "twice"]):
        return budget * 2
    m = re.search(
        r"(增加|提高|涨|up|increase|减少|降低|降|down|decrease|cut)\s*(\d+(?:\.\d+)?)\s*%",
        q,
    )
    if m:
        pct = float(m.group(2)) / 100
        up = m.group(1) in ["增加", "提高", "涨", "up", "increase"]
        return budget * (1 + pct if up else 1 - pct)
    return None


def _fetch_allocation(budget):
    import requests

    resp = requests.post(API, json={"budget": budget}, timeout=60)
    resp.raise_for_status()
    data = resp.json()
    if not data.get("success"):
        raise ValueError("optimizer returned success=False")
    return data["allocation"]


def _what_if(question, budget, allocation, new_budget):
    try:
        new_alloc = _fetch_allocation(new_budget)
    except Exception:
        return (
            f"budget={new_budget:g} 超出当前模型的可行范围，优化器算不出可行分配。"
            f"试试接近当前 budget={budget:g} 的小幅变化，比如增减 10%。"
        )
    prompt = (
        "你是营销预算顾问。用户问了一个 what-if 问题，新分配已由优化器算好。"
        "只依据下面数字，用中文说明新旧分配的差异，不要自己算数、不要编造 ROI。\n"
        f"问题={question}\n旧 budget={budget}, 旧 allocation={dict(zip(CHANNELS, allocation))}\n"
        f"新 budget={new_budget}, 新 allocation={dict(zip(CHANNELS, new_alloc))}"
    )
    text = _llm(prompt)
    if text:
        return text
    lines = [f"budget 从 {budget:g} 变为 {new_budget:g}，优化器重算的新分配："]
    for name, old, new in zip(CHANNELS, allocation, new_alloc):
        lines.append(f"{name}: {old:.2f} → {new:.2f}（{new - old:+.2f}）")
    return "\n".join(lines)


_UNANSWERABLE = ["roi", "回报", "收益", "效果", "转化", "为什么.*高", "why.*high"]


def _free_form_template(question, budget, allocation):
    q = question.lower()
    if any(re.search(p, q) for p in _UNANSWERABLE):
        return (
            "基于当前结果无法回答：这里只有 budget 和 allocation，"
            "没有 ROI 等模型指标。需要模型指标才能解释渠道效果，我不编造。"
        )
    shares = _shares(allocation)
    facts = "；".join(
        f"{name} {value:.2f}（占 {share:.1f}%）"
        for name, value, share in zip(CHANNELS, allocation, shares)
    )
    top = CHANNELS[allocation.index(max(allocation))]
    low = CHANNELS[allocation.index(min(allocation))]
    return (
        f"当前 budget={budget}，分配为：{facts}。占比最高的是 {top}，最低的是 {low}。"
    )


def _rag_context(question):
    try:
        import sys

        sys.path.insert(0, "rag")
        from retrieve import retrieve

        hits = retrieve(question, top_k=2)
        return "\n".join(f"[{path}] {text}" for _, path, text in hits)
    except Exception:
        return ""


def answer(question, budget, allocation):
    new_budget = parse_new_budget(question, budget)
    if new_budget is not None:
        return _what_if(question, budget, allocation, new_budget)
    context = _rag_context(question)
    prompt = (
        "你是营销预算顾问。只依据下面 budget、allocation 和文档回答用户问题，"
        "占比最高/最低等可从 allocation 直接看出的，要直接回答并写出渠道名如 channel_3。"
        "不要编造 ROI 或结果里没有的信息；如果结果和文档都没有答案，"
        "明说「基于当前结果无法回答，需要模型指标」。用了文档在末尾标注出处。\n"
        f"budget={budget}, allocation={dict(zip(CHANNELS, allocation))}\n"
        f"文档：\n{context}\n问题={question}"
    )
    return _llm(prompt) or _free_form_template(question, budget, allocation)


if __name__ == "__main__":
    print(explain(5.28, [12.80, 15.42, 19.20]))
    print(answer("哪个渠道占比最高", 5.28, [12.80, 15.42, 19.20]))
    print(answer("为什么 channel_3 的 ROI 高", 5.28, [12.80, 15.42, 19.20]))
