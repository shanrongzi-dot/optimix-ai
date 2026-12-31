import json
import sys

sys.path.insert(0, ".")
from explain import _llm, explain


def judge(text):
    prompt = (
        "给下面营销预算解释打分，只回一个数字1-5，不要其他文字。"
        "标准：5=清楚具体、占比和建议明确；3=能懂但笼统；1=混乱或没信息。\n"
        f"解释：{text}"
    )
    raw = _llm(prompt)
    if not raw:
        return None
    for ch in raw:
        if ch in "12345":
            return int(ch)
    return None


def main():
    cases = [json.loads(line) for line in open("evals/cases.jsonl") if line.strip()]
    scores = []
    for c in cases:
        if c["type"] != "explain":
            continue
        text = explain(c["budget"], c["allocation"])
        s = judge(text)
        scores.append(s)
        print(s, text[:60])
    vals = [s for s in scores if s]
    if vals:
        print(
            f"\navg judge score: {sum(vals) / len(vals):.2f} over {len(vals)} explain cases"
        )


if __name__ == "__main__":
    main()
