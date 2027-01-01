"""Single agent: LLM decides when to call optimize(budget)."""

import requests
from google import genai
from google.genai import types

API = "https://optimix-ai.duckdns.org/optimize"
MODEL = "gemini-3.5-flash-lite"


def optimize(budget: float) -> dict:
    """Run the MMM optimizer for a budget and return channel allocation."""
    resp = requests.post(API, json={"budget": budget}, timeout=60)
    resp.raise_for_status()
    data = resp.json()
    if not data.get("success"):
        return {"error": "infeasible budget"}
    alloc = data["allocation"]
    total = sum(alloc)
    return {
        "budget": budget,
        "allocation": alloc,
        "shares_percent": [round(v / total * 100, 1) for v in alloc],
    }


def run_agent(question, budget, allocation):
    client = genai.Client()  # GEMINI_API_KEY from env
    config = types.GenerateContentConfig(
        tools=[optimize],
        system_instruction=(
            "你是营销预算顾问。当前 budget 和 allocation 已给出。"
            "需要新 budget 的分配时调用 optimize 工具，不要自己算数。"
            "对比方案就多次调用。只依据工具结果和当前数字回答，"
            "不要编造 ROI。答不出明说无法回答。"
            "对比两个 budget 时必须分别调用 optimize 两次再比较，不要直接拒答。"
        ),
    )
    contents = [f"当前 budget={budget}, allocation={allocation}\n问题={question}"]
    for _ in range(3):
        resp = client.models.generate_content(
            model=MODEL, contents=contents, config=config
        )
        calls = resp.function_calls or []
        if not calls:
            return (resp.text or "").strip()
        contents.append(resp.candidates[0].content)
        for call in calls:
            result = optimize(**dict(call.args))
            print("tool call:", call.name, dict(call.args), "->", result)
            contents.append(
                types.Content(
                    role="tool",
                    parts=[
                        types.Part.from_function_response(
                            name=call.name, response=result
                        )
                    ],
                )
            )
    return "已达到工具调用上限，无法完成。"


if __name__ == "__main__":
    print(
        run_agent(
            "老板只批了比现在多大概六分之一，channel_1 会不会超过 channel_2",
            5.28,
            [12.80, 15.42, 19.20],
        )
    )
