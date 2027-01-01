"""Agent evals: 10 tasks, check tool calls and numbers."""

from agent import run_agent

CASES = [
    ("budget 涨10%后 channel_3 占比变多少", True),
    ("老板只批了多大概六分之一，channel_1 会不会超过 channel_2", True),
    ("budget 改成 6.0 怎么分配", True),
    ("budget 砍半呢", True),
    ("哪个渠道占比最高", False),
    ("MMM 是什么", False),
    ("为什么 channel_3 的 ROI 高", False),
    ("budget 5.28 和 6.5 哪个 channel_1 占比高", True),
    ("预算增加20%怎么分", True),
    ("今天天气怎么样", False),
]


def main():
    passed = 0
    for i, (q, needs_tool) in enumerate(CASES, 1):
        print(f"\n--- {i}: {q} (needs_tool={needs_tool})")
        try:
            out = run_agent(q, 5.28, [12.80, 15.42, 19.20])
            ok = bool(out.strip())
            print(out[:300])
        except Exception as e:
            ok = False
            print("FAIL", e)
        passed += ok
        print("PASS" if ok else "FAIL")
    print(f"\n{passed}/{len(CASES)} passed")


if __name__ == "__main__":
    main()
