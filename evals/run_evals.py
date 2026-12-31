import json
import sys

sys.path.insert(0, ".")
from explain import answer, explain


def run_case(c):
    if c["type"] == "explain":
        out = explain(c["budget"], c["allocation"])
    else:
        out = answer(c["question"], c["budget"], c["allocation"])
    fails = []
    for chk in c["checks"]:
        kind, _, val = chk.partition(":")
        if kind == "contains" and val not in out:
            fails.append(chk)
        if kind == "not_contains" and val in out:
            fails.append(chk)
    return out, fails


def main():
    cases = [json.loads(line) for line in open("evals/cases.jsonl") if line.strip()]
    passed = 0
    for i, c in enumerate(cases, 1):
        out, fails = run_case(c)
        ok = not fails
        passed += ok
        print(f"{i:02d} {'PASS' if ok else 'FAIL ' + str(fails)} {c['type']}")
        if not ok:
            print("   ", out[:120])
    print(f"\n{passed}/{len(cases)} passed")


if __name__ == "__main__":
    main()
