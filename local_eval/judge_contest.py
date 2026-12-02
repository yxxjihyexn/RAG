r"""대회 실제 질문(250개)에서 우리 Top-5가 답을 담고 있는지 Haiku로 판정한다 (정답 없이 하는 '대회 문제 진단').

연습 평가셋(A/B)은 우리가 만든 문제라 대회에서 실제로 틀리는 곳을 못 비출 수 있다.
그래서 대회 질문 그대로, 제출한 Top-5 조각마다 yes/partial/no를 판정한다.
  - 5개 모두 yes가 아님  → '5위 안에 답이 없는' 의심 문제 (대회 Hit@5 실패 후보)
  - 1위가 yes가 아님      → '1위가 틀린' 의심 문제 (대회 Hit@1 실패 후보)

실행: venv\Scripts\python.exe local_eval\judge_contest.py steps/s16b_pick_prompt_v2
출력: local_eval/judge_contest_<run>.json
"""
import collections
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from make_eval import MODEL, client  # noqa: E402

SYSTEM = """보험 약관 검색 결과를 검토합니다. <question>은 고객 질문, <passage n="번호">는 검색된 약관 조각입니다 (앞의 [ ]는 그 조각이 속한 특약·구역).
조각마다 그 조각 '하나만' 보고 질문에 답할 수 있는지 판정하세요.
- yes: 이 조각만으로 질문이 묻는 내용(숫자·기간·조건·절차 등)에 답할 수 있다.
- partial: 관련 내용은 있지만 질문이 묻는 핵심이 빠졌거나 잘려 있거나 다른 경우를 다룬다.
- no: 답할 수 없다.
질문이 특정 특약을 가리키면, [ ]의 특약이 다른 조각은 no."""
SCHEMA = {"type": "object", "properties": {
    "checks": {"type": "array", "items": {"type": "object", "properties": {
        "n": {"type": "integer"}, "answer": {"type": "string", "enum": ["yes", "partial", "no"]}},
        "required": ["n", "answer"], "additionalProperties": False}},
    "missing": {"type": "string"}},
    "required": ["checks", "missing"], "additionalProperties": False}


def judge(item):
    q = item["question"]
    ps = "\n".join(f'<passage n="{i + 1}">[{h["contract"]}] {h["text"]}</passage>' for i, h in enumerate(item["hits"][:5]))
    msg = (f"<question>{q}</question>\n{ps}\n\n"
           "checks에 조각마다 판정을 쓰고, missing에는 yes가 하나도 없으면 '답하려면 어떤 내용이 필요한지' 한 줄로, 있으면 빈 문자열.")
    for _ in range(3):
        try:
            r = client().messages.create(model=MODEL, max_tokens=1500, system=SYSTEM,
                                         output_config={"format": {"type": "json_schema", "schema": SCHEMA}},
                                         messages=[{"role": "user", "content": msg}])
            out = json.loads(next(b.text for b in r.content if b.type == "text"))
            v = {c["n"]: c["answer"] for c in out["checks"]}
            return [v.get(i + 1, "no") for i in range(len(item["hits"][:5]))], out["missing"]
        except Exception:  # noqa: BLE001
            continue
    return ["unknown"] * 5, ""


def main():
    run = Path(sys.argv[1])
    items = json.loads((run / "retrieval.json").read_text(encoding="utf-8"))
    with ThreadPoolExecutor(8) as pool:
        res = list(pool.map(judge, items))
    out = []
    for it, (v, missing) in zip(items, res):
        out.append({"id": it["id"], "question": it["question"], "verdicts": v, "missing": missing,
                    "hits": [{"page": h["page"], "contract": h["contract"], "text": h["text"][:300]} for h in it["hits"][:5]]})
    (HERE / f"judge_contest_{run.name}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    no5 = [x for x in out if "yes" not in x["verdicts"]]
    top_bad = [x for x in out if x["verdicts"][0] != "yes"]
    first_yes = collections.Counter(next((i + 1 for i, v in enumerate(x["verdicts"]) if v == "yes"), 0) for x in out)
    print(f"대회 {len(out)}문제: 1위 yes {len(out) - len(top_bad)} / 5위 안 yes 없음 {len(no5)}")
    print("처음 yes가 나온 순위:", dict(sorted(first_yes.items())), "(0 = 없음)")
    print(f"저장: {HERE / f'judge_contest_{run.name}.json'}")


if __name__ == "__main__":
    main()
