r"""1위 실패 분석: '정답은 5위 안에 있는데 1위가 아닌' 문제에서, 1위로 뽑힌 조각이 실제로 답을 담고 있는지 Haiku로 판정한다.

판정 (조각 하나만 보고 질문에 답할 수 있는가)
  yes     = 이 조각만으로 질문에 답할 수 있음
  partial = 관련 내용은 있지만 질문이 묻는 핵심(숫자·조건 등)이 빠짐
  no      = 답할 수 없음
→ 1위 조각이 yes면 '같은 내용이 다른 곳에도 있는' 경우(연습 문제가 한 곳만 정답으로 침),
  partial/no면 Haiku가 진짜로 잘못 고른 경우.

실행: venv\Scripts\python.exe local_eval\judge_top1.py steps/s15c_rerank_fuse_half
입력: local_eval/failures_{A,B}_<run>.json (analyze_failures.py 결과) / 출력: local_eval/judge_top1_<run>.json
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from make_eval import MODEL, client  # noqa: E402

SYSTEM = """보험 약관 조각 <passage> 하나만 보고 고객 질문 <question>에 답할 수 있는지 판정하세요.
- yes: 이 조각만으로 질문이 묻는 내용(숫자·기간·조건·절차 등)에 답할 수 있다.
- partial: 관련 내용은 있지만 질문이 묻는 핵심이 빠져 있거나 다른 경우를 다룬다.
- no: 답할 수 없다.
질문이 특정 특약을 가리키면, 조각 앞 [ ]의 특약이 다르면 no."""
SCHEMA = {"type": "object", "properties": {"verdict": {"type": "string", "enum": ["yes", "partial", "no"]},
                                           "reason": {"type": "string"}},
          "required": ["verdict", "reason"], "additionalProperties": False}


def judge(q, passage):
    for _ in range(3):  # 응답이 비거나 잘리면 다시 물음
        try:
            r = client().messages.create(model=MODEL, max_tokens=1000, system=SYSTEM,
                                         output_config={"format": {"type": "json_schema", "schema": SCHEMA}},
                                         messages=[{"role": "user", "content": f"<question>{q}</question>\n<passage>\n{passage}\n</passage>"}])
            txt = next((b.text for b in r.content if b.type == "text"), None)
            if txt:
                return json.loads(txt)
        except Exception:  # noqa: BLE001
            continue
    return {"verdict": "unknown", "reason": "판정 불가"}


def main():
    run = Path(sys.argv[1]).name
    cases = []
    for s in "AB":
        f = HERE / f"failures_{s}_{run}.json"
        for x in json.loads(f.read_text(encoding="utf-8")):
            if x["why"][0] == "E":  # 정답은 5위 안, 1위는 다른 조각
                cases.append({**x, "set": s})
    with ThreadPoolExecutor(8) as pool:
        tops = list(pool.map(lambda x: judge(x["question"], f"[{x['top1']['contract']}] {x['top1']['text']}"), cases))
        golds = list(pool.map(lambda x: judge(x["question"], f"[{x['contract']}] {x['evidence']}"), cases))
    out = []
    for x, t, g in zip(cases, tops, golds):
        out.append({"set": x["set"], "id": x["id"], "question": x["question"], "final_rank": x["final_rank"],
                    "top1_page": x["top1"]["page"], "gold_page": x["page"], "same_contract": x["top1"]["same_contract"],
                    "top1_verdict": t["verdict"], "top1_reason": t["reason"], "gold_verdict": g["verdict"],
                    "top1_text": x["top1"]["text"][:160], "gold_text": x["evidence"][:160]})
    (HERE / f"judge_top1_{run}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    import collections
    for s in "AB":
        o = [x for x in out if x["set"] == s]
        c = collections.Counter(x["top1_verdict"] for x in o)  # unknown = 판정 불가
        g = collections.Counter(x["gold_verdict"] for x in o)
        print(f"평가셋 {s}: 정답은 5위 안인데 1위가 아닌 {len(o)}문제 → 1위 조각 판정 yes {c['yes']} / partial {c['partial']} / no {c['no']}"
              f"  (참고: 정답 근거 판정 yes {g['yes']} / partial {g['partial']} / no {g['no']})")
    print(f"\n저장: {HERE / f'judge_top1_{run}.json'}")


if __name__ == "__main__":
    main()
