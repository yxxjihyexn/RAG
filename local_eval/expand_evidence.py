"""연습 문제의 정답 근거를 '문장' → '문단'으로 넓힌다 (질문은 그대로).
공식 채점은 정답 근거 문단의 글자 2-gram 70% 이상이 passage 하나에 들어 있어야 정답이라,
근거가 짧으면 연습 점수가 실제보다 후하게 나온다.

방법: 그 쪽(+다음 쪽) 원문, 질문, 기존 근거 문장을 Haiku에 주고
      '질문에 답하는 데 필요한 문단(항·호 묶음)'을 원문 그대로 복사하게 한다 (대략 100~450자).
      원문에 그대로 있는지 확인되면 교체, 아니면 기존 근거 유지.
실행: venv\\Scripts\\python.exe local_eval\\expand_evidence.py
"""
import json
from concurrent.futures import ThreadPoolExecutor

import pymupdf

from make_eval import HERE, MODEL, PDF, client, norm

SET = HERE / "eval_set.json"

SYSTEM = """보험 약관 원문 <page>, 질문 <question>, 답의 핵심 근거 문장 <evidence>가 주어집니다.
이 질문의 '근거 문단'을 <page>에서 원문 그대로 복사하세요.
- 근거 문단 = 핵심 근거 문장을 포함하는, 하나의 의미 단위(조항의 한 항, 또는 항과 그에 딸린 호 목록, 표라면 해당 표 부분).
- 길이는 대략 100~450자. 핵심 근거 문장이 이미 그 정도로 완결된 문단이면 그대로 둬도 됩니다.
- 글자를 고치거나 요약하지 말고, 줄바꿈 정도만 달라도 됩니다. 쪽 번호·머리글은 넣지 마세요."""

SCHEMA = {"type": "object", "properties": {"paragraph": {"type": "string"}},
          "required": ["paragraph"], "additionalProperties": False}


def expand(item, text):
    msg = f"<question>{item['question']}</question>\n<evidence>{item['evidence']}</evidence>\n<page>\n{text}\n</page>"
    r = client().messages.create(model=MODEL, max_tokens=2000, system=SYSTEM,
                                 output_config={"format": {"type": "json_schema", "schema": SCHEMA}},
                                 messages=[{"role": "user", "content": msg}])
    return json.loads(next(b.text for b in r.content if b.type == "text"))["paragraph"]


def main():
    data = json.loads(SET.read_text(encoding="utf-8"))
    doc = pymupdf.open(PDF)
    page_text = lambda p: "\n".join(doc[i - 1].get_text() for i in (p, p + 1) if i <= doc.page_count)  # noqa: E731
    items = data["items"]
    with ThreadPoolExecutor(8) as pool:
        outs = list(pool.map(lambda it: expand(it, page_text(it["page"])), items))
    changed = 0
    for it, par in zip(items, outs):
        it.setdefault("evidence_short", it["evidence"])
        ok = norm(par) in norm(page_text(it["page"])) and norm(it["evidence_short"])[:20] in norm(par)
        if ok and len(norm(par)) >= len(norm(it["evidence_short"])):
            it["evidence"] = par.strip()
            changed += 1
    SET.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    L = sorted(len(i["evidence"]) for i in items)
    print(f"문단으로 넓힘 {changed}/{len(items)} — 근거 길이 최소 {L[0]} / 중앙 {L[len(L)//2]} / 최대 {L[-1]}")


if __name__ == "__main__":
    main()
