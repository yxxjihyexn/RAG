r"""연습 문제 보강: 표에서 답을 찾는 문제 30개 추가 (체크리스트 PART 3 '평가 데이터를 다양하게')
기존 100문항은 표 문제가 적어서(분류표 유형 5개) 표 추출 방식을 바꿔도 효과를 잴 수 없다.

방법: 표가 있는 쪽(파싱 결과에 표가 나온 쪽)을 무작위로 골라 Haiku에게 원문(get_text)을 주고,
      '표의 특정 행·칸을 읽어야 답할 수 있는 질문' + 그 행 원문(evidence)을 만들게 한다.
      evidence가 원문에 그대로 있는지 확인해 지어낸 건 버린다. → eval_set.json에 e101~e130으로 추가 (table=True)
실행: venv\Scripts\python.exe local_eval\make_eval_tables.py
"""
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor

import pymupdf

from make_eval import HERE, MODEL, PDF, client, contract_of, norm, page_sections

sys.path.insert(0, str(HERE.parent))
from core import filter_pages, parsed_pages  # noqa: E402

SET = HERE / "eval_set.json"
SEED, N_ADD = 7, 30

SYSTEM = """당신은 보험 약관 검색 대회의 연습 문제를 만드는 사람입니다.
<page>는 치아보험 약관 PDF 한 쪽의 원문이고, 이 쪽에는 표가 있습니다. <contract>는 이 쪽이 속한 계약입니다.
표의 특정 행이나 칸을 읽어야만 답할 수 있는 질문 1개와 그 근거 원문을 만드세요.

- 질문은 고객이나 상담사가 물을 법한 자연스러운 한두 문장. 표의 값(비율·금액·기간·코드·분류·지급률 등)을 묻는다.
- 이 쪽이 특약에 속하면 질문에서 그 특약을 알아볼 수 있게 한다(정식 이름 또는 '임플란트 특약' 같은 표현).
- "이 표", "위 표"처럼 문서를 가리키는 말은 쓰지 않는다.
- evidence: 답이 들어 있는 표의 행(필요하면 열 제목 포함)을 <page>에서 그대로 복사(40~300자). 줄바꿈은 그대로 둬도 된다. 고쳐 쓰지 말 것.
- qtype: 분류·코드·항목을 묻으면 "분류표", 비율·금액·기간을 묻으면 "숫자·기간".
- 표가 목차이거나 질문을 만들 수 없으면 usable=false, 나머지는 빈 문자열."""

SCHEMA = {
    "type": "object",
    "properties": {
        "usable": {"type": "boolean"},
        "qtype": {"type": "string", "enum": ["분류표", "숫자·기간", ""]},
        "question": {"type": "string"},
        "answer": {"type": "string"},
        "evidence": {"type": "string"},
    },
    "required": ["usable", "qtype", "question", "answer", "evidence"],
    "additionalProperties": False,
}


def gen(page, text, contract):
    msg = f"<contract>{contract}</contract>\n<page number=\"{page}\">\n{text}\n</page>"
    r = client().messages.create(model=MODEL, max_tokens=2000, system=SYSTEM,
                                 output_config={"format": {"type": "json_schema", "schema": SCHEMA}},
                                 messages=[{"role": "user", "content": msg}])
    return json.loads(next(b.text for b in r.content if b.type == "text"))


def main():
    data = json.loads(SET.read_text(encoding="utf-8"))
    if any(i.get("table") for i in data["items"]):
        sys.exit("이미 표 문제가 추가되어 있습니다.")
    doc = pymupdf.open(PDF)
    sections = page_sections(doc)
    kept, _ = filter_pages(parsed_pages())
    table_pages = sorted(p["page"] for p in kept if "|---" in p["text"])
    used = {i["page"] for i in data["items"]}
    rng = random.Random(SEED)
    # 쪽마다 1문제, 이미 쓴 쪽은 뒤로 (부족하면 같은 쪽에서 한 번 더)
    order = rng.sample([p for p in table_pages if p not in used], len([p for p in table_pages if p not in used]))
    order += rng.sample(table_pages, len(table_pages))
    texts = {p: doc[p - 1].get_text() for p in table_pages}

    added, rejected, i = [], [], 0
    with ThreadPoolExecutor(8) as pool:
        while len(added) < N_ADD and i < len(order):
            batch = order[i:i + (N_ADD - len(added)) + 4]
            i += len(batch)
            futs = [(p, pool.submit(gen, p, texts[p], contract_of(sections[p], p))) for p in batch]
            for p, f in futs:
                if len(added) >= N_ADD:
                    break
                g = f.result()
                if not g["usable"] or not g["question"].strip():
                    rejected.append({"page": p, "reason": "질문 만들 수 없음"})
                    continue
                if len(norm(g["evidence"])) < 15 or norm(g["evidence"]) not in norm(texts[p]):
                    rejected.append({"page": p, "reason": "evidence가 원문에 없음"})
                    continue
                n = len(data["items"]) + len(added) + 1
                added.append({"id": f"e{n:03d}", "question": g["question"], "qtype": g["qtype"], "page": p,
                              "section": sections[p], "contract": contract_of(sections[p], p),
                              "evidence": g["evidence"].strip(), "answer": g["answer"], "table": True})
                print(f"{added[-1]['id']} p.{p:3d} [{g['qtype']}] {g['question']}")
    data["items"] += added
    data["n"] = len(data["items"])
    data.setdefault("rejected_tables", rejected)
    SET.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n표 문제 {len(added)}개 추가 (버림 {len(rejected)}) → 전체 {data['n']}문항")


if __name__ == "__main__":
    main()
