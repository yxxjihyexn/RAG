r"""평가셋 B: 대회 질문처럼 '일상어로 바꿔 말한' 연습 문제 100개 (평가셋 업데이트 — 검색 시스템 버전(sNN)과는 별개)

왜: 평가셋 A(eval_set.json, 122문항)는 질문에 약관 단어가 그대로 많이 들어가 너무 쉬웠다.
    질문 단어가 검색된 1위 조각에 그대로 있는 비율(중앙값): 대회 0.50 / 평가셋 A 0.67 (특약 단서 없는 질문은 0.82)
    → 일상어 질문을 잘 이해하는 개선(예: 임베딩 교체)의 효과가 연습에서 작게 보였다 (연습 +0.06, 실제 +0.14).

방법
1. 목차·간지·빈 쪽을 뺀 본문 쪽을 무작위로 고르고(seed 2026), Haiku가 질문 1개 + 근거 문단(원문 그대로)을 만든다.
2. 질문은 고객 말투로, 약관 용어·조항 번호를 그대로 쓰지 않게 한다.
3. 코드 검사 (통과 못 하면 버림):
   - 근거 문단이 그 쪽 원문에 실제로 있는가 (공백 무시)
   - 쉬움 검사: 질문의 단어(Kiwi 형태소, 2글자 이상) 중 근거 문단에 그대로 있는 비율 ≤ 0.55
   - 특약 단서 비율을 대회와 같게: 특약 쪽에서 만든 문제 중 일부만 특약 이름을 넣게 지시하고, 전체 24% 근처로 맞춤
4. → eval_set_B.json (평가셋 A = eval_set.json은 그대로 둠)

실행: venv\Scripts\python.exe local_eval\make_eval_B.py
"""
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor

import pymupdf

from make_eval import HERE, MODEL, PDF, client, contract_of, norm, page_sections

sys.path.insert(0, str(HERE.parent))
from core import filter_pages, parsed_pages, rider_in_question, toks  # noqa: E402

OUT = HERE / "eval_set_B.json"
SEED, N_TARGET, CLUE_RATE, MAX_OVERLAP = 2026, 100, 0.24, 0.55
QTYPES = ["일상 표현", "숫자·기간", "조건·예외", "일상 표현", "조건·예외"]  # 대회 예시처럼 일상형 비중을 높게

SYSTEM = """당신은 보험 약관 검색 대회의 연습 문제를 만드는 사람입니다.
<page>는 치아보험 약관 한 쪽의 원문, <contract>는 이 쪽이 속한 계약입니다.
실제 고객이나 상담사가 할 법한 질문 1개와, 그 답의 근거 문단을 만드세요.

질문 작성 규칙 (가장 중요)
- 고객의 일상 말투로 쓴다. 약관에 나오는 전문 용어·명사를 그대로 옮기지 말고, 고객이 실제로 쓸 말로 바꾼다.
  예) '보험계약대출' → '보험 담보로 돈 빌리는 거', '납입최고' → '보험료 밀렸다고 연락 오는 거', '부활' → '끊긴 보험 다시 살리기'
- 조항 번호(제n조), 표 제목, 약관 문장을 그대로 쓰지 않는다. 상황을 곁들여도 좋다(예: "애가 넘어져서 앞니가 깨졌는데…").
- "이 조항", "위 내용"처럼 문서를 가리키는 말 금지. 한두 문장, 대략 30~70자.
- <rider>가 '넣기'이면 특약을 알아볼 수 있는 이름(정식 이름이나 '임플란트 특약' 같은 줄임말)을 질문에 넣는다.
  '빼기'이면 특약 이름을 넣지 않는다.
- 질문 유형은 <type>을 따르되, 이 쪽에 맞지 않으면 가장 맞는 유형을 qtype에 쓴다.

근거(evidence): 답이 들어 있는 문단(항 하나, 또는 항과 딸린 호 목록)을 <page>에서 그대로 복사, 100~450자. 고쳐 쓰지 말 것.
목차·서식처럼 질문을 만들 수 없는 쪽이면 usable=false, 나머지는 빈 문자열."""

SCHEMA = {
    "type": "object",
    "properties": {
        "usable": {"type": "boolean"},
        "qtype": {"type": "string", "enum": ["일상 표현", "숫자·기간", "조건·예외", "분류표", "특약 지정", ""]},
        "question": {"type": "string"},
        "answer": {"type": "string"},
        "evidence": {"type": "string"},
    },
    "required": ["usable", "qtype", "question", "answer", "evidence"],
    "additionalProperties": False,
}


def word_overlap(q: str, ev: str) -> float:
    a = {w for w in toks(q) if len(w) >= 2}
    b = set(toks(ev))
    return len(a & b) / len(a) if a else 1.0


def gen(page, text, contract, qtype, rider):
    msg = (f"<contract>{contract}</contract>\n<type>{qtype}</type>\n<rider>{rider}</rider>\n"
           f"<page number=\"{page}\">\n{text}\n</page>")
    r = client().messages.create(model=MODEL, max_tokens=4000, system=SYSTEM,
                                 output_config={"format": {"type": "json_schema", "schema": SCHEMA}},
                                 messages=[{"role": "user", "content": msg}])
    return json.loads(next(b.text for b in r.content if b.type == "text"))


def main():
    doc = pymupdf.open(PDF)
    sections = page_sections(doc)
    kept, _ = filter_pages(parsed_pages())
    pages = [p["page"] for p in kept if len(norm(doc[p["page"] - 1].get_text())) >= 300]
    texts = {p: doc[p - 1].get_text() for p in pages}
    rng = random.Random(SEED)
    order = rng.sample(pages, len(pages)) * 2  # 부족하면 같은 쪽에서 한 번 더

    items, rejected, i = [], [], 0
    n_clue = 0
    with ThreadPoolExecutor(8) as pool:
        while len(items) < N_TARGET and i < len(order):
            batch = order[i:i + (N_TARGET - len(items)) + 6]
            i += len(batch)
            jobs = []
            for k, p in enumerate(batch):
                contract = contract_of(sections[p], p)
                # 특약 쪽이면 일부만 특약 이름을 넣게 해서 전체 비율을 24% 근처로
                want_clue = "특약" in contract and (n_clue + sum(j[3] == "넣기" for j in jobs)) < CLUE_RATE * N_TARGET \
                    and rng.random() < 0.6
                jobs.append((p, contract, pool.submit(gen, p, texts[p], contract, QTYPES[(len(items) + k) % len(QTYPES)],
                                                      "넣기" if want_clue else "빼기"), "넣기" if want_clue else "빼기"))
            for p, contract, fut, rider in jobs:
                if len(items) >= N_TARGET:
                    break
                try:
                    g = fut.result()
                except Exception as e:  # noqa: BLE001  (응답이 잘리는 등 실패하면 건너뜀)
                    rejected.append({"page": p, "reason": f"응답 오류: {type(e).__name__}"})
                    continue
                q, ev = g["question"].strip(), g["evidence"].strip()
                if not g["usable"] or not q:
                    rejected.append({"page": p, "reason": "질문 못 만듦"})
                    continue
                if len(norm(ev)) < 40 or norm(ev) not in norm(texts[p] + (doc[p].get_text() if p < doc.page_count else "")):
                    rejected.append({"page": p, "reason": "근거가 원문에 없음"})
                    continue
                ov = word_overlap(q, ev)
                if ov > MAX_OVERLAP:
                    rejected.append({"page": p, "reason": f"너무 쉬움(겹침 {ov:.2f})", "question": q})
                    continue
                clue = bool(rider_in_question(q))
                if clue and n_clue >= CLUE_RATE * N_TARGET + 2:
                    rejected.append({"page": p, "reason": "특약 단서 질문 비율 초과"})
                    continue
                n_clue += clue
                items.append({"id": f"b{len(items) + 1:03d}", "question": q, "qtype": g["qtype"], "page": p,
                              "section": sections[p], "contract": contract, "evidence": ev, "answer": g["answer"],
                              "word_overlap": round(ov, 2), "set": "B"})
                print(f"{items[-1]['id']} p.{p:3d} [{g['qtype']}] 겹침 {ov:.2f} {'(특약)' if clue else ''} {q}")

    OUT.write_text(json.dumps({"seed": SEED, "model": MODEL, "n": len(items), "max_overlap": MAX_OVERLAP,
                               "rejected": rejected, "items": items}, ensure_ascii=False, indent=1), encoding="utf-8")
    import statistics
    print(f"\n저장: {OUT} — {len(items)}문항, 버림 {len(rejected)} "
          f"(너무 쉬움 {sum('쉬움' in r['reason'] for r in rejected)})")
    print(f"질문-근거 단어 겹침 중앙값 {statistics.median(x['word_overlap'] for x in items):.2f} | "
          f"특약 단서 비율 {n_clue / len(items):.0%}")


if __name__ == "__main__":
    main()
