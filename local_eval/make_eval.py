"""연습용 채점표(로컬 평가셋) 만들기
대회 정답은 비공개이고 제출은 하루 5번뿐이라, 내 컴퓨터에서 점수를 매겨 볼 문제를 직접 만든다.

방법
1. policy.pdf 각 쪽의 원문 글자를 pymupdf로 뽑는다 (어떤 청킹 방식과도 무관한 '원본' 기준).
2. PDF 책갈피(목차)로 쪽마다 어느 구역(주계약·특약·별첨 등)인지 붙인다.
3. 쪽을 랜덤으로 골라(seed 고정) Haiku에게 넘기고,
   대회 질문과 비슷한 스타일의 질문 1개 + 정답 근거 원문(evidence)을 만들게 한다.
4. evidence가 실제 그 쪽 원문에 있는지 공백을 무시하고 확인 → 없으면 버린다(지어낸 근거 방지).
5. 목표 개수가 찰 때까지 반복 → eval_set.json

실행: venv\\Scripts\\python.exe make_eval.py
"""
import json
import os
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic
import pymupdf
from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
PDF = HERE.parent / "policy.pdf"
TEMPLATE = HERE.parent / "submission_template.json"
OUT = HERE / "eval_set.json"
MODEL = "claude-haiku-5-5"
SEED, N_TARGET = 42, 100
SKIP_PAGES = set(range(1, 11))  # 표지·개인정보 안내·전체 목차
MIN_CHARS = 200                 # 글자가 너무 적은 쪽은 후보에서 제외

QTYPES = ["일상 표현", "특약 지정", "숫자·기간", "조건·예외", "분류표"]


def norm(s: str) -> str:
    """비교용: 공백·표 기호·마크다운 기호 제거, 따옴표 통일 (PDF 줄바꿈으로 생긴 '지체 없 이' 같은 공백 대응)"""
    s = s.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    s = re.sub(r"[|#*>`]", "", s)
    return re.sub(r"\s+", "", s)


def page_sections(doc) -> dict[int, str]:
    """책갈피(목차) 시작 쪽 기준으로 쪽마다 구역 이름을 붙인다."""
    toc = sorted((p, t.strip()) for lvl, t, p in doc.get_toc() if lvl == 2)
    out, name = {}, "앞부분(표지·안내)"
    for p in range(1, doc.page_count + 1):
        for start, title in toc:
            if start == p:
                name = title
        out[p] = name
    return out


def contract_of(section: str, page: int) -> str:
    """구역 → 어느 계약(주계약/특약/별첨)에 속하는지. 주계약 관·부표는 '주계약'으로 묶는다."""
    if "특약" in section:
        return section
    if section.startswith("[별첨"):
        return "별첨"
    return "주계약(보통약관)"


SYSTEM = """당신은 보험 약관 검색 대회의 연습 문제를 만드는 사람입니다.
<page>는 치아보험 약관 PDF의 한 쪽 원문이고, <contract>는 이 쪽이 속한 계약(주계약 또는 특약 이름)입니다.
이 쪽 내용만으로 답할 수 있는 질문 1개와 그 근거 원문을 만드세요.

질문 유형은 <type>으로 지정됩니다. 지정 유형이 이 쪽에 맞지 않으면 가장 잘 맞는 다른 유형을 고르고 qtype에 실제 유형을 쓰세요.
- 일상 표현: 고객이 일상어로 묻는 질문. 약관 용어를 그대로 쓰지 않는다. (예: 은행에서 보험료를 냈는데 영수증을 못 받았어요)
- 특약 지정: 질문에 특약의 정식 이름을 넣어 어느 특약 내용인지 밝힌다. (예: 크라운치료보장특약A10에서 ...)
- 숫자·기간: 일수·햇수·비율·금액 등 숫자를 묻는다. (예: 청약 철회 후 환급까지 며칠?)
- 조건·예외: 보장되는/안 되는 조건, 예외를 묻는다. (예: 저절로 빠진 이도 장해로 인정되나요?)
- 분류표: 분류표·부표의 특정 항목·코드·분류를 묻는다.

규칙
- 같은 조항이 여러 특약에 반복되는 약관입니다. 이 쪽이 특약에 속하면, 질문에서 특약을 알아볼 수 있게 하세요
  (특약 지정 유형은 정식 이름, 다른 유형은 '임플란트 특약' 같은 고객식 표현도 가능).
- "이 조항", "위 내용"처럼 문서를 가리키는 말은 쓰지 않는다. 질문은 한두 문장.
- evidence: 답의 근거가 되는 원문 구절을 <page>에서 그대로 복사(1~3문장, 40~300자). 고쳐 쓰지 말 것.
- 목차·표지·서식처럼 질문을 만들 수 없는 쪽이면 usable=false, 나머지는 빈 문자열.

아래는 실제 대회 질문의 말투 예시입니다(내용은 참고하지 말고 말투만):
{examples}"""

SCHEMA = {
    "type": "object",
    "properties": {
        "usable": {"type": "boolean"},
        "qtype": {"type": "string", "enum": QTYPES + [""]},
        "question": {"type": "string"},
        "answer": {"type": "string"},
        "evidence": {"type": "string"},
    },
    "required": ["usable", "qtype", "question", "answer", "evidence"],
    "additionalProperties": False,
}

_client = None


def client():
    global _client
    if _client is None:
        # 레포 폴더의 .env를 먼저 읽고, 없으면 상위 폴더(fde 프로젝트)의 .env를 읽는다
        load_dotenv(HERE.parent / ".env")
        load_dotenv(HERE.parent.parent.parent / ".env")
        key = os.getenv("CLAUDE_API_KEY") or os.getenv("ANTHROPIC_API_KEY")
        if not key:
            sys.exit(".env에 CLAUDE_API_KEY가 없습니다.")
        _client = anthropic.Anthropic(api_key=key)
    return _client


def generate(system: str, page: int, text: str, contract: str, qtype: str) -> dict:
    msg = f"<contract>{contract}</contract>\n<type>{qtype}</type>\n<page number=\"{page}\">\n{text}\n</page>"
    resp = client().messages.create(
        model=MODEL, max_tokens=2000, system=system,
        output_config={"format": {"type": "json_schema", "schema": SCHEMA}},
        messages=[{"role": "user", "content": msg}],
    )
    return json.loads(next(b.text for b in resp.content if b.type == "text"))


def main():
    doc = pymupdf.open(PDF)
    sections = page_sections(doc)
    texts = {p: doc[p - 1].get_text() for p in range(1, doc.page_count + 1)}

    # 대회 질문 말투 예시 6개 (질문만, 정답 정보 없음)
    tq = json.loads(TEMPLATE.read_text(encoding="utf-8"))["results"]
    rng = random.Random(SEED)
    examples = "\n".join("- " + q["question"] for q in rng.sample(tq, 6))
    system = SYSTEM.format(examples=examples)

    cands = [p for p in texts if p not in SKIP_PAGES and len(norm(texts[p])) >= MIN_CHARS]
    order = rng.sample(cands, len(cands))
    print(f"전체 {doc.page_count}쪽 중 후보 {len(cands)}쪽 (앞 10쪽·{MIN_CHARS}자 미만 제외)")

    items, rejected, i = [], [], 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        while len(items) < N_TARGET and i < len(order):
            batch = order[i:i + (N_TARGET - len(items)) + 5]
            i += len(batch)
            jobs = []
            for k, p in enumerate(batch):
                qtype = QTYPES[(len(items) + k) % len(QTYPES)]
                contract = contract_of(sections[p], p)
                jobs.append((p, contract, pool.submit(generate, system, p, texts[p], contract, qtype)))
            for p, contract, fut in jobs:
                if len(items) >= N_TARGET:
                    break
                try:
                    g = fut.result()
                except Exception as e:  # noqa: BLE001
                    rejected.append({"page": p, "reason": f"API 오류: {e}"[:200]})
                    continue
                if not g["usable"] or not g["question"].strip():
                    rejected.append({"page": p, "reason": "질문 만들 수 없는 쪽"})
                    continue
                if len(norm(g["evidence"])) < 15 or norm(g["evidence"]) not in norm(texts[p]):
                    rejected.append({"page": p, "reason": "evidence가 원문에 없음", "evidence": g["evidence"]})
                    continue
                items.append({
                    "id": f"e{len(items) + 1:03d}", "question": g["question"], "qtype": g["qtype"],
                    "page": p, "section": sections[p], "contract": contract,
                    "evidence": g["evidence"], "answer": g["answer"],
                })
                print(f"{items[-1]['id']} p.{p:3d} [{g['qtype']}] {g['question']}")

    OUT.write_text(json.dumps({"seed": SEED, "model": MODEL, "n": len(items), "rejected": rejected, "items": items},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n저장: {OUT} — {len(items)}문항, 버림 {len(rejected)}개")


if __name__ == "__main__":
    main()
