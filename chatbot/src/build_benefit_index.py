r"""금액 조항 색인 만들기 (한 번만 실행, 결과는 사람이 검증한 뒤 사용)

실행 (2주차 폴더에서): ..\..\venv\Scripts\python.exe chatbot\src\build_benefit_index.py
출력: chatbot/data/benefit_index_draft.json  (검증 전 초안)

하는 일
1. 약관 조각 중 "가입금액의 ○%"가 적힌 조각만 고른다 (금액 조항)
2. Haiku가 조각마다 (치료, 계약, 단위, 지급률, 감액 조건과 감액 지급률)을 뽑는다
3. 코드 검사: 뽑은 지급률 문구가 그 조각 원문에 실제로 있는지 확인 (없으면 표시)
색인에는 약관 원문 문장을 저장하지 않는다(공개 레포). 원문은 실행할 때 조각에서 꺼내 쓴다.
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent))
import core  # noqa: E402
from src import llm, search_tool  # noqa: E402

PCT = re.compile(r"가입금액의\s*[\d.]+\s*%")

SYSTEM = """당신은 치아보험 약관에서 **보험금 지급률 조항**만 표로 옮기는 정리 담당입니다.
주어진 약관 조각에서 치료별 보험금 지급률을 빠짐없이 뽑습니다. 해석하거나 계산하지 않고 원문 표현을 그대로 옮깁니다.

# 규칙
- 한 행 = (치료 1개, 계약 1개). 조각에 여러 치료가 있으면 여러 행.
- treatment: 약관의 치료 이름 그대로 (예: "크라운치료", "치수치료", "임플란트(Implant)").
- unit: 지급 단위 원문 그대로 (예: "치료치아 1개당", "영구치 발치 1개당", "연간 1회 한도"). 없으면 "".
- rate: 기본 지급률 원문 그대로 (예: "보험가입금액의 2%", "특약보험가입금액의 1%").
- reduced: 감액 조건과 그때 지급률 원문 그대로. 예) {"condition": "최초계약의 계약일부터 1년 미만에 치아관련 질병을 직접적인 원인으로 치료한 경우", "rate": "보험가입금액의 1%"}. 없으면 [].
- 표가 깨져 글자가 뒤섞여 있어도 같은 행의 내용을 조합해 옮기되, 숫자·문구를 지어내지 않습니다. 확실하지 않으면 note에 적습니다.
- 지급률(가입금액의 ○%)이 없는 내용은 뽑지 않습니다."""

SCHEMA = {"type": "object", "properties": {"rows": {"type": "array", "items": {"type": "object", "properties": {
    "treatment": {"type": "string"}, "unit": {"type": "string"}, "rate": {"type": "string"},
    "reduced": {"type": "array", "items": {"type": "object", "properties": {
        "condition": {"type": "string"}, "rate": {"type": "string"}},
        "required": ["condition", "rate"], "additionalProperties": False}},
    "note": {"type": "string"}},
    "required": ["treatment", "unit", "rate", "reduced", "note"], "additionalProperties": False}}},
    "required": ["rows"], "additionalProperties": False}


def norm(t: str) -> str:
    return re.sub(r"\s+", "", t)


def main():
    chunks = core.make_chunks({**core.DEFAULT, **search_tool.CFG})
    targets = [r for r in chunks if PCT.search(r["text"])]
    print(f"금액 조항 조각 {len(targets)}개")
    rows = []
    for r in targets:
        text = core.clean_out(r["text"])
        out, _ = llm.call_json("색인", SYSTEM, f'<chunk contract="{r["contract"]}" page="{r["page"]}">\n{text}\n</chunk>',
                               SCHEMA, max_tokens=3000)
        for x in out["rows"]:
            checks = [x["rate"]] + [y["rate"] for y in x["reduced"]]
            missing = [c for c in checks if norm(c) not in norm(text)]
            rows.append({**x, "contract": r["contract"], "page": r["page"], "chunk_id": r.get("id", r.get("chunk_id")),
                         "rate_in_text": not missing, "rate_missing": missing})
        print(f'  p{r["page"]} {r["contract"][:14]}: {len(out["rows"])}행')
    path = HERE.parent / "data" / "benefit_index_draft.json"
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"초안 {len(rows)}행 → {path}  (원문에 없는 지급률 문구: {sum(not x['rate_in_text'] for x in rows)}행)")


if __name__ == "__main__":
    main()
