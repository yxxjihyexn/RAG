"""대회에서 만든 검색 시스템을 챗봇의 '도구(함수)'로 감싼다.

대회 최종 검색(s20)은 CPU 리랭커 때문에 질문당 약 25초가 걸려 대화에 쓰기 어렵다.
그래서 대회 실험 s32 방식을 쓴다: 하이브리드 검색(bge-m3 + BM25, RRF로 합치기) → Haiku가 조각마다 판단.
 - 하이브리드 검색: 0.2초 (이 파일)
 - Haiku 판단: 챗봇의 '근거 판정' 단계(turn.py)가 그 역할을 한다 (0/1/2점 루브릭)
s32는 대회 질문 기준 자체 채점 C2 0.959 (최종안 s20은 0.97)로, 정확도는 비슷하고 훨씬 빠르다.

도구 3개 (모델이 언제·무엇으로 부를지 정하고, 실행은 이 파일이 한다)
 - search_policy(query, contract, k): 약관 검색
 - get_clause(contract, article): 조항 하나 전체 가져오기
 - get_contract(customer_id): 고객이 가입한 계약·특약 조회 (예시 데이터)
"""
import json
import re
import sys
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHATBOT = HERE.parent
ROOT = CHATBOT.parent
sys.path.insert(0, str(ROOT))

# s32_hyb_haiku20 의 검색 설정에서, 질문 재작성·Haiku 고르기는 챗봇 단계가 대신하므로 뺀 것
CFG = {"drop_pages": True, "table": "plain", "chunker": "article", "prefix": "contract", "embed_model": "BAAI/bge-m3",
       "retriever": "hybrid", "bm25_weight": 1.0}

CONTRACTS = ["주계약(보통약관)", "보철치료보장특약", "크라운치료보장특약", "특정임플란트치조골이식술치료보장특약",
             "보험금 대리청구 지정서비스특약", "신한단체취급보험료할인특약", "장애인전용보험전환특약",
             "특정신체부위·질병보장제한부 인수특약", "표준하체인수특약", "별첨"]


@lru_cache(maxsize=1)
def pipe():
    """검색기를 한 번만 만든다 (임베딩은 대회 때 만든 cache/를 그대로 재사용 → 처음 한 번 모델 올리는 데 30초쯤)"""
    from core import Pipeline
    run = CHATBOT / ".cache"
    run.mkdir(exist_ok=True)
    return Pipeline(CFG, run)


def _hit(i: int) -> dict:
    r = pipe().rows[i]
    import core
    art = (r["jo"] or r["kwan"] or "").strip() or core.sections().get(r["page"], "").strip() or "안내 자료"  # 요약서·가이드북 쪽은 조 번호가 없어 구역 이름으로
    return {"chunk_id": int(i), "contract": r["contract"], "article": art,
            "page": r["page"], "pages": r["pages"], "text": core.clean_out(r["text"]).strip()}


def search_policy(query: str, contract: str = "", k: int = 8) -> list[dict]:
    """하이브리드 검색 상위 k개. contract가 있으면 그 계약의 조각을 앞으로 (순서는 유지)."""
    k = max(3, min(int(k or 8), 10))
    lst = pipe().candidates([query], 30)[0]
    if contract and contract != "모름":
        key = contract.split("(")[0][:6]
        lst = [i for i in lst if pipe().rows[i]["contract"].startswith(key)] + \
              [i for i in lst if not pipe().rows[i]["contract"].startswith(key)]
    return [_hit(i) for i in lst[:k]]


def get_clause(contract: str, article: str) -> list[dict]:
    """'제4조' 처럼 조 번호로 그 조항의 조각 전체를 순서대로 (최대 6개)"""
    m = re.search(r"제\s*(\d+)\s*조(?:\s*의\s*(\d+))?", article or "")
    if not m:
        return []
    want = (m.group(1), m.group(2))
    key = (contract or "주계약").split("(")[0][:6]
    rows = pipe().rows

    def jo_no(jo):
        j = re.match(r"\s*제\s*(\d+)\s*조(?:\s*의\s*(\d+))?", jo or "")
        return (j.group(1), j.group(2)) if j else None
    ids = [i for i, r in enumerate(rows) if r["contract"].startswith(key) and jo_no(r["jo"]) == want]
    return [_hit(i) for i in ids[:6]]


@lru_cache(maxsize=1)
def _customers() -> dict:
    return json.loads((CHATBOT / "data" / "customers.json").read_text(encoding="utf-8"))


def get_contract(customer_id: str) -> dict:
    c = _customers().get((customer_id or "").strip().upper())
    return c or {"error": f"고객번호 {customer_id}를 찾지 못했습니다."}


# ---------- 모델에게 알려주는 도구 설명 (JSON Schema) ----------
TOOLS = [
    {"name": "search_policy",
     "description": "치아보험 약관(주계약·특약)에서 질문에 답이 될 조각을 검색한다. 보장 여부·지급 조건·면책·금액·절차 등 약관 내용이 필요한 모든 질문에 사용한다.",
     "strict": True,
     "input_schema": {"type": "object", "properties": {
         "standalone_question": {"type": "string", "description": "앞 대화를 몰라도 이해되게 다시 쓴 상담사 질문 (대명사·생략 채우기)"},
         "query": {"type": "string", "description": "검색용 문장: 원래 질문의 핵심어 + 약관에 쓰일 법한 용어 (예: 이빨 씌우기 → 크라운치료, 돈 빌리기 → 보험계약대출)"},
         "intent": {"type": "string", "enum": ["보장여부", "지급조건_금액", "면책_감액", "청구절차", "계약관리", "용어설명"]},
         "contract": {"type": "string", "enum": CONTRACTS + ["모름"], "description": "질문이 가리키는 계약·특약. 단서가 없으면 '모름'"}},
         "required": ["standalone_question", "query", "intent", "contract"], "additionalProperties": False}},
    {"name": "get_clause",
     "description": "조 번호를 알 때 그 조항 전체를 가져온다 (예: '크라운 특약 제4조 전문 보여줘').",
     "strict": True,
     "input_schema": {"type": "object", "properties": {
         "contract": {"type": "string", "enum": CONTRACTS},
         "article": {"type": "string", "description": "예: 제4조, 제2조의3"}},
         "required": ["contract", "article"], "additionalProperties": False}},
    {"name": "get_contract",
     "description": "고객번호로 고객이 가입한 주계약·특약과 계약일을 조회한다. 대화 상태에 고객 계약 정보가 아직 없고, 답이 가입 특약이나 계약일(경과기간)에 따라 달라질 때 사용한다.",
     "strict": True,
     "input_schema": {"type": "object", "properties": {"customer_id": {"type": "string"}},
                      "required": ["customer_id"], "additionalProperties": False}},
    {"name": "no_search",
     "description": "약관 검색이 필요 없는 경우에만 사용: 고객 가입 내역만 묻는 질문(가입내역, get_contract 결과로 답함), 인사·잡담, 약관과 무관한 질문, 질문이 너무 모호해 무엇을 찾을지 정할 수 없는 경우.",
     "strict": True,
     "input_schema": {"type": "object", "properties": {
         "standalone_question": {"type": "string"},
         "intent": {"type": "string", "enum": ["가입내역", "약관외", "인사_잡담", "정보부족"]},
         "reason": {"type": "string"}},
         "required": ["standalone_question", "intent", "reason"], "additionalProperties": False}},
]


def run_tool(name: str, args: dict):
    if name == "search_policy":
        q = args["standalone_question"] + " " + args["query"]  # 대회 s32처럼 '원래 질문 + 약관 말투 문장'으로 검색
        return search_policy(q, args.get("contract", ""))
    if name == "get_clause":
        return get_clause(args["contract"], args["article"])
    if name == "get_contract":
        return get_contract(args["customer_id"])
    if name == "no_search":
        return {"ok": True}
    return {"error": f"모르는 도구 {name}"}
