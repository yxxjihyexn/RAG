r"""평가셋 C 만들기: '실제 대회 질문 250개'에 우리가 정답 근거를 달아 만든 연습 문제.

A·B는 Haiku가 지어낸 질문이라 대회 질문과 말투·주제 분포가 달라서, 대회 점수를 잘 예측하지 못했다.
C는 질문은 대회 그대로 쓰고, 정답 근거만 만든다.

정답 근거 만드는 법
1. 지금까지 만든 제출 파일 전부(베이스라인 ~ 최신, 서로 다른 검색 방식)의 Top-5에 나온 쪽을 모은다
   → 한 버전에만 기대지 않도록 여러 방식이 찾은 쪽을 후보로 (많이 나온 쪽 순서로 최대 MAX_PAGES쪽)
2. Haiku에게 질문 + 후보 쪽 원문을 주고, 답이 되는 부분을 '원문 그대로' 인용하게 한다
3. 인용이 실제 원문에 있는지 bigram coverage로 확인 (0.95 미만이면 버림)

검증: 대회 점수를 아는 제출 파일들을 C로 채점해 대회 점수와 비교 (score_C.py)

실행: venv\Scripts\python.exe local_eval\make_eval_C.py
출력: local_eval/eval_set_C.json
"""
import collections
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
from core import contract_of, parsed_pages  # noqa: E402
from evaluate import bigrams, clean  # noqa: E402
from make_eval import MODEL, client  # noqa: E402

MAX_PAGES = 8
OUT = HERE / "eval_set_C.json"


def page_texts():
    import core
    return {p["page"]: core.clean_out(p["text"]) for p in parsed_pages()}


class PageFinder:
    """제출된 조각 글 → 그 글이 나온 쪽 번호 (청킹 방식이 달라도 찾을 수 있게 글자 비교)"""

    def __init__(self, pages):
        import core
        self.pages = {k: clean(v).replace("|", "") for k, v in pages.items()}  # 표 기호 '|'는 제출 글에서 지워지므로 양쪽 다 빼고 비교
        self.core = core

    def find(self, text):
        t = clean(self.core.clean_out(text)).replace("|", "")
        for L in (40, 20):
            for start in (0, len(t) // 2):
                key = t[start:start + L]
                if len(key) < 10:
                    continue
                hit = [p for p, v in self.pages.items() if key in v]
                if hit:
                    return hit
        return []


SYSTEM = """보험 약관에서 고객 질문의 정답 근거를 찾는 사람입니다.
<question>은 고객 질문이고, <page n="쪽번호" contract="특약·구역">는 약관 원문 쪽들입니다.
질문에 직접 답하는 부분을 찾아 '원문 그대로' 인용하세요.
- 인용은 원문 글자를 한 글자도 바꾸지 말고 이어진 한 덩어리로 (줄바꿈·표 기호는 빼도 됨). 80~300자.
- 질문이 묻는 핵심(숫자·기간·조건·절차)이 꼭 들어가야 합니다.
- 질문이 특정 특약을 가리키면 그 특약 쪽에서 인용합니다.
- 같은 내용이 요약 안내 쪽과 약관 조항 쪽에 모두 있으면, 질문 표현에 더 가까운 쪽을 고르세요.
- 어느 쪽에도 답이 없으면 found=false."""
SCHEMA = {"type": "object", "properties": {
    "found": {"type": "boolean"}, "page": {"type": "integer"}, "evidence": {"type": "string"}},
    "required": ["found", "page", "evidence"], "additionalProperties": False}


def in_page(evidence, page_text):
    """인용의 bigram이 쪽 원문에 들어 있는 비율 (쪽 전체 기준 — 채점용 coverage는 앞 500자만 보므로 따로 계산)"""
    g, p = bigrams(evidence), bigrams(page_text)
    total = sum(g.values())
    return sum(min(c, p[b]) for b, c in g.items()) / total if total else 0.0


def label(arg):
    q, cand, pages = arg
    body = "\n".join(f'<page n="{p}" contract="{contract_of(p)}">\n{pages[p]}\n</page>' for p in cand)
    for _ in range(3):
        try:
            r = client().messages.create(model=MODEL, max_tokens=1500, system=SYSTEM,
                                         output_config={"format": {"type": "json_schema", "schema": SCHEMA}},
                                         messages=[{"role": "user", "content": f"<question>{q}</question>\n{body}"}])
            out = json.loads(next(b.text for b in r.content if b.type == "text"))
            if not out["found"] or out["page"] not in pages:
                return None
            if in_page(out["evidence"], pages[out["page"]]) < 0.95 or len(clean(out["evidence"])) < 20:
                continue  # 원문에 없는 글을 지어냄 → 다시
            return out
        except Exception:  # noqa: BLE001
            continue
    return None


def main():
    import core
    core.TOP_K = 5
    pages = page_texts()
    finder = PageFinder(pages)
    qs = json.loads((ROOT / "submission_template.json").read_text(encoding="utf-8"))["results"]
    subs = sorted(ROOT.glob("steps/*/submission.json"))
    print("후보 쪽을 모을 제출 파일:", [s.parent.name for s in subs])
    votes = collections.defaultdict(collections.Counter)
    for s in subs:
        for r in json.loads(s.read_text(encoding="utf-8"))["results"]:
            for rank, c in enumerate(r["contexts"][:5]):
                for p in finder.find(c)[:2]:
                    votes[r["id"]][p] += 5 - rank  # 높은 순위일수록 가중치
    args = []
    for q in qs:
        cand = [p for p, _ in votes[q["id"]].most_common(MAX_PAGES)]
        args.append((q["question"], sorted(cand), pages))
    with ThreadPoolExecutor(8) as pool:
        labs = list(pool.map(label, args))
    items, rejected = [], []
    for q, lab in zip(qs, labs):
        if lab is None:
            rejected.append(q["id"])
            continue
        items.append({"id": q["id"], "question": q["question"], "page": lab["page"],
                      "contract": contract_of(lab["page"]), "evidence": lab["evidence"]})
    OUT.write_text(json.dumps({"model": MODEL, "n": len(items), "rejected": rejected, "items": items},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"평가셋 C: {len(items)}문항 (근거 못 찾음 {len(rejected)}) → {OUT}")


if __name__ == "__main__":
    main()
