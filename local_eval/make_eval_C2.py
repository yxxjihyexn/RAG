r"""평가셋 C2: C와 같은 대회 질문에, 답이 되는 곳을 '여러 곳'(최대 3곳) 인용하게 해 정답 근거를 여러 개로.
C는 한 곳만 정답으로 인정해서, 같은 답이 다른 쪽(요약 표·안내 자료·다른 조항)에 있으면 틀렸다고 채점됨 → 대회보다 약 0.046 낮게 나옴.
채점: 근거 중 하나라도 coverage ≥ 0.7이면 정답 (score_C.py --set C2)
실행: venv\Scripts\python.exe local_eval\make_eval_C2.py
"""
import collections, json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT))
from core import contract_of  # noqa: E402
from evaluate import clean  # noqa: E402
from make_eval import MODEL, client  # noqa: E402
from make_eval_C import PageFinder, in_page, page_texts, MAX_PAGES  # noqa: E402

SYSTEM = """보험 약관에서 고객 질문의 정답 근거를 찾는 사람입니다.
<question>은 고객 질문이고, <page n="쪽번호" contract="특약·구역">는 약관 원문 쪽들입니다.
질문에 직접 답하는 부분을 '모두' 찾아 각각 원문 그대로 인용하세요 (서로 다른 곳, 최대 3곳, 가장 직접적인 것부터).
- 같은 답이 약관 조항, 요약 표, 안내 자료 등 여러 곳에 있으면 각각 따로 인용합니다.
- 인용은 원문 글자를 바꾸지 말고 이어진 한 덩어리로 (줄바꿈·표 기호는 빼도 됨). 40~250자. 질문의 핵심(숫자·기간·조건·절차)이 꼭 들어가야 합니다.
- 질문이 특정 특약을 가리키면 그 특약 쪽에서만 인용합니다.
- 주제만 비슷하고 질문의 답이 없는 곳은 넣지 않습니다. 답이 없으면 빈 목록."""
SCHEMA = {"type": "object", "properties": {"quotes": {"type": "array", "items": {"type": "object", "properties": {
    "page": {"type": "integer"}, "evidence": {"type": "string"}}, "required": ["page", "evidence"], "additionalProperties": False}}},
    "required": ["quotes"], "additionalProperties": False}


def label(arg):
    q, cand, pages = arg
    body = "\n".join(f'<page n="{p}" contract="{contract_of(p)}">\n{pages[p]}\n</page>' for p in cand)
    for _ in range(3):
        try:
            r = client().messages.create(model=MODEL, max_tokens=2500, system=SYSTEM,
                                         output_config={"format": {"type": "json_schema", "schema": SCHEMA}},
                                         messages=[{"role": "user", "content": f"<question>{q}</question>\n{body}"}])
            out = json.loads(next(b.text for b in r.content if b.type == "text"))["quotes"]
            ok = [x for x in out if x["page"] in pages and len(clean(x["evidence"])) >= 15 and in_page(x["evidence"], pages[x["page"]]) >= 0.95]
            if out and not ok:
                continue
            return ok[:3]
        except Exception:  # noqa: BLE001
            continue
    return []


def main():
    pages = page_texts(); finder = PageFinder(pages)
    qs = json.loads((ROOT / "submission_template.json").read_text(encoding="utf-8"))["results"]
    subs = sorted(ROOT.glob("steps/*/submission.json"))
    votes = collections.defaultdict(collections.Counter)
    for s in subs:
        for r in json.loads(s.read_text(encoding="utf-8"))["results"]:
            for rank, c in enumerate(r["contexts"][:5]):
                for p in finder.find(c)[:2]:
                    votes[r["id"]][p] += 5 - rank
    args = [(q["question"], sorted(p for p, _ in votes[q["id"]].most_common(MAX_PAGES)), pages) for q in qs]
    with ThreadPoolExecutor(8) as pool:
        labs = list(pool.map(label, args))
    items, rejected = [], []
    for q, lab in zip(qs, labs):
        if not lab:
            rejected.append(q["id"]); continue
        items.append({"id": q["id"], "question": q["question"], "page": lab[0]["page"], "contract": contract_of(lab[0]["page"]),
                      "evidence": lab[0]["evidence"],
                      "evidences": [{"page": x["page"], "contract": contract_of(x["page"]), "evidence": x["evidence"]} for x in lab]})
    (HERE / "eval_set_C2.json").write_text(json.dumps({"model": MODEL, "n": len(items), "rejected": rejected, "items": items}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"평가셋 C2: {len(items)}문항 (근거 못 찾음 {len(rejected)}), 근거 개수 분포 {dict(collections.Counter(len(x['evidences']) for x in items))}")


if __name__ == "__main__":
    main()
