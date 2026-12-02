r"""평가셋 C(대회 질문 + 우리가 단 정답 근거)로 submission.json을 채점하고, 대회 점수를 아는 버전은 나란히 비교한다.

실행: venv\Scripts\python.exe local_eval\score_C.py            (모든 steps/*/submission.json)
      venv\Scripts\python.exe local_eval\score_C.py s16b s22   (이름에 이 글자가 들어간 것만)
      --set C2 : 정답 근거 여러 개 버전 (하나라도 맞으면 정답)
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
from core import clean_out, contract_of  # noqa: E402
from evaluate import THRESHOLD, coverage, rider_in_question, scores  # noqa: E402
from make_eval_C import PageFinder, page_texts  # noqa: E402

# 대회 사이트 제출 기록 (MRR@5, Hit@1, Hit@5)
CONTEST = {"s00_baseline": (0.5321, None, None), "s04a_meta_contract": (0.6014, 0.4920, 0.7800),
           "s05c_bge_m3": (0.7455, 0.6440, 0.9040), "s08a_rerank10": (0.8431, 0.7880, 0.9120),
           "s10_rewrite": (0.8807, 0.8160, 0.9760), "s11b_llm_pick10": (0.9336, 0.9040, 0.9760),
           "s12_pick_kind": (0.9321, 0.9000, 0.9720), "s16b_pick_prompt_v2": (0.9531, 0.9360, 0.9760),
           "s22_clean_out": (0.9531, 0.9360, 0.9760), "s20_rerank30": (0.9709, 0.9560, 0.9920)}

_finder = None


def contracts_of_text(text):
    """제출 글이 나온 쪽들의 특약 이름 전부 (같은 문장이 여러 특약에 있을 수 있음)"""
    global _finder
    _finder = _finder or PageFinder(page_texts())
    return {contract_of(p) for p in _finder.find(text)}


def judge_any(it, ev, hits):
    """특약을 지정한 질문이면, 그 글이 나온 쪽 중 하나라도 해당 특약이면 인정 (쪽을 못 찾으면 글만으로 판단)"""
    rider = rider_in_question(it["question"])
    must = ev["contract"] if ("특약" in ev["contract"] and rider and ev["contract"].startswith(rider)) else None
    for r, h in enumerate(hits[:5], 1):
        # 근거를 마크다운 표에서 인용하면 '|'가 섞임 → 제출 글엔 없으므로 빼고 비교
        if coverage(ev["evidence"].replace("|", " "), h["text"]) >= THRESHOLD and (must is None or not h["contracts"] or must in h["contracts"]):
            return r
    return None


# 대회에서 s16b와 s22(찌꺼기 제거)가 같은 점수 → 찌꺼기는 대회 채점에 영향 없음. 그래서 제출 글도 찌꺼기를 지우고 채점 (정답 근거도 지운 글에서 만듦)
def score_file(path, items):
    res = {r["id"]: r["contexts"] for r in json.loads(Path(path).read_text(encoding="utf-8"))["results"]}
    rows = []
    for it in items:
        hits = [{"text": clean_out(c), "contracts": contracts_of_text(c)} for c in res[it["id"]][:5]]
        evs = it.get("evidences") or [it]  # C2: 근거 여러 개 중 하나라도 맞으면 정답
        ranks = [judge_any(it, e, hits) for e in evs]
        rank = min((r for r in ranks if r), default=None)
        rows.append({"id": it["id"], "question": it["question"], "rank": rank})
    return scores(rows), rows


def main():
    args = sys.argv[1:]
    which = "C"
    if "--set" in args:
        k = args.index("--set"); which = args[k + 1]; args = args[:k] + args[k + 2:]
    items = json.loads((HERE / f"eval_set_{which}.json").read_text(encoding="utf-8"))["items"]
    pat = args
    subs = [s for s in sorted(ROOT.glob("steps/*/submission.json")) if not pat or any(p in s.parent.name for p in pat)]
    print(f"평가셋 {which} {len(items)}문항\n{'버전':24s} {'C MRR':>7s} {'대회':>7s} {'차이':>7s} | {'C Hit@1':>7s} {'대회':>6s} | {'C Hit@5':>7s} {'대회':>6s}")
    out = {}
    errs = []
    for s in subs:
        sc, rows = score_file(s, items)
        if s.parent.name in CONTEST and s.parent.name != "s00_baseline":
            errs.append(sc["MRR@5"] - CONTEST[s.parent.name][0])
        out[s.parent.name] = rows
        c = CONTEST.get(s.parent.name)
        f = lambda x: f"{x:.4f}" if x is not None else "   -  "  # noqa: E731
        print(f"{s.parent.name:24s} {sc['MRR@5']:7.4f} {f(c and c[0]):>7s} {(f'{sc['MRR@5'] - c[0]:+.4f}' if c else ''):>7s} | "
              f"{sc['Hit@1']:7.3f} {f(c and c[1]):>6s} | {sc['Hit@5']:7.3f} {f(c and c[2]):>6s}")
    if errs:
        print(f"대회 점수를 아는 버전 {len(errs)}개: 평균 차이 {sum(errs) / len(errs):+.4f}, 평균 오차 {sum(abs(e) for e in errs) / len(errs):.4f}")
    (HERE / f"results_{which}.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
