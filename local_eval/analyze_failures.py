r"""실패 분석: 지정한 단계(run)에서 1위를 못 맞힌 연습 문제마다 '정답이 어느 단계에서 밀려났는지' 추적한다.

추적 단계
  ① 하이브리드 후보(벡터 50 + BM25 50 → RRF) 안에 정답 조각이 있었나, 몇 위였나
  ② 리랭커에 넘기는 상위 rerank_n개 안에 들었나
  ③ 리랭커가 몇 위로 매겼나 (최종 순위)
정답 조각 판정은 채점기와 같음 (근거 글자 2개 묶음 70% 이상 + 특약 지정 질문이면 같은 특약)

실행: venv\Scripts\python.exe local_eval\analyze_failures.py steps/s08a_rerank10
출력: 화면 요약 + local_eval/failures_<run>.json (문제별 상세)
"""
import collections
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from evaluate import EVAL_SETS, coverage, rider_in_question  # noqa: E402


def load_pipe(run_dir: Path):
    spec = importlib.util.spec_from_file_location("p", run_dir / "pipeline.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.pipe()


def main():
    args = sys.argv[1:]
    which = "A"
    if "--set" in args:  # 평가셋 고르기: --set A (기본) / --set B
        k = args.index("--set")
        which = args[k + 1].upper()
        del args[k:k + 2]
    run_dir = (ROOT / args[0]).resolve()
    pipe = load_pipe(run_dir)
    c = pipe.cfg
    items = json.loads(EVAL_SETS[which].read_text(encoding="utf-8"))["items"]
    qs = [{"id": it["id"], "question": it["question"]} for it in items]

    pool = pipe.candidates([q["question"] for q in qs], 100)  # 하이브리드 후보 (넉넉히 100위까지)
    final = {r["id"]: r["hits"] for r in pipe.search_all(qs)}

    def is_gold(it, row):
        if coverage(it["evidence"], row["text"]) < 0.7:
            return False
        rider = rider_in_question(it["question"])
        must = it["contract"] if ("특약" in it["contract"] and rider and it["contract"].startswith(rider)) else None
        return must is None or row["contract"] == must

    out, cat = [], collections.Counter()
    for it, cand in zip(items, pool):
        hits = final[it["id"]]
        frank = next((k for k, h in enumerate(hits, 1) if is_gold(it, h)), None)
        if frank == 1:
            continue
        prank = next((k for k, i in enumerate(cand, 1) if is_gold(it, pipe.rows[i])), None)
        any_gold = any(is_gold(it, r) for r in pipe.rows)
        if not any_gold:
            why = "A 정답을 담은 조각이 아예 없음 (청킹/근거 문제)"
        elif prank is None:
            why = "B 하이브리드 후보 100위 안에 없음"
        elif prank > c["rerank_n"]:
            why = f"C 후보엔 있지만 리랭커 상위 {c['rerank_n']}개 밖 ({prank}위)"
        elif frank is None:
            why = "D 리랭커가 5위 밖으로 밀어냄"
        else:
            why = f"E 리랭커가 {frank}위로 매김 (1위는 다른 조각)"
        key = why.split(" (")[0] if why.startswith(("C", "E")) else why
        cat[key[:1]] += 1
        top = hits[0]
        out.append({"id": it["id"], "qtype": it["qtype"], "question": it["question"], "contract": it["contract"],
                    "page": it["page"], "evidence": it["evidence"][:200], "why": why, "pool_rank": prank,
                    "final_rank": frank,
                    "top1": {"contract": top.get("contract"), "page": top["page"], "text": top["text"][:200],
                             "same_contract": top.get("contract") == it["contract"]}})

    name = {"A": "정답 조각 없음", "B": "1차 후보에 없음", "C": "리랭커 후보 밖", "D": "리랭커가 5위 밖으로", "E": "5위 안이지만 1위 아님"}
    print(f"\n[{run_dir.name}] 1위를 못 맞힌 문제 {len(out)}개 / {len(items)}")
    for k in "ABCDE":
        print(f"  {k} {name[k]:14s} {cat[k]:3d}")
    print("\n  1위 조각이 정답과 같은 특약/구역인 경우:", sum(o["top1"]["same_contract"] for o in out), "/", len(out))
    print("  유형별:", dict(collections.Counter(o["qtype"] for o in out)))
    f = HERE / f"failures_{which}_{run_dir.name}.json"
    f.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n상세: {f}")


if __name__ == "__main__":
    main()
