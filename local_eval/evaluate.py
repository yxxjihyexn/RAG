r"""연습용 채점기: eval_set.json(100문항)으로 run 폴더의 검색 결과를 채점한다.

채점 기준 = 대회 공식 채점 방식을 그대로 따라 함 (대회 사이트 '채점 방식' 안내)
- passage(제출한 조각)는 앞 500자만 본다.
- passage와 정답 근거(evidence)를 유니코드 NFKC 정규화 → 공백·문장부호 제거 → 글자 2-gram(bigram)으로 바꾼다.
- 정답 근거의 bigram 중 passage에 들어 있는 비율(coverage, 중복 개수 반영)이 0.7 이상이면 그 passage는 정답(hit).
  약관에 같은 문구가 반복되면 어디서 가져와도 정답.
- 단, 질문이 특정 특약을 가리키면 그 특약의 조항만 정답.
  (연습 문제에서는 '정답이 특약에 있고 질문에 그 특약 단서가 있으면' 같은 특약 조각만 인정)
- MRR@5 : 처음 정답이 k위면 1/k점의 평균 ← 대회 순위 기준 / Hit@1 / Hit@5
- 참고용 '다른 특약에서 가져옴': 글은 맞는데 질문이 가리킨 특약이 아닌 곳에서 가져온 경우

실행: venv\Scripts\python.exe local_eval\evaluate.py runs/r01_prefix "메모"
  → run 폴더의 search_all로 100문항 검색 → 채점 → local_eval/results/<run>.json 저장, runs.md에 한 줄 기록
run 폴더 규칙: pipeline.py(또는 baseline.py)에 search_all(questions) → [{"id", "hits": [{"page", "text"}, ...]}]
"""
import collections
import datetime
import importlib.util
import json
import os
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from core import contract_of as contract_of_page, rider_in_question  # noqa: E402

EVAL_SET = HERE / "eval_set.json"  # 평가셋 A (기본)
# 평가셋 고르기 (--set A/B). 평가셋은 '연습 문제'이고, 검색 시스템의 버전(sNN)과는 별개다.
#   A = eval_set.json   122문항 (Haiku 생성 + 표 문제). 질문에 약관 단어가 많아 쉬운 편
#   B = eval_set_B.json 100문항 (일상어로 바꿔 말한 어려운 문제, 특약 단서 21%)
EVAL_SETS = {"A": HERE / "eval_set.json", "B": HERE / "eval_set_B.json"}
K, MAX_CHARS, THRESHOLD = 5, 500, 0.7


def clean(s: str) -> str:
    """NFKC 정규화 후 공백과 문장부호(유니코드 P 분류) 제거"""
    s = unicodedata.normalize("NFKC", s)
    return "".join(ch for ch in s if not ch.isspace() and not unicodedata.category(ch).startswith("P"))


def bigrams(s: str) -> collections.Counter:
    s = clean(s)
    return collections.Counter(s[i:i + 2] for i in range(len(s) - 1))


def coverage(evidence: str, passage: str) -> float:
    g, p = bigrams(evidence), bigrams(passage[:MAX_CHARS])
    total = sum(g.values())
    return sum(min(c, p[b]) for b, c in g.items()) / total if total else 0.0


def hit_contract(h: dict) -> str:
    return h.get("contract") or contract_of_page(h["page"])


def judge(item: dict, hits: list[dict]) -> tuple[int | None, int | None, list[float]]:
    """(정답 순위, 다른 특약에서 가져온 첫 순위, 순위별 coverage)"""
    rider = rider_in_question(item["question"])
    must = item["contract"] if ("특약" in item["contract"] and rider and item["contract"].startswith(rider)) else None
    rank, other, covs = None, None, []
    for r, h in enumerate(hits[:K], 1):
        cov = coverage(item["evidence"], h["text"])
        covs.append(round(cov, 2))
        if cov >= THRESHOLD:
            if must is None or hit_contract(h) == must:
                rank = rank or r
            else:
                other = other or r
    return rank, other, covs


def scores(rows: list[dict]) -> dict:
    n = len(rows)
    return {"n": n,
            "MRR@5": round(sum(1 / r["rank"] for r in rows if r["rank"]) / n, 4),
            "Hit@1": round(sum(r["rank"] == 1 for r in rows) / n, 4),
            "Hit@5": round(sum(r["rank"] is not None for r in rows) / n, 4)}


CONTEST_CLUE_RATE = 0.24  # 대회 질문 250개 중 특약 단서가 있는 비율 (연습 문제는 48%)


def weighted_scores(rows: list[dict]) -> dict:
    """대회 비율 보정 점수: 특약 단서가 있는 질문 24% · 없는 질문 76% 비중으로 평균.
    연습 문제는 특약 단서 질문이 대회보다 두 배 많아서, 특약 관련 개선이 부풀려 보이는 것을 줄이려고 만듦."""
    a = [r for r in rows if rider_in_question(r["question"])]
    b = [r for r in rows if not rider_in_question(r["question"])]
    sa, sb = scores(a), scores(b)
    return {k: round(CONTEST_CLUE_RATE * sa[k] + (1 - CONTEST_CLUE_RATE) * sb[k], 4) for k in ("MRR@5", "Hit@1", "Hit@5")}


def load_search(run_dir: Path):
    for name in ("pipeline.py", "baseline.py"):
        f = run_dir / name
        if f.exists():
            sys.path.insert(0, str(run_dir))
            spec = importlib.util.spec_from_file_location(f"run_{run_dir.name}", f)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod.search_all
    sys.exit(f"{run_dir}에 pipeline.py / baseline.py가 없습니다.")


def main():
    if len(sys.argv) < 2:
        sys.exit("사용법: evaluate.py <run 폴더 이름> [메모]")
    args = sys.argv[1:]
    which = "A"
    if "--set" in args:
        k = args.index("--set")
        which = args[k + 1].upper()
        del args[k:k + 2]
    run = Path(args[0]).name
    note = " ".join(args[1:])
    run_dir = (ROOT / args[0]).resolve()
    items = json.loads(EVAL_SETS[which].read_text(encoding="utf-8"))["items"]

    search_all = load_search(run_dir)
    cwd = os.getcwd()
    os.chdir(run_dir)  # run 폴더 기준 상대 경로(DB 등)를 쓰므로
    try:
        retrieved = search_all([{"id": it["id"], "question": it["question"]} for it in items])
    finally:
        os.chdir(cwd)
    by_id = {r["id"]: r["hits"] for r in retrieved}

    rows = []
    for it in items:
        hits = by_id[it["id"]]
        rank, text_only, covs = judge(it, hits)
        rows.append({**{k: it[k] for k in ("id", "question", "qtype", "page", "contract", "evidence")}, "table": bool(it.get("table")),
                     "rider_q": bool("특약" in it["contract"] and rider_in_question(it["question"])
                                     and it["contract"].startswith(rider_in_question(it["question"]))),
                     "rank": rank, "text_only_rank": text_only, "coverage": covs,
                     "got": [{"page": h.get("pages") or [h["page"]], "contract": hit_contract(h), "text": h["text"]}
                             for h in hits[:K]]})

    total = scores(rows)
    wtd = weighted_scores(rows)
    by_type = {t: scores([r for r in rows if r["qtype"] == t]) for t in sorted({r["qtype"] for r in rows})}
    by_contract = {c: scores([r for r in rows if r["contract"] == c]) for c in sorted({r["contract"] for r in rows})}
    table_rows = [r for r in rows if r.get("table")]
    by_group = {"기존 100문항": scores([r for r in rows if not r.get("table")])}
    if table_rows:
        by_group["표 문제"] = scores(table_rows)
    rider_rows = [r for r in rows if r.get("rider_q")]
    if rider_rows:
        by_group["특약 질문"] = scores(rider_rows)
    wrong_rider = sum(1 for r in rows if r["rank"] is None and r["text_only_rank"])

    print(f"\n[{run}] 연습 채점 결과 — 평가셋 {which} ({len(rows)}문항)")
    print(f"  MRR@5 {total['MRR@5']:.4f} | Hit@1 {total['Hit@1']:.2f} | Hit@5 {total['Hit@5']:.2f}")
    print(f"  못 찾은 문제 {sum(r['rank'] is None for r in rows)}개 중 '글은 맞는데 질문이 가리킨 특약이 아닌 곳' {wrong_rider}개")
    print(f"  [대회 비율 보정] MRR@5 {wtd['MRR@5']:.4f} | Hit@1 {wtd['Hit@1']:.2f} | Hit@5 {wtd['Hit@5']:.2f}")
    for g, x in by_group.items():
        print(f"  [{g}] n={x['n']}  MRR@5 {x['MRR@5']:.4f} | Hit@1 {x['Hit@1']:.2f} | Hit@5 {x['Hit@5']:.2f}")
    print("\n  질문 유형별:")
    for t, s in by_type.items():
        print(f"    {t:8s} n={s['n']:3d}  MRR@5 {s['MRR@5']:.3f}  Hit@1 {s['Hit@1']:.2f}  Hit@5 {s['Hit@5']:.2f}")
    print("\n  구역별:")
    for c, s in by_contract.items():
        print(f"    {c[:28]:28s} n={s['n']:3d}  MRR@5 {s['MRR@5']:.3f}  Hit@5 {s['Hit@5']:.2f}")

    out_dir = HERE / ("results" if which == "A" else f"results_{which}")
    out_dir.mkdir(exist_ok=True)
    (out_dir / f"{run}.json").write_text(json.dumps(
        {"run": run, "note": note, "summary": total, "weighted": wtd, "by_type": by_type, "by_contract": by_contract, "by_group": by_group,
         "wrong_rider": wrong_rider, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")

    log = HERE / ("runs.md" if which == "A" else f"runs_{which}.md")
    if not log.exists():
        log.write_text(f"# Run 기록표 (연습 채점 — 평가셋 {which})\n\n| 날짜 | 단계 | 바꾼 것 | MRR@5 | 보정 MRR@5 | Hit@1 | Hit@5 | 대회 점수 |\n"
                       "|---|---|---|---|---|---|---|---|\n", encoding="utf-8")
    with log.open("a", encoding="utf-8") as f:
        f.write(f"| {datetime.date.today()} | {run} | {note} | {total['MRR@5']:.4f} | {wtd['MRR@5']:.4f} | "
                f"{total['Hit@1']:.2f} | {total['Hit@5']:.2f} |  |\n")
    print(f"\n저장: {out_dir / (run + '.json')}  /  기록: {log}")


if __name__ == "__main__":
    main()
