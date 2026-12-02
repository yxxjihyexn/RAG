r"""대회 질문 중 '1위가 답이 아니라고 판정된' 문제만 골라, 리랭커 후보 20개 전부를 Haiku로 판정한다.
→ 답을 담은 조각이 20개 안 어디에 있는지 보면, 실패가 '순서(리랭커·Haiku 고르기)' 문제인지 '후보에 아예 없음(검색·청킹)' 문제인지 나뉜다.
실행: venv\Scripts\python.exe local_eval\judge_contest_deep.py steps/s16b_pick_prompt_v2
"""
import collections, json, sys, importlib.util
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import core  # noqa: E402
from judge_contest import judge  # noqa: E402

run = Path(sys.argv[1])
prev = {x["id"]: x for x in json.loads((HERE / f"judge_contest_{run.name}.json").read_text(encoding="utf-8"))}
sus = [i for i, x in prev.items() if x["verdicts"][0] != "yes"]
qs = [q for q in json.loads((core.ROOT / "submission_template.json").read_text(encoding="utf-8"))["results"] if q["id"] in sus]
spec = importlib.util.spec_from_file_location("p", run / "pipeline.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
core.TOP_K = 20
res = m.search_all(qs)
def judge20(it):  # 5개씩 4묶음으로 판정 (한 번에 20개는 길어서)
    v = []
    for k in range(0, 20, 5):
        v += judge({"question": it["question"], "hits": it["hits"][k:k + 5]})[0]
    return v
with ThreadPoolExecutor(4) as pool:
    vs = list(pool.map(judge20, res))
out = []
for it, v in zip(res, vs):
    first = next((i + 1 for i, a in enumerate(v) if a == "yes"), 0)
    out.append({"id": it["id"], "question": it["question"], "verdicts": v, "first_yes": first,
                "yes_hits": [{"rank": i + 1, "page": it["hits"][i]["page"], "contract": it["hits"][i]["contract"], "text": it["hits"][i]["text"][:200]} for i, a in enumerate(v) if a == "yes"][:3],
                "top1": {"page": it["hits"][0]["page"], "contract": it["hits"][0]["contract"], "text": it["hits"][0]["text"][:200]}})
(HERE / f"judge_contest_deep_{run.name}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
c = collections.Counter("2~5위" if 2 <= x["first_yes"] <= 5 else "6~10위" if 6 <= x["first_yes"] <= 10 else "11~20위" if x["first_yes"] > 10 else "20위 안에 없음" for x in out)
print(f"1위가 답이 아닌 {len(out)}문제 → 답 있는 조각의 첫 위치:", dict(c))
