r"""검색 속도 재기 (챗봇용): 질문 하나당 단계별 걸리는 시간. 저장된 결과(캐시)를 쓰지 않고 실제로 계산한다.
실행: venv\Scripts\python.exe local_eval\time_search.py [질문 수]
단계: ① 질문 재작성(Haiku) ② 하이브리드 1차 검색(bge-m3 + BM25 + RRF) ③ 리랭커(20개/30개) ④ Haiku 1위 고르기(10개)
"""
import json, statistics, sys, tempfile, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import core  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 15
CFG = {**core.DEFAULT, "drop_pages": True, "table": "plain", "chunker": "article", "prefix": "contract", "embed_model": "BAAI/bge-m3",
       "retriever": "hybrid", "rerank": "BAAI/bge-reranker-v2-m3", "rerank_n": 30, "rewrite": True, "rerank_fuse": 10, "rerank_fuse_w": 0.5}
qs = [q["question"] for q in json.loads((ROOT / "submission_template.json").read_text(encoding="utf-8"))["results"]][::250 // N][:N]

t0 = time.time(); pipe = core.Pipeline(CFG, ROOT / "steps" / "s20_rerank30"); pipe.candidates(["준비"], 5)
t_load_embed = time.time() - t0
t0 = time.time(); ce = core._cross(CFG["rerank"]); ce.predict([("준비", "준비")]); t_load_ce = time.time() - t0

real_cache = core.CACHE
T = {k: [] for k in ["재작성", "1차검색", "리랭커20", "리랭커30", "Haiku고르기"]}
for q in qs:
    core.CACHE = Path(tempfile.mkdtemp())  # Haiku 결과 캐시를 비운 폴더로 → 실제 호출 시간
    t = time.time(); rw = core.rewrite_queries([q])[0]; T["재작성"].append(time.time() - t)
    core.CACHE = real_cache
    t = time.time(); lst = pipe.candidates([q + " " + rw], 30)[0]; T["1차검색"].append(time.time() - t)
    pairs = [(q, core.index_text(pipe.rows[i], CFG)) for i in lst]
    t = time.time(); ce.predict(pairs[:20], batch_size=core.EMBED_BATCH); T["리랭커20"].append(time.time() - t)
    t = time.time(); sc = ce.predict(pairs, batch_size=core.EMBED_BATCH); T["리랭커30"].append(time.time() - t)
    top = [lst[j] for j in sorted(range(len(lst)), key=lambda j: -sc[j])][:10]
    core.CACHE = Path(tempfile.mkdtemp())
    t = time.time(); core.llm_pick_best([(q, [core.index_text(pipe.rows[i], CFG) for i in top])], version="v2"); T["Haiku고르기"].append(time.time() - t)
    core.CACHE = real_cache
print(f"\n모델 올리기(처음 한 번): 임베딩+색인 {t_load_embed:.1f}초 · 리랭커 {t_load_ce:.1f}초")
print(f"질문 {len(qs)}개, 질문 하나당 (중앙값 / 최대)")
for k, v in T.items():
    print(f"  {k:10s} {statistics.median(v):5.2f}초 / {max(v):5.2f}초")
