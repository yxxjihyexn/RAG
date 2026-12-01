r"""s16a_pick_rider: 질문이 특약을 가리키면 그 특약의 조각만 Haiku의 1위 후보로 (코드로 강제) (체크리스트 이후, 실패 분석으로 찾은 개선)
체크리스트: 체크리스트 이후 — 실패 분석: 정답이 5위 안인데 1위가 아님
이전 단계(s15c, 채택)에서 바꾼 것: 질문이 특약을 가리키면 그 특약의 조각만 Haiku의 1위 후보로 (코드로 강제)
누적 설정: {"drop_pages": True, "table": "plain", "chunker": "article", "prefix": "contract", "embed_model": "BAAI/bge-m3", "retriever": "hybrid", "bm25_weight": 1.0, "rerank": "BAAI/bge-reranker-v2-m3", "rerank_n": 20, "rewrite": True, "rerank_fuse": 10, "rerank_fuse_w": 0.5, "llm_pick": 10, "pick_rider": True}
실행(제출 파일 만들기): venv\Scripts\python.exe steps\s16a_pick_rider\pipeline.py
채점: venv\Scripts\python.exe local_eval\evaluate.py steps/s16a_pick_rider "메모"
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from core import Pipeline, make_submission  # noqa: E402

CFG = {"drop_pages": True, "table": "plain", "chunker": "article", "prefix": "contract", "embed_model": "BAAI/bge-m3", "retriever": "hybrid", "bm25_weight": 1.0, "rerank": "BAAI/bge-reranker-v2-m3", "rerank_n": 20, "rewrite": True, "rerank_fuse": 10, "rerank_fuse_w": 0.5, "llm_pick": 10, "pick_rider": True}
_pipe = None


def pipe():
    global _pipe
    if _pipe is None:
        _pipe = Pipeline(CFG, HERE)
    return _pipe


def search_all(questions):
    return pipe().search_all(questions)


if __name__ == "__main__":
    make_submission(pipe())
