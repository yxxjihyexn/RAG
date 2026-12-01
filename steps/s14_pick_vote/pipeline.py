r"""s14 Haiku에게 후보 10개·20개로 두 번 물어 일치할 때만 1위로 (체크리스트 이후, 실패 분석으로 찾은 개선)
체크리스트: 체크리스트 이후 — 실패 분석: 정답이 5위 안인데 1위가 아님
이전 단계(s11b, 채택)에서 바꾼 것: 후보 10개·20개 두 번 물어 같은 조각을 고를 때만 1위로 올리고, 다르면 리랭커 순서 유지
누적 설정: {"drop_pages": True, "table": "plain", "chunker": "article", "prefix": "contract", "embed_model": "BAAI/bge-m3", "retriever": "hybrid", "bm25_weight": 1.0, "rerank": "BAAI/bge-reranker-v2-m3", "rerank_n": 20, "rewrite": True, "llm_pick_vote": [10, 20]}
실행(제출 파일 만들기): venv\Scripts\python.exe steps\s14_pick_vote\pipeline.py
채점: venv\Scripts\python.exe local_eval\evaluate.py steps/s14_pick_vote "메모"
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from core import Pipeline, make_submission  # noqa: E402

CFG = {"drop_pages": True, "table": "plain", "chunker": "article", "prefix": "contract", "embed_model": "BAAI/bge-m3", "retriever": "hybrid", "bm25_weight": 1.0, "rerank": "BAAI/bge-reranker-v2-m3", "rerank_n": 20, "rewrite": True, "llm_pick_vote": [10, 20]}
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
