r"""s09 Top-5에 같은 내용 중복 제거
체크리스트: PART3 Top-5에 같은 내용 중복 제거
이전 단계(s08a, 채택)에서 바꾼 것: Top-5에서 같은 특약 안에서만 70% 이상 겹치는 조각 제거
누적 설정: {"drop_pages": True, "table": "plain", "chunker": "article", "prefix": "contract", "embed_model": "BAAI/bge-m3", "retriever": "hybrid", "bm25_weight": 1.0, "rerank": "BAAI/bge-reranker-v2-m3", "rerank_n": 10, "dedup": "same_contract"}
실행(제출 파일 만들기): venv\Scripts\python.exe steps\s09b_dedup_same\pipeline.py
채점: venv\Scripts\python.exe local_eval\evaluate.py steps/s09b_dedup_same "메모"
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from core import Pipeline, make_submission  # noqa: E402

CFG = {"drop_pages": True, "table": "plain", "chunker": "article", "prefix": "contract", "embed_model": "BAAI/bge-m3", "retriever": "hybrid", "bm25_weight": 1.0, "rerank": "BAAI/bge-reranker-v2-m3", "rerank_n": 10, "dedup": "same_contract"}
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
