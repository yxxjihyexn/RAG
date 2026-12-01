r"""s10 질문을 약관 말투로 풀어 써서 검색 (체크리스트 이후, 실패 분석으로 찾은 개선)
체크리스트: 체크리스트 이후 — 평가셋 B 실패 분석 (일상어 질문을 못 찾음)
이전 단계(s07b = 리랭커 후보 20개, 평가셋 B로 재확인해 복귀)에서 바꾼 것: 1차 후보 검색에 Haiku가 약관 말투로 풀어 쓴 문장을 함께 씀 (리랭커는 원래 질문)
누적 설정: {"drop_pages": True, "table": "plain", "chunker": "article", "prefix": "contract", "embed_model": "BAAI/bge-m3", "retriever": "hybrid", "bm25_weight": 1.0, "rerank": "BAAI/bge-reranker-v2-m3", "rerank_n": 20, "rewrite": True}
실행(제출 파일 만들기): venv\Scripts\python.exe steps\s10_rewrite\pipeline.py
채점: venv\Scripts\python.exe local_eval\evaluate.py steps/s10_rewrite "메모"
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from core import Pipeline, make_submission  # noqa: E402

CFG = {"drop_pages": True, "table": "plain", "chunker": "article", "prefix": "contract", "embed_model": "BAAI/bge-m3", "retriever": "hybrid", "bm25_weight": 1.0, "rerank": "BAAI/bge-reranker-v2-m3", "rerank_n": 20, "rewrite": True}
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
