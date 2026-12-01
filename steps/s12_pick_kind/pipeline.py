r"""s12 Haiku에게 조각 종류(본문·안내 자료·예시) 알려주고 본문 우선 (체크리스트 이후, 실패 분석으로 찾은 개선)
체크리스트: 체크리스트 이후 — 실패 분석: Haiku가 요약서·예시 조각을 1위로 고름
이전 단계(s11b, 채택)에서 바꾼 것: Haiku가 1위를 고를 때 보는 라벨을 [계약 › 약관 본문/안내 자료/예시 그림 설명]으로 바꾸고 본문 우선 규칙 추가 (검색·리랭커는 그대로)
누적 설정: {"drop_pages": True, "table": "plain", "chunker": "article", "prefix": "contract", "embed_model": "BAAI/bge-m3", "retriever": "hybrid", "bm25_weight": 1.0, "rerank": "BAAI/bge-reranker-v2-m3", "rerank_n": 20, "rewrite": True, "llm_pick": 10, "pick_kind": True}
실행(제출 파일 만들기): venv\Scripts\python.exe steps\s12_pick_kind\pipeline.py
채점: venv\Scripts\python.exe local_eval\evaluate.py steps/s12_pick_kind "메모"
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from core import Pipeline, make_submission  # noqa: E402

CFG = {"drop_pages": True, "table": "plain", "chunker": "article", "prefix": "contract", "embed_model": "BAAI/bge-m3", "retriever": "hybrid", "bm25_weight": 1.0, "rerank": "BAAI/bge-reranker-v2-m3", "rerank_n": 20, "rewrite": True, "llm_pick": 10, "pick_kind": True}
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
