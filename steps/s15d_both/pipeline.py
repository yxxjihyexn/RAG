r"""s15d_both: s15a(질문·재작성 따로 검색) + s15c(리랭커 + 1차 순위 0.5) 함께 (체크리스트 이후, 실패 분석으로 찾은 개선)
체크리스트: 체크리스트 이후 — 실패 분석: 정답이 5위 안인데 1위가 아님
이전 단계(s11b, 채택)에서 바꾼 것: s15a와 s15c를 함께 적용 (조합 확인용)
누적 설정: {"drop_pages": True, "table": "plain", "chunker": "article", "prefix": "contract", "embed_model": "BAAI/bge-m3", "retriever": "hybrid", "bm25_weight": 1.0, "rerank": "BAAI/bge-reranker-v2-m3", "rerank_n": 20, "rewrite": "fuse", "rerank_fuse": 10, "rerank_fuse_w": 0.5, "llm_pick": 10}
실행(제출 파일 만들기): venv\Scripts\python.exe steps\s15d_both\pipeline.py
채점: venv\Scripts\python.exe local_eval\evaluate.py steps/s15d_both "메모"
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from core import Pipeline, make_submission  # noqa: E402

CFG = {"drop_pages": True, "table": "plain", "chunker": "article", "prefix": "contract", "embed_model": "BAAI/bge-m3", "retriever": "hybrid", "bm25_weight": 1.0, "rerank": "BAAI/bge-reranker-v2-m3", "rerank_n": 20, "rewrite": "fuse", "rerank_fuse": 10, "rerank_fuse_w": 0.5, "llm_pick": 10}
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
