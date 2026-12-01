r"""s06 BM25로 조항 번호·용어 보강
체크리스트: PART2-2 BM25로 조항 번호·용어 보강
이전 단계(s05c, 임시 채택)에서 바꾼 것: s06a와 같되 BM25 비중을 절반(0.5)으로
누적 설정: {"drop_pages": True, "table": "plain", "chunker": "article", "prefix": "contract", "embed_model": "BAAI/bge-m3", "retriever": "hybrid", "bm25_weight": 0.5}
실행(제출 파일 만들기): venv\Scripts\python.exe steps\s06b_hybrid_half\pipeline.py
채점: venv\Scripts\python.exe local_eval\evaluate.py steps/s06b_hybrid_half "메모"
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from core import Pipeline, make_submission  # noqa: E402

CFG = {"drop_pages": True, "table": "plain", "chunker": "article", "prefix": "contract", "embed_model": "BAAI/bge-m3", "retriever": "hybrid", "bm25_weight": 0.5}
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
