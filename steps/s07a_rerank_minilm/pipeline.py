r"""s07 하이브리드(RRF) + 리랭킹
체크리스트: PART2-3 하이브리드(RRF) + 리랭킹
이전 단계(s06a, 채택)에서 바꾼 것: 하이브리드 후보 20개를 작은 다국어 리랭커(mMiniLM)로 다시 순위
누적 설정: {"drop_pages": True, "table": "plain", "chunker": "article", "prefix": "contract", "embed_model": "BAAI/bge-m3", "retriever": "hybrid", "bm25_weight": 1.0, "rerank": "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", "rerank_n": 20}
실행(제출 파일 만들기): venv\Scripts\python.exe steps\s07a_rerank_minilm\pipeline.py
채점: venv\Scripts\python.exe local_eval\evaluate.py steps/s07a_rerank_minilm "메모"
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from core import Pipeline, make_submission  # noqa: E402

CFG = {"drop_pages": True, "table": "plain", "chunker": "article", "prefix": "contract", "embed_model": "BAAI/bge-m3", "retriever": "hybrid", "bm25_weight": 1.0, "rerank": "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", "rerank_n": 20}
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
