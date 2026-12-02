r"""s18a_pick_v2r: (비교 기준) s16b와 같은 Haiku 질문을 다시 해서 1위만 사용 — Haiku 응답의 흔들림을 재기 위한 확인용
체크리스트: 체크리스트 이후 — 실패 분석: 정답이 5위 안인데 1위가 아님
이전 단계(s16b, 채택)에서 바꾼 것: (비교 기준) s16b와 같은 Haiku 질문을 다시 해서 1위만 사용 — Haiku 응답의 흔들림을 재기 위한 확인용
누적 설정: {"drop_pages": True, "table": "plain", "chunker": "article", "prefix": "contract", "embed_model": "BAAI/bge-m3", "retriever": "hybrid", "bm25_weight": 1.0, "rerank": "BAAI/bge-reranker-v2-m3", "rerank_n": 20, "rewrite": True, "rerank_fuse": 10, "rerank_fuse_w": 0.5, "llm_pick": 10, "pick_prompt": "v2r"}
실행(제출 파일 만들기): venv\Scripts\python.exe steps\s18a_pick_v2r\pipeline.py
채점: venv\Scripts\python.exe local_eval\evaluate.py steps/s18a_pick_v2r "메모"
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from core import Pipeline, make_submission  # noqa: E402

CFG = {"drop_pages": True, "table": "plain", "chunker": "article", "prefix": "contract", "embed_model": "BAAI/bge-m3", "retriever": "hybrid", "bm25_weight": 1.0, "rerank": "BAAI/bge-reranker-v2-m3", "rerank_n": 20, "rewrite": True, "rerank_fuse": 10, "rerank_fuse_w": 0.5, "llm_pick": 10, "pick_prompt": "v2r"}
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
