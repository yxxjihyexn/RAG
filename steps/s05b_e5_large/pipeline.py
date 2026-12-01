r"""s05 임베딩 모델 변경
체크리스트: PART2-1 임베딩 모델 변경
이전 단계(s04a, 채택)에서 바꾼 것: 임베딩 모델 e5-small → intfloat/multilingual-e5-large
누적 설정: {"drop_pages": True, "table": "plain", "chunker": "article", "prefix": "contract", "embed_model": "intfloat/multilingual-e5-large"}
실행(제출 파일 만들기): venv\Scripts\python.exe steps\s05b_e5_large\pipeline.py
채점: venv\Scripts\python.exe local_eval\evaluate.py steps/s05b_e5_large "메모"
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from core import Pipeline, make_submission  # noqa: E402

CFG = {"drop_pages": True, "table": "plain", "chunker": "article", "prefix": "contract", "embed_model": "intfloat/multilingual-e5-large"}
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
