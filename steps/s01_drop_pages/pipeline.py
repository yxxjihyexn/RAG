r"""s01 목차·간지·빈 페이지 제거
체크리스트: PART1-1 목차·간지·빈 페이지 제거
이전 단계(s00)에서 바꾼 것: 목차 14쪽·간지 23쪽·빈 쪽 9쪽을 빼고 청킹
누적 설정: {"drop_pages": True}
실행(제출 파일 만들기): venv\Scripts\python.exe steps\s01_drop_pages\pipeline.py
채점: venv\Scripts\python.exe local_eval\evaluate.py steps/s01_drop_pages "메모"
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from core import Pipeline, make_submission  # noqa: E402

CFG = {"drop_pages": True}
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
