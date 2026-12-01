r"""s02 표는 구조를 살려 추출 (plain)
체크리스트: PART1-2 표는 구조를 살려 추출
이전 단계(s01, 채택)에서 바꾼 것: 표 기호 정리: 한 행=한 줄, 칸은 띄어쓰기, | 와 구분선 제거
누적 설정: {"drop_pages": True, "table": "plain"}
실행(제출 파일 만들기): venv\Scripts\python.exe steps\s02a_table_plain\pipeline.py
채점: venv\Scripts\python.exe local_eval\evaluate.py steps/s02a_table_plain "메모"
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from core import Pipeline, make_submission  # noqa: E402

CFG = {"drop_pages": True, "table": "plain"}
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
