r"""s02 표는 구조를 살려 추출 (header)
체크리스트: PART1-2 표는 구조를 살려 추출
이전 단계(s01, 채택)에서 바꾼 것: s02a + 검색할 때만 조각에 그 표의 열 제목 라벨
누적 설정: {"drop_pages": True, "table": "header"}
실행(제출 파일 만들기): venv\Scripts\python.exe steps\s02b_table_header\pipeline.py
채점: venv\Scripts\python.exe local_eval\evaluate.py steps/s02b_table_header "메모"
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from core import Pipeline, make_submission  # noqa: E402

CFG = {"drop_pages": True, "table": "header"}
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
