r"""s03 확인용: 머리글·쪽번호만 지우기 (쪽 단위 청킹 유지)
체크리스트: PART1-3 조항 단위, 500자 이하로 청킹
이전 단계(s02a, 채택)에서 바꾼 것: 쪽 아래 머리글·쪽번호만 지움 (s03a의 효과를 나눠 보기 위한 확인용)
누적 설정: {"drop_pages": True, "table": "plain", "strip_footer": True}
실행(제출 파일 만들기): venv\Scripts\python.exe steps\s03c_footer_only\pipeline.py
채점: venv\Scripts\python.exe local_eval\evaluate.py steps/s03c_footer_only "메모"
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from core import Pipeline, make_submission  # noqa: E402

CFG = {"drop_pages": True, "table": "plain", "strip_footer": True}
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
