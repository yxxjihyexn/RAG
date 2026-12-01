r"""s00 baseline (공식 rag_baseline.zip과 같은 구성)
체크리스트: —
이전 단계(—)에서 바꾼 것: 없음 (출발점). 공식 코드 baseline.py도 이 폴더에 있음
누적 설정: {}
실행(제출 파일 만들기): venv\Scripts\python.exe steps\s00_baseline\pipeline.py
채점: venv\Scripts\python.exe local_eval\evaluate.py steps/s00_baseline "메모"
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from core import Pipeline, make_submission  # noqa: E402

CFG = {}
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
