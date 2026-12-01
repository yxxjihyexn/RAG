r"""s04 특약명·관·조항·쪽을 메타데이터로
체크리스트: PART1-4 특약명·관·조항·쪽을 메타데이터로
이전 단계(s03a, 채택)에서 바꾼 것: 질문에 특약 단서가 있으면 조각의 특약명 메타데이터로 그 특약 조각을 앞으로
누적 설정: {"drop_pages": True, "table": "plain", "chunker": "article", "rider_boost": True}
실행(제출 파일 만들기): venv\Scripts\python.exe steps\s04c_meta_boost\pipeline.py
채점: venv\Scripts\python.exe local_eval\evaluate.py steps/s04c_meta_boost "메모"
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from core import Pipeline, make_submission  # noqa: E402

CFG = {"drop_pages": True, "table": "plain", "chunker": "article", "rider_boost": True}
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
