r"""s04 특약명·관·조항·쪽을 메타데이터로
체크리스트: PART1-4 특약명·관·조항·쪽을 메타데이터로
이전 단계(s03a, 채택)에서 바꾼 것: 검색할 때만 조각 앞에 [특약명] 라벨
누적 설정: {"drop_pages": True, "table": "plain", "chunker": "article", "prefix": "contract"}
실행(제출 파일 만들기): venv\Scripts\python.exe steps\s04a_meta_contract\pipeline.py
채점: venv\Scripts\python.exe local_eval\evaluate.py steps/s04a_meta_contract "메모"
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from core import Pipeline, make_submission  # noqa: E402

CFG = {"drop_pages": True, "table": "plain", "chunker": "article", "prefix": "contract"}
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
