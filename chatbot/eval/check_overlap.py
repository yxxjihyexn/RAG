r"""프롬프트 예시 ↔ 평가 질문 겹침 검사 (API 호출 없음)

실행 (chatbot 폴더에서): ..\..\..\venv\Scripts\python.exe eval\check_overlap.py
프롬프트를 바꿀 때마다 돌린다. 겹침이 있으면 종료 코드 1.

왜: Few-shot 예시에 시험 문제(평가 질문)가 그대로 있으면 AI가 답을 '외워서' 맞히므로 점수가 부풀려진다.
검사: 평가 질문 24개 각각을, 현재 프롬프트(prompts/*.md, archive 제외)의 줄들과 비교
  - 띄어쓰기·문장부호를 지운 질문이 프롬프트 줄 안에 그대로 있으면 → 겹침
  - 글자 두 개씩 묶음(bigram)이 질문의 80% 이상 같은 줄이 있으면 → 비슷함 (사람이 확인)
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROMPTS = HERE.parent / "prompts"
SIM = 0.8


def norm(t: str) -> str:
    return re.sub(r"[\s\W_]+", "", t)


def bigrams(t: str) -> set[str]:
    return {t[i:i + 2] for i in range(len(t) - 1)}


def main() -> int:
    sc = json.loads((HERE / "scenarios.json").read_text(encoding="utf-8"))["scenarios"]
    qs = [(s["id"], k + 1, t["q"]) for s in sc for k, t in enumerate(s["turns"])]
    lines = [(f.name, i + 1, ln) for f in sorted(PROMPTS.glob("*.md"))
             for i, ln in enumerate(f.read_text(encoding="utf-8").splitlines())]
    found = 0
    for sid, turn, q in qs:
        nq, bq = norm(q), bigrams(norm(q))
        for fname, ln_no, ln in lines:
            nl = norm(ln)
            if not nq or not nl:
                continue
            if nq in nl:
                kind = "겹침"
            elif len(bq) >= 4 and len(bq & bigrams(nl)) / len(bq) >= SIM:
                kind = "비슷함"
            else:
                continue
            found += 1
            print(f"[{kind}] {sid} {turn}턴 \"{q}\"\n        ← {fname}:{ln_no}  {ln.strip()[:90]}")
    print(f"평가 질문 {len(qs)}개 × 프롬프트 {len({l[0] for l in lines})}개 파일 검사 → {found}건")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
