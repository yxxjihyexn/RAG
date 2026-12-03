r"""3턴 대화를 터미널에서 돌려 보는 점검용 스크립트: venv\Scripts\python.exe chatbot\smoke.py"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import search_tool, turn

t0 = time.time(); search_tool.pipe(); print(f"검색기 준비 {time.time()-t0:.1f}초")
state, hist = turn.new_state("C001"), []
for q in sys.argv[1:] or ["크라운 치료하면 보험금 나와요?", "그럼 가입하고 6개월 만에 받으면요?", "사고로 이가 깨진 거래요"]:
    r = turn.run_turn(q, state, hist)
    hist.append({"question": q, "answer": r["out"]["answer"]})
    print("\n=== 상담사:", q)
    print("재작성:", r["standalone_question"], "| 의도:", r["intent"], "| 도구:", [t["name"] for t in r["tools"]])
    print("판정:", [(h["page"], h["score"]) for h in r["judged"]])
    print("상태:", r["out"]["answer_status"], "| 되묻기:", r["out"]["follow_up_question"])
    print(r["out"]["answer"])
    print("인용:", [(c["evidence_id"], c["article"], c["page"], c["verified"]) for c in r["citations"]], r["warnings"])
    print("시간:", r["total_sec"], "초 |", [(u["step"], u["sec"], u["cache_read"]) for u in r["usage"]])
print("\n최종 상태:", json.dumps({k: v for k, v in state.items() if k != "customer"}, ensure_ascii=False))
