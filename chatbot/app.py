r"""보험 상담사용 멀티턴 RAG 챗봇 (Streamlit 웹 화면)

실행 (2주차 폴더에서):  ..\..\venv\Scripts\streamlit.exe run chatbot\app.py
"""
import html
import re
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import search_tool, turn  # noqa: E402

st.set_page_config(page_title="치아보험 약관 상담 도우미", page_icon="🦷", layout="wide")

STATUS = {"answered": ("답변", "green"), "partial": ("일부 답변", "orange"), "need_info": ("고객 확인 필요", "blue"),
          "no_evidence": ("근거 없음", "red"), "out_of_scope": ("약관 범위 밖", "gray")}


@st.cache_resource(show_spinner="약관 검색기 준비 중… (처음 한 번, 30초 안팎)")
def load_search():
    search_tool.pipe()
    return True


def highlight(text: str, quote: str) -> str:
    """근거 원문에서 인용 부분을 노란색으로 (띄어쓰기·줄바꿈 차이는 무시하고 찾기)"""
    esc = html.escape(text)
    q = [re.escape(html.escape(ch)) for ch in quote if not ch.isspace()]
    if len(q) < 6:
        return esc.replace("\n", "<br>")
    m = re.search(r"\s*".join(q), esc)
    if m:
        esc = esc[:m.start()] + "<mark>" + esc[m.start():m.end()] + "</mark>" + esc[m.end():]
    return esc.replace("\n", "<br>")


def reset(customer_id: str):
    st.session_state.state = turn.new_state(customer_id)
    st.session_state.history = []
    st.session_state.results = []


def show_plan(p: dict):
    """① 약 2.5초: 이해한 질문과 분류 (상담사가 질문 종류를 먼저 알고, 잘못 이해했으면 바로 다시 묻게)"""
    st.caption(f"📌 **이렇게 이해했어요** — {p['standalone_question']}  ·  분류 `{p['intent'] or '-'}`"
               + (f"  ·  계약 `{p['contract']}`" if p.get("contract") and p["contract"] != "모름" else ""))


def show_script(sc: dict | None, warnings: list[str] = ()):
    """③ 약 11초: 고객에게 읽어 줄 멘트"""
    if sc:
        st.success(f"🗣️ **고객 안내 멘트** — {sc['script']}")
        if sc["terms"]:
            st.caption("풀어 준 약관 용어: " + " · ".join(f"{t['term']} = {t['plain']}" for t in sc["terms"]))
        if sc.get("counselor_check"):
            st.caption(f"📋 **상담사 확인 필요:** {sc['counselor_check']}")
    for w in warnings:
        st.warning(w)


def show_answer(a: dict, sec: float):
    """② 약 9초: 검사를 마친 본문 + 인용 + 경고 + 근거 원문"""
    out = a["out"]
    label, color = STATUS[out["answer_status"]]
    st.markdown(f":{color}-background[{label}]  ·  의도 `{a['intent']}`  ·  {sec}초")
    st.markdown(re.sub(r"\s*(고객 확인 필요:)", "\n\n**고객 확인 필요:**", out["answer"]))  # 확인 필요 줄을 목록과 떼어 따로 표시
    if out["follow_up_question"]:
        st.info(f"**고객에게 확인할 질문** — {out['follow_up_question']}")
    r = a
    seen = set()
    for c in r["citations"]:
        key = (c["evidence_id"], c["page"])
        if key in seen:
            continue
        seen.add(key)
        mark = "" if c["verified"] else " ⚠️ 원문과 다름"
        st.caption(f"📎 [{c['evidence_id']}] {c['contract']} · {c['article']} · {c['page']}쪽{mark}")
    for w in r["warnings"]:
        st.warning(w)
    with st.expander("근거 원문 보기"):
        quotes = {}
        for c in r["citations"]:
            quotes.setdefault(c["evidence_id"], []).append(c["quote"])
        for h in r["evidence"]:
            body = h["text"]
            shown = html.escape(body).replace("\n", "<br>")
            for q in quotes.get(h["eid"], []):
                hl = highlight(body, q)
                if "<mark>" in hl:
                    shown = hl
                    break
            st.markdown(f"**[{h['eid']}] {h['contract']} · {h['article']} · {h['page']}쪽** (판정 {h['score']}점: {h['reason']})")
            st.markdown(f"<div style='font-size:0.85em;line-height:1.5'>{shown}</div>", unsafe_allow_html=True)
            st.divider()


def show_result(r: dict):
    """지난 턴 다시 그리기: 이해한 질문 → 본문 → 멘트 → 기록 (실시간과 같은 순서)"""
    show_plan(r)
    n_ans = r.get("n_answer_warnings", len(r["warnings"]))
    show_answer({**r, "warnings": r["warnings"][:n_ans]}, r["total_sec"])
    show_script(r.get("script"), r["warnings"][n_ans:])
    show_details(r)


def show_details(r: dict):
    out = r["out"]
    if r.get("progress"):
        with st.expander(f"진행 기록 · {r['total_sec']}초"):
            st.markdown("\n".join(f"- `{p['sec']:5.1f}초` **{p['msg']}**" + (f" · {p['detail']}" if p.get("detail") else "")
                                  for p in r["progress"]))
    with st.expander("처리 과정 (8단계)"):
        st.markdown(f"**1 입력** 질문 + 상태 요약 + 최근 3턴\n\n"
                    f"**2 재작성** {r['standalone_question']}\n\n"
                    f"**3 의도** {r['intent']}  ·  특약 {r['contract'] or '-'}\n\n"
                    f"**4 도구 호출** " + " → ".join(f"`{t['name']}`" for t in r["tools"]))
        for t in r["tools"]:
            st.caption(f"{t['name']}({', '.join(f'{k}={v}' for k, v in t['args'].items())}) → {t['n'] if t['n'] is not None else '-'}건, {t['sec']}초")
        st.markdown("**5 근거 판정** (2=직접 답, 1=일부, 0=없음)")
        st.dataframe([{"점수": h["score"], "계약": h["contract"][:14], "조항": h["article"][:22], "쪽": h["page"], "이유": h["reason"]}
                      for h in r["judged"]], hide_index=True, use_container_width=True)
        st.markdown("**6 조건 대조 (CoT)**")
        st.dataframe(out["condition_check"], hide_index=True, use_container_width=True)
        st.markdown("**7 구조화 출력 / 호출별 시간·토큰** (cache_read = 캐시에서 읽은 앞부분 토큰)")
        st.dataframe(r["usage"], hide_index=True, use_container_width=True)


# ---------------- 화면 ----------------
load_search()
customers = search_tool._customers()
with st.sidebar:
    st.header("🦷 상담 정보")
    cid = st.selectbox("상담 고객 (예시 데이터)", ["(선택 안 함)"] + list(customers), key="cid")
    cid = "" if cid.startswith("(") else cid
    if "state" not in st.session_state or st.session_state.state.get("customer_id") != cid:
        reset(cid)
    if cid:
        c = customers[cid]
        st.caption(f"계약일 {c['contract_date']} ({c['renewal']}) · 피보험자 {c['insured_age']}세")
        st.caption("가입: " + ", ".join(c["contracts"]))
    if st.button("새 상담 시작", use_container_width=True):
        reset(cid)
        st.rerun()
    st.subheader("대화 상태 요약")
    s = st.session_state.state
    st.markdown(f"**주제** {s['topic'] or '-'}")
    if s["summary"]:
        st.caption(s["summary"])
    if s["customer_facts"]:
        st.markdown("**확인된 사실**\n" + "\n".join(f"- {x}" for x in s["customer_facts"]))
    if s["open_questions"]:
        st.markdown("**확인할 것**\n" + "\n".join(f"- {x}" for x in s["open_questions"]))

st.title("치아보험 약관 상담 도우미")
st.caption("상담사용 · 모든 답변에 약관 조항·쪽 근거를 붙이고, 근거가 없으면 답하지 않고 되묻습니다. (모델: Claude Haiku 5.5)")

for r in st.session_state.results:
    with st.chat_message("user"):
        st.markdown(r["question"])
    with st.chat_message("assistant"):
        show_result(r)

if q := st.chat_input("고객 문의를 입력하세요 (예: 크라운 치료하면 보험금 나와요?)"):
    with st.chat_message("user"):
        st.markdown(q)
    with st.chat_message("assistant"):
        # 도전 기법(스트리밍): 기다리는 동안 지금 어느 단계인지, 무엇을 찾았는지 바로바로 보여 준다
        # 준비된 것부터 먼저: ① 이해한 질문(약 2.5초) → ② 검사를 마친 본문(약 9초) → ③ 고객 안내 멘트(약 11초)
        plan_box = st.container()
        status = st.status("질문 이해 중", expanded=True)
        answer_box, script_box = st.container(), st.container()

        def on_progress(msg: str):
            status.update(label=msg)
            status.write("· " + msg)

        def on_partial(kind: str, data: dict):
            if kind == "plan":
                with plan_box:
                    show_plan(data)
            elif kind == "answer":
                with answer_box:
                    show_answer(data, data["sec"])

        try:
            r = turn.run_turn(q, st.session_state.state, st.session_state.history,
                              on_progress=on_progress, on_partial=on_partial)
        except Exception as e:  # noqa: BLE001
            status.update(label="처리 중 오류가 났습니다", state="error")
            st.error(f"처리 중 오류가 났습니다: {type(e).__name__}. 잠시 후 다시 시도해 주세요.")
            st.stop()
        status.update(label=f"답변이 준비됐어요 · {r['total_sec']}초", state="complete", expanded=False)
        with script_box:
            show_script(r.get("script"), r["warnings"][r["n_answer_warnings"]:])
            show_details(r)
    st.session_state.history.append({"question": q, "answer": r["out"]["answer"]})
    st.session_state.results.append(r)
    st.rerun()
