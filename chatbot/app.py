r"""보험 상담사용 멀티턴 RAG 챗봇 (Streamlit 웹 화면)

실행 (2주차 폴더에서):  ..\..\venv\Scripts\streamlit.exe run chatbot\app.py
"""
import html
import re
import sys
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import search_tool, turn  # noqa: E402

st.set_page_config(page_title="치아보험 약관 상담 도우미", page_icon="🦷", layout="wide")

STATUS = {"answered": ("답변", "#0A7A3E", "#E3F5EA"), "partial": ("일부 답변", "#9A5B00", "#FFF1D6"),
          "need_info": ("고객 확인 필요", "#0046FF", "#E6EDFF"), "no_evidence": ("근거 없음", "#B42318", "#FDE8E7"),
          "out_of_scope": ("약관 범위 밖", "#4A5160", "#ECEEF2")}

# 화면 스타일: 상담사가 한눈에 읽도록 (색은 파랑 하나 + 상태색, 카드는 답변·멘트에만)
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Sans+KR:wght@400;500;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, .stChatMessage, button, input, textarea {font-family:'Noto Sans KR', sans-serif !important;}
.stApp {background:#FFFFFF;}
[data-testid="stSidebar"] {background:#F3F6FB;}
.block-container {max-width:1100px; padding-top:2.2rem;}
h1 {font-weight:800 !important; letter-spacing:-0.03em; color:#14213D;}
.sub {color:#5C6068; font-size:0.95rem; margin:-0.6rem 0 1.4rem;}
.plan {background:#F3F6FB; border-radius:14px; padding:12px 16px; margin:2px 0 12px; color:#24272D; font-size:0.95rem; line-height:1.55;}
.plan b {color:#0046FF;}
.pill {display:inline-block; padding:3px 12px; border-radius:30px; font-size:0.8rem; font-weight:700; margin-right:6px; vertical-align:middle;}
.pill.gray {background:#ECEEF2; color:#4A5160; font-weight:500;}
.meta {margin:2px 0 8px;}
.chips {margin:10px 0 4px; line-height:2.1;}
.chip {display:inline-block; background:#F3F6FB; color:#24429A; border:1px solid #DCE3EF; border-radius:30px; padding:2px 12px; font-size:0.8rem; margin-right:6px; white-space:nowrap;}
.chip.bad {background:#FDE8E7; color:#B42318; border-color:#F5C2BE;}
.script {border:2px solid #0046FF; background:#F5F8FF; border-radius:18px; padding:18px 22px; margin:14px 0 8px;}
.script .t {font-size:0.85rem; font-weight:700; color:#0046FF; margin-bottom:6px;}
.script .s {font-size:1.18rem; line-height:1.7; color:#14213D; font-weight:500;}
.script .terms {font-size:0.85rem; color:#5C6068; margin-top:10px;}
.check {display:inline-block; background:#FFF1D6; color:#7A4A00; border-radius:30px; padding:4px 14px; font-size:0.85rem; font-weight:600; margin-top:4px;}
.side-card {background:#FFFFFF; border-radius:14px; padding:12px 14px; font-size:0.85rem; color:#4A5160; line-height:1.6; margin-bottom:10px;}
mark {background:#FFE45C; padding:0 2px;}
.ev {padding:10px 0; border-bottom:1px solid #EEF1F6; font-size:0.9rem;}
.ev:last-child {border-bottom:none;}
.ev .why {color:#5C6068; font-size:0.85rem; margin:2px 0 4px;}
.ev summary {cursor:pointer; color:#0046FF; font-size:0.82rem;}
.evtext {font-size:0.82rem; line-height:1.6; color:#4A5160; background:#F8FAFD; border-radius:10px; padding:10px 12px; margin-top:6px;}
.pill.ok2 {background:#E3F5EA; color:#0A7A3E;}
/* 상담사 질문: 메신저처럼 오른쪽 파랑 말풍선 */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {flex-direction:row-reverse; background:transparent;}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {display:flex; justify-content:flex-end;}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] [data-testid="stMarkdownContainer"] {background:#0046FF; color:#FFFFFF; border-radius:18px 18px 4px 18px; padding:8px 18px; max-width:min(640px, 60vw) !important; width:max-content !important; margin-left:auto;}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] > div {width:100%;}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stElementContainer"] {display:flex !important; justify-content:flex-end; width:100% !important;}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stMarkdownContainer"] p {color:#FFFFFF; margin:0;}
</style>""", unsafe_allow_html=True)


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


def esc(x) -> str:
    return html.escape(str(x))


def show_plan(p: dict):
    """① 약 2.5초: 이해한 질문과 분류 (상담사가 질문 종류를 먼저 알고, 잘못 이해했으면 바로 다시 묻게)"""
    extra = f' <span class="pill gray">{esc(p["contract"])}</span>' if p.get("contract") and p["contract"] != "모름" else ""
    st.markdown(f'<div class="plan"><b>이렇게 이해했어요</b> &nbsp;<span class="pill gray">{esc(p["intent"] or "-")}</span>{extra}'
                f'<br>{esc(p["standalone_question"])}</div>', unsafe_allow_html=True)


def show_script(sc: dict | None, warnings: list[str] = ()):
    """③ 약 11초: 고객에게 읽어 줄 멘트 (소리 내 읽으므로 크게)"""
    if sc:
        terms = " · ".join(f"{esc(t['term'])} = {esc(t['plain'])}" for t in sc["terms"])
        st.markdown(f'<div class="script"><div class="t">🗣️ 고객에게 이렇게 안내하세요</div><div class="s">{esc(sc["script"])}</div>'
                    + (f'<div class="terms">풀어 준 용어 · {terms}</div>' if terms else "") + "</div>", unsafe_allow_html=True)
        if sc.get("counselor_check"):
            st.markdown(f'<span class="check">📋 상담사 확인 필요 · {esc(sc["counselor_check"])}</span>', unsafe_allow_html=True)
    for w in warnings:
        st.warning(w)


def show_answer(a: dict, sec: float):
    """② 약 9초: 검사를 마친 본문 + 인용 칩 + 경고"""
    out = a["out"]
    label, fg, bg = STATUS[out["answer_status"]]
    st.markdown(f'<div class="meta"><span class="pill" style="background:{bg};color:{fg}">{label}</span>'
                f'<span class="pill gray">{esc(a["intent"])}</span><span class="pill gray">{sec}초</span></div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown(re.sub(r"\s*(고객 확인 필요:)", "\n\n**고객 확인 필요:**", out["answer"]))  # 확인 필요 줄을 목록과 떼어 따로 표시
        seen, chips = set(), []
        for c in a["citations"]:
            key = (c["evidence_id"], c["page"])
            if key in seen:
                continue
            seen.add(key)
            name = esc(str(c["contract"]).split("(")[0])
            chips.append(f'<span class="chip{"" if c["verified"] else " bad"}">{esc(c["evidence_id"])} · {name} {esc(c["page"])}쪽'
                         + ("" if c["verified"] else " · 원문과 다름") + "</span>")
        if chips:
            st.markdown('<div class="chips">' + "".join(chips) + "</div>", unsafe_allow_html=True)
    if out["follow_up_question"]:
        st.info(f"**고객에게 확인할 질문** — {out['follow_up_question']}")
    for w in a["warnings"]:
        st.warning(w)


def show_result(r: dict):
    """지난 턴 다시 그리기: 이해한 질문 → 본문 → 멘트 → 자세히 보기 (실시간과 같은 순서)"""
    show_plan(r)
    n_ans = r.get("n_answer_warnings", len(r["warnings"]))
    show_answer({**r, "warnings": r["warnings"][:n_ans]}, r["total_sec"])
    show_script(r.get("script"), r["warnings"][n_ans:])
    show_details(r)


def show_details(r: dict):
    """근거 판정: 답변에 실제로 쓴 조항만(최대 4개) 점수·이유와 함께. 원문은 눌러야 펼쳐짐 (과제 필수: 근거 원문 표시)"""
    used = [h for h in r["evidence"] if not str(h["eid"]).startswith("T")]
    if not used:
        return
    quotes = {}
    for c in r["citations"]:
        quotes.setdefault(c["evidence_id"], []).append(c["quote"])
    rows = []
    for h in used:
        body = h["text"]
        shown = html.escape(body).replace("\n", "<br>")
        for q in quotes.get(h["eid"], []):
            hl = highlight(body, q)
            if "<mark>" in hl:
                shown = hl
                break
        sc = h.get("score", 0)
        rows.append(f'<div class="ev"><span class="pill {"ok2" if sc == 2 else "gray"}">{sc}점</span><b>{esc(h["eid"])}</b> '
                    f'{esc(str(h["contract"]).split("(")[0])} · {esc(h["article"])} · {esc(h["page"])}쪽'
                    f'<div class="why">{esc(h.get("reason", ""))}</div>'
                    f'<details><summary>원문 보기</summary><div class="evtext">{shown}</div></details></div>')
    with st.expander(f"근거 판정 · 답변에 쓴 조항 {len(used)}개"):
        st.markdown("".join(rows), unsafe_allow_html=True)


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
        st.markdown(f'<div class="side-card"><b>{esc(cid)}</b> · 피보험자 {esc(c["insured_age"])}세<br>계약일 {esc(c["contract_date"])} ({esc(c["renewal"])})<br>'
                    + "<br>".join("· " + esc(x) for x in c["contracts"]) + "</div>", unsafe_allow_html=True)
    if st.button("새 상담 시작", width="stretch"):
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
st.markdown('<div class="sub">모든 답변에 약관 조항·쪽 근거를 붙이고, 근거가 없으면 답하지 않고 되묻습니다 · Claude Haiku 5.5</div>', unsafe_allow_html=True)

for r in st.session_state.results:
    with st.chat_message("user"):
        st.markdown(r["question"])
    with st.chat_message("assistant"):
        show_result(r)
if st.session_state.results:
    # 화면에는 이번 질문부터 보이게: 마지막 상담사 질문으로 이동 (이전 답변은 위로 스크롤)
    components.html("""<script>setTimeout(() => {
      const m = window.parent.document.querySelectorAll('[data-testid="stChatMessage"]');
      if (m.length >= 2) m[m.length - 2].scrollIntoView({block: "start"});
    }, 300);</script>""", height=0)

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
