r"""진행 상황 페이지(report.html): 강의자료 62쪽 체크리스트 순서대로 한 단계씩 쌓아 가는 과정을 보여준다.
local_eval/results/<단계 폴더>.json을 읽어 점수를 채우고, 단계 설명·판단은 아래 PLAN에 적는다.
실행: venv\Scripts\python.exe local_eval\build_report.py  → local_eval/report.html (Artifact로 다시 게시)
"""
import datetime
import html
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "report.html"
LEADERBOARD_BASE = 0.5321
LEADERBOARD_MINE = (0.9709, "s20", "7위 예상/24")  # 뚱이 최고 제출 (MRR@5, 단계, 순위)

# 체크리스트 순서 = 진행 순서. state: adopted(채택) / rejected(되돌림) / decide(판단 대기) / now(진행 중) / todo
PLAN = [
    {"id": "s00", "dir": "s00_baseline", "part": "출발점", "item": "baseline", "state": "adopted",
     "what": "공식 rag_baseline.zip 구성 그대로: pymupdf4llm 파싱 → 쪽마다 500자/100자 겹침 → e5-small 벡터 Top-5",
     "why": "모든 비교의 기준. 실험용 공통 코드(core.py)로 돌린 결과가 공식 코드와 250문제 1위 모두 같음을 확인함.",
     "result": "연습 0.5015 (122문항) / 대회 0.5321"},
    {"id": "s01", "dir": "s01_drop_pages", "part": "PART 1 파싱·청킹", "item": "목차·간지·빈 페이지 제거", "state": "adopted",
     "what": "목차 14쪽 · 간지(특약 표지 등 제목만 있는 쪽) 23쪽 · 빈 쪽 9쪽을 빼고 청킹. 목차 앞에 본문 문장이 있는 p232는 그 문장만 남김.",
     "why": "목차 조각은 '제3조 보험금의 지급사유'처럼 질문과 단어가 겹쳐 검색에 잘 걸리지만, 정답 근거 문단을 담고 있지 않아 Top-5 자리만 차지한다.",
     "result": "연습 점수는 그대로(122문항 기준 0.5015로 s00과 같음). 연습 문제는 목차 쪽에서 만들지 않아 효과가 안 잡힘. 대신 대회 질문 250개에서 baseline Top-5 1,250칸 중 38칸이 지운 쪽 조각이었고, 7문제는 1위가 목차·간지였음 → 실제 대회에서는 오를 가능성."},
    {"id": "s02a", "dir": "s02a_table_plain", "part": "PART 1 파싱·청킹", "item": "표 구조 살리기 ① 표 기호 정리", "state": "adopted",
     "what": "표의 한 행을 한 줄로 두고 칸은 띄어쓰기로 구분. '|'·구분선 '|---|'·<br> 제거. 제출 글도 이 정리된 글.",
     "why": "'|'는 공식 채점에서 지워지지 않는 기호라 정답 판정을 방해한다. 같은 표 한 줄이 '|'가 있으면 coverage 0.76, 없으면 1.0 (기준 0.7).",
     "result": "+0.027 (0.5015 → 0.5288). 표 문제 0.553 → 0.668(+0.115), 기존 100문항 0.490 → 0.498. 일상 표현은 0.404 → 0.377로 조금 내림."},
    {"id": "s02b", "dir": "s02b_table_header", "part": "PART 1 파싱·청킹", "item": "표 구조 살리기 ② + 검색용 열 제목", "state": "rejected",
     "what": "s02a + 열 제목이 잘려 나간 표 조각(16개)에 검색할 때만 그 표의 열 제목 라벨을 붙임. 제출 글은 s02a와 같음(원문 그대로).",
     "why": "숫자만 있는 표 행은 무슨 표인지 알 수 없어 검색이 어렵다. 원래는 행마다 열 제목을 넣으려 했지만, 58쪽 '원문 텍스트를 그대로 넣는다' 규칙 때문에 검색용 라벨로만 씀.",
     "result": "+0.029 (0.5015 → 0.5306). s02a보다 +0.002뿐 — 라벨이 붙는 조각이 16개라 효과가 작음. 표 문제 점수는 s02a와 같음."},
    {"id": "s03c", "dir": "s03c_footer_only", "part": "PART 1 파싱·청킹 (확인용)", "item": "확인용: 머리글·쪽번호만 지우기", "state": "rejected",
     "what": "쪽 단위 청킹은 그대로 두고, 쪽 아래 머리글·쪽번호('SHINHAN LIFE 50', '보철치료보장특약A10 83' 등)만 지움.",
     "why": "s03a는 조항 단위로 자르려고 쪽을 이어 붙이면서 머리글도 함께 지운다. 두 가지가 섞여 있어서, 점수가 어느 쪽 덕분인지 나눠 보려고 머리글만 지운 경우를 따로 잼.",
     "result": "+0.012 (0.5288 → 0.5408). 머리글 지우기만으로도 오름. 표 문제는 그대로(0.668)."},
    {"id": "s03a", "dir": "s03a_article", "part": "PART 1 파싱·청킹", "item": "조항 단위, 500자 이하로 청킹", "state": "adopted",
     "what": "머리글·쪽번호를 지우고 쪽을 이어 붙인 뒤 '제n조' 경계에서 먼저 나눔. 500자 넘는 조항만 500자/100자 겹침으로 다시 자름. 조각 711 → 684개.",
     "why": "조항이 쪽·500자 경계에서 쪼개지지 않고 한 덩어리가 되면 검색 모델이 내용을 더 잘 이해한다. (근거가 쪼개져 아예 못 맞히는 문제는 원래 3개뿐이라 그 효과는 작음)",
     "result": "+0.024 (0.5288 → 0.5527), Hit@5 0.66 → 0.70. 머리글 지우기 몫 +0.012, 조항 단위 몫 약 +0.012. 표 문제 0.668 → 0.711. (s04 준비 중 구역 경계 버그를 고쳐 재채점: 0.5507 → 0.5527)"},
    {"id": "s03b", "dir": "s03b_article_merge", "part": "PART 1 파싱·청킹", "item": "조항 단위 + 150자 미만 합치기", "state": "rejected",
     "what": "s03a + 150자 미만 짧은 조각을 바로 뒤 조각과 합침(같은 계약 안, 합쳐도 500자 이하일 때). 150자 미만 조각 64 → 54개.",
     "why": "강의자료 59쪽: 150자 미만 조각은 불리.",
     "result": "+0.016 (0.5288 → 0.5452). s03a보다 −0.006 — 합치면 짧은 조항이 다른 조항과 섞여 오히려 흐려짐."},
    {"id": "s04a", "dir": "s04a_meta_contract", "part": "PART 1 파싱·청킹", "item": "메타데이터 ① 검색용 [특약명] 라벨", "state": "adopted",
     "what": "검색할 때만 조각 앞에 [크라운치료보장특약A10(무배당, 갱신형)] 같은 특약명 라벨을 붙임. 제출 글은 원문 그대로.",
     "why": "특약마다 같은 조항이 반복돼 글만으로는 어느 특약인지 모른다. 라벨이 붙으면 '크라운 특약에서…'라는 질문과 그 특약 조각이 더 가까워진다.",
     "result": "+0.146 (0.5527 → 0.6982), 보정 0.641 → 0.717. 특약 질문 54개 0.368 → 0.691로 거의 두 배. ★ 첫 제출: 대회 MRR@5 0.6014 (baseline 0.5321 대비 +0.069, 16위/18) — 연습(+0.20)보다 훨씬 작게 오름."},
    {"id": "s04b", "dir": "s04b_meta_full", "part": "PART 1 파싱·청킹", "item": "메타데이터 ② [특약명 › 관 › 조항] 라벨", "state": "rejected",
     "what": "검색할 때만 [특약명 › 제n관 … › 제n조 …] 라벨. 조각 첫머리에 이미 있는 조항 제목은 중복해서 넣지 않음.",
     "why": "특약뿐 아니라 '보험금의 지급' 관인지 '계약의 해지' 관인지까지 알려주면 더 정확해질 거라는 가설.",
     "result": "+0.137 (0.5527 → 0.6899). s04a보다 −0.008, Hit@5는 0.83 → 0.79로 낮음. 일상 표현 Hit@5 0.63 → 0.47. 라벨이 길어지면서 본문의 비중이 줄어든 것으로 보임."},
    {"id": "s04c", "dir": "s04c_meta_boost", "part": "PART 1 파싱·청킹", "item": "메타데이터 ③ 특약명으로 순서 조정", "state": "rejected",
     "what": "라벨 없이, 질문에 '임플란트'·'크라운' 같은 특약 단서가 있으면 후보 30개 중 그 특약(메타데이터) 조각을 앞으로 옮김.",
     "why": "59쪽: 특약을 지정한 질문은 그 특약 조항만 정답. 메타데이터를 검색 '필터'처럼 쓰는 방법.",
     "result": "+0.052 (0.5527 → 0.6046). 잘못된 특약 0개가 됐지만 특약 질문은 0.488로 라벨 방식(0.691)보다 한참 낮음 — 후보 30개 안에 맞는 특약의 정답 조각이 아예 없는 경우가 많음."},
    {"id": "s05a", "dir": "s05a_e5_base", "part": "PART 2 검색", "item": "임베딩 ① e5-base", "state": "rejected",
     "what": "임베딩 모델 e5-small → multilingual-e5-base (약 2.4배 크기). 나머지 설정은 s04a와 같음.",
     "why": "작은 모델은 '은행에서 보험료 냈는데 영수증을 못 받았어요' 같은 일상어 질문의 뜻을 잘 못 잡는다. 대회 질문의 76%는 특약 단서가 없는 질문.",
     "result": "보정 +0.013 (0.717 → 0.730). 일상 표현 0.401 → 0.561로 크게 오름, 특약 질문은 0.691 → 0.637로 내림. 149초."},
    {"id": "s05b", "dir": "s05b_e5_large", "part": "PART 2 검색", "item": "임베딩 ② e5-large", "state": "rejected",
     "what": "e5-small → multilingual-e5-large (약 4.7배). 같은 계열의 가장 큰 모델.",
     "why": "같은 계열에서 크기만 키우면 얼마나 오르는지 확인.",
     "result": "보정 +0.051 (0.717 → 0.769), 연습 MRR@5 0.776로 가장 높음. 특약 질문 0.801, 일상 표현 0.609, Hit@5 0.89. 418초."},
    {"id": "s05c", "dir": "s05c_bge_m3", "part": "PART 2 검색", "item": "임베딩 ③ bge-m3 (임시 채택)", "state": "adopted",
     "what": "e5-small → BAAI/bge-m3 (약 4.8배). 다른 회사의 다국어 모델, 한국어 검색 성능이 좋다고 알려짐.",
     "why": "계열이 다른 큰 모델과 비교.",
     "result": "보정 +0.062 (0.717 → 0.779)로 가장 높음. 411초. ★ 2차 제출: 대회 MRR@5 0.7455 (s04a 0.6014 대비 +0.144, 15위/18) — 연습(+0.062)보다 두 배 넘게 오름."},
    {"id": "s06a", "dir": "s06a_hybrid", "part": "PART 2 검색", "item": "BM25 보강 ① 같은 비중으로 합치기", "state": "adopted",
     "what": "벡터(bge-m3) 후보 50개 + BM25 후보 50개를 순위로 합침(RRF). BM25는 Kiwi로 조사를 떼고, '제11조'·'제2조의3' 같은 조항 번호를 한 단어로 추가해 색인.",
     "why": "벡터는 뜻으로 찾아서 '치조골이식술'·'제11조'·'A10'처럼 정확히 일치해야 하는 단어에 약할 수 있다. 단어 일치 검색이 그 약점을 메운다.",
     "result": "보정 +0.049 (0.779 → 0.828), Hit@5 0.90 → 0.93. 특약 지정 0.775 → 0.938, 표 문제 0.924 → 0.955, 일상 표현 0.601 → 0.645. 33초 (임베딩 재사용)."},
    {"id": "s06b", "dir": "s06b_hybrid_half", "part": "PART 2 검색", "item": "BM25 보강 ② BM25 비중 절반", "state": "rejected",
     "what": "s06a와 같되 BM25 순위 점수에 0.5를 곱함.",
     "why": "벡터가 이미 강해서 BM25가 오히려 방해할 수 있는지 확인.",
     "result": "보정 +0.030 (0.779 → 0.809). s06a보다 −0.019 — BM25를 줄이면 오히려 손해."},
    {"id": "s07a", "dir": "s07a_rerank_minilm", "part": "PART 2 검색", "item": "리랭킹 ① 작은 리랭커 (mMiniLM)", "state": "rejected",
     "what": "하이브리드 후보 20개를 다국어 크로스인코더 mmarco-mMiniLMv2(약 1.2억)로 다시 순위. 리랭커도 [특약명] 라벨이 붙은 글을 읽음.",
     "why": "Hit@5 0.95인데 Hit@1 0.74 — 정답이 5위 안엔 있는데 1위가 아닌 경우가 많다. 리랭커는 질문과 조각을 같이 읽어 순서를 바로잡는다(서류 심사 → 면접).",
     "result": "보정 +0.022 (0.828 → 0.850), Hit@1 0.74 → 0.80, 일상 표현 0.645 → 0.711. Hit@5는 0.95 → 0.92로 조금 내림. 3분."},
    {"id": "s07b", "dir": "s07b_rerank_bge", "part": "PART 2 검색", "item": "리랭킹 ② 큰 리랭커 (bge-reranker-v2-m3) · 후보 20개", "state": "adopted",
     "what": "같은 후보 20개를 bge-reranker-v2-m3(약 5.7억)로 다시 순위.",
     "why": "더 큰 리랭커가 순서를 얼마나 더 잘 바로잡는지 확인.",
     "result": "보정 +0.056 (0.828 → 0.884), Hit@1 0.74 → 0.85. s07a보다 +0.034. 단 28.5분 — 대회 질문 250개면 약 1시간."},
    {"id": "s08a", "dir": "s08a_rerank10", "part": "PART 2 검색", "item": "후보 수 ① 리랭커 후보 10개", "state": "rejected",
     "what": "리랭커에 넘기는 하이브리드 후보를 20개 → 10개로 줄임.",
     "why": "큰 리랭커가 너무 느림(250문항 약 1시간). Hit@5가 0.93이라 정답이 10위 밖에 있는 경우는 드물 것이라는 가설.",
     "result": "평가셋 A 보정 0.889로 20개(0.884)와 같아 채택했었음. ★ 3차 제출: 대회 0.8431. → 그러나 어려운 평가셋 B로 재확인하니 10개 0.506 / 20개 0.567 — 정답의 23%가 11~30위라 10개로는 놓침. 20개(s07b)로 되돌림."},
    {"id": "s08b", "dir": "s08b_rerank30", "part": "PART 2 검색", "item": "후보 수 ② 리랭커 후보 30개", "state": "rejected",
     "what": "리랭커 후보 20개 → 30개.",
     "why": "21~30위에 있던 정답까지 1위로 끌어올릴 수 있는지 확인.",
     "result": "보정 0.884 — s07b와 같음. 계산은 1.5배(연습 122문항 약 40분). 후보를 늘려도 이득 없음."},
    {"id": "s09a", "dir": "s09a_dedup_all", "part": "PART 3 검색 평가", "item": "중복 제거 ① 특약 상관없이", "state": "rejected",
     "what": "Top-5에서 앞 순위 조각과 70% 이상 겹치는(공식 채점과 같은 글자 2개 묶음 방식) 조각은 건너뛰고 리랭커 후보 10개 중 다음 순위로 채움.",
     "why": "s08a의 Top-5 610칸 중 154칸이 앞 순위와 거의 같은 내용(같은 특약 34 · 다른 특약의 같은 조항 120). 낭비된 칸을 다른 후보로 채우면 5위 안에 정답이 들어올 기회가 는다.",
     "result": "보정 0.889 → 0.889 (+0.0002), 사실상 변화 없음. MRR은 '처음 맞힌 순위'만 보므로, 중복은 대부분 정답 뒤에 있어 점수에 영향이 없었음."},
    {"id": "s09b", "dir": "s09b_dedup_same", "part": "PART 3 검색 평가", "item": "중복 제거 ② 같은 특약 안에서만", "state": "rejected",
     "what": "s09a와 같되, 같은 특약 안의 중복만 지우고 다른 특약의 같은 조항은 남김.",
     "why": "특약을 지정한 질문은 그 특약 조항만 정답 → 다른 특약 조각이 앞에 있을 때 맞는 특약의 조각을 중복으로 지우면 정답을 버리게 된다.",
     "result": "보정 0.888 (−0.001), 사실상 변화 없음."},
    {"id": "s10", "part": "체크리스트 이후 (실패 분석)", "item": "질문을 약관 말투로 풀어 써서 검색", "dir": "s10_rewrite", "state": "adopted",
     "what": "Haiku가 고객 질문을 약관 용어로 풀어 쓴 문장(예: '보험 담보로 돈 빌리기' → '보험계약대출')을 만들고, 1차 후보 검색에 원래 질문과 함께 씀. 리랭커는 원래 질문 그대로. 정답은 보지 않고 질문만 보고 만듦.",
     "why": "평가셋 B 실패 분석: 일상어 질문에서 정답이 리랭커 후보 밖(11~30위)으로 밀리거나 비슷한 조항에 1위를 뺏김. 말이 달라서 못 찾는 문제를 줄이려는 것.",
     "result": "기준(후보 20개 s07b) 대비 평가셋 A 보정 0.884 → 0.888, 평가셋 B 0.567 → 0.575. 두 평가셋 모두 Hit@5가 오름(A 0.927 → 0.944, B 0.74 → 0.80) — 정답을 5위 안에 넣는 경우가 늘었지만 1위로 올리는 건 아직. 둘 다 나빠지지 않아 채택."},
    {"id": "s11", "dir": "s11_llm_pick", "part": "체크리스트 이후 (실패 분석)", "item": "Haiku로 최종 1위 고르기 (후보 5개)", "state": "rejected",
     "what": "리랭커 상위 5개를 Haiku에게 보여주고 '질문에 직접 답하는 내용이 들어 있는' 조각 하나를 골라 1위로 올림. 나머지 순서는 그대로. 정답은 보지 않음.",
     "why": "s10 실패 분석: 1위를 놓친 문제 대부분(A 19/23, B 40/55)이 정답이 5위 안에 있었음. 리랭커가 주제만 비슷하고 답은 없는 조각(지급 예시 그림 설명, 비슷한 다른 조항)을 1위로 올림.",
     "result": "평가셋 A 보정 0.888 → 0.892, 평가셋 B 0.575 → 0.681 (+0.106), B의 Hit@1 0.45 → 0.60. 후보 10개(s11b)가 더 좋아 되돌림."},
    {"id": "s11b", "dir": "s11b_llm_pick10", "part": "체크리스트 이후 (실패 분석)", "item": "Haiku로 최종 1위 고르기 (후보 10개)", "state": "adopted",
     "what": "s11과 같되 리랭커 상위 10개를 보여줌 → 리랭커가 6~10위로 밀어 둔 정답도 1위로 올릴 수 있음.",
     "why": "평가셋 B에서 리랭커가 정답을 5위 밖으로 밀어낸 경우가 7개 있었음.",
     "result": "평가셋 A 보정 0.888 → 0.899, 평가셋 B 0.575 → 0.724 (+0.149), B의 Hit@1 0.45 → 0.66. 한 번의 변경으로 가장 큰 상승. ★ 5차 제출: 대회 MRR@5 0.9336 · Hit@1 0.904 · Hit@5 0.976 (4차 0.8807 대비 +0.053, Hit@1 0.816 → 0.904)."},
    {"id": "s12", "dir": "s12_pick_kind", "part": "체크리스트 이후 (실패 분석)", "item": "Haiku에게 조각 종류 알려주고 본문 우선", "state": "rejected",
     "what": "Haiku가 1위를 고를 때 보는 라벨을 [계약 › 약관 본문 / 안내 자료(요약서·가이드북 등) / 예시 그림 설명]으로 바꾸고, 같은 내용이면 본문 조항을 고르라는 규칙 추가. 검색·리랭커는 그대로.",
     "why": "s11b 실패 분석: Haiku가 고른 1위 중 요약서의 보장한도 표처럼 '같은 내용을 다른 곳에 적은' 조각이 많았음. 연습 문제는 한 곳만 정답으로 쳐서, 대회 정답이 본문을 선호하는지는 제출로만 알 수 있음.",
     "result": "연습: A 보정 0.899 → 0.902, B 0.724 → 0.727 (거의 같음). 1위가 안내 자료인 대회 질문 31 → 24개. ★ 6차 제출: 0.9321 (5차 0.9336보다 −0.0015, 약 1문제) → 대회 정답은 본문만 선호하지 않음. 되돌림 (s11b 유지)."},
    {"id": "s13", "dir": "s13_llm_pick20", "part": "체크리스트 이후 (실패 분석)", "item": "Haiku에게 후보 20개 보여주기", "state": "rejected",
     "what": "Haiku가 읽는 후보를 10개 → 20개로 (리랭커 후보 20개 전부). 리랭커 쪽 계산은 그대로.",
     "why": "평가셋 B에서 리랭커가 정답을 11~20위로 밀어 둔 경우가 9개 있었음.",
     "result": "A 보정 0.899 → 0.892, B 0.724 → 0.734 — 엇갈림. A+B 222문항은 0.812 → 0.815로 사실상 같고, 문제별로 좋아진 14 · 나빠진 16. 후보가 늘면 헷갈리는 조각도 늘어 원래 맞히던 문제를 틀림 → 되돌림."},
    {"id": "s14", "dir": "s14_pick_vote", "part": "체크리스트 이후 (실패 분석)", "item": "Haiku에게 두 번 물어 일치할 때만 바꾸기", "state": "rejected",
     "what": "후보 10개·20개로 각각 Haiku에게 물어 둘 다 같은 조각을 고를 때만 1위로, 다르면 리랭커 순서 유지 (저장된 결과 재사용, 추가 비용 없음).",
     "why": "s13에서 Haiku의 선택이 후보 수에 따라 흔들림 → 확신이 있을 때만 바꾸면 나빠지는 문제를 줄일 수 있다는 가설.",
     "result": "A 보정 0.901 (+0.002), B 0.705 (−0.019). A+B 0.806으로 s11b(0.812)보다 낮음 — 너무 보수적이라 s11b가 맞히던 어려운 문제를 놓침 → 되돌림. s11b가 최종."},
    {"id": "s15a", "dir": "s15a_rewrite_fuse", "part": "체크리스트 이후 (5위 밖 분석)", "item": "질문·재작성 문장을 따로 검색해 합치기", "state": "rejected",
     "what": "원래 질문과 약관 말투 문장을 이어 붙여 한 번 검색하던 것을, 따로 검색해 순위로 합침(RRF).",
     "why": "5위 밖 분석: 1차 검색 순위가 21~100위이거나 100위 밖인 문제(B 11개) — 말이 너무 달라 못 찾음.",
     "result": "A 0.898 · B 0.735, 노린 Hit@5는 오히려 양쪽 모두 소폭 하락 → 되돌림. s15c와 함께 쓴 s15d도 s15c 단독보다 낮음(A+B 0.828 < 0.843)."},
    {"id": "s15c", "dir": "s15c_rerank_fuse_half", "part": "체크리스트 이후 (5위 밖 분석)", "item": "리랭커 순위 + 1차 검색 순위(비중 0.5)", "state": "adopted",
     "what": "리랭커가 매긴 순서와 1차 검색(하이브리드) 순서를 1/(10+순위)로 합쳐 최종 순서를 정함. 1차 검색 쪽 비중 0.5. 그다음 Haiku가 상위 10개 중 1위를 고름.",
     "why": "5위 밖 분석: 1차 검색에서 1위였던 정답을 리랭커가 5위 밖으로 밀어낸 경우(A 4 · B 5). 비중 1.0(s15b)은 Hit@5는 올랐지만 A의 MRR이 떨어져 0.5로 조정.",
     "result": "A 보정 0.899 → 0.919, B 0.724 → 0.762, Hit@5 A 0.943 → 0.959 · B 0.83 → 0.87. A+B 222문항 0.812 → 0.843."},
    {"id": "s16a", "dir": "s16a_pick_rider", "part": "체크리스트 이후 (1위 실패 분석)", "item": "특약 단서가 있으면 그 특약 조각만 1위 후보로", "state": "rejected",
     "what": "질문에 특약 단서(크라운, 임플란트 등)가 있으면 그 특약 조각만 Haiku가 1위로 고를 수 있게 코드로 강제.",
     "why": "1위 실패 분석: Haiku가 답 없는 조각을 고른 A의 3문제가 모두 질문과 다른 특약의 조각.",
     "result": "A 특약 질문 0.893 → 0.911로 올랐지만 B가 0.762 → 0.747로 하락(단서가 있어도 답이 주계약에 있는 질문) → 되돌림."},
    {"id": "s16b", "dir": "s16b_pick_prompt_v2", "part": "체크리스트 이후 (1위 실패 분석)", "item": "Haiku가 후보마다 판단한 뒤 고르기", "state": "adopted",
     "what": "Haiku가 후보 10개 각각에 '이 조각만 보고 답할 수 있나'(yes·partial·no)를 먼저 적고, yes 중에서 1위를 고름. 잘려서 답이 끝까지 안 나오는 조각은 partial.",
     "why": "1위 실패 분석(26문제를 Haiku로 판정): 1위 조각이 '답 있음' 8 · '일부만'(잘린 조각 등) 12 · '답 없음' 6. 같은 문제의 정답 조각은 15개가 '답 있음' → 완결된 정답을 보고도 잘린 조각을 고름.",
     "result": "A 보정 0.919 → 0.945, B 0.762 → 0.787, Hit@1 A 0.869 → 0.902 · B 0.70 → 0.73. A+B 0.843 → 0.865. ★ 7차 제출(s15c + s16b): 대회 MRR@5 0.9531 · Hit@1 0.936 · Hit@5 0.976 (5차 0.9336 대비 +0.020, 7위/18)."},
    {"id": "s17", "dir": "s17_unit_split", "part": "체크리스트 이후 (1위 실패 분석)", "item": "항·호·문장 경계로만 자르기", "state": "rejected",
     "what": "500자를 넘는 조항을 줄바꿈 위치(100자 겹침)가 아니라 항(①②)·호(1. 가.)·문장 끝('~다.')에서만 잘라 500자 이하로 묶음. 앞 조각의 마지막 단위가 150자 이하면 다음 조각 앞에도 붙임.",
     "why": "1위 실패 분석: '일부만 있음' 12개 중 상당수가 조각이 문장·표 중간에서 잘려 핵심 숫자가 빠진 경우. 문장 끝에서 끝나는 조각 56% → 67%, 150자 미만 조각 73 → 56개.",
     "result": "A 보정 0.945 → 0.904(−0.041, 좋아진 5 · 나빠진 14), B 0.787 → 0.792(좋아진 11 · 나빠진 11) → 되돌림. 모든 조각이 100자씩 겹치던 안전장치가 약해진 손해가 더 큼 (사전 진단에서도 정답을 통째로 담은 조각 수는 217 → 216으로 늘지 않았음)."},
    {"id": "s18", "dir": "s18b_pick_order", "part": "체크리스트 이후 (7차 이후 분석)", "item": "Haiku 판단으로 2~5위도 정렬", "state": "rejected",
     "what": "Haiku가 후보마다 내린 판단(답 있음 → 일부 → 없음)으로 1위 다음 순서를 정렬. 확인용 s18a(같은 질문을 다시 해서 1위만 사용)와 비교해 Haiku 응답의 흔들림과 정렬 효과를 나눔.",
     "why": "7차 이후 분석: 1위를 놓친 문제 중 상당수는 Haiku가 고른 1위도 답을 담은 경우(같은 내용이 다른 곳에도 있음). 정답을 2위에라도 두면 0점 → 0.5점.",
     "result": "흔들림(s16b → s18a): A+B 0.8652 → 0.8652로 같음, 평가셋별로 ±0.01. 정렬 효과(s18a → s18b): +0.003 — 흔들림 범위 안이라 확실한 이득이 아님 → s16b 유지."},
    {"id": "s19", "dir": "s19_pick20_v2", "part": "체크리스트 이후 (7차 이후 분석)", "item": "판단 후 고르기(v2)로 Haiku 후보 20개", "state": "rejected",
     "what": "s16b에서 Haiku가 판단 후 고르는 후보만 10개 → 20개. (s13은 바로 고르는 방식 v1에서 20개였음)",
     "why": "v2는 후보마다 판단하므로 헷갈리는 조각이 늘어도 걸러낼 수 있다는 가설.",
     "result": "A 0.945 → 0.953 (좋아진 3 · 나빠진 0), B 0.787 → 0.770 (좋아진 3 · 나빠진 6), A+B +0.001 — 쉬운 문제는 좋아졌지만 어려운 문제에서 손해 → s16b 유지."},
    {"id": "s20", "dir": "s20_rerank30", "part": "체크리스트 이후 (7차 이후 분석)", "item": "리랭커 후보 20 → 30개", "state": "adopted",
     "what": "리랭커가 다시 읽는 1차 후보를 20개에서 30개로.",
     "why": "B의 '리랭커 후보 밖' 8문제 중 4개가 1차 검색 21~30위 → 리랭커·Haiku가 볼 기회를 주려는 것.",
     "result": "A 0.945 → 0.935, B 0.787 → 0.802, A+B +0.005 (흔들림 범위). 노린 4문제 중 살아난 건 1개 — 리랭커가 봐도 여전히 낮게 매김 → 원인은 후보 수가 아니라 '말이 너무 다름'. s16b 유지. → 평가셋 C(대회 질문)로 다시 재니 C 0.907 → 0.920, C2 0.915 → 0.929 (나빠진 1문제) ★ 9차 제출: 대회 0.9709 · Hit@1 0.956 · Hit@5 0.992 (+0.018) → 채택."},
    {"id": "s21", "dir": "s21_hyde", "part": "체크리스트 이후 (7차 이후 분석)", "item": "가상 답 문단으로 검색 (HyDE)", "state": "rejected",
     "what": "Haiku가 '약관에 있을 법한 답 문단'(150~250자)을 지어 쓰고, 1차 검색 문장에 그것도 덧붙임.",
     "why": "s20에서 확인: 남은 큰 실패는 질문(일상어)과 약관 문장이 너무 달라 1차 검색에서 못 찾는 것. 가상 문단은 약관 문체라 다리 역할.",
     "result": "A 0.945 → 0.937 (좋아진 4 · 나빠진 4), B 0.787 → 0.777 (좋아진 6 · 나빠진 7), A+B 0.8652 → 0.8611. 후보 밖 8문제 중 2개(b056, b099)는 1위로 살렸지만, 가상 문단의 지어낸 내용이 다른 문제의 검색을 흐림 → s16b 유지."},
]
# 지금 진행 중인 작업 (페이지 맨 위 노란 표시)
NOW_TEXT = "9차(s20 리랭커 후보 30개) 대회 0.9709 — 평가셋 C(대회 질문 + 직접 단 근거)로 판단 기준을 바꿈"
ALWAYS = [  # 단계와 상관없이 계속 지키는 것 (PART 3)
    ("본인만의 평가 데이터를 다양하게", "done", "s02 전에 표 문제 22개 추가 → 122문항. s04부터 '특약 질문 54개'(정답이 특약에 있고 질문에 그 특약 단서가 있는 문제) 점수를 따로 봄"),
    ("자체 평가로 확실히 개선된 뒤 제출", "done", "PART 1을 마치고 첫 제출(s04a): 연습 +0.20 / 대회 +0.069. 방향은 맞지만 연습이 효과를 부풀림"),
    ("연습 점수와 실제 점수 맞추기", "part", "연습 문제는 특약 단서 질문이 48%(대회 24%) → '보정 MRR@5'(24% 비중) 추가. 보정 후에도 약 2배 부풀림(연습 문제가 더 쉬움) → 큰 결정은 제출로 확인"),
    ("한 번에 한 가지만 바꿔가며 실험", "done", "단계마다 하나만 바꾸고, 오르면 채택해 다음 단계의 기준으로"),
    ("과정을 기록하고 반복 개선", "done", "local_eval/runs.md(Run 기록표) · 실험설명.md · 이 페이지"),
]
STATE = {"adopted": "채택", "rejected": "되돌림", "decide": "판단 대기", "now": "진행 중", "todo": "대기"}


def e(s):
    return html.escape(str(s), quote=True)


def main():
    res = {}
    for f in (HERE / "results").glob("*.json"):
        d = json.loads(f.read_text(encoding="utf-8"))
        res[d["run"]] = d
    base = res.get("s00_baseline")
    bm = base["summary"]["MRR@5"] if base else 0
    cur = bm  # 마지막 채택 단계 점수
    for s in PLAN:
        if s["state"] == "adopted" and s.get("dir") in res:
            cur = res[s["dir"]]["summary"]["MRR@5"]
    done = sum(1 for s in PLAN if s.get("dir") in res)
    nxt = next((s for s in PLAN if s["state"] in ("decide", "now", "todo")), None)

    # 계단 막대: 단계 순서대로
    rows, prev = [], bm
    for s in PLAN:
        d = res.get(s.get("dir", ""))
        if d:
            m = d["summary"]["MRR@5"]
            delta = "기준" if s["id"] == "s00" else f"{m - prev:+.3f}"
            cls = {"adopted": "ad", "rejected": "rj", "decide": "dc"}.get(s["state"], "dc")
            bar = f'<i style="width:{m * 100:.1f}%"></i><em style="left:{bm * 100:.1f}%"></em>'
            val = f"{m:.3f}"
            if s["state"] == "adopted":
                prev = m
        else:
            cls, bar, val, delta = "wt", f'<em style="left:{bm * 100:.1f}%"></em><span>아직</span>', "—", ""
        rows.append(f'<div class="bar {cls}"><div class="bl"><b>{e(s["id"])}</b> {e(s["item"])}</div>'
                    f'<div class="bt">{bar}</div><div class="bv">{val}</div><div class="bd">{e(delta)}</div>'
                    f'<div class="bs"><span class="st {s["state"]}">{STATE[s["state"]]}</span></div></div>')

    # 단계별 상세 카드
    cards = []
    for s in PLAN:
        d = res.get(s.get("dir", ""))
        sc = ""
        if d:
            x = d["summary"]
            w = d.get("weighted", {}).get("MRR@5")
            sc = (f'<p class="sc"><span class="n">MRR@5 {x["MRR@5"]:.3f}</span>' + (f' · 보정 {w:.3f}' if w else '')
                  + f' · Hit@1 {x["Hit@1"]:.2f} · Hit@5 {x["Hit@5"]:.2f}</p>')
        res_line = f'<p><b>결과</b> {e(s["result"])}</p>' if s.get("result") else ""
        cards.append(f'<article class="{s["state"]}"><header><b>{e(s["id"])}</b><span class="st {s["state"]}">{STATE[s["state"]]}</span></header>'
                     f'<p class="tag">{e(s["part"])}</p><h3>{e(s["item"])}</h3>{sc}'
                     f'<p><b>무엇을</b> {e(s["what"])}</p><p><b>왜</b> {e(s["why"])}</p>{res_line}</article>')

    always = "".join(f'<tr><td data-l="항목"><b>{e(a)}</b></td><td data-l="상태"><span class="st {"adopted" if b == "done" else "decide"}">{"지키는 중" if b == "done" else "보강 필요"}</span></td><td data-l="현재">{e(c)}</td></tr>'
                     for a, b, c in ALWAYS)
    log = (HERE / "runs.md").read_text(encoding="utf-8") if (HERE / "runs.md").exists() else ""
    log_rows = [l for l in log.splitlines() if l.startswith("| 20")]
    log_html = "".join("<tr>" + "".join(f"<td>{e(c.strip())}</td>" for c in l.strip().strip("|").split("|")) + "</tr>" for l in log_rows)

    head_now = NOW_TEXT

    # ── 평가셋 A·B와 실제 대회 점수 비교 (A = 쉬운 연습 문제, B = 일상어로 바꿔 말한 어려운 문제) ──
    def load_set(d, name):
        f = HERE / d / f"{name}.json"
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
    SUBMITTED = [("s00_baseline", "baseline", 0.5321), ("s04a_meta_contract", "1차 s04a (PART 1)", 0.6014),
                 ("s05c_bge_m3", "2차 s05c (bge-m3)", 0.7455), ("s08a_rerank10", "3차 s08a (BM25+리랭커)", 0.8431),
                 ("s10_rewrite", "4차 s10 (후보 20 + 질문 재작성)", 0.8807),
                 ("s11b_llm_pick10", "5차 s11b (Haiku 1위 고르기)", 0.9336), ("s16b_pick_prompt_v2", "7차 s16b (리랭커+1차 순위 · 판단 후 고르기)", 0.9531), ("s20_rerank30", "9차 s20 (리랭커 후보 30개, 평가셋 C로 판단)", 0.9709)]
    calib, prev = [], None
    for name, label, real in SUBMITTED:
        a, b = load_set("results", name), load_set("results_B", name)
        av = a["weighted"]["MRR@5"] if a else None
        bv = b["summary"]["MRR@5"] if b else None
        cell = lambda v, p: "—" if v is None else (f"{v:.3f}" + (f' <small>({v - p:+.3f})</small>' if p is not None else ""))  # noqa: E731
        calib.append(f'<tr><td data-l="버전"><b>{e(label)}</b></td><td data-l="대회 실제" class="n">{cell(real, prev[0] if prev else None)}</td>'
                     f'<td data-l="평가셋 A (보정)" class="n">{cell(av, prev[1] if prev else None)}</td>'
                     f'<td data-l="평가셋 B" class="n">{cell(bv, prev[2] if prev else None)}</td></tr>')
        prev = (real, av, bv)
    # 리랭커 후보 수를 평가셋 B로 재확인
    rr = []
    for name, k in (("s08a_rerank10", 10), ("s07b_rerank_bge", 20), ("s08b_rerank30", 30)):
        a, b = load_set("results", name), load_set("results_B", name)
        rr.append(f'<tr><td data-l="후보 수"><b>{k}개</b></td><td data-l="평가셋 A (보정)" class="n">{a["weighted"]["MRR@5"]:.3f}</td>'
                  f'<td data-l="평가셋 B" class="n">{(f"{b["summary"]["MRR@5"]:.3f}" if b else "채점 중")}</td></tr>')
    # 평가셋 B 실패 분석 (s08a)
    fb = HERE / "failures_B_s08a_rerank10.json"
    fail_rows = ""
    if fb.exists():
        import collections
        fl = json.loads(fb.read_text(encoding="utf-8"))
        cnt = collections.Counter(x["why"][:1] for x in fl)
        label = {"C": ("리랭커 후보(10개) 밖", "정답이 1차 검색 11~30위에 있었는데 리랭커에 10개만 넘겨 기회가 없었음"),
                 "E": ("후보 안, 2~5위", "리랭커가 같은 특약 안의 비슷한 조항을 1위로 올림"),
                 "D": ("리랭커가 5위 밖으로", "후보 10개 안에 있었지만 리랭커가 6위 이하로 내림"),
                 "B": ("1차 후보 100위 밖", "검색이 정답을 아예 못 찾음"),
                 "A": ("정답 조각 없음", "근거 문단이 조각 하나에 70% 이상 담기지 않음")}
        fail_rows = "".join(f'<tr><td data-l="원인"><b>{e(label[k][0])}</b></td><td data-l="문제 수" class="n">{cnt[k]}</td><td data-l="뜻">{e(label[k][1])}</td></tr>'
                            for k in "CEDBA" if cnt[k])
        n_fail = len(fl)
    else:
        n_fail = 0
    eval_section = f"""
<section class="band" style="background:var(--ys)"><div class="wrap">
 <h2>체크리스트 이후: 평가셋을 실제 대회처럼 바꿈 (평가셋 A → B)</h2>
 <p class="sub" style="color:var(--ink)"><b>평가셋 = 우리가 만든 연습 문제(모의고사)</b>이고, <b>검색 시스템의 버전(sNN) = 시험 보는 학생</b>이다. 둘은 별개.
 평가셋 A는 질문에 약관 단어가 그대로 많이 들어가 쉬웠다 (질문 단어가 1위 조각에 그대로 있는 비율: 대회 0.50 · A 0.67 · A의 특약 단서 없는 질문 0.82).
 그래서 고객 말투로 바꿔 말한 어려운 문제 100개(평가셋 B, 특약 단서 21%)를 새로 만들고, 대회에 제출했던 4개 버전을 다시 채점해 실제 점수와 비교했다.</p>
 <div class="two2">
  <div><h3>제출한 버전을 A·B로 다시 채점 (괄호 = 직전 대비 오른 폭)</h3>
   <div class="scroll"><table class="stack"><thead><tr><th>버전</th><th>대회 실제</th><th>평가셋 A (보정)</th><th>평가셋 B</th></tr></thead><tbody>{''.join(calib)}</tbody></table></div>
   <p class="sub" style="color:var(--ink);margin-top:10px">B는 '뜻 이해'의 효과(모델 교체)를, A는 '단어 일치'의 효과(BM25)를 실제에 가깝게 보여준다. 실제 대회는 그 중간 →
   앞으로는 <b>A와 B 둘 다에서 나빠지지 않고 한쪽 이상에서 오르면 채택</b>.</p></div>
  <div><h3>평가셋 B 실패 분석 (s08a, 1위를 못 맞힌 {n_fail}/100)</h3>
   <div class="scroll"><table class="stack"><thead><tr><th>원인</th><th>문제 수</th><th>뜻</th></tr></thead><tbody>{fail_rows}</tbody></table></div>
   <h3 style="margin-top:18px">리랭커 후보 수를 B로 다시 확인</h3>
   <p class="sub" style="color:var(--ink)">s08에서 '후보 10·20·30개 점수가 같다'며 10개를 골랐지만 그건 쉬운 A로 잰 결과. B에서는 정답의 23%가 11~30위에 있다. → <b>B에서 20개가 +0.061, A는 그대로 → 20개(s07b)로 되돌림.</b> 쉬운 모의고사로 내린 결정을 어려운 모의고사가 바로잡은 사례.</p>
   <div class="scroll"><table class="stack"><thead><tr><th>후보 수</th><th>평가셋 A (보정)</th><th>평가셋 B</th></tr></thead><tbody>{''.join(rr)}</tbody></table></div></div>
 </div>
</div></section>"""
    now = datetime.datetime.now().strftime("%m월 %d일 %H:%M")
    page = f"""<title>RAG 대회 실험 현황</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+KR:wght@400;600;700&family=Space+Grotesk:wght@500;700&display=swap" rel="stylesheet">
<style>
/* VOICE work — 단계별 실험 노트
   IDEA 체크리스트를 한 칸씩 밟아 올라가는 계단: 단계마다 채택/되돌림이 찍힌다
   PICTURE 단계 순서대로 MRR@5 막대, baseline 세로선, 아직 안 한 단계는 빈 칸
   COLOUR white, ink #0b0b10, signal green #00a862(채택), 주황 #d9480f(되돌림), 노랑(판단 대기)
   TYPE Space Grotesk(숫자) + IBM Plex Sans KR
   LAYOUT 제목·지금 단계·핵심 수치 → 계단 막대 전체 폭 → 단계 카드 3열 → PART3 표 → Run 기록표 */
:root{{color-scheme:light dark;--bg:light-dark(#fff,#0b0f0d);--ink:light-dark(#0b0b10,#eef3f0);--mute:light-dark(#5d6168,#9aa39e);--line:light-dark(#e3e5e8,#24302a);--g:#00a862;--gs:light-dark(#e3f8ee,#0f2b1e);--red:light-dark(#d9480f,#ff8a5c);--rs:light-dark(#fdece4,#3a1d12);--y:light-dark(#8a5a00,#f0c060);--ys:light-dark(#fff1cc,#33280c);--bar:light-dark(#c9ccd1,#3b4440)}}
:root[data-theme=light]{{color-scheme:light}}:root[data-theme=dark]{{color-scheme:dark}}
*{{box-sizing:border-box;min-width:0}}
body{{background:var(--bg);color:var(--ink);font:16px/1.6 "IBM Plex Sans KR",system-ui,sans-serif;overflow-x:clip;margin:0}}
.band{{padding-block:clamp(24px,3.5vw,44px);padding-left:max(5vw,16px,env(safe-area-inset-left,0px));padding-right:max(5vw,16px,env(safe-area-inset-right,0px))}}
.wrap{{max-width:1240px;margin:0 auto}}
.n,.num{{font-family:"Space Grotesk","IBM Plex Sans KR",sans-serif;font-variant-numeric:tabular-nums}}
h1{{font-size:clamp(28px,4vw,42px);line-height:1.15;letter-spacing:-.02em;margin:0 0 10px}}
h2{{font-size:22px;line-height:1.3;margin:0 0 6px}}h3{{font-size:18px;margin:4px 0 6px;line-height:1.35}}
.lede{{color:var(--mute);margin:0;max-width:64ch}}
.now{{display:inline-block;margin-top:14px;padding:6px 14px;border-radius:999px;background:var(--ys);color:var(--y);font-weight:700;font-size:15px}}
.top{{display:grid;grid-template-columns:minmax(0,1.5fr) minmax(0,1fr);gap:32px;align-items:end}}
.figs{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}}
.fg{{border-top:2px solid var(--ink);padding-top:8px}}.fg.g{{border-color:var(--g)}}
.fg .num{{font-size:clamp(24px,3vw,34px);font-weight:700;line-height:1.1;white-space:nowrap}}.fg.g .num{{color:var(--g)}}
.fg small{{display:block;color:var(--mute);font-size:13px;line-height:1.35;margin-top:4px}}
.chart{{background:var(--gs)}}
.chead{{display:flex;flex-wrap:wrap;justify-content:space-between;gap:8px 24px;align-items:baseline;margin-bottom:12px}}
.legend{{font-size:13px;color:var(--mute)}}.legend i{{display:inline-block;width:2px;height:12px;background:var(--ink);vertical-align:-1px;margin-right:6px}}
.bar{{display:grid;grid-template-columns:minmax(0,250px) minmax(0,1fr) 56px 60px 86px;gap:12px;align-items:center;padding:7px 0;border-bottom:1px solid color-mix(in srgb,var(--ink) 10%,transparent)}}
.bl{{font-size:14px;line-height:1.3}}.bl b{{font-family:"Space Grotesk",sans-serif;margin-right:6px}}
.bt{{position:relative;height:22px;background:color-mix(in srgb,var(--bg) 70%,transparent);border-radius:3px}}
.bt i{{position:absolute;inset:0 auto 0 0;background:var(--bar);border-radius:3px}}
.bt em{{position:absolute;top:-4px;bottom:-4px;width:2px;background:var(--ink)}}
.bt span{{position:absolute;left:10px;top:1px;font-size:13px;color:var(--mute)}}
.bar.ad .bt i{{background:var(--g)}}.bar.rj .bt i{{background:var(--red)}}.bar.dc .bt i{{background:#e0a92e}}
.bar.wt .bt{{background:repeating-linear-gradient(-45deg,transparent 0 6px,color-mix(in srgb,var(--ink) 6%,transparent) 6px 12px)}}
.bv{{font:700 17px "Space Grotesk",sans-serif;text-align:right;white-space:nowrap}}
.bd{{font:500 14px "Space Grotesk",sans-serif;text-align:right;white-space:nowrap;color:var(--mute)}}
.bs{{text-align:right}}
.st{{display:inline-block;font-size:12px;font-weight:700;padding:1px 9px;border-radius:999px;white-space:nowrap}}
.st.adopted{{background:var(--g);color:#fff}}.st.rejected{{background:var(--rs);color:var(--red)}}.st.decide{{background:var(--ys);color:var(--y)}}.st.now{{background:var(--ink);color:var(--bg)}}.st.todo{{background:var(--line);color:var(--mute)}}
.cards{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}}
.cards article{{border:1px solid var(--line);border-radius:6px;padding:16px}}
.cards article.decide{{border-color:#e0a92e;box-shadow:inset 0 3px 0 #e0a92e}}.cards article.adopted{{box-shadow:inset 0 3px 0 var(--g)}}
.cards article.todo{{color:var(--mute)}}.cards article.todo h3,.cards article.todo b{{color:var(--ink)}}
.cards header{{display:flex;justify-content:space-between;align-items:center}}.cards header b{{font:700 15px "Space Grotesk",sans-serif}}
.cards p{{margin:6px 0 0;font-size:15px}}.cards .tag{{font-size:13px;color:var(--mute);margin-top:4px}}
.cards .sc{{font-size:14px;color:var(--mute)}}.cards .sc .n{{color:var(--ink);font-weight:700}}
.sub{{color:var(--mute);font-size:14px;margin:0 0 12px}}
.scroll{{overflow-x:auto}}
table{{border-collapse:collapse;width:100%;font-size:14px}}
th,td{{text-align:left;padding:9px 10px;border-bottom:1px solid var(--line);vertical-align:top}}
thead th{{font-size:13px;color:var(--mute);font-weight:600;border-bottom:1px solid var(--ink)}}
.two2{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:32px;margin-top:16px}}
@media(max-width:900px){{.two2{{grid-template-columns:1fr}}}}
td small{{color:var(--mute);font-weight:400}}
.foot{{color:var(--mute);font-size:13px;border-top:1px solid var(--line)}}
@media(max-width:900px){{.top{{grid-template-columns:1fr}}.cards{{grid-template-columns:repeat(2,minmax(0,1fr))}}}}
@media(max-width:600px){{.cards{{grid-template-columns:1fr}}.bar{{grid-template-columns:minmax(0,1fr) 50px 52px 76px;row-gap:4px}}.bl{{grid-column:1/-1}}table{{font-size:13px}}th,td{{padding:6px 4px}}.stack thead{{display:none}}.stack tr{{display:grid;padding-block:10px;border-bottom:1px solid var(--line)}}.stack td{{display:flex;justify-content:space-between;gap:12px;border:0;padding:2px 0}}.stack td::before{{content:attr(data-l);color:var(--mute);flex:none}}}}
</style>

<header class="band"><div class="wrap top">
 <div>
  <h1>체크리스트 순서대로 한 단계씩: {done}/{len(PLAN)} 단계 평가</h1>
  <p class="lede">강의자료 62쪽 '점수를 올리는 체크리스트' 순서대로 진행. 단계마다 하나만 바꾸고, 연습 점수가 오르면 채택해 다음 단계의 기준으로 삼는다. 연습 문제 122개(표 문제 22개 포함) · 공식 채점 방식(근거 bigram 70%).</p>
  <span class="now">{e(head_now)}</span>
 </div>
 <div class="figs">
  <div class="fg"><div class="num">{bm:.3f}</div><small>연습 baseline<br>MRR@5</small></div>
  <div class="fg"><div class="num">{cur:.3f}</div><small>연습: 현재 채택 기준<br>{cur - bm:+.3f}</small></div>
  <div class="fg g"><div class="num">{LEADERBOARD_MINE[0]:.3f}</div><small>대회 제출 최고 ({LEADERBOARD_MINE[1]})<br>baseline {LEADERBOARD_BASE:.3f} · {LEADERBOARD_MINE[2]}</small></div>
 </div>
</div></header>
{eval_section}

<section class="band chart"><div class="wrap">
 <div class="chead"><h2>체크리스트 단계별 MRR@5 (평가셋 A)</h2><span class="legend"><i></i>세로선 = baseline {bm:.3f} · 변화는 직전 채택 단계 대비 · 이 막대는 평가셋 A(쉬운 연습 문제) 점수</span></div>
 {''.join(rows)}
</div></section>

<section class="band"><div class="wrap">
 <h2>단계마다 무엇을, 왜</h2>
 <p class="sub">초록 = 채택, 노랑 = 판단 대기, 회색 = 아직. 판단 대기 단계는 결과를 보고 채택/되돌림을 정한다.</p>
 <div class="cards">{''.join(cards)}</div>
</div></section>

<section class="band"><div class="wrap">
 <h2>계속 지키는 것 (PART 3 검색 평가)</h2>
 <div class="scroll"><table class="stack"><thead><tr><th>항목</th><th>상태</th><th>현재</th></tr></thead><tbody>{always}</tbody></table></div>
</div></section>

<section class="band"><div class="wrap">
 <h2>Run 기록표</h2>
 <p class="sub">채점할 때마다 자동으로 한 줄씩 쌓임 (local_eval/runs.md). 최종 제출물에 들어가는 기록.</p>
 <div class="scroll"><table><thead><tr><th>날짜</th><th>단계</th><th>바꾼 것</th><th>MRR@5</th><th>보정 MRR@5</th><th>Hit@1</th><th>Hit@5</th><th>대회 점수</th></tr></thead><tbody>{log_html}</tbody></table></div>
</div></section>

<footer class="band foot"><div class="wrap">마지막 업데이트 {now} · 연습 문제 122개는 Haiku로 생성, 정답 근거 문단 중간값 190자 · 자세한 설명은 과제 폴더의 실험설명.md</div></footer>
"""
    OUT.write_text(page, encoding="utf-8")
    print(f"저장: {OUT} ({done}/{len(PLAN)} 단계 평가)")


if __name__ == "__main__":
    main()
