# 치아보험 약관 상담 도우미 (2주차 추가 과제: 멀티턴 RAG 챗봇)

보험 상담사가 고객 문의를 입력하면, 약관에서 근거를 찾아 **조항·쪽을 붙여** 답하는 웹 챗봇입니다.
근거가 없으면 답하지 않고, 고객 사실에 따라 결론이 갈리면 되묻습니다. 3턴 이상 이어지는 대화를 기억합니다.

## 실행
```
# 2주차 폴더에서 (.env 에 CLAUDE_API_KEY 필요)
..\..\venv\Scripts\pip.exe install streamlit
..\..\venv\Scripts\streamlit.exe run chatbot\app.py
```
- 처음 한 번 검색 모델(bge-m3)을 올리는 데 30초 안팎이 걸립니다.
- 터미널 점검: `..\..\venv\Scripts\python.exe chatbot\smoke.py`
- 평가: `..\..\venv\Scripts\python.exe chatbot\eval\run_eval.py v3 "메모"` (Haiku 약 75회 호출)

## 구조 (1주차 서비스 구조 재사용: 웹 화면 → 처리 단계 → LLM 호출, 프롬프트는 md 파일로 분리)
```
chatbot/
  app.py               웹 화면 (Streamlit): 대화, 근거 원문(인용 부분 노란색), 처리 과정 8단계, 상태 요약
  src/turn.py          한 턴 8단계 처리 + 인용 검증 안전장치
  src/search_tool.py   대회 검색 시스템을 도구(함수) 3개로 감싸기: search_policy / get_clause / get_contract
  src/llm.py           Haiku 호출 (Structured Outputs, Function calling, Prefix cache, 시간·토큰 기록)
  prompts/*.md         단계별 system / user 프롬프트 (archive/ 에 이전 버전)
  schemas/*.json       구조화 출력 형식 (근거 판정, 답변)
  data/customers.json  예시 고객 계약 (가상 데이터)
  eval/                멀티턴 평가 시나리오 8개 x 3턴, 실행·채점 스크립트, 버전별 결과
```

## 한 턴 처리 (강의자료 66쪽 8단계)
| 단계 | 하는 일 | 1주차 기법 |
|---|---|---|
| 1 입력 | 질문 + 상태 요약 + 최근 3턴 + 고객 계약 | Context Engineering |
| 2·3·4 재작성·의도·검색 | Haiku가 `search_policy(standalone_question, query, intent, contract)`의 **인자를 채우는 방식**으로 재작성·의도 분류를 한 번에. 실행은 코드 | Function calling, Few-shot, System/User 분리 |
| 5 근거 판정 | 조각마다 2(직접 답)/1(일부)/0(없음) | Rubric, Structured Outputs |
| 6·7 답변 | 조건 대조(충족/불충족/확인필요) → 결론 → 인용 → 되묻기 → 상태 갱신 | CoT, Markdown 템플릿, Structured Outputs |
| 8 화면 | 답변 상태 배지, 📎 조항·쪽, 근거 원문 하이라이트 | |

- **안전장치(코드)**: 인용문이 실제 근거 원문에 있는지 글자쌍으로 확인(80% 미만이면 ⚠️). 답했다는데 확인된 인용이 없으면 '근거 없음'으로 낮춤.
- **Prefix cache**: 고정 system 프롬프트(+Few-shot)에 캐시 표시 → 두 번째 호출부터 캐시 읽기 확인 (평가 73회 중 71회 캐시 적중).

## 모델·검색
- LLM: Claude Haiku 5.5 (`claude-haiku-5-5`), effort low. 턴당 3회 호출(고객 조회 시 4회).
- 검색: 대회 실험 s32 방식 = bge-m3 + BM25 하이브리드(RRF) → Haiku 판정.
  대회 최종안(s20)은 CPU 리랭커 때문에 질문당 25초라 대화용으로는 s32를 씀 (자체 채점 C2 0.959 vs 0.97, 검색 0.2초).

