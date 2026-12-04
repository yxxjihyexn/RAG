"""Haiku 호출 한 곳에 모으기 (1주차 src/llm.py와 같은 역할).

- 모델: claude-haiku-5-5 고정 (프로젝트 규칙)
- API 키: .env 의 CLAUDE_API_KEY (값은 읽기만 하고 화면·로그에 찍지 않음)
- Function calling(도구 호출)은 API 방식에서만 되므로 1주차의 headless(claude -p) 대신 API를 쓴다.
- 호출마다 걸린 시간·토큰·캐시 읽은 토큰을 기록 → 화면의 '처리 과정'과 평가 리포트에 쓴다.
"""
import json
import os
import time
from functools import lru_cache
from pathlib import Path

MODEL = "claude-haiku-5-5"
ROOT = Path(__file__).resolve().parents[2]  # 2주차 레포 루트


@lru_cache(maxsize=1)
def client():
    import anthropic
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    load_dotenv(ROOT.parent.parent / ".env")
    return anthropic.Anthropic(api_key=os.getenv("CLAUDE_API_KEY") or os.getenv("ANTHROPIC_API_KEY"), max_retries=3)


def cached_system(text: str) -> list[dict]:
    """고정 system 프롬프트(+Few-shot)에 캐시 표시 → 같은 앞부분은 다음 호출부터 캐시에서 읽음 (Prefix cache)
    측정용 스위치: 환경변수 NO_PROMPT_CACHE=1 이면 캐시 표시를 빼고 보낸다 (켬/끔 비교 실험)"""
    if os.getenv("NO_PROMPT_CACHE") == "1":
        return [{"type": "text", "text": text}]
    return [{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}]


def usage_of(r, t0: float, step: str) -> dict:
    u = r.usage
    return {"step": step, "sec": round(time.time() - t0, 2),
            "input": u.input_tokens, "output": u.output_tokens,
            "cache_read": getattr(u, "cache_read_input_tokens", 0) or 0,
            "cache_write": getattr(u, "cache_creation_input_tokens", 0) or 0}


def call_json(step: str, system: str, user: str, schema: dict, max_tokens: int = 3000, effort: str = "low"):
    """Structured Outputs: 정해진 JSON 형식으로만 답하게 해서 바로 파싱한다."""
    t0 = time.time()
    r = client().messages.create(
        model=MODEL, max_tokens=max_tokens, system=cached_system(system),
        output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}},
        messages=[{"role": "user", "content": user}])
    text = next(b.text for b in r.content if b.type == "text")
    return json.loads(text), usage_of(r, t0, step)


def call_tools(step: str, system: str, messages: list, tools: list, max_tokens: int = 2000, effort: str = "low"):
    """Function calling 한 번: 모델이 어떤 도구를 어떤 값으로 부를지 정한다 (실행은 우리 코드가 함)."""
    t0 = time.time()
    r = client().messages.create(
        model=MODEL, max_tokens=max_tokens, system=cached_system(system), tools=tools,
        tool_choice={"type": "auto"}, output_config={"effort": effort}, messages=messages)
    return r, usage_of(r, t0, step)
