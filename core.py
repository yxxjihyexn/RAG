"""실험 공통 코드: 설정(config)만 바꿔서 파이프라인을 구성한다. (한 번에 하나씩 바꿔 비교하기 위함)

단계: 파싱 → 청킹 → (색인용 텍스트 만들기) → 검색(벡터/BM25/하이브리드) → (특약 우선) → (리랭킹) → Top-5

config 키 (기본값 = baseline과 같은 구성)
  drop_pages   False | True : 목차·간지·빈 페이지를 빼고 청킹 (P1-1)
  table        None | "plain" | "header" : 표 정리 (P1-2). plain=칸을 띄어쓰기로(제출 글도 바뀜),
                                          header=plain + 검색할 때만 조각에 그 표의 열 제목 라벨
  chunker      "page"    : 쪽마다 500자/100자 겹침으로 자르기 (baseline)
               "article" : 쪽 아래 머리글·쪽번호를 지우고 약관을 이어 붙인 뒤 '제n조' 경계에서 먼저 나누고, 500자 넘는 조항만 500/100으로 자르기 (P1-3)
  merge_small  0 | N : article에서 N자 미만 조각을 바로 뒤 조각과 합치기 (같은 계약 안, 합쳐도 500자 이하)
  unit_split   False | True : article에서 긴 조항을 항·호·문장 경계로만 잘라 500자 이하로 묶기 (s17)
  strip_footer False | True : 쪽 아래 머리글·쪽번호 지우기 (article은 항상 지움). s03 효과를 나눠 보는 확인용
  prefix       False | "contract" | "full" : 검색할 때만 조각 앞에 메타데이터 라벨 (P1-4)
               contract=[특약명], full=[특약명 › 관 › 조항]
                              (제출하는 contexts는 원문 그대로)
  embed_model  "intfloat/multilingual-e5-small" (baseline) 등
  retriever    "vector" | "bm25" | "hybrid"(벡터+BM25 순위 합치기, RRF) (P2-2)
               BM25는 Kiwi 형태소 + 조항 번호('제11조')를 한 단어로 추가해서 색인
  bm25_weight  1.0 : hybrid에서 BM25 순위 점수에 곱하는 비중 (벡터는 1.0)
  rider_boost  False | True : 질문에 특약 이름 단서가 있으면 그 특약의 조각을 앞으로
  rerank       None | 크로스인코더 모델 이름 (1차 후보 rerank_n개를 질문과 같이 읽고 다시 점수 매김) (P2-3)
  rerank_n     20 : 리랭커에 넘기는 1차 후보 수 (P2-4)
  dedup        None | "all" | "same_contract" : Top-5 중복 제거 (P3). 앞 순위와 70% 이상 겹치면 건너뜀.
               all=특약 상관없이, same_contract=같은 특약 안에서만 (다른 특약의 같은 조항은 남김)
  rewrite      False | True : 1차 후보를 찾을 때 질문 + Haiku가 약관 말투로 풀어 쓴 문장으로 검색 (s10). 리랭커는 원래 질문
  llm_pick     0 | N : 리랭커 상위 N개를 Haiku에게 보여주고 질문에 직접 답하는 조각 하나를 골라 1위로 (s11)
  pick_kind    False | True : Haiku에게 조각 종류 라벨(약관 본문 / 안내 자료 / 예시 그림 설명)을 보여주고 본문 우선 규칙 추가 (s12)
  llm_pick_vote None | [N1, N2] : 후보 N1개·N2개로 각각 Haiku에게 물어 둘 다 같은 조각을 고를 때만 1위로 (s14)
  rewrite="fuse" : 원래 질문과 풀어 쓴 문장을 따로 검색해 순위로 합침 (s15a)
  rerank_fuse  0 | k : 리랭커 순위와 1차 검색 순위를 1/(k+순위)로 합쳐 최종 순서 (s15b)
  rerank_fuse_w 1.0 : rerank_fuse에서 1차 검색 순위의 비중 (s15c)
  pick_rider   False | True : 질문에 특약 단서가 있으면 그 특약 조각만 Haiku의 1위 후보로 (s16a)
  pick_prompt  "v1" | "v2" | "v2r" : v2 = 조각마다 yes/partial/no를 먼저 판단하고 고르게 (s16b). v2r = v2 + 판단 저장
  pick_order   False | True : (v2r) 1위 다음 순서를 Haiku 판단(yes → partial → no)으로 정렬 (s18)
  table_rows   False | True : PDF 표를 표 인식(pymupdf find_tables)으로 칸 순서대로 다시 읽어 '열 제목 + 행' 조각을 추가 (s26).
               pymupdf4llm은 칸 안 글이 길면 옆 칸 글과 뒤섞어서, 표 안의 답이 한 조각에 이어진 글로 안 남음
  clean_out    False | True : 제출하는 글에서 채점기가 지우지 않는 변환 찌꺼기(<u> 태그, 백틱, 깨진 글자 �)를 지움 (s22). 검색은 그대로
  hyde         False | True : (rewrite=True와 함께) 1차 검색 문장에 Haiku가 쓴 '가상 약관 답 문단'도 덧붙임 (s21, HyDE)
"""
import bisect
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
PDF = ROOT / "policy.pdf"
TEMPLATE = ROOT / "submission_template.json"
CACHE = ROOT / "cache"
TOP_K, MAX_CHARS, MAX_BYTES = 5, 500, 3 * 1024 * 1024
EMBED_BATCH = 4  # 임베딩 한 번에 처리하는 개수 (큰 모델에서 메모리 부족을 피하려고 16 → 4)

DEFAULT = {"drop_pages": False, "table": None, "chunker": "page", "merge_small": 0, "strip_footer": False, "prefix": False, "embed_model": "intfloat/multilingual-e5-small",
           "retriever": "vector", "bm25_weight": 1.0, "rider_boost": False, "rerank": None, "rerank_n": 20, "dedup": None, "rewrite": False, "llm_pick": 0, "pick_kind": False, "llm_pick_vote": None, "rerank_fuse": 0, "rerank_fuse_w": 1.0, "pick_rider": False, "pick_prompt": "v1", "unit_split": False, "pick_order": False, "hyde": False, "clean_out": False, "table_rows": False}


# ---------------- 1. 파싱 (한 번만 하고 저장) ----------------
def parsed_pages() -> list[dict]:
    CACHE.mkdir(exist_ok=True)
    f = CACHE / "pages_pymupdf4llm.json"
    if not f.exists():
        import pymupdf4llm
        pages = pymupdf4llm.to_markdown(str(PDF), page_chunks=True, use_ocr=False, force_ocr=False, show_progress=True)
        f.write_text(json.dumps([{"page": p["metadata"]["page_number"], "text": p["text"]} for p in pages],
                                ensure_ascii=False), encoding="utf-8")
    return json.loads(f.read_text(encoding="utf-8"))


# ---------------- 구역(주계약/특약/별첨) ----------------
@lru_cache(maxsize=1)
def sections() -> dict[int, str]:
    import pymupdf
    doc = pymupdf.open(PDF)
    toc = sorted((p, t.strip()) for lvl, t, p in doc.get_toc() if lvl == 2)
    out, name = {}, "앞부분(표지·안내)"
    for p in range(1, doc.page_count + 1):
        for start, title in toc:
            if start == p:
                name = title
        out[p] = name
    return out


def contract_of(page: int) -> str:
    s = sections().get(page, "")
    if "특약" in s:
        return s
    if s.startswith("[별첨"):
        return "별첨"
    return "주계약(보통약관)"


# 질문 속 단서 → 특약. 정식 이름의 앞부분과 고객이 쓸 법한 줄임말
RIDER_KEYS = {
    "보철치료보장특약": ["보철"],
    "크라운치료보장특약": ["크라운"],
    "특정임플란트치조골이식술치료보장특약": ["임플란트", "치조골"],
    "보험금 대리청구 지정서비스특약": ["대리청구"],
    "신한단체취급보험료할인특약": ["단체취급", "단체"],
    "장애인전용보험전환특약": ["장애인전용"],
    "특정신체부위·질병보장제한부 인수특약": ["특정신체부위", "보장제한부"],
    "표준하체인수특약": ["표준하체"],
}


def rider_in_question(q: str) -> str | None:
    found = [name for name, keys in RIDER_KEYS.items() if any(k in q for k in keys)]
    return found[0] if len(found) == 1 else None


# ---------------- 1-1. 목차·간지·빈 페이지 거르기 (P1-1) ----------------
def _lines(t: str) -> list[str]:
    out = []
    for l in t.splitlines():
        s = re.sub(r"^[#\-\*\s`]+", "", l).strip()
        if not s or re.fullmatch(r"[-|\s]+", s) or "SHINHAN LIFE" in s or re.fullmatch(r"\d{10,}", s):
            continue
        out.append(s)
    return out


TOC_HEAD = re.compile(r"(?m)^[#\s`*]*(약\W*관\W*)?목\W*차\W*$")


def page_kind(t: str) -> str:
    """'empty'(빈 쪽) / 'divider'(간지: 제목·쪽번호만) / 'toc'(목차) / 'content'(본문)"""
    n = len(re.sub(r"\s", "", t))
    if n < 15:
        return "empty"
    lines = _lines(t)
    sent = sum(bool(re.search(r"다\.|(다|요)\s*$", l)) for l in lines)
    if n < 120 and sent == 0:
        return "divider"
    if TOC_HEAD.search(t):  # '목차'가 제목 줄로 단독으로 있을 때만 (문장 속 '약관 목차'는 제외)
        return "toc"
    tocish = sum((bool(re.match(r"\|?\s*(제\s*\d+\s*(관|조)|\d+\.\s)", l)) or bool(re.search(r"\|\s*\d{1,3}\s*\|?\s*$", l)))
                 and "다." not in l for l in lines)
    if lines and tocish / len(lines) >= 0.6 and sent <= 1:
        return "toc"
    return "content"


def filter_pages(pages: list[dict]) -> tuple[list[dict], dict]:
    """목차·간지·빈 쪽을 빼고, 목차 쪽이라도 '목차' 제목 앞에 본문 문장이 있으면 그 부분만 남긴다."""
    kept, removed = [], {"empty": [], "divider": [], "toc": []}
    for p in pages:
        k = page_kind(p["text"])
        if k == "content":
            kept.append(p)
            continue
        removed[k].append(p["page"])
        if k == "toc":
            m = TOC_HEAD.search(p["text"])
            head = p["text"][:m.start()].strip() if m else ""
            if len(head) >= 30 and "다." in head:
                kept.append({"page": p["page"], "text": head})
    return kept, removed


# ---------------- 1-2. 표 정리 (P1-2) ----------------
def _cells(line: str) -> list[str]:
    cells = [re.sub(r"<br\s*/?>", " ", c).strip() for c in line.strip().strip("|").split("|")]
    return [re.sub(r"\s+", " ", c) for c in cells]


def convert_tables(text: str) -> tuple[str, list[tuple[str, str]]]:
    """마크다운 표(| 칸 | 칸 |)를 원문에 가깝게 정리한다: 한 행 = 한 줄, 칸은 띄어쓰기로 구분,
    '|'와 구분선 '|---|'·<br> 제거 ('|'는 공식 채점에서 지워지지 않는 기호라서).
    돌려주는 것: (정리된 글, [(표의 행, 그 표의 열 제목)] 목록 — 검색용 라벨에 씀)"""
    out, pairs, header = [], [], None
    for line in text.splitlines():
        st = line.strip()
        if not (st.startswith("|") and st.count("|") >= 2):
            header = None
            out.append(line)
            continue
        if re.fullmatch(r"\|?(\s*:?-{3,}:?\s*\|)+\s*:?-*:?\s*\|?", st):  # 구분선
            continue
        cells = [c for c in _cells(st) if c]
        if not cells:
            continue
        row = " ".join(cells)
        if header is None:
            header = row
        else:
            pairs.append((row, header))
        out.append(row)
    return "\n".join(out), pairs


# ---------------- 2. 청킹 ----------------
def _splitter():
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    return RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)


ARTICLE_RE = re.compile(r"(?m)^[#\-\s*]*제\s*\d+\s*조(?:의\s*\d+)?\s")


KWAN_RE = re.compile(r"(?m)^[#\-\s*]*(제\s*\d+\s*관\s+[^\n]{1,40})")


def _title(s: str) -> str:
    """제목 줄 정리: 마크다운 기호·여분 공백 제거, 40자까지"""
    return re.sub(r"\s+", " ", re.sub(r"[#*`]", "", s)).strip(" -")[:40]


# ---- (s17) 의미 단위로 자르기: 항(①②)·호(1. 가. 1))·※ 줄의 시작, 그리고 문장 끝('~다.') 뒤에서만 자른다 ----
UNIT_START_RE = re.compile(r"(?m)^(?=[ \t]*(?:[-*#]+[ \t]*)*(?:[①-⑳]|\d{1,2}[.)][ \t]|[가-하][.)][ \t]|※))")
SENT_END_RE = re.compile(r"다\.(?=\s)")


def unit_chunks(seg: str, size: int = 500, carry: int = 150) -> list[str]:
    """조항 하나(seg)를 의미 단위로 나눈 뒤, size자를 넘지 않게 단위를 이어 붙여 조각을 만든다.
    - 단위 중간에서는 자르지 않음 (단위 하나가 size를 넘을 때만 줄바꿈·공백에서 자름)
    - 앞 조각의 마지막 단위가 carry자 이하이면 다음 조각 앞에도 붙임 (겹침 역할)"""
    cuts = {0, len(seg)} | {m.start() for m in UNIT_START_RE.finditer(seg)} | {m.end() for m in SENT_END_RE.finditer(seg)}
    cuts = sorted(cuts)
    units = [seg[a:b] for a, b in zip(cuts, cuts[1:]) if seg[a:b].strip()]
    fine = []
    for u in units:  # 단위 하나가 너무 길면(표 등) 기존 방식으로 줄바꿈·공백에서 자름
        if len(u.strip()) > size:
            fine += [t for t in _splitter().split_text(u) if t.strip()]
        else:
            fine.append(u)
    out, cur = [], []
    for u in fine:
        if cur and len("".join(cur + [u]).strip()) > size:
            out.append("".join(cur).strip())
            last = cur[-1]
            cur = [last] if len(last.strip()) <= carry and len((last + u).strip()) <= size else []
        cur.append(u)
    if cur:
        out.append("".join(cur).strip())
    return [t for t in out if t]


def strip_footer(text: str, page: int) -> str:
    """쪽 맨 아래 4줄 안의 머리글·쪽번호 줄을 지운다.
    예: 'SHINHAN LIFE 50', '보철치료보장특약A10(무배당, 갱신형) 83', '- 3 -', '2212152200000002114'"""
    lines = text.splitlines()
    idx = [i for i, l in enumerate(lines) if l.strip()][-4:]
    drop = set()
    for i in idx:
        s = re.sub(r"[#*`]", "", lines[i]).strip()
        if (re.fullmatch(r"\d+", s) or re.fullmatch(r"SHINHAN LIFE\s*\d*", s) or re.fullmatch(r"-\s*\d+\s*-", s)
                or (len(s) < 70 and re.search(rf"\s{page}$", s) and "다." not in s)
                or (len(s) < 70 and re.sub(r"\s", "", s).startswith("ThePride"))):  # 쪽번호 없는 상품명 머리글
            drop.add(i)
    return "\n".join(l for i, l in enumerate(lines) if i not in drop)


def page_tables() -> dict:
    """(s26) 쪽마다 표 인식 결과: {쪽: [[행의 칸 글, ...], ...] 표 목록}. 오래 걸려서 cache/tables_pymupdf.json에 저장"""
    f = CACHE / "tables_pymupdf.json"
    if f.exists():
        return {int(k): v for k, v in json.loads(f.read_text(encoding="utf-8")).items()}
    import pymupdf
    doc = pymupdf.open(PDF)
    out = {}
    for i, page in enumerate(doc):
        tabs = []
        for tb in page.find_tables().tables:
            rows = [[(c or "").replace("\n", " ").strip() for c in row] for row in tb.extract()]
            rows = [r for r in rows if any(r)]
            if len(rows) >= 2:
                tabs.append(rows)
        if tabs:
            out[i + 1] = tabs
    f.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out


def table_row_chunks(keep_pages: set) -> list[dict]:
    """(s26) 표마다 '열 제목 줄 + 행들'을 500자 이하로 묶은 조각. 행이 혼자 500자를 넘으면 잘라서 씀"""
    sp = _splitter()
    rows_out = []
    for pg, tabs in sorted(page_tables().items()):
        if pg not in keep_pages:
            continue
        for tab in tabs:
            head = " ".join(c for c in tab[0] if c)
            lines = [" ".join(c for c in r if c) for r in tab[1:]]
            buf = head
            for ln in lines:
                if not ln:
                    continue
                if len(buf) + 1 + len(ln) <= 500:
                    buf += "\n" + ln
                    continue
                if buf != head:
                    rows_out.append({"page": pg, "pages": [pg], "text": buf})
                if len(head) + 1 + len(ln) <= 500:
                    buf = head + "\n" + ln
                else:
                    rows_out += [{"page": pg, "pages": [pg], "text": t} for t in sp.split_text(ln) if t.strip()]
                    buf = head
            if buf != head:
                rows_out.append({"page": pg, "pages": [pg], "text": buf})
    return [{**r, "kwan": "", "jo": "", "kind": "table_row"} for r in rows_out]


def make_chunks(cfg: dict) -> list[dict]:
    pages = parsed_pages()
    if cfg["drop_pages"]:
        pages, _ = filter_pages(pages)
    table_pairs = {}
    if cfg["table"]:
        conv = []
        for p in pages:
            t, pairs = convert_tables(p["text"])
            conv.append({**p, "text": t})
            table_pairs[p["page"]] = pairs
        pages = conv
    sp = _splitter()
    rows = []
    if cfg["chunker"] == "page":
        for p in pages:
            text = strip_footer(p["text"], p["page"]) if cfg["strip_footer"] else p["text"]
            for t in sp.split_text(text):
                if t.strip():
                    rows.append({"page": p["page"], "pages": [p["page"]], "text": t})
    elif cfg["chunker"] == "article":
        # 쪽들을 이어 붙인다 (조항이 쪽을 넘어가도 한 덩어리가 되도록). 이때 쪽 아래 머리글·쪽번호는 지운다.
        full, starts = "", []
        for p in pages:
            starts.append((len(full), p["page"]))
            full += strip_footer(p["text"], p["page"]) + "\n"
        offs = [s for s, _ in starts]
        page_at = lambda i: starts[bisect.bisect_right(offs, i) - 1][1]  # noqa: E731
        # 자르는 위치 = 조항 제목('제n조') 시작 + 구역(특약 등)이 바뀌는 쪽의 시작
        # (구역이 바뀌는지는 '바로 앞에 남아 있는 쪽'과 비교. 간지를 지웠으면 pg-1 쪽이 없을 수 있어서)
        sec_change = {o for i, (o, pg) in enumerate(starts)
                      if i == 0 or sections().get(pg) != sections().get(starts[i - 1][1])}
        cuts = sorted({0, len(full)} | {m.start() for m in ARTICLE_RE.finditer(full)} | sec_change)
        segs = [(a, b) for a, b in zip(cuts, cuts[1:]) if full[a:b].strip()]
        if cfg["merge_small"]:  # 짧은 조각은 바로 뒤 조각과 합친다 (같은 계약 안, 합쳐도 500자 이하일 때만)
            merged = []
            for a, b in segs:
                if merged:
                    pa, pb = merged[-1]
                    if (len(full[pa:pb].strip()) < cfg["merge_small"]
                            and contract_of(page_at(pa)) == contract_of(page_at(a))
                            and len(full[pa:b].strip()) <= 500):
                        merged[-1] = (pa, b)
                        continue
                merged.append((a, b))
            segs = merged
        # 메타데이터용: 관('제n관 …')·조항('제n조 …') 제목의 위치. 조각이 시작하는 곳에서 가장 가까운 앞 제목을 붙인다.
        sec_starts = sorted({0} | sec_change)
        kwans = [(m.start(), _title(m.group(1))) for m in KWAN_RE.finditer(full)]
        jos = [(m.start(), _title(full[m.start():full.find("\n", m.start() + 1)])) for m in ARTICLE_RE.finditer(full)]

        def last_before(items, s_abs, sec0):
            got = ""
            for p_, t_ in items:
                if p_ > s_abs + 10:
                    break
                if p_ >= sec0:
                    got = t_
            return got

        for a, b in segs:
            seg = full[a:b]
            pos = 0
            for t in (unit_chunks(seg) if cfg["unit_split"] else sp.split_text(seg)):
                if not t.strip():
                    continue
                k = seg.find(t[:50], pos)
                k = k if k >= 0 else pos
                pos = k + 1
                s_abs, e_abs = a + k, a + k + len(t) - 1
                pg = sorted({page_at(s_abs), page_at(e_abs)})
                sec0 = sec_starts[bisect.bisect_right(sec_starts, s_abs) - 1]
                rows.append({"page": pg[0], "pages": list(range(pg[0], pg[-1] + 1)), "text": t,
                             "kwan": last_before(kwans, s_abs, sec0), "jo": last_before(jos, s_abs, sec0)})
    else:
        raise ValueError(cfg["chunker"])
    if cfg["table_rows"]:
        rows += table_row_chunks({p["page"] for p in pages})
    for i, r in enumerate(rows):
        r["chunk_id"] = i
        r["contract"] = contract_of(r["page"])
        # 표의 행이 들어 있는데 열 제목은 잘려 나간 조각 → 검색용 라벨로 열 제목 기록 (제출 글은 그대로)
        heads = []
        for pg in r["pages"]:
            for row, head in table_pairs.get(pg, []):
                if row in r["text"] and head not in r["text"] and head not in heads:
                    heads.append(head)
        r["table_head"] = " / ".join(heads)
    return rows


def index_text(r: dict, cfg: dict) -> str:
    """검색(색인)에만 쓰는 글. 제출하는 contexts는 항상 r["text"] 원문 그대로."""
    t = r["text"]
    if cfg["table"] == "header" and r.get("table_head"):
        t = f"[표: {r['table_head']}] " + t
    if cfg["prefix"] in (True, "contract"):
        t = f"[{r['contract']}] " + t
    elif cfg["prefix"] == "full":  # 특약명 › 관 › 조항 (조각 첫머리에 이미 있는 조항 제목은 중복해서 넣지 않음)
        parts = [r["contract"]] + [x for x in (r.get("kwan"), r.get("jo")) if x and x not in t[:60]]
        t = "[" + " › ".join(parts) + "] " + t
    return t


# ---------------- 2-1. 내용 겹침 (P3 중복 제거용, 공식 채점과 같은 방식) ----------------
def _bigrams(t: str):
    import collections
    import unicodedata
    t = unicodedata.normalize("NFKC", t)
    t = "".join(ch for ch in t if not ch.isspace() and not unicodedata.category(ch).startswith("P"))
    return collections.Counter(t[i:i + 2] for i in range(len(t) - 1))


def overlap(a: str, b: str) -> float:
    """두 글의 겹침: 짧은 쪽 글자 2개 묶음 중 긴 쪽에 들어 있는 비율 (양방향 중 큰 값)"""
    ga, gb = _bigrams(a[:MAX_CHARS]), _bigrams(b[:MAX_CHARS])
    def cov(x, y):
        tot = sum(x.values())
        return sum(min(c, y[k]) for k, c in x.items()) / tot if tot else 0.0
    return max(cov(ga, gb), cov(gb, ga))


# ---------------- 2-2. 질문을 약관 말투로 풀어 쓰기 (s10) ----------------
REWRITE_MODEL = "claude-haiku-5-5"
REWRITE_SYSTEM = """당신은 치아보험 약관 검색을 돕는 사람입니다.
고객의 질문 <question>을 보험 약관에 실제로 쓰일 법한 표현으로 풀어 쓴 검색용 문장을 만드세요.
- 고객의 일상어를 약관 용어로 바꿉니다. 예) 보험 담보로 돈 빌리기 → 보험계약대출, 보험료 밀렸다고 연락 → 보험료 납입최고(독촉),
  끊긴 보험 다시 살리기 → 계약의 부활(효력회복), 이빨에 씌우는 치료 → 크라운치료, 돌려받는 돈 → 해약환급금
- 질문에 특약 이름이나 단서(크라운, 임플란트 등)가 있으면 그대로 유지합니다. 없으면 특약 이름을 지어내지 않습니다.
- 답을 추측하거나 숫자·기간을 지어내지 않습니다. 질문이 묻는 내용만 약관 말투로 바꿉니다.
- 한두 문장, 100자 안팎. 문장만 출력합니다."""


def rewrite_queries(qs: list[str]) -> list[str]:
    """질문마다 약관 말투 검색 문장을 만든다. 같은 질문은 cache/rewrite.json에서 재사용 (API 키는 .env의 CLAUDE_API_KEY)"""
    import hashlib
    import os
    from concurrent.futures import ThreadPoolExecutor
    cfile = CACHE / "rewrite.json"
    cache = json.loads(cfile.read_text(encoding="utf-8")) if cfile.exists() else {}
    key = lambda q: hashlib.sha1((REWRITE_MODEL + "|" + q).encode("utf-8")).hexdigest()[:20]  # noqa: E731
    todo = sorted({q for q in qs if key(q) not in cache})
    if todo:
        import anthropic
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
        load_dotenv(ROOT.parent.parent / ".env")
        client = anthropic.Anthropic(api_key=os.getenv("CLAUDE_API_KEY") or os.getenv("ANTHROPIC_API_KEY"))

        def one(q):
            for _ in range(3):
                try:
                    r = client.messages.create(model=REWRITE_MODEL, max_tokens=400, system=REWRITE_SYSTEM,
                                               messages=[{"role": "user", "content": f"<question>{q}</question>"}])
                    return next(b.text for b in r.content if b.type == "text").strip()
                except Exception:  # noqa: BLE001
                    continue
            return ""
        with ThreadPoolExecutor(8) as pool:
            for q, rw in zip(todo, pool.map(one, todo)):
                cache[key(q)] = rw
        cfile.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        print(f"  질문 풀어 쓰기: 새로 {len(todo)}개 (빈 결과 {sum(not cache[key(q)] for q in todo)}개)", flush=True)
    return [cache[key(q)] for q in qs]


# ---------------- 2-2b. 가상 답 문단 만들기 (s21, HyDE) ----------------
HYDE_SYSTEM = """당신은 치아보험 약관을 잘 아는 사람입니다.
고객의 질문 <question>에 답하는 내용이 약관에 있다면 어떻게 쓰여 있을지, 약관 조항 문체로 가상의 문단을 쓰세요.
- 약관에서 실제로 쓰는 용어(보험계약대출, 납입최고, 계약의 부활, 보장개시일, 감액지급, 해약환급금 등)를 씁니다.
- 질문에 특약 이름이나 단서(크라운, 임플란트 등)가 있으면 그대로 씁니다. 없으면 특약 이름을 지어내지 않습니다.
- 정확한 숫자를 모르면 그럴듯하게 써도 됩니다 (검색용 문단이라 정확할 필요는 없음).
- 150~250자 한 문단. 문단만 출력합니다."""


def hyde_passages(qs: list[str]) -> list[str]:
    """질문마다 '약관에 있을 법한 답 문단'을 만든다. cache/hyde.json에 저장·재사용"""
    import hashlib
    import os
    from concurrent.futures import ThreadPoolExecutor
    cfile = CACHE / "hyde.json"
    cache = json.loads(cfile.read_text(encoding="utf-8")) if cfile.exists() else {}
    key = lambda q: hashlib.sha1((REWRITE_MODEL + "|hyde|" + q).encode("utf-8")).hexdigest()[:20]  # noqa: E731
    todo = sorted({q for q in qs if key(q) not in cache})
    if todo:
        import anthropic
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
        load_dotenv(ROOT.parent.parent / ".env")
        client = anthropic.Anthropic(api_key=os.getenv("CLAUDE_API_KEY") or os.getenv("ANTHROPIC_API_KEY"))

        def one(q):
            for _ in range(3):
                try:
                    r = client.messages.create(model=REWRITE_MODEL, max_tokens=600, system=HYDE_SYSTEM,
                                               messages=[{"role": "user", "content": f"<question>{q}</question>"}])
                    return next(b.text for b in r.content if b.type == "text").strip()
                except Exception:  # noqa: BLE001
                    continue
            return ""
        with ThreadPoolExecutor(8) as pool:
            for q, h in zip(todo, pool.map(one, todo)):
                cache[key(q)] = h
        cfile.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        print(f"  가상 답 문단 만들기: 새로 {len(todo)}개 (빈 결과 {sum(not cache[key(q)] for q in todo)}개)", flush=True)
    return [cache[key(q)] for q in qs]


# ---------------- 2-3. Haiku로 최종 1위 고르기 (s11) ----------------
PICK_SYSTEM = """당신은 보험 약관 검색 결과를 검토하는 사람입니다.
<question>은 고객 질문이고, <passage n="번호">들은 검색된 약관 조각입니다 (앞의 [ ]는 그 조각이 속한 특약·구역 이름).
질문에 '직접 답하는 내용'이 들어 있는 조각 하나의 번호를 고르세요.
- 주제만 비슷하고 답이 없는 조각(예시 그림 설명, 목록 제목, 다른 경우를 다루는 조항)보다, 질문이 묻는 조건·숫자·기간·절차가 실제로 적힌 조각을 고릅니다.
- 질문이 특정 특약(예: 크라운, 임플란트, 표준하체)을 가리키면 그 특약의 조각을 우선합니다. 질문에 특약 단서가 없으면 특약 이름은 따지지 않습니다.
- 조각에 적힌 내용만으로 판단하고, 약관 바깥 지식으로 답을 추측하지 않습니다.
- 확실히 답하는 조각이 없으면 가장 가까운 조각을 고릅니다."""
PICK_SCHEMA = {"type": "object", "properties": {"best": {"type": "integer"}}, "required": ["best"],
               "additionalProperties": False}


FRONT_MATTER = {"약관 가이드북", "약관 요약서", "주요보험용어 해설", "가입부터 지급까지 쉽게 찾기!"}
PREFER_BODY_RULE = ("\n- 같은 내용이 '약관 본문' 조각과 '안내 자료(가이드북·요약서·용어해설)'나 '예시 그림 설명' 조각에 함께 있으면, "
                    "'약관 본문' 조각을 고릅니다.")


def kind_label(r: dict) -> str:
    """Haiku에게만 보여주는 라벨: 어느 계약의 어떤 종류의 글인지 (약관 본문 / 안내 자료 / 예시 그림 설명)"""
    sec = sections().get(r["page"], "")
    if sec in FRONT_MATTER:
        kind = f"안내 자료: {sec}"
    elif "Start of picture text" in r["text"] or "지급예시" in r["text"][:80]:
        kind = "예시 그림 설명"
    else:
        kind = "약관 본문"
    return f"[{r['contract']} › {kind}] "


PICK_SYSTEM_V2 = """당신은 보험 약관 검색 결과를 검토하는 사람입니다.
<question>은 고객 질문이고, <passage n="번호">들은 검색된 약관 조각입니다 (앞의 [ ]는 그 조각이 속한 특약·구역 이름).

먼저 조각마다 '이 조각만 보고 질문에 답할 수 있는가'를 판단해 checks에 적으세요.
- yes: 질문이 묻는 숫자·기간·조건·절차가 이 조각에 실제로 적혀 있다.
- partial: 관련 내용은 있지만 핵심이 빠졌거나, 문장·표가 중간에 잘려 답이 끝까지 나오지 않는다.
- no: 답이 없다. 질문이 특정 특약을 가리키는데 [ ]의 특약이 다른 경우도 no.
그다음 best에 가장 좋은 조각 번호를 고르세요: yes 중에서 질문에 가장 직접적인 것. yes가 없으면 partial 중에서.
조각에 적힌 내용만으로 판단하고, 약관 바깥 지식으로 답을 추측하지 않습니다."""
PICK_SCHEMA_V2 = {"type": "object",
                  "properties": {"checks": {"type": "array", "items": {"type": "object", "properties": {
                      "n": {"type": "integer"}, "answer": {"type": "string", "enum": ["yes", "partial", "no"]}},
                      "required": ["n", "answer"], "additionalProperties": False}},
                      "best": {"type": "integer"}},
                  "required": ["checks", "best"], "additionalProperties": False}


def llm_pick_best(items: list[tuple[str, list[str]]], prefer_body: bool = False, version: str = "v1") -> list[int]:
    """(질문, 후보 조각 글 목록)마다 Haiku가 '직접 답하는' 조각 번호(0부터)를 고른다. cache/llm_pick.json에 저장해 재사용.
    prefer_body=True면 '본문 조항 우선' 규칙을 추가 (s12).
    version="v2"면 조각마다 yes/partial/no를 먼저 판단한 뒤 고르게 함 (s16b).
    version="v2r"은 v2와 같은 질문이지만 조각별 판단(checks)까지 저장해 {"best", "checks"}로 돌려줌 (s18)."""
    v2like = version in ("v2", "v2r")
    system = (PICK_SYSTEM_V2 if v2like else PICK_SYSTEM) + (PREFER_BODY_RULE if prefer_body else "")
    schema = PICK_SCHEMA_V2 if v2like else PICK_SCHEMA
    import hashlib
    import os
    from concurrent.futures import ThreadPoolExecutor
    cfile = CACHE / "llm_pick.json"
    cache = json.loads(cfile.read_text(encoding="utf-8")) if cfile.exists() else {}
    keyf = lambda q, ps: hashlib.sha1((REWRITE_MODEL + ("|body" if prefer_body else "") + ("" if version == "v1" else "|" + version) + "|" + q + "\n" + "\n<>\n".join(ps)).encode("utf-8")).hexdigest()[:20]  # noqa: E731
    keys = [keyf(q, ps) for q, ps in items]
    todo = [(k, q, ps) for k, (q, ps) in zip(keys, items) if k not in cache]
    if todo:
        import anthropic
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
        load_dotenv(ROOT.parent.parent / ".env")
        client = anthropic.Anthropic(api_key=os.getenv("CLAUDE_API_KEY") or os.getenv("ANTHROPIC_API_KEY"))

        def one(arg):
            _, q, ps = arg
            msg = f"<question>{q}</question>\n" + "\n".join(f'<passage n="{i + 1}">\n{p}\n</passage>' for i, p in enumerate(ps))
            for _ in range(3):
                try:
                    r = client.messages.create(model=REWRITE_MODEL, max_tokens=200 if version == "v1" else 1500, system=system,
                                               output_config={"format": {"type": "json_schema", "schema": schema}},
                                               messages=[{"role": "user", "content": msg}])
                    out = json.loads(next(x.text for x in r.content if x.type == "text"))
                    b = out["best"] - 1
                    b = b if 0 <= b < len(ps) else 0
                    if version == "v2r":
                        checks = {str(c_["n"] - 1): c_["answer"] for c_ in out.get("checks", []) if 1 <= c_["n"] <= len(ps)}
                        return {"best": b, "checks": checks}
                    return b
                except Exception:  # noqa: BLE001
                    continue
            return {"best": 0, "checks": {}} if version == "v2r" else 0  # 실패하면 순서를 바꾸지 않음
        with ThreadPoolExecutor(8) as pool:
            for (k, _, _), b in zip(todo, pool.map(one, todo)):
                cache[k] = b
        cfile.write_text(json.dumps(cache), encoding="utf-8")
        bestof = lambda v: v["best"] if isinstance(v, dict) else v  # noqa: E731
        print(f"  Haiku 1위 고르기: 새로 {len(todo)}개 (1위를 바꾼 것 {sum(bestof(cache[k]) != 0 for k, _, _ in todo)}개)", flush=True)
    return [cache[k] for k in keys]


# ---------------- 3. 검색기 ----------------
@lru_cache(maxsize=4)
def embedder(name: str):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(name, device="cpu")


def _qp(name: str):
    """e5 계열은 'query: ' / 'passage: ' 접두어 규칙이 있음"""
    return ("query: ", "passage: ") if "e5" in name else ("", "")


@lru_cache(maxsize=1)
def kiwi():
    from kiwipiepy import Kiwi
    return Kiwi()


KEEP = ("NN", "NR", "NP", "SN", "SL", "SH", "VV", "VA", "XR", "MAG")


ARTNO_RE = re.compile(r"제\s*(\d+)\s*(조|관|항|호)(?:\s*의\s*(\d+))?")


def toks(s: str) -> list[str]:
    """BM25용 단어 목록: Kiwi 형태소(조사 등 제거) + 조항 번호를 한 단어로('제11조', '제2관', '제1조의2')"""
    out = [t.form for t in kiwi().tokenize(s) if t.tag.startswith(KEEP)]
    for m in ARTNO_RE.finditer(s):
        out.append(f"제{m.group(1)}{m.group(2)}" + (f"의{m.group(3)}" if m.group(3) else ""))
    return out


class Pipeline:
    def __init__(self, cfg: dict, run_dir: Path):
        self.cfg = {**DEFAULT, **cfg}
        self.dir = Path(run_dir)
        self.rows = make_chunks(self.cfg)
        (self.dir / "chunks.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in self.rows), encoding="utf-8")
        texts = [index_text(r, self.cfg) for r in self.rows]
        c = self.cfg
        if c["retriever"] in ("vector", "hybrid"):
            # 같은 모델 + 같은 색인 글이면 다시 계산하지 않도록 cache/에 공유 저장 (모델 이름 + 글 내용의 해시로 구분)
            import hashlib
            key = hashlib.sha1((c["embed_model"] + "|" + "\n".join(texts)).encode("utf-8")).hexdigest()[:16]
            f = CACHE / f"emb_{c['embed_model'].replace('/', '_')}_{key}.npy"
            if f.exists():
                self.emb = np.load(f)
            else:
                _, pp = _qp(c["embed_model"])
                self.emb = embedder(c["embed_model"]).encode(
                    [pp + t for t in texts], normalize_embeddings=True, batch_size=EMBED_BATCH, show_progress_bar=True)
                np.save(f, self.emb)
        if c["retriever"] in ("bm25", "hybrid"):
            from rank_bm25 import BM25Okapi
            self.bm25 = BM25Okapi([toks(t) for t in texts])

    def _vector(self, qs, n):
        qp, _ = _qp(self.cfg["embed_model"])
        qe = embedder(self.cfg["embed_model"]).encode([qp + q for q in qs], normalize_embeddings=True, batch_size=EMBED_BATCH)
        sims = qe @ self.emb.T
        return [list(np.argsort(-s)[:n]) for s in sims]

    def _bm25(self, qs, n):
        return [list(np.argsort(-self.bm25.get_scores(toks(q)))[:n]) for q in qs]

    def candidates(self, qs, n):
        r = self.cfg["retriever"]
        if r == "vector":
            return self._vector(qs, n)
        if r == "bm25":
            return self._bm25(qs, n)
        out = []
        for v, b in zip(self._vector(qs, 50), self._bm25(qs, 50)):  # RRF: 1/(60+순위) 더하기
            sc = {}
            for lst, w in ((v, 1.0), (b, self.cfg["bm25_weight"])):
                for rank, i in enumerate(lst):
                    sc[i] = sc.get(i, 0) + w / (60 + rank + 1)
            out.append(sorted(sc, key=lambda i: -sc[i])[:n])
        return out

    def search_all(self, questions: list[dict]) -> list[dict]:
        c = self.cfg
        qs = [q["question"] for q in questions]
        n = max(TOP_K, c["rerank_n"] if c["rerank"] else TOP_K, c["llm_pick"] or 0)  # 리랭커 없이 Haiku가 고를 때도 고를 개수만큼 가져옴
        if c["rider_boost"]:
            n = max(n, 30)
        if c["rewrite"] == "fuse":  # (s15a) 원래 질문과 풀어 쓴 문장을 '따로' 검색해서 순위로 합침 (RRF)
            rws = rewrite_queries(qs)
            a_lists = self.candidates(qs, 50)
            b_lists = self.candidates([rw or q for q, rw in zip(qs, rws)], 50)
            cands = []
            for a_l, b_l in zip(a_lists, b_lists):
                sc = {}
                for lst_ in (a_l, b_l):
                    for rank, i in enumerate(lst_):
                        sc[i] = sc.get(i, 0) + 1 / (60 + rank + 1)
                cands.append(sorted(sc, key=lambda i: -sc[i])[:n])
        elif c["rewrite"]:  # 1차 후보 찾기에만: 원래 질문 + 약관 말투로 풀어 쓴 문장 (리랭커는 원래 질문으로)
            ext = [q + " " + rw for q, rw in zip(qs, rewrite_queries(qs))]
            if c["hyde"]:  # (s21) 가상 답 문단까지 덧붙여 1차 검색 — 질문과 약관의 말이 너무 다를 때 다리 역할
                ext = [e + " " + h for e, h in zip(ext, hyde_passages(qs))]
            cands = self.candidates(ext, n)
        else:
            cands = self.candidates(qs, n)
        if c["rider_boost"]:
            new = []
            for q, lst in zip(qs, cands):
                rider = rider_in_question(q)
                if rider:  # 순서는 유지하되 해당 특약 조각을 앞으로
                    lst = [i for i in lst if self.rows[i]["contract"].startswith(rider)] + \
                          [i for i in lst if not self.rows[i]["contract"].startswith(rider)]
                new.append(lst)
            cands = new
        if c["rerank"]:
            # 메모리 절약: 1차 검색이 끝났으니 임베딩 모델을 내리고 리랭커를 올린다
            import gc
            embedder.cache_clear()
            gc.collect()
            # 같은 (질문, 조각) 쌍의 리랭커 점수는 항상 같으므로 cache/에 저장해 두고 다시 쓴다
            import hashlib
            cfile = CACHE / f"rerank_{c['rerank'].replace('/', '_')}.json"
            cache = json.loads(cfile.read_text(encoding="utf-8")) if cfile.exists() else {}
            ce, new, n_new = None, [], 0
            for n_done, (q, lst) in enumerate(zip(qs, cands), 1):
                lst = lst[:c["rerank_n"]]
                # 리랭커도 검색용 글(조각 앞 [특약명] 라벨 포함)을 읽게 해서 특약 구분을 돕는다
                pairs = [(q, index_text(self.rows[i], c)) for i in lst]
                keys = [hashlib.sha1((a + "\n" + b).encode("utf-8")).hexdigest()[:20] for a, b in pairs]
                todo = [k for k, key in enumerate(keys) if key not in cache]
                if todo:
                    ce = ce or _cross(c["rerank"])
                    got = ce.predict([pairs[k] for k in todo], batch_size=EMBED_BATCH)
                    for k, v in zip(todo, got):
                        cache[keys[k]] = float(v)
                    n_new += len(todo)
                sc = [cache[key] for key in keys]
                order = [lst[j] for j in np.argsort(-np.asarray(sc))]
                if c["rerank_fuse"]:  # (s15b) 리랭커 순위와 1차 검색 순위를 함께 반영: 1/(k+리랭커순위) + 1/(k+1차순위)
                    k_ = c["rerank_fuse"]
                    pos1 = {i: r for r, i in enumerate(lst)}
                    pos2 = {i: r for r, i in enumerate(order)}
                    w_ = c["rerank_fuse_w"]  # 1차 검색 순위의 비중 (리랭커는 1.0)
                    order = sorted(lst, key=lambda i: -(1 / (k_ + pos2[i] + 1) + w_ / (k_ + pos1[i] + 1)))
                new.append(order)
                if n_done % 10 == 0 or n_done == len(qs):
                    print(f"  리랭킹 {n_done}/{len(qs)} (새로 계산한 쌍 {n_new})", flush=True)
                    if n_new:
                        cfile.write_text(json.dumps(cache), encoding="utf-8")
            cands = new
        if c["llm_pick_vote"]:  # 후보 수를 달리해 여러 번 물어 모두 같은 조각을 고를 때만 1위로 (다르면 리랭커 순서 유지) (s14)
            votes = []
            for N in c["llm_pick_vote"]:
                b = llm_pick_best([(q, [index_text(self.rows[i], c) for i in lst[:N]]) for q, lst in zip(qs, cands)])
                votes.append([lst[k] for lst, k in zip(cands, b)])
            new = []
            for k, lst in enumerate(cands):
                chosen = {v[k] for v in votes}
                new.append([votes[0][k]] + [i for i in lst if i != votes[0][k]] if len(chosen) == 1 else lst)
            cands = new
        elif c["llm_pick"]:  # Haiku가 상위 N개 중 '직접 답하는' 조각을 골라 1위로 (나머지 순서는 그대로)
            N = c["llm_pick"]
            label = (lambda r: kind_label(r) + r["text"]) if c["pick_kind"] else (lambda r: index_text(r, c))
            pools = []
            for q, lst in zip(qs, cands):
                pool = lst[:N]
                rider = rider_in_question(q) if c["pick_rider"] else None
                if rider:  # (s16a) 질문이 특약을 가리키면 그 특약의 조각만 1위 후보로
                    same = [i for i in lst if self.rows[i]["contract"].startswith(rider)][:N]
                    pool = same or pool
                pools.append(pool)
            picks = llm_pick_best([(q, [label(self.rows[i]) for i in pool]) for q, pool in zip(qs, pools)],
                                  prefer_body=c["pick_kind"], version=c["pick_prompt"])
            new = []
            for lst, pool, pk in zip(cands, pools, picks):
                b = pk["best"] if isinstance(pk, dict) else pk
                if c["pick_order"] and isinstance(pk, dict):  # (s18) 1위 다음은 Haiku 판단 순서: yes → partial → no (같은 판단 안에서는 원래 순서)
                    rank_of = {"yes": 0, "partial": 1, "no": 2}
                    rest = [k for k in range(len(pool)) if k != b]
                    rest.sort(key=lambda k: (rank_of.get(pk["checks"].get(str(k), "partial"), 1), k))
                    head = [pool[b]] + [pool[k] for k in rest]
                    new.append(head + [i for i in lst if i not in head])
                else:
                    new.append([pool[b]] + [i for i in lst if i != pool[b]])
            cands = new
        if c["dedup"]:  # Top-5에 같은 내용이 두 번 들어가지 않게: 앞 순위와 70% 이상 겹치면 건너뛰고 다음 후보로
            new = []
            for lst in cands:
                keep = []
                for i in lst:
                    dup = any(overlap(self.rows[i]["text"], self.rows[j]["text"]) >= 0.7
                              and (c["dedup"] == "all" or self.rows[i]["contract"] == self.rows[j]["contract"])
                              for j in keep)
                    if not dup:
                        keep.append(i)
                    if len(keep) == TOP_K:
                        break
                new.append(keep + [i for i in lst if i not in keep][:TOP_K - len(keep)])
            cands = new
        return [{"id": q["id"], "question": q["question"],
                 "hits": [{"chunk_id": int(i), "page": self.rows[i]["page"], "pages": self.rows[i]["pages"],
                           "contract": self.rows[i]["contract"],
                           "text": clean_out(self.rows[i]["text"]) if c["clean_out"] else self.rows[i]["text"]} for i in lst[:TOP_K]]}
                for q, lst in zip(questions, cands)]


@lru_cache(maxsize=2)
def _cross(name: str):
    from sentence_transformers import CrossEncoder
    return CrossEncoder(name, device="cpu", max_length=512)


# ---------------- 4. 제출 파일 + 형식 검사 ----------------
HTML_TAG_RE = re.compile(r"</?[A-Za-z][A-Za-z0-9]*\s*/?>")


def clean_out(text: str) -> str:
    """(s22) 공식 채점기는 공백·문장부호만 지우므로, PDF 변환에서 생긴 <u></u>·백틱·�가 글자 사이에 끼면 bigram이 깨진다 → 제출 글에서 제거"""
    t = HTML_TAG_RE.sub("", text).replace("`", "").replace("�", " ")
    return re.sub(r"[ 	]{2,}", " ", t)


def make_submission(pipe: Pipeline) -> Path:
    tmpl = json.loads(TEMPLATE.read_text(encoding="utf-8"))["results"]
    res = pipe.search_all(tmpl)
    sub = {"results": [{"id": r["id"], "question": r["question"], "contexts": [h["text"] for h in r["hits"]]}
                       for r in res]}
    out = pipe.dir / "submission.json"
    out.write_text(json.dumps(sub, ensure_ascii=False, indent=1), encoding="utf-8")
    (pipe.dir / "retrieval.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    errs = validate(out)
    print(f"submission.json {out.stat().st_size / 1024 / 1024:.2f}MB — 형식 검사: {'통과' if not errs else errs[:5]}")
    return out


def validate(path: Path) -> list[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    tmpl = {t["id"]: t["question"] for t in json.loads(TEMPLATE.read_text(encoding="utf-8"))["results"]}
    items, errs = data["results"], []
    ids = [x["id"] for x in items]
    if len(ids) != len(set(ids)) or set(ids) != set(tmpl):
        errs.append("id 누락/중복")
    for x in items:
        c = x["contexts"]
        if len(c) != TOP_K:
            errs.append(f"{x['id']}: contexts {len(c)}개")
        for s in c:
            if not s.strip() or len(s) > MAX_CHARS:
                errs.append(f"{x['id']}: 빈 문자열 또는 {len(s)}자")
        if x["question"] != tmpl.get(x["id"]):
            errs.append(f"{x['id']}: question 불일치")
    if path.stat().st_size > MAX_BYTES:
        errs.append("3MB 초과")
    return errs
