import csv
import datetime
import json
import os
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

GROQ_API_KEY = os.environ["GROQ_API_KEY"].strip()
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
MODELS = ["qwen/qwen3.8-27b", "openai/gpt-oss-120b"]

DATA_DIR = Path("data")
REPORT_DIR = Path("reports")
ANKI_DIR = Path("anki")
SEEN_FILE = DATA_DIR / "seen_ids.json"
HEADERS = {"User-Agent": "MorningAgent/1.0 (mailto:morning-agent@example.com)"}

# 轨道 A：你的核心课题关键词（不依赖 CAD、公差图、统一雅可比小旋量）
CORE_QUERY_CROSSREF = (
    '"Jacobian-torsor" OR "Jacobian torsor" OR "tolerance graph" '
    'OR "small displacement torsor" OR "without CAD" "tolerance analysis"'
)
CORE_QUERY_OPENALEX = (
    '"Jacobian-torsor" OR "tolerance graph" OR "small displacement torsor" '
    'OR "unified Jacobian" tolerance'
)
CORE_KEYWORDS = (
    "jacobian",
    "torsor",
    "tolerance graph",
    "tolerance network",
    "without cad",
    "cad-free",
    "cad-less",
    "non-cad",
)

# 轨道 B：广义三维公差前沿关键词
BROAD_QUERY_CROSSREF = (
    '"3D tolerance analysis" OR "assembly tolerance" OR "skin model shapes" '
    'OR "tolerance stack-up" OR "statistical tolerance analysis"'
)
BROAD_QUERY_OPENALEX = (
    '"3D tolerance analysis" OR "assembly tolerance" OR "skin model shapes" OR "GD&T"'
)
BROAD_KEYWORDS = (
    "tolerance",
    "skin model",
    "gd&t",
    "stack-up",
    "stackup",
    "geometric dimensioning",
    "assembly deviation",
)


def clean_html(text: str) -> str:
    return " ".join(re.sub(r"<[^>]+>", " ", text or "").split())


def match_keywords(paper: dict, keywords: tuple[str, ...]) -> bool:
    blob = f"{paper.get('title', '')} {paper.get('summary', '')}".lower()
    return any(kw in blob for kw in keywords)


def fetch_crossref(query: str, keywords: tuple[str, ...], from_date: str, sort: str, rows: int = 20) -> list[dict]:
    params = urllib.parse.urlencode({
        "query": query,
        "filter": f"has-abstract:true,from-pub-date:{from_date}",
        "sort": sort,
        "order": "desc",
        "rows": rows,
    })
    req = urllib.request.Request(f"https://api.crossref.org/works?{params}", headers=HEADERS)
    with urllib.request.urlopen(req, timeout=30) as resp:
        items = json.loads(resp.read().decode("utf-8"))["message"]["items"]

    papers = []
    for it in items:
        doi = it.get("DOI", "")
        titles = it.get("title") or []
        abstract = clean_html(it.get("abstract", ""))[:420]
        if not doi or not titles or not abstract:
            continue
        dp = (it.get("published") or it.get("created") or {}).get("date-parts", [[2026]])[0]
        pub = "-".join(f"{x:02d}" for x in dp[:3])
        p = {
            "id": f"https://doi.org/{doi}",
            "title": clean_html(titles[0]),
            "summary": abstract,
            "published": pub,
        }
        if match_keywords(p, keywords):
            papers.append(p)
    return papers


def fetch_openalex(query: str, keywords: tuple[str, ...], from_date: str, sort: str, per_page: int = 20) -> list[dict]:
    params = urllib.parse.urlencode({
        "search": query,
        "filter": f"has_abstract:true,from_publication_date:{from_date}",
        "sort": sort,
        "per-page": per_page,
    })
    req = urllib.request.Request(f"https://api.openalex.org/works?{params}", headers=HEADERS)
    with urllib.request.urlopen(req, timeout=30) as resp:
        results = json.loads(resp.read().decode("utf-8")).get("results", [])

    papers = []
    for w in results:
        inv = w.get("abstract_inverted_index") or {}
        words = sorted((pos, word) for word, positions in inv.items() for pos in positions)
        abstract = " ".join(word for _, word in words)[:420]
        if not w.get("title") or not abstract:
            continue
        p = {
            "id": w.get("doi") or w.get("id", ""),
            "title": clean_html(w["title"]),
            "summary": abstract,
            "published": w.get("publication_date", ""),
        }
        if match_keywords(p, keywords):
            papers.append(p)
    return papers


def fetch_track(track_name: str, cr_q: str, oa_q: str, keywords: tuple[str, ...], from_date: str, cr_sort: str, oa_sort: str) -> list[dict]:
    for source, fn in [
        ("Crossref", lambda: fetch_crossref(cr_q, keywords, from_date, cr_sort, 20)),
        ("OpenAlex", lambda: fetch_openalex(oa_q, keywords, from_date, oa_sort, 20)),
    ]:
        try:
            res = fn()
            if res:
                print(f"[{track_name}] 从 {source} 成功抓取 {len(res)} 篇")
                return res
        except Exception as e:
            print(f"[{track_name}] {source} 抓取失败，尝试下一个源: {e}")
    return []


def call_groq(prompt: str) -> dict:
    system_msg = (
        "你是专注机械工程三维公差分析方向的科研与英语学习助手。"
        "请严格只输出一个合法的 JSON 对象，不要包含额外解释。"
    )
    for model in MODELS:
        payload = json.dumps({
            "model": model,
            "messages": [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": 2800,
        }).encode("utf-8")

        for attempt in range(3):
            req = urllib.request.Request(
                GROQ_URL,
                data=payload,
                headers={
                    "Authorization": f"Bearer {GROQ_API_KEY}",
                    "Content-Type": "application/json",
                    "User-Agent": "Mozilla/5.0",
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                text = data["choices"][0]["message"]["content"]
                text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
                match = re.search(r"\{.*\}", text, flags=re.S)
                if match:
                    return json.loads(match.group(0))
            except Exception as e:
                print(f"[{model}] 第 {attempt + 1} 次尝试失败: {e}")
                time.sleep(5 * (attempt + 1))
    raise RuntimeError("所有模型调用均失败，请检查 GROQ_API_KEY 或网络状态。")


def format_pool(papers: list[dict], prefix: str) -> str:
    if not papers:
        return "（本池暂无新增未读文献）"
    return "\n\n".join(
        f"[{prefix}{i+1}] 标题: {p['title']}\n日期: {p['published']}\n链接: {p['id']}\n摘要: {p['summary']}"
        for i, p in enumerate(papers)
    )


def main():
    DATA_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    ANKI_DIR.mkdir(exist_ok=True)

    seen_ids = set(json.loads(SEEN_FILE.read_text("utf-8"))) if SEEN_FILE.exists() else set()

    # 轨道 A：核心课题必选池（放宽到 2020 年至今、按相关性排序，保证每天必有未读的核心课题文献）
    core_raw = fetch_track(
        "核心课题轨",
        CORE_QUERY_CROSSREF,
        CORE_QUERY_OPENALEX,
        CORE_KEYWORDS,
        from_date="2020-01-01",
        cr_sort="relevance",
        oa_sort="relevance_score:desc",
    )
    core_papers = [p for p in core_raw if p["id"] not in seen_ids][:4]
    core_ids = {p["id"] for p in core_papers}

    # 轨道 B：广义公差前沿拓展池（2024 年至今、按最新发表排序）
    broad_raw = fetch_track(
        "公差前沿轨",
        BROAD_QUERY_CROSSREF,
        BROAD_QUERY_OPENALEX,
        BROAD_KEYWORDS,
        from_date="2024-01-01",
        cr_sort="published",
        oa_sort="publication_date:desc",
    )
    broad_papers = [p for p in broad_raw if p["id"] not in seen_ids and p["id"] not in core_ids][:5]

    selected_pool = core_papers + broad_papers
    if not selected_pool:
        print("今天两个池子都没有新的未读公差论文，跳过本次 API 调用以节省额度。")
        return

    prompt = f"""你是专注机械工程【三维公差分析】方向的科研与英语助手。我的核心研究课题是：【不依赖 CAD 模型的三维公差分析、公差图法（Tolerance Graph）、统一雅可比小旋量模型（Jacobian-Torsor）】。

请阅读下方两个池子的英文论文摘要，严格按以下规则完成两件事并返回 JSON：
1. 生成适合导入 Logseq（使用 [[双链]] 标签）的中文科研晨报，共精选 3 篇论文：
   - **第 1 篇（⭐ 核心课题必读）**：必须从【核心课题必选池】中挑选最契合我课题的 1 篇，深度拆解：
     * 论文标题与链接
     * 研究痛点与装配/几何场景
     * 核心建模方法（重点讲清是否摆脱 CAD 模型、公差图/有向图怎么建、雅可比矩阵或小旋量模型怎么推导/改进）
     * 可直接复用到我课题中的启发
   - **第 2–3 篇（公差前沿拓展）**：从【广义公差拓展池】中挑选最值得读的 2 篇（如池中不足则按实际篇数选），概括痛点、方法和亮点。
2. 从上述精选的 3 篇英文摘要中，提炼 6 个适合四六级及机械英文论文写作的高频实用句型，做成 Anki 完形填空卡片（把关键词写成 {{{{c1::word}}}} 格式）。

严格返回如下 JSON 结构：
{{
  "logseq_markdown": "完整的中文 Markdown 简报内容",
  "anki_cards": [
    {{"front": "包含 {{{{c1::keyword}}}} 的完整英文原句", "back": "中文翻译 + 关键词释义"}}
  ]
}}

=== 【核心课题必选池】（必须至少选 1 篇）===
{format_pool(core_papers, "C")}

=== 【广义公差拓展池】（选 2 篇）===
{format_pool(broad_papers, "B")}
"""

    result = call_groq(prompt)
    today = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=8)).strftime("%Y-%m-%d")

    report_path = REPORT_DIR / f"{today}.md"
    header = f"# {today} 三维公差科研与英语晨报 #公差分析 #雅可比小旋量 #科研晨报\n\n"
    report_path.write_text(header + result.get("logseq_markdown", ""), encoding="utf-8")

    anki_path = ANKI_DIR / f"{today}_anki.csv"
    with anki_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Front", "Back"])
        for card in result.get("anki_cards", []):
            writer.writerow([card.get("front", ""), card.get("back", "")])

    seen_ids.update(p["id"] for p in selected_pool)
    SEEN_FILE.write_text(json.dumps(sorted(seen_ids), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"完成！核心池 {len(core_papers)} 篇 + 拓展池 {len(broad_papers)} 篇，已生成 {report_path} 和 {anki_path}")


if __name__ == "__main__":
    main()
