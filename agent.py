import csv
import datetime
import json
import os
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

GROQ_API_KEY = os.environ["GROQ_API_KEY"]
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
MODELS = ["qwen/qwen3.8-27b", "openai/gpt-oss-120b"]

DATA_DIR = Path("data")
REPORT_DIR = Path("reports")
ANKI_DIR = Path("anki")
SEEN_FILE = DATA_DIR / "seen_ids.json"
HEADERS = {"User-Agent": "MorningAgent/1.0 (mailto:morning-agent@example.com)"}


def clean_html(text: str) -> str:
    return " ".join(re.sub(r"<[^>]+>", " ", text or "").split())


def fetch_crossref(max_results: int = 12) -> list[dict]:
    params = urllib.parse.urlencode({
        "query": "3D tolerance analysis OR Jacobian torsor OR surface defect detection OR spraying robot",
        "filter": "has-abstract:true,from-pub-date:2025-01-01",
        "sort": "published",
        "order": "desc",
        "rows": max_results,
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
        papers.append({
            "id": f"https://doi.org/{doi}",
            "title": clean_html(titles[0]),
            "summary": abstract,
            "published": pub,
        })
    return papers


def fetch_openalex(max_results: int = 12) -> list[dict]:
    params = urllib.parse.urlencode({
        "search": "tolerance analysis OR surface defect detection OR spraying robot",
        "filter": "has_abstract:true",
        "sort": "publication_date:desc",
        "per-page": max_results,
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
        papers.append({
            "id": w.get("doi") or w.get("id", ""),
            "title": clean_html(w["title"]),
            "summary": abstract,
            "published": w.get("publication_date", ""),
        })
    return papers


def fetch_arxiv_rss(max_results: int = 12) -> list[dict]:
    req = urllib.request.Request("https://rss.arxiv.org/rss/cs.RO+cs.CV", headers=HEADERS)
    with urllib.request.urlopen(req, timeout=30) as resp:
        root = ET.fromstring(resp.read())

    papers = []
    for item in root.findall("./channel/item")[:max_results]:
        link = (item.findtext("link") or "").strip()
        title = clean_html(item.findtext("title") or "")
        desc = clean_html(item.findtext("description") or "")[:420]
        if link and title and desc:
            papers.append({"id": link, "title": title, "summary": desc, "published": "recent"})
    return papers


def fetch_papers() -> list[dict]:
    for name, fn in [("Crossref", fetch_crossref), ("OpenAlex", fetch_openalex), ("arXiv RSS", fetch_arxiv_rss)]:
        try:
            papers = fn(12)
            if papers:
                print(f"已从 {name} 成功抓取 {len(papers)} 篇论文")
                return papers
        except Exception as e:
            print(f"{name} 抓取失败，自动切换下一个数据源: {e}")
    raise RuntimeError("所有论文数据源均暂时不可用。")


def call_groq(prompt: str) -> dict:
    system_msg = (
        "你是机械工程与工业视觉领域的科研与英语学习助手。"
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


def main():
    DATA_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    ANKI_DIR.mkdir(exist_ok=True)

    seen_ids = set(json.loads(SEEN_FILE.read_text("utf-8"))) if SEEN_FILE.exists() else set()
    papers = [p for p in fetch_papers() if p["id"] not in seen_ids][:8]

    if not papers:
        print("今天没有新的未读论文，跳过本次 API 调用以节省额度。")
        return

    papers_text = "\n\n".join(
        f"[{i+1}] 标题: {p['title']}\n日期: {p['published']}\n链接: {p['id']}\n摘要: {p['summary']}"
        for i, p in enumerate(papers)
    )

    prompt = f"""请阅读以下英文论文摘要，完成两件事并严格按 JSON 格式返回：
1. 从中挑选最值得读的 3 篇（优先三维公差分析、工业视觉缺陷检测、机器人控制），用中文总结核心痛点、方法与可借鉴点，适合导入 Logseq（使用 [[双链]] 标签）。
2. 从上述英文摘要中提炼 6 个适合四六级/科研阅读的高频实用英文句子，做成 Anki 完形填空卡片（把关键词写成 {{{{c1::word}}}} 格式）。

严格返回如下 JSON 结构：
{{
  "logseq_markdown": "完整的中文 Markdown 简报内容",
  "anki_cards": [
    {{"front": "包含 {{{{c1::keyword}}}} 的完整英文原句", "back": "中文翻译 + 关键词释义"}}
  ]
}}

论文列表：
{papers_text}
"""

    result = call_groq(prompt)
    today = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=8)).strftime("%Y-%m-%d")

    report_path = REPORT_DIR / f"{today}.md"
    header = f"# {today} 科研与英语晨报 #科研晨报\n\n"
    report_path.write_text(header + result.get("logseq_markdown", ""), encoding="utf-8")

    anki_path = ANKI_DIR / f"{today}_anki.csv"
    with anki_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Front", "Back"])
        for card in result.get("anki_cards", []):
            writer.writerow([card.get("front", ""), card.get("back", "")])

    seen_ids.update(p["id"] for p in papers)
    SEEN_FILE.write_text(json.dumps(sorted(seen_ids), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"完成！已生成 {report_path} 和 {anki_path}")


if __name__ == "__main__":
    main()
