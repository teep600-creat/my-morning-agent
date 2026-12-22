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
# 优先用中文科研总结表现稳的 Qwen，失败时自动回退到 GPT-OSS-120B
MODELS = ["qwen/qwen3.8-27b", "openai/gpt-oss-120b"]

# 结合你的科研方向：三维公差分析、工业视觉缺陷检测、喷涂机器人
ARXIV_QUERY = (
    'all:"tolerance analysis" OR all:"surface defect detection" '
    'OR all:"spraying robot" OR all:"Jacobian" AND all:"assembly"'
)

DATA_DIR = Path("data")
REPORT_DIR = Path("reports")
ANKI_DIR = Path("anki")
SEEN_FILE = DATA_DIR / "seen_ids.json"


def fetch_arxiv(max_results: int = 12) -> list[dict]:
    params = urllib.parse.urlencode({
        "search_query": ARXIV_QUERY,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
        "max_results": max_results,
    })
    req = urllib.request.Request(
        f"https://export.arxiv.org/api/query?{params}",
        headers={"User-Agent": "Mozilla/5.0 (MorningAgent/1.0)"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        root = ET.fromstring(resp.read())

    ns = {"a": "http://www.w3.org/2005/Atom"}
    papers = []
    for entry in root.findall("a:entry", ns):
        arxiv_id = entry.find("a:id", ns).text.strip()
        title = " ".join(entry.find("a:title", ns).text.split())
        summary = " ".join(entry.find("a:summary", ns).text.split())[:420]
        published = entry.find("a:published", ns).text[:10]
        papers.append({
            "id": arxiv_id,
            "title": title,
            "summary": summary,
            "published": published,
        })
    return papers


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
                # 兼容带思考标签的输出，提取 JSON 主体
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
    papers = [p for p in fetch_arxiv(12) if p["id"] not in seen_ids][:8]

    if not papers:
        print("今天没有新的未读论文，跳过本次 API 调用以节省额度。")
        return

    # 打包成单次请求，把 Token 控制在 Groq 8,000 TPM 限额以内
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

    # 1. 保存 Logseq 科研晨报
    report_path = REPORT_DIR / f"{today}.md"
    header = f"# {today} 科研与英语晨报 #科研晨报\n\n"
    report_path.write_text(header + result.get("logseq_markdown", ""), encoding="utf-8")

    # 2. 保存 Anki 完形填空 CSV（可直接导入 Anki 的 Cloze 模板）
    anki_path = ANKI_DIR / f"{today}_anki.csv"
    with anki_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Front", "Back"])
        for card in result.get("anki_cards", []):
            writer.writerow([card.get("front", ""), card.get("back", "")])

    # 3. 更新已读缓存，防止下次重复消耗额度
    seen_ids.update(p["id"] for p in papers)
    SEEN_FILE.write_text(json.dumps(sorted(seen_ids), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"完成！已生成 {report_path} 和 {anki_path}")


if __name__ == "__main__":
    main()
