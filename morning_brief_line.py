import os
import re
import json
import html
import logging
from datetime import datetime, timedelta
from email.utils import parsedate_to_datetime
from zoneinfo import ZoneInfo

import yfinance as yf
import feedparser
import requests
from dotenv import load_dotenv
from anthropic import Anthropic


# ============================================================
# 1. 基本設定
# ============================================================

load_dotenv()

TZ = ZoneInfo(os.getenv("TIMEZONE", "Asia/Taipei"))
HOURS_BACK = int(os.getenv("HOURS_BACK", "10"))
MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5")

MAX_NEWS = int(os.getenv("MAX_NEWS", "30"))
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "1800"))

REPORT_DIR = os.getenv("REPORT_DIR", "reports")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)

SESSION = requests.Session()
SESSION.headers.update({
    "User-Agent": "Mozilla/5.0"
})

RSS_BASE = "https://news.google.com/rss/search"

NEWS_QUERIES = [
    "US stock market economy Federal Reserve inflation earnings",
    "world news geopolitics energy commodities central banks",
    "Taiwan semiconductor supply chain TSMC trade"
]


# ============================================================
# 2. 行情清單
# ============================================================

TICKERS = {
    # 美國主要指數
    "S&P 500": "^GSPC",
    "NASDAQ Composite": "^IXIC",
    "Dow Jones": "^DJI",
    "Philadelphia Semiconductor": "^SOX",
    "VIX": "^VIX",

    # 美國科技股
    "台積電 ADR": "TSM",
    "輝達 NVIDIA": "NVDA",
    "蘋果 Apple": "AAPL",
    "谷歌 Alphabet": "GOOGL",
    "美光 Micron": "MU",

    # ETF
    "VOO": "VOO",
    "美元 ETF UUP": "UUP",
    "美國中期公債 ETF IEF": "IEF",

    # 美國公債殖利率
    "美國10年期公債殖利率": "^TNX",

    # 台灣市場
    "台灣加權指數": "^TWII",
}


# ============================================================
# 3. 工具函數
# ============================================================

def now_local():
    return datetime.now(TZ)


def clean_html(raw):
    """移除新聞摘要中的 HTML 標籤。"""
    if not raw:
        return ""

    text = re.sub(r"<[^>]+>", " ", str(raw))
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def parse_news_date(value):
    """解析新聞發布時間。"""
    if not value:
        return None

    try:
        dt = parsedate_to_datetime(value)

        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=TZ)

        return dt.astimezone(TZ)

    except Exception:
        return None


def get_market_status(date_string):
    """檢查行情資料距離目前日期是否過久。"""
    try:
        data_date = datetime.strptime(
            date_string, "%Y-%m-%d"
        ).date()

        today = now_local().date()
        age = (today - data_date).days

        if age > 4:
            return "STALE"

        return "OK"

    except Exception:
        return "UNKNOWN"


# ============================================================
# 4. 抓取美股與台股行情
# ============================================================

def market_snapshot():

    symbols = list(TICKERS.values())

    logging.info("下載行情，共 %d 個標的", len(symbols))

    result = []
    errors = []

    try:
        data = yf.download(
            symbols,
            period="10d",
            interval="1d",
            auto_adjust=True,
            progress=False,
            threads=True,
            group_by="column"
        )

        if data.empty:
            raise RuntimeError("Yahoo Finance 沒有回傳行情")

    except Exception as e:
        logging.exception("行情下載失敗")
        return {
            "items": [],
            "errors": [str(e)]
        }

    for name, ticker in TICKERS.items():

        try:
            if isinstance(data.columns, type(
                __import__("pandas").MultiIndex.from_tuples(
                    [("Close", "TEST")]
                )
            )):
                if ("Close", ticker) in data.columns:
                    series = data[("Close", ticker)]

                elif (ticker, "Close") in data.columns:
                    series = data[(ticker, "Close")]

                elif "Close" in data.columns.get_level_values(0):
                    series = data["Close"][ticker]

                else:
                    raise ValueError("找不到 Close 欄位")

            else:
                if "Close" not in data.columns:
                    raise ValueError("找不到 Close 欄位")

                series = data["Close"]

            series = series.dropna()

            if len(series) < 2:
                raise ValueError("有效交易日資料不足")

            last = float(series.iloc[-1])
            prev = float(series.iloc[-2])

            last_date = series.index[-1].strftime("%Y-%m-%d")
            prev_date = series.index[-2].strftime("%Y-%m-%d")

            if prev == 0:
                raise ValueError("前一日價格為零")

            change_pct = (last / prev - 1) * 100

            item = {
                "name": name,
                "ticker": ticker,
                "close": round(last, 3),
                "previous_close": round(prev, 3),
                "change_pct": round(change_pct, 2),
                "date": last_date,
                "previous_date": prev_date,
                "source": "Yahoo Finance",
                "status": get_market_status(last_date)
            }

            result.append(item)

        except Exception as e:

            errors.append({
                "name": name,
                "ticker": ticker,
                "error": str(e)
            })

            logging.warning(
                "行情缺漏 %s: %s", ticker, e
            )

    return {
        "items": result,
        "errors": errors
    }


# ============================================================
# 5. 行情資料驗證
# ============================================================

def validate_market_data(market):

    items = market["items"]
    errors = []

    market_map = {
        item["name"]: item
        for item in items
    }

    required = [
        "S&P 500",
        "NASDAQ Composite",
        "Dow Jones",
        "Philadelphia Semiconductor",
        "VIX",
        "台積電 ADR",
        "輝達 NVIDIA",
        "美光 Micron",
        "台灣加權指數"
    ]

    for name in required:

        item = market_map.get(name)

        if not item:
            errors.append(f"缺少必要行情：{name}")
            continue

        if item["status"] != "OK":
            errors.append(
                f"行情日期可能過舊：{name} ({item['date']})"
            )

        if item["close"] <= 0:
            errors.append(f"行情數值異常：{name}")

    return {
        "valid": len(errors) == 0,
        "errors": errors
    }


# ============================================================
# 6. 抓取 Google News RSS
# ============================================================

def fetch_news():

    now = now_local()
    cutoff = now - timedelta(hours=HOURS_BACK)

    articles = []
    seen = set()

    for query in NEWS_QUERIES:

        try:

            response = SESSION.get(
                RSS_BASE,
                params={
                    "q": query,
                    "hl": "en-US",
                    "gl": "US",
                    "ceid": "US:en"
                },
                timeout=20
            )

            response.raise_for_status()

            feed = feedparser.parse(response.content)

            for item in feed.entries:

                link = item.get("link", "")
                title = item.get("title", "").strip()

                if not title or not link or link in seen:
                    continue

                published = item.get("published", "")
                published_dt = parse_news_date(published)

                if published_dt is None:
                    continue

                if published_dt < cutoff or published_dt > now + timedelta(minutes=10):
                    continue

                summary = clean_html(
                    item.get("summary", "")
                )

                if len(summary) > 400:
                    summary = summary[:400] + "..."

                source = item.get("source", {}).get(
                    "title", "Google News RSS"
                )

                articles.append({
                    "title": title,
                    "summary": summary,
                    "source": source,
                    "published": published_dt.strftime(
                        "%Y-%m-%d %H:%M"
                    ),
                    "link": link
                })

                seen.add(link)

        except Exception as e:
            logging.warning("新聞來源失敗 (%s): %s", query, e)

    articles.sort(
        key=lambda x: x["published"],
        reverse=True
    )

    return articles[:MAX_NEWS]


# ============================================================
# 7. 建立固定行情區塊
# ============================================================

def build_market_section(market):

    lines = [
        "## 📊 重點行情",
        ""
    ]

    for item in market["items"]:

        status = (
            "⚠️"
            if item["status"] != "OK"
            else ""
        )

        lines.append(
            f"- {item['name']}：{item['close']:,.3f} "
            f"({item['change_pct']:+.2f}%) | {item['date']} {status}"
        )

    lines.extend([
        "",
        "資料來源：Yahoo Finance（最近日線收盤，非即時報價）"
    ])

    return "\n".join(lines)


# ============================================================
# 8. Claude 產生精華市場分析 (保留六大結構但極簡化)
# ============================================================

def generate_report(market, news):

    api_key = os.getenv("ANTHROPIC_API_KEY")

    if not api_key:
        raise RuntimeError("缺少 ANTHROPIC_API_KEY")

    client = Anthropic(api_key=api_key)

    now = now_local().strftime(
        "%Y-%m-%d %H:%M %Z"
    )

    validation = validate_market_data(market)

    prompt = f"""
你是專業美股及台股市場研究分析師。現在時間：{now}

請根據提供的行情及新聞資料，產出一份「1分鐘內可快速讀完」的繁體中文晨報。

【核心原則】
1. 每段限用 1～3 句極簡短句直切重點，絕不寫冗長說教或學術廢話。
2. 絕對禁止虛構、猜測任何未提供的指數點位或支撐壓力價位。
3. 不可將台積電 ADR 漲跌幅直接換算為台股漲跌點數。
4. 若行情 status 不是 OK，務必提醒資料可能過期。
【新聞時效與可信度規則】
1. 所有新聞均已由程式篩選在指定時間窗口內。
2. 不得自行補充資料庫以外的新聞事件。
3. 不得使用模型既有知識假裝成當晚發生的新聞。
4. 若新聞不足 3 則，只分析實際取得的新聞。
5. 若沒有新聞，明確寫出「本時段未取得有效新聞」。
6. 不得為了湊足新聞數量而重複或虛構事件。
【輸出結構】（嚴格依照以下標題與精簡字數輸出）

## 🎯 市場總結
（用 2 句話點出隔夜美股方向、主要推手與最大風險）

## 📊 重點行情
（此區塊由程式自動插入，你只要輸出這行標題即可，不要自行列出任何數字）

## 📰 隔夜關鍵大事
（挑選最重要的 3 則新聞，每則限 2 行：第 1 行事件重點、第 2 行受影響產業）

## 🇹🇼 台股影響直擊
（用 3 個簡短條列說明：加權指數近期狀態與日期、台積電 ADR 與半導體風向、今日機會與風險。嚴禁捏造未授權點數）

## 👀 今日盤中必盯
（列出 2～3 個最關鍵的觀察指標或資金流向，不設虛構價位）

## 💡 操作建議
（用 1 句中性客觀的話總結目前環境，不給具體買賣指令）

【行情資料】
{json.dumps(market, ensure_ascii=False)}

【行情驗證結果】
{json.dumps(validation, ensure_ascii=False)}

【新聞資料】
{json.dumps(news, ensure_ascii=False)}

請直接輸出晨報內容，不要輸出思考過程。
"""

    logging.info("開始 Claude 市場分析")

    msg = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    ai_report = "\n".join(
        block.text
        for block in msg.content
        if getattr(block, "type", "") == "text"
    )

    market_section = build_market_section(market)

    # 將 AI 留下的「## 📊 重點行情」佔位符替換為 Python 產生的真實行情
    if "## 📊 重點行情" in ai_report:
        final_body = ai_report.replace("## 📊 重點行情", market_section, 1)
    else:
        final_body = ai_report + "\n\n" + market_section

    header = (
        f"# 🌅 美股隔夜 × 台股晨報\n\n"
        f"**產生時間：{now}**\n\n"
    )

    return header + final_body


# ============================================================
# 9. AI 報告輸出稽核 (支援帶逗號數字比對)
# ============================================================

def audit_report(report, market):
    errors = []

    market_map = {
        item["name"]: item
        for item in market["items"]
    }

    twii = market_map.get("台灣加權指數")

    match = re.search(
        r"🇹🇼.*?台股影響直擊.*?(?=## 👀|$)",
        report,
        flags=re.S
    )

    if match:
        taiwan_section = match.group(0)

        potential_points = re.findall(r"\b\d{1,2},\d{3}\b|\b\d{4,5}\b", taiwan_section)

        allowed_numbers = set()
        for item in market["items"]:
            raw_close = str(item["close"])
            clean_close = raw_close.replace(",", "")
            try:
                val_int = str(int(float(clean_close)))
                allowed_numbers.add(val_int)
                allowed_numbers.add(clean_close)
                if len(val_int) >= 4:
                    formatted_comma = f"{int(val_int[:-3])},{val_int[-3:]}"
                    allowed_numbers.add(formatted_comma)
            except ValueError:
                continue

        unauthorized_points = [
            pt for pt in potential_points 
            if pt not in allowed_numbers and not pt.startswith("202")
        ]

        if unauthorized_points:
            errors.append(
                f"台股分析出現未授權的指數點位數字：{unauthorized_points}"
            )

    required = [
        "S&P 500", "NASDAQ Composite", "Dow Jones",
        "Philadelphia Semiconductor", "VIX",
        "台積電 ADR", "輝達 NVIDIA", "美光 Micron", "台灣加權指數"
    ]

    for name in required:
        if name not in market_map:
            errors.append(f"缺少行情：{name}")

    if twii and twii["status"] != "OK":
        errors.append("台灣加權指數資料可能過期，需人工確認")

    if not report.strip():
        errors.append("AI 報告內容為空")

    if len(report) < 150:
        errors.append("AI 報告長度異常")

    return {
        "valid": len(errors) == 0,
        "errors": errors
    }


# ============================================================
# 10. Markdown 轉 HTML
# ============================================================

def inline_format(text):
    text = html.escape(text, quote=True)
    text = re.sub(r'\[([^\]]+)\]\((https?://[^ )]+)\)', r'<a href="\2" style="color:#2563a6">\1</a>', text)
    text = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', text)
    text = re.sub(r'(?<!\*)\*([^*]+)\*(?!\*)', r'<em>\1</em>', text)
    return text


def markdown_to_html(report):
    lines = report.splitlines()
    out = []
    in_list = False

    def close_list():
        nonlocal in_list
        if in_list:
            out.append("</ul>")
            in_list = False

    for raw in lines:
        line = raw.strip()
        if not line:
            close_list()
            continue

        if line.startswith("- ") or line.startswith("* "):
            if not in_list:
                out.append("<ul>")
                in_list = True
            content = line[2:]
            out.append(f"<li>{inline_format(content)}</li>")
            continue

        close_list()

        if line.startswith("### "):
            out.append(f"<h3>{inline_format(line[4:])}</h3>")
        elif line.startswith("## "):
            out.append(f"<h2>{inline_format(line[3:])}</h2>")
        elif line.startswith("# "):
            out.append(f"<h1>{inline_format(line[2:])}</h1>")
        elif line == "---":
            out.append("<hr>")
        else:
            out.append(f"<p>{inline_format(line)}</p>")

    close_list()
    body = "\n".join(out)

    return f"""
<!doctype html>
<html>
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"></head>
<body style="margin:0;background:#f3f5f8;font-family:Arial,'Microsoft JhengHei',sans-serif;color:#202938;line-height:1.65;">
<div style="max-width:680px;margin:0 auto;padding:16px 12px">
<div style="background:linear-gradient(135deg,#102a43,#2563a6);color:white;padding:20px;border-radius:14px 14px 0 0;">
<div style="font-size:12px;opacity:.85">DAILY GLOBAL MARKET BRIEF</div>
<div style="font-size:22px;font-weight:700;margin-top:4px">🌅 美股隔夜 × 台股晨報</div>
</div>
<div style="background:white;padding:20px;border-radius:0 0 14px 14px;box-shadow:0 4px 14px #102a4312;">
{body}
<hr style="border:0;border-top:1px solid #e5eaf0;margin:20px 0;">
<p style="font-size:12px;color:#68778a">🤖 AI 輔助研究摘要｜不構成投資建議。</p>
</div>
</div>
</body>
</html>
"""


# ============================================================
# 11. LINE 推播
# ============================================================

def send_line_message(report):
    token = os.getenv("LINE_CHANNEL_ACCESS_TOKEN")
    user_ids_raw = os.getenv("LINE_USER_IDS") or os.getenv("LINE_USER_ID", "")
    user_ids = [uid.strip() for uid in user_ids_raw.split(",") if uid.strip()]

    if not token or not user_ids:
        logging.warning("缺少 LINE 設定，跳過 LINE 發送")
        return

    url = "https://api.line.me/v2/bot/message/push"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {token}"
    }

    clean_report = re.sub(r'#{1,6}\s*', '', report)
    clean_report = re.sub(r'\*\*(.+?)\*\*', r'\1', clean_report)
    clean_report = re.sub(r'\[([^\]]+)\]\((https?://[^ )]+)\)', r'\1 (\2)', clean_report)

    today = now_local().strftime("%Y-%m-%d")
    prefix = f"🌅 美股晨報 ({today})\n━━━━━━━━━━━━━━━\n"
    suffix = "\n━━━━━━━━━━━━━━━\n🤖 AI 市場研究摘要｜僅供參考"

    safe_report = clean_report[:4500 - len(prefix) - len(suffix)]
    message_text = prefix + safe_report + suffix

    for user_id in user_ids:
        payload = {"to": user_id, "messages": [{"type": "text", "text": message_text}]}
        try:
            response = SESSION.post(url, headers=headers, json=payload, timeout=15)
            if response.status_code == 200:
                logging.info("LINE 推播成功：%s", user_id)
            else:
                logging.error("LINE 推播失敗：%s %s", response.status_code, response.text)
        except Exception as e:
            logging.exception("LINE 推播例外：%s", e)


# ============================================================
# 12. 主程式
# ============================================================

def main():
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise RuntimeError("請在 .env 設定 ANTHROPIC_API_KEY")

    logging.info("=" * 50)
    logging.info("美股隔夜 × 台股晨報啟動")
    logging.info("=" * 50)

    market = market_snapshot()
    if not market["items"]:
        raise RuntimeError("行情資料全部下載失敗，停止產生報告")

    validation = validate_market_data(market)
    for error in validation["errors"]:
        logging.warning("行情警告：%s", error)

    news = fetch_news()
    report = generate_report(market, news)

    audit = audit_report(report, market)
    if not audit["valid"]:
        logging.error("報告未通過驗證")
        for error in audit["errors"]:
            logging.error("稽核錯誤：%s", error)
        report += (
            "\n\n---\n"
            "⚠️ 報告驗證未通過\n"
            + "\n".join(f"- {e}" for e in audit["errors"])
            + "\n請人工確認後再使用。"
        )

    os.makedirs(REPORT_DIR, exist_ok=True)
    stamp = now_local().strftime("%Y%m%d_%H%M")
    md_file = os.path.join(REPORT_DIR, f"morning_{stamp}.md")
    html_file = os.path.join(REPORT_DIR, f"morning_{stamp}.html")

    with open(md_file, "w", encoding="utf-8") as f:
        f.write(report)
    with open(html_file, "w", encoding="utf-8") as f:
        f.write(markdown_to_html(report))

    logging.info("Markdown：%s", md_file)
    logging.info("HTML：%s", html_file)

    if audit["valid"]:
        send_line_message(report)
    else:
        logging.error("因稽核未通過，跳過 LINE 正式推播")

    logging.info("=" * 50)
    logging.info("晨報流程完成")
    logging.info("=" * 50)


if __name__ == "__main__":
    main()