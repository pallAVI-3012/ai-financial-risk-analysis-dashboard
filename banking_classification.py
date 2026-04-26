import os
import json
import re
from typing import List, Union, Dict, Any
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

try:
    import newspaper
except ImportError:
    newspaper = None

BANK_NAMES = {
    "JPM": "JPMorgan Chase & Co.",
    "BAC": "Bank of America",
    "C": "Citigroup Inc.",
    "WFC": "Wells Fargo",
    "USB": "U.S. Bancorp",
    "FITB": "Fifth Third Bancorp",
    "BARC": "Barclays"
}


def get_openai_client():
    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key or api_key == "your-openai-api-key-here":
        return None
    return OpenAI(api_key=api_key)


def extract_year_from_url_or_date(url: str, publish_date) -> str:
    year_match = re.search(r'(202[0-9])', url)
    if year_match:
        return year_match.group(1)
    if publish_date:
        try:
            if isinstance(publish_date, str):
                year_match = re.search(r'(202[0-9])', str(publish_date))
                if year_match:
                    return year_match.group(1)
            elif hasattr(publish_date, 'year'):
                year = int(publish_date.year)
                if 2000 <= year <= 2100:
                    return str(year)
        except Exception:
            pass
    return None


def article_extraction_from_news(url: str) -> tuple:
    if newspaper is None:
        print(f"Warning: newspaper module not available. Skipping {url}")
        return "", None
    try:
        article = newspaper.Article(url)
        article.download()
        article.parse()
        return article.text, article.publish_date
    except Exception as e:
        print(f"Error extracting article from {url}: {e}")
        return "", None


def analysis_of_the_data(client, prompt, text=""):
    if client is None:
        return "OpenAI client not available"
    try:
        full_message = prompt + "\n\n" + text if text.strip() else prompt
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": full_message}],
            temperature=0.5
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"Error calling OpenAI: {e}")
        return f"Error: {str(e)}"


def run_news_analysis(urls: Union[str, List[str]]) -> Dict[str, Any]:
    client = get_openai_client()
    if client is None:
        print("OpenAI client not available - check your OPENAI_API_KEY in .env")
        return {"articles": [], "entity_summary": {}}

    if isinstance(urls, str):
        urls_list = [urls]
    else:
        urls_list = urls if isinstance(urls, list) else []

    articles_for_batch = []

    print(f"\nSTEP 1: Extracting {len(urls_list)} article(s) from URLs...")
    for url in urls_list:
        url = url.strip()
        if not url:
            continue
        print(f"  Extracting from: {url[:80]}")
        text, publish_date = article_extraction_from_news(url)
        if not text:
            print(f"  Skipped: Could not extract content")
            continue
        raw_data = {
            "source_url": url,
            "article_text_length": len(text),
            "publish_date": str(publish_date) if publish_date else None,
            "text_preview": text[:500] if len(text) > 500 else text,
        }
        year = extract_year_from_url_or_date(url, publish_date)
        articles_for_batch.append({
            "url": url, "text": text, "publish_date": publish_date,
            "year": year, "raw_data": raw_data
        })

    if not articles_for_batch:
        print("No valid articles found")
        return {"articles": [], "entity_summary": {}}

    print(f"\nSTEP 2: Analyzing {len(articles_for_batch)} article(s) with OpenAI...")

    formatted_articles = ""
    for idx, article_data in enumerate(articles_for_batch, 1):
        formatted_articles += f"\n--- ARTICLE {idx} ---\n"
        formatted_articles += f"URL: {article_data['url']}\n"
        formatted_articles += f"Publish Date: {article_data['publish_date']}\n"
        formatted_articles += f"Content:\n{article_data['text'][:2000]}\n"

    batch_prompt = f"""You are analyzing {len(articles_for_batch)} banking/financial news article(s).

For EACH article, analyze it independently and return a STRICT JSON array with per-article analysis.

Articles to analyze:
{formatted_articles}

Return STRICT JSON array (no other text):
[
  {{
    "article_id": 1,
    "headline": "...",
    "date": "...",
    "linked_banks": ["JPM", "BAC"],
    "sectors": ["Credit Risk", "Regulatory"],
    "severity": 4,
    "tone": "negative",
    "risk_score": 72,
    "summary": "..."
  }}
]

Requirements:
- Return array with {len(articles_for_batch)} objects (one per article)
- linked_banks use tickers: JPM, BAC, C, WFC, USB, FITB, BARC
- severity 1-5, risk_score 0-100
- No markdown formatting, ONLY JSON array"""

    batch_response = analysis_of_the_data(client, batch_prompt, "")

    all_articles = []
    try:
        clean_output = batch_response.replace("```json", "").replace("```", "").strip()
        articles_array = json.loads(clean_output)
        if not isinstance(articles_array, list):
            articles_array = [articles_array]

        for idx, parsed_article in enumerate(articles_array):
            if idx >= len(articles_for_batch):
                break
            source_data = articles_for_batch[idx]
            parsed_article["source_url"] = source_data["url"]
            parsed_article["year"] = source_data["year"]
            parsed_article["raw_data"] = source_data["raw_data"]
            if not parsed_article.get("date"):
                parsed_article["date"] = str(source_data["publish_date"]) if source_data["publish_date"] else ""
            all_articles.append(parsed_article)

        print(f"Successfully parsed {len(all_articles)} article(s)")
    except json.JSONDecodeError as e:
        print(f"JSON Parse Error: {e}")
        return {"articles": [], "entity_summary": {}}

    print(f"\nSTEP 3: Aggregating {len(all_articles)} article(s)...")
    return aggregate_news_articles(all_articles)


def aggregate_news_articles(articles: List[Dict[str, Any]]) -> Dict[str, Any]:
    entity_summary = {}

    for article in articles:
        linked_banks = article.get("linked_banks", [])
        risk_score = float(article.get("risk_score", 50.0))
        source_url = article.get("source_url", "Unknown")
        year = article.get("year")
        headline = article.get("headline", "No headline")

        for bank in linked_banks:
            if bank not in entity_summary:
                entity_summary[bank] = {
                    "name": BANK_NAMES.get(bank, bank),
                    "risk_scores": [],
                    "overall_risk_score": 0.0,
                    "risk_range": {"min": float('inf'), "max": float('-inf')},
                    "trend": "stable",
                    "count": 0,
                    "key_drivers": [],
                    "sector_heatmap": {},
                    "narrative": "",
                    "news_details": []
                }

            ent = entity_summary[bank]
            ent['risk_scores'].append(risk_score)

            summary_text = article.get('summary', '')[:500]
            ent['news_details'].append({
                'year': year,
                'source_url': source_url,
                'risk_score': int(risk_score),
                'severity': article.get('severity', 1),
                'tone': article.get('tone', 'neutral'),
                'sectors': article.get('sectors', []),
                'summary': summary_text
            })

            sectors = article.get("sectors", [])
            for sector in sectors:
                if sector not in ent["sector_heatmap"]:
                    ent["sector_heatmap"][sector] = 0
                severity = article.get("severity", 1)
                ent["sector_heatmap"][sector] = max(ent["sector_heatmap"][sector], severity)

            if headline and headline not in ent["key_drivers"]:
                ent["key_drivers"].append(headline)

    for bank in entity_summary:
        ent = entity_summary[bank]
        scores = ent['risk_scores']
        if scores:
            min_score = min(scores)
            max_score = max(scores)
            avg_score = sum(scores) / len(scores)

            ent['overall_risk_score'] = int(avg_score)
            ent['risk_range']['min'] = int(min_score)
            ent['risk_range']['max'] = int(max_score)
            ent['count'] = len(scores)

            risk_spread = max_score - min_score
            if risk_spread > 15 and min_score < max_score / 2:
                ent['trend'] = "improving"
            elif risk_spread > 15 and max_score > min_score * 1.5:
                ent['trend'] = "deteriorating"
            else:
                ent['trend'] = "stable"

            tone_dist = {}
            for nd in ent['news_details']:
                tone = nd['tone']
                tone_dist[tone] = tone_dist.get(tone, 0) + 1

            tone_summary = ", ".join([f"{count} {tone}" for tone, count in sorted(tone_dist.items())])
            avg_score_text = "low" if avg_score < 35 else "moderate" if avg_score < 60 else "elevated"

            ent['narrative'] = (
                f"Analyzed {ent['count']} news article(s). "
                f"Average risk score: {int(avg_score)}/100 ({avg_score_text}). "
                f"Risk range: {int(min_score)}-{int(max_score)}/100. "
                f"Trend: {ent['trend']}. "
                f"Tone distribution: {tone_summary}."
            )
            ent['key_drivers'] = ent['key_drivers'][:5]
            del ent['risk_scores']

    return {"articles": articles, "entity_summary": entity_summary}
