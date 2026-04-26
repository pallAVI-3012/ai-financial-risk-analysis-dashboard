import io
import re
from typing import List, Dict, Any

try:
    from PyPDF2 import PdfReader
except Exception:
    PdfReader = None

KEYWORD_SECTORS = {
    "Credit Risk": [r"charge[- ]?off", r"chargeoff", r"net charge", r"delinquency", r"impairment", r"nonperform"],
    "Liquidity / Funding": [r"liquidit", r"deposit decline", r"deposit outflow", r"funding pressure"],
    "Capital / Earnings": [r"earnings", r"eps", r"capital ratio", r"cet1", r"tier 1"],
    "Regulatory / Legal": [r"investigation", r"lawsuit", r"settlement", r"fine", r"enforcement action"],
    "Operational Risk": [r"control deficiency", r"fraud", r"cyber", r"system outage", r"operational loss"],
    "Market / Trading Risk": [r"market risk", r"trading loss", r"volatility", r"xccy"],
}

BANK_NAMES = {
    "JPM": "JPMorgan Chase & Co.",
    "BAC": "Bank of America",
    "C": "Citigroup Inc.",
    "WFC": "Wells Fargo",
    "USB": "U.S. Bancorp",
    "FITB": "Fifth Third Bancorp",
    "BARC": "Barclays"
}

SEVERE_INDICATORS = [r"material\s+(loss|charge|impairment)", r"significant\s+(decline|loss)", r"deteriorat"]
MODERATE_INDICATORS = [r"elevated\s+(risk|provision)", r"higher\s+(risk|loss)", r"increase\s+in\s+(charge|loss)"]
POSITIVE_INDICATORS = [r"strong\s+(capital|liquidity|earnings)", r"improve|strengthen", r"stable", r"solid", r"well\s+above", r"adequate\s+capital"]


def extract_year_from_text_or_filename(text: str, filename: str):
    combined = f"{filename} {text[:5000]}"
    quarter_match = re.search(r"(?:q[1-4]|[1-4]q)[\s_-]?(\d{2})", combined, re.I)
    if quarter_match:
        year = int(quarter_match.group(1))
        return 2000 + year if year < 80 else 1900 + year

    year_match = re.search(r"\b(20\d{2})\b", combined)
    if year_match:
        return int(year_match.group(1))
    return None


def extract_text_from_pdf_bytes(b: bytes) -> str:
    if PdfReader is None:
        return ""
    try:
        reader = PdfReader(io.BytesIO(b))
        texts = []
        for p in reader.pages:
            try:
                t = p.extract_text() or ""
            except Exception:
                t = ""
            texts.append(t)
        return "\n".join(texts)
    except Exception:
        return ""


def analyze_text_simple(text: str, filename: str) -> Dict[str, Any]:
    txt = (text or "").lower()
    headline = filename
    year = extract_year_from_text_or_filename(text or "", filename)

    linked = []
    for ticker in ["JPM", "BAC", "C", "WFC", "USB", "FITB", "BARC"]:
        if re.search(r"\b" + ticker.lower() + r"\b", txt):
            linked.append(ticker)

    sectors = []
    sector_mentions = {}
    for sector, patterns in KEYWORD_SECTORS.items():
        count = sum(len(re.findall(p, txt, re.I)) for p in patterns)
        if count > 0:
            sectors.append(sector)
            sector_mentions[sector] = count

    severe_count = sum(len(re.findall(p, txt, re.I)) for p in SEVERE_INDICATORS)
    moderate_count = sum(len(re.findall(p, txt, re.I)) for p in MODERATE_INDICATORS)
    positive_count = sum(len(re.findall(p, txt, re.I)) for p in POSITIVE_INDICATORS)

    raw_data = {
        "transcript_text_length": len(text or ""),
        "year": year,
        "sector_mentions": sector_mentions,
        "severe_indicator_count": severe_count,
        "moderate_indicator_count": moderate_count,
        "positive_indicator_count": positive_count,
    }

    risk_score = 50
    risk_score += min(severe_count * 15, 30)
    risk_score += min(moderate_count * 8, 24)
    risk_score -= min(positive_count * 12, 36)
    risk_score = max(0, min(100, risk_score))

    if risk_score >= 75:
        severity = 5
        severity_label = "Critical"
    elif risk_score >= 60:
        severity = 4
        severity_label = "High"
    elif risk_score >= 40:
        severity = 3
        severity_label = "Moderate"
    elif risk_score >= 25:
        severity = 2
        severity_label = "Low"
    else:
        severity = 1
        severity_label = "Minimal"

    if risk_score <= 25:
        tone = "positive"
    elif risk_score >= 60:
        tone = "negative"
    elif risk_score >= 40:
        tone = "mixed"
    else:
        tone = "neutral"

    sents = re.split(r"(?<=[.!?])\s+", (text or "").strip())
    summary = " ".join(sents[:3]) if sents else ""
    if len(summary) > 300:
        summary = summary[:300] + "..."

    return {
        "headline": headline,
        "date": None,
        "year": year,
        "linked_banks": linked,
        "sectors": sectors,
        "raw_data": raw_data,
        "severity": severity,
        "severity_label": severity_label,
        "tone": tone,
        "risk_score": int(risk_score),
        "summary": summary,
    }


def process_single_pdf(file_bytes: bytes, filename: str) -> Dict[str, Any]:
    text = extract_text_from_pdf_bytes(file_bytes)
    return analyze_text_simple(text, filename)


def aggregate_articles(articles: List[Dict[str, Any]]) -> Dict[str, Any]:
    entity_summary: Dict[str, Dict[str, Any]] = {}

    for a in articles:
        for b in a.get('linked_banks', []) or []:
            if b not in entity_summary:
                entity_summary[b] = {
                    "name": BANK_NAMES.get(b, b),
                    "overall_risk_score": 0,
                    "risk_range": {"min": 100, "max": 0},
                    "trend": "stable",
                    "count": 0,
                    "key_drivers": [],
                    "sector_heatmap": {},
                    "narrative": "",
                    "transcript_details": []
                }

            ent = entity_summary[b]
            risk = a.get('risk_score', 0)

            ent['transcript_details'].append({
                'file': a.get('headline'),
                'year': a.get('year'),
                'risk_score': risk,
                'severity': a.get('severity_label', ''),
                'tone': a.get('tone', ''),
                'sectors': a.get('sectors', []),
                'raw_data': a.get('raw_data', {})
            })

            ent['overall_risk_score'] += risk
            ent['risk_range']['min'] = min(ent['risk_range']['min'], risk)
            ent['risk_range']['max'] = max(ent['risk_range']['max'], risk)
            ent['count'] += 1

            for s in a.get('sectors', []):
                ent['sector_heatmap'][s] = ent['sector_heatmap'].get(s, 0) + 1

            if a.get('summary'):
                ent['key_drivers'].append(a.get('summary'))

    for k, v in entity_summary.items():
        if v['count']:
            avg_risk = v['overall_risk_score'] / v['count']
            v['overall_risk_score'] = int(avg_risk)

            risk_spread = v['risk_range']['max'] - v['risk_range']['min']
            if risk_spread > 15 and v['risk_range']['min'] < v['risk_range']['max'] / 2:
                v['trend'] = "improving"
            elif risk_spread > 15 and v['risk_range']['max'] > v['risk_range']['min'] * 1.5:
                v['trend'] = "deteriorating"
            else:
                v['trend'] = "stable"

            tone_dist = {}
            for td in v['transcript_details']:
                tone = td['tone']
                tone_dist[tone] = tone_dist.get(tone, 0) + 1

            tone_summary = ", ".join([f"{count} {tone}" for tone, count in sorted(tone_dist.items())])
            avg_score_text = "low" if v['overall_risk_score'] < 35 else "moderate" if v['overall_risk_score'] < 60 else "elevated"

            v['narrative'] = (
                f"Analyzed {v['count']} earnings call transcript(s). "
                f"Average risk score: {v['overall_risk_score']}/100 ({avg_score_text}). "
                f"Trend: {v['trend']}. "
                f"Risk range: {v['risk_range']['min']}-{v['risk_range']['max']}/100. "
                f"Tone distribution: {tone_summary}."
            )
            v['key_drivers'] = v['key_drivers'][:5]

            if v['sector_heatmap']:
                maxv = max(v['sector_heatmap'].values())
                for sname in list(v['sector_heatmap'].keys()):
                    v['sector_heatmap'][sname] = int(round(5.0 * (v['sector_heatmap'][sname] / maxv)))

    return {"articles": articles, "entity_summary": entity_summary}
