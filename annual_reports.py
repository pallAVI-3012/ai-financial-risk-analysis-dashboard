import os
import re
import json
import numpy as np
from typing import Dict, List, Any, Optional
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

try:
    import pdfplumber
except ImportError:
    pdfplumber = None

try:
    from PyPDF2 import PdfReader
except ImportError:
    PdfReader = None

METRIC_PATTERNS = {
    'total_revenue': r'(?:total\s+(?:net\s+)?revenue|net\s+revenues?).*?(\d+(?:,\d+)*(?:\.\d+)?)\s*(?:million|m|$M)',
    'net_income': r'net\s+income\s*(?:\(.*?\))?\s*(\d+(?:,\d+)*(?:\.\d+)?)\s*(?:million|m|$M)',
    'roa': r'return\s+on\s+(?:average\s+)?assets?.*?(\d+\.?\d*)\s*%',
    'roe': r'return\s+on\s+(?:average\s+)?equity.*?(\d+\.?\d*)\s*%',
    'nco': r'net\s+charge[- ]?offs?.*?(\d+(?:,\d+)*(?:\.\d+)?)\s*(?:million|m|$M)',
    'nco_rate': r'nco\s+rate.*?(\d+\.?\d*)\s*%',
    'npa': r'nonperforming\s+assets.*?(\d+(?:,\d+)*(?:\.\d+)?)\s*(?:million|m|$M)',
    'npa_ratio': r'npa.*?ratio.*?(\d+\.?\d*)\s*%',
    'provision_credit_losses': r'provision\s+(?:for\s+)?credit\s+losses?.*?(\d+(?:,\d+)*(?:\.\d+)?)\s*(?:million|m|$M)',
    'cet1_ratio': r'(?:common\s+equity\s+tier\s+1|cet1).*?ratio.*?(\d+\.?\d*)\s*%',
    'tier1_ratio': r'tier\s+1.*?ratio.*?(\d+\.?\d*)\s*%',
    'total_assets': r'total\s+assets?.*?(\d+(?:,\d+)*(?:\.\d+)?)\s*(?:million|m|$M)',
    'total_deposits': r'total\s+(?:customer\s+)?deposits?.*?(\d+(?:,\d+)*(?:\.\d+)?)\s*(?:million|m|$M)',
    'acl': r'allowance\s+for\s+credit\s+losses?.*?(\d+(?:,\d+)*(?:\.\d+)?)\s*(?:million|m|$M)',
}


def get_openai_client():
    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key or api_key == "your-openai-api-key-here":
        return None
    return OpenAI(api_key=api_key)


def extract_tables_from_pdf(pdf_path: str) -> List[Dict[str, Any]]:
    tables = []
    if not pdfplumber:
        return tables
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages, 1):
                page_tables = page.extract_tables()
                if page_tables:
                    for table_idx, table in enumerate(page_tables):
                        tables.append({"page": page_num, "table_index": table_idx, "data": table})
    except Exception as e:
        print(f"  Error extracting tables: {e}")
    return tables


def extract_text_from_pdf(pdf_path: str) -> str:
    text = ""
    if pdfplumber:
        try:
            with pdfplumber.open(pdf_path) as pdf:
                for page in pdf.pages:
                    extracted = page.extract_text()
                    if extracted:
                        text += extracted + "\n"
            if text:
                return text
        except Exception:
            pass
    if PdfReader:
        try:
            reader = PdfReader(pdf_path)
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        except Exception:
            pass
    return text


def extract_year_from_pdf(text: str) -> Optional[int]:
    first_page_text = text[:5000]
    patterns = [
        r'(?:annual\s+report|form\s+10-k)\s+(?:for\s+the\s+)?(?:fiscal\s+)?(?:year\s+)?(?:ended\s+)?(?:.*?\s+)?(\d{4})',
        r'fiscal\s+(?:year\s+)(\d{4})',
        r'(?:december|as\s+of)\s+(?:\d+,?\s+)?(\d{4})',
        r'year\s+ended\s+(?:december\s+\d+,?\s+)?(\d{4})',
    ]
    for pattern in patterns:
        match = re.search(pattern, first_page_text, re.IGNORECASE)
        if match:
            try:
                year = int(match.group(1))
                if 2018 <= year <= 2030:
                    return year
            except (ValueError, TypeError):
                pass
    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        for match in matches:
            try:
                year = int(match)
                if 2018 <= year <= 2030:
                    return year
            except (ValueError, TypeError):
                pass
    return None


def chunk_text(text: str, chunk_size: int = 3000, overlap: int = 500) -> List[str]:
    chunks = []
    step = chunk_size - overlap
    for i in range(0, len(text), step):
        chunk = text[i:i + chunk_size]
        if chunk.strip():
            chunks.append(chunk)
    return chunks


def extract_metrics_with_llm(client, text_chunk: str, chunk_num: int = 1, total_chunks: int = 1) -> Dict[str, Any]:
    if not client:
        return {}
    extraction_prompt = f"""Extract financial metrics from this annual report text.
Analyze CHUNK {chunk_num}/{total_chunks}.

Return STRICT JSON (no other text):
{{
  "NCO": number or null,
  "ACL": number or null,
  "LOANS": number or null,
  "NPA": number or null,
  "NCO_rate": number or null,
  "NPA_ratio": number or null,
  "ROA": number or null,
  "ROE": number or null,
  "CET1_ratio": number or null,
  "Tier1_ratio": number or null,
  "Total_assets": number or null,
  "Total_deposits": number or null
}}

Rules:
- Values in billions where appropriate
- Percentages in % form
- null if not found
- No hallucinations

Text:
{text_chunk[:2500]}
"""
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": extraction_prompt}],
            temperature=0.3
        )
        response_text = response.choices[0].message.content
        clean_json = response_text.replace("```json", "").replace("```", "").strip()
        metrics = json.loads(clean_json)
        return {k: v for k, v in metrics.items() if v is not None}
    except Exception as e:
        print(f"  LLM extraction error: {e}")
        return {}


def merge_extraction_results(results_list: List[Dict[str, Any]]) -> Dict[str, Any]:
    merged = {}
    for result in results_list:
        for key, value in result.items():
            if key not in merged or merged[key] is None:
                merged[key] = value
    return merged


def extract_metrics_from_text(text: str) -> Dict[str, float]:
    text_lower = text.lower()
    metrics = {}
    for metric_name, pattern in METRIC_PATTERNS.items():
        match = re.search(pattern, text_lower, re.IGNORECASE)
        if match:
            try:
                value_str = match.group(1) if match.lastindex and match.lastindex >= 1 else None
                if value_str:
                    value_str = value_str.replace(',', '').strip()
                    metrics[metric_name] = float(value_str)
            except (ValueError, IndexError, AttributeError):
                pass
    return metrics


def calculate_annual_report_risk_scores(metrics: Dict[str, float]) -> Dict[str, Any]:
    scores = {
        'credit_quality_score': 50.0,
        'profitability_score': 50.0,
        'capital_adequacy_score': 50.0,
        'metrics_used': []
    }

    credit_scores = []
    if 'nco_rate' in metrics or 'NCO_rate' in metrics:
        nco_rate = metrics.get('nco_rate', metrics.get('NCO_rate', 0))
        nco_risk = min(max(nco_rate * 20, 0), 100)
        credit_scores.append(nco_risk)
        scores['metrics_used'].append(f"NCO Rate: {nco_rate}%")
    if 'npa_ratio' in metrics or 'NPA_ratio' in metrics:
        npa_ratio = metrics.get('npa_ratio', metrics.get('NPA_ratio', 0))
        npa_risk = min(max(npa_ratio * 30, 0), 100)
        credit_scores.append(npa_risk)
        scores['metrics_used'].append(f"NPA Ratio: {npa_ratio}%")
    if credit_scores:
        scores['credit_quality_score'] = np.mean(credit_scores)

    profitability_scores = []
    if 'roa' in metrics or 'ROA' in metrics:
        roa = metrics.get('roa', metrics.get('ROA', 0))
        roa_score = 100 - min(max(roa * 50, 0), 100)
        profitability_scores.append(roa_score)
        scores['metrics_used'].append(f"ROA: {roa}%")
    if 'roe' in metrics or 'ROE' in metrics:
        roe = metrics.get('roe', metrics.get('ROE', 0))
        roe_score = 100 - min(max(roe * 5, 0), 100)
        profitability_scores.append(roe_score)
        scores['metrics_used'].append(f"ROE: {roe}%")
    if profitability_scores:
        scores['profitability_score'] = np.mean(profitability_scores)

    capital_scores = []
    if 'cet1_ratio' in metrics or 'CET1_ratio' in metrics:
        cet1 = metrics.get('cet1_ratio', metrics.get('CET1_ratio', 0))
        if cet1 >= 13:
            cet1_score = 20
        elif cet1 >= 10:
            cet1_score = 50
        else:
            cet1_score = 80
        capital_scores.append(cet1_score)
        scores['metrics_used'].append(f"CET1: {cet1}%")
    if 'tier1_ratio' in metrics or 'Tier1_ratio' in metrics:
        tier1 = metrics.get('tier1_ratio', metrics.get('Tier1_ratio', 0))
        if tier1 >= 12:
            tier1_score = 20
        elif tier1 >= 10:
            tier1_score = 50
        else:
            tier1_score = 80
        capital_scores.append(tier1_score)
        scores['metrics_used'].append(f"Tier 1: {tier1}%")
    if capital_scores:
        scores['capital_adequacy_score'] = np.mean(capital_scores)

    return scores


def process_annual_report_pdf(pdf_path: str, entity: str = "JPM") -> Dict[str, Any]:
    client = get_openai_client()
    if not Path(pdf_path).exists():
        print(f"File not found: {pdf_path}")
        return {}

    print(f"\nProcessing annual report: {Path(pdf_path).name}")

    tables = extract_tables_from_pdf(pdf_path)
    text = extract_text_from_pdf(pdf_path)
    if not text:
        print("  Failed to extract text from PDF")
        return {}

    print(f"  Extracted text: {len(text)} characters")

    year = extract_year_from_pdf(text)
    if not year:
        print("  Could not determine year from PDF")
        return {}

    print(f"  Detected fiscal year: {year}")

    raw_data = {
        "tables_count": len(tables),
        "tables": tables[:10],
        "text_sample": text[:2000],
        "text_length": len(text)
    }

    chunks = chunk_text(text, chunk_size=3000, overlap=500)
    print(f"  Created {len(chunks)} chunk(s)")

    max_chunks_to_process = min(len(chunks), 15)
    llm_results = []
    if client:
        for idx, chunk in enumerate(chunks[:max_chunks_to_process], 1):
            print(f"    Processing chunk {idx}/{max_chunks_to_process}...")
            result = extract_metrics_with_llm(client, chunk, chunk_num=idx, total_chunks=max_chunks_to_process)
            if result:
                llm_results.append(result)

    llm_metrics = merge_extraction_results(llm_results)
    regex_metrics = extract_metrics_from_text(text)
    metrics = {**regex_metrics, **llm_metrics}

    if not metrics:
        print(f"  No metrics found")
    else:
        print(f"  Extracted {len(metrics)} total metrics")

    scores = calculate_annual_report_risk_scores(metrics)

    entity_key = f"{entity}_{year}"
    overall_score = np.mean([
        scores['credit_quality_score'],
        scores['profitability_score'],
        scores['capital_adequacy_score']
    ])

    return {
        "year": year,
        "entity": entity,
        "raw_extraction": raw_data,
        "structured_metrics": metrics,
        "calculated_metrics": {
            "credit_quality_score": scores['credit_quality_score'],
            "profitability_score": scores['profitability_score'],
            "capital_adequacy_score": scores['capital_adequacy_score'],
        },
        "risk_scores": scores,
        "entity_summary": {
            entity_key: {
                "name": entity,
                "year": year,
                "overall_risk_score": overall_score,
                "key_drivers": scores['metrics_used'][:5],
                "sector_heatmap": {
                    "Credit Quality": min(max(scores['credit_quality_score'] / 20, 0), 5),
                    "Profitability": min(max((100 - scores['profitability_score']) / 20, 0), 5),
                    "Capital Adequacy": min(max(scores['capital_adequacy_score'] / 20, 0), 5),
                },
                "narrative": (
                    f"Annual Report {year} Analysis for {entity}: "
                    f"Credit Quality ({scores['credit_quality_score']:.1f}/100), "
                    f"Profitability ({scores['profitability_score']:.1f}/100), "
                    f"Capital Adequacy ({scores['capital_adequacy_score']:.1f}/100). "
                    f"Overall Risk Score: {overall_score:.1f}/100. "
                    f"Key metrics: {', '.join(scores['metrics_used'][:3])}"
                )
            }
        }
    }


def process_multiple_annual_report_pdfs(pdf_paths: List[str], entity: str = "JPM") -> Dict[str, Any]:
    all_results = {}
    aggregated_summary = {}

    for pdf_path in pdf_paths:
        result = process_annual_report_pdf(pdf_path, entity)
        if result and "entity_summary" in result:
            year = result.get("year")
            if year:
                all_results[year] = result
                for key, value in result["entity_summary"].items():
                    aggregated_summary[key] = value

    return {
        "entity_summary": aggregated_summary,
        "annual_reports_by_year": all_results
    }
