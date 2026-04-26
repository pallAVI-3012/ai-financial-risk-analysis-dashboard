import re
import pandas as pd
from bs4 import BeautifulSoup
from io import StringIO
from typing import Dict, Optional, Tuple, List, Any


class DirectHTMLParser:
    def table_to_text(self, df: pd.DataFrame) -> str:
        df = df.fillna("")
        values_text = " ".join(str(x) for x in df.values.flatten())
        columns_text = " ".join(str(x) for x in df.columns)
        index_text = " ".join(str(x) for x in df.index)
        return f"{columns_text} {index_text} {values_text}".lower()

    def detect_bank_and_year(self, html: str) -> Tuple[Optional[str], Optional[int]]:
        soup = BeautifulSoup(html, 'html.parser')
        title = soup.find('title')
        title_text = title.get_text() if title else ""
        h1 = soup.find('h1')
        h1_text = h1.get_text() if h1 else ""
        search_text = (title_text + " " + h1_text + " " + html[:10000]).lower()

        bank_name = None
        bank_mapping = {
            'JPM': ['jpmorgan', 'jp morgan', 'chase'],
            'BAC': ['bank of america', 'bofa'],
            'C': ['citigroup', 'citi '],
            'WFC': ['wells fargo'],
            'GS': ['goldman sachs'],
            'MS': ['morgan stanley'],
        }
        for ticker, keywords in bank_mapping.items():
            for keyword in keywords:
                if keyword in search_text:
                    bank_name = ticker
                    break
            if bank_name:
                break

        year = None
        fiscal_dates = re.findall(
            r'(20\d{2})1231|December\s+31.*?(20\d{2})|December\s+31,\s+(20\d{2})',
            html, re.IGNORECASE
        )
        if fiscal_dates:
            for date_tuple in fiscal_dates:
                for date_str in date_tuple:
                    if date_str and date_str.isdigit() and len(date_str) == 4:
                        year = int(date_str)
                        break
                if year:
                    break
        return bank_name, year

    def extract_tables(self, html: str) -> List[pd.DataFrame]:
        soup = BeautifulSoup(html, 'html.parser')
        tables = soup.find_all('table')
        parsed_tables = []
        for table in tables:
            try:
                dfs = pd.read_html(StringIO(str(table)))
                if dfs and len(dfs) > 0:
                    df = dfs[0]
                    if len(df) > 1 and len(df.columns) > 1:
                        parsed_tables.append(df)
            except Exception:
                continue
        return parsed_tables

    def clean_number(self, val) -> Optional[float]:
        try:
            if pd.isna(val) or val is None or val == "":
                return None
            val_str = str(val).strip()
            if val_str in ["-", "—", "na", "N/A", "n/a"]:
                return None
            if "%" in val_str:
                val_str = val_str.replace("%", "").strip()
                return float(val_str.replace(",", "")) / 100
            val_str = val_str.replace("$", "").replace(",", "").replace("(", "-").replace(")", "")
            if "(" in str(val) or val_str.startswith("-"):
                return -abs(float(val_str.replace("-", "")))
            return float(val_str)
        except Exception:
            return None

    def detect_unit(self, table_text: str) -> str:
        text_lower = table_text.lower()
        if "millions" in text_lower or "(in millions)" in text_lower:
            return "millions"
        if "billions" in text_lower or "(in billions)" in text_lower:
            return "billions"
        if "thousands" in text_lower:
            return "thousands"
        return "millions"

    def normalize_value(self, value: Optional[float], unit: str) -> Optional[float]:
        if value is None:
            return None
        if unit == "millions":
            return value / 1000
        if unit == "thousands":
            return value / 1000000
        return value

    def text_from_html(self, html: str) -> str:
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style"]):
            tag.decompose()
        text = soup.get_text(" ", strip=True)
        text = text.replace("\xa0", " ")
        text = re.sub(r"\s+", " ", text)
        return text

    def parse_first_number(self, row_text: str) -> Optional[float]:
        match = re.search(r"\$?\s*\(?\d[\d,]*(?:\.\d+)?\)?\s*%?", row_text)
        if not match:
            return None
        return self.clean_number(match.group(0))

    def parse_first_percentage(self, row_text: str) -> Optional[float]:
        match = re.search(r"\(?\d+(?:\.\d+)?\)?\s*%", row_text)
        if not match:
            return None
        value = self.clean_number(match.group(0))
        if value is None:
            return None
        return value * 100

    def get_row_after_label(self, block: str, label_pattern: str, stop_patterns: List[str]) -> Optional[str]:
        match = re.search(label_pattern, block, re.IGNORECASE)
        if not match:
            return None
        start = match.start()
        end = len(block)
        for stop in stop_patterns:
            stop_match = re.search(stop, block[match.end():], re.IGNORECASE)
            if stop_match:
                end = min(end, match.end() + stop_match.start())
        return block[start:end].strip()

    def extract_current_year_credit_quality_metrics(self, html: str) -> Tuple[Dict[str, Optional[float]], Dict[str, Any]]:
        text = self.text_from_html(html)
        lower = text.lower()
        metrics = {"NCO": None, "ACL": None, "LOANS": None, "NPA": None}
        evidence = {}

        idx = lower.find("credit quality metrics")
        if idx < 0:
            return metrics, evidence

        balance_block_start = max(0, idx - 1200)
        block_end = min(len(text), idx + 1800)
        balance_block = text[balance_block_start:block_end]
        credit_block = text[idx:block_end]

        row_specs = {
            "LOANS": (
                balance_block,
                r"\bLoans\b",
                [
                    r"\bTotal assets\b",
                    r"\bDeposits\b",
                    r"\bLong-term debt\b",
                    r"\bCommon stockholders",
                    r"\bTotal stockholders",
                    r"\bEmployees\b",
                    r"\bHeadcount\b",
                    r"\bCredit quality metrics\b",
                ],
            ),
            "ACL": (
                credit_block,
                r"\bAllowances?\s+for\s+(?:credit\s+losses|loan\s+losses\s+and\s+lending-related\s+commitments)\b",
                [
                    r"\bAllowance for loan losses to total retained loans\b",
                    r"\bNonperforming assets\b",
                    r"\bNet charge-offs\b",
                    r"\bNet charge-off rate\b",
                ],
            ),
            "NPA": (
                credit_block,
                r"\bNonperforming assets\b",
                [
                    r"\bNet charge-offs\b",
                    r"\bNet charge-off rate\b",
                    r"\bAs of\b",
                    r"\([a-z]\)",
                ],
            ),
            "NCO": (
                credit_block,
                r"\bNet charge-offs\b",
                [
                    r"\bNet charge-off rate\b",
                    r"\bAs of\b",
                    r"\([a-z]\)",
                ],
            ),
        }

        for metric, (source_block, label, stops) in row_specs.items():
            row = self.get_row_after_label(source_block, label, stops)
            if not row:
                continue
            row_without_label = re.sub(label, "", row, count=1, flags=re.IGNORECASE).strip()
            value = self.parse_first_number(row_without_label)
            if value is None:
                continue
            metrics[metric] = self.normalize_value(value, "millions")
            evidence[metric] = {
                "source": "10-K Credit quality metrics / selected balance sheet block",
                "row": row[:300],
                "current_year_value_used": value,
                "unit": "millions; normalized to billions",
            }

        if metrics["LOANS"] is None:
            loan_match = re.search(r"\bLoans\s+\$?\s*(\d[\d,]*(?:\.\d+)?)\s+\$?\s*\d", balance_block, re.IGNORECASE)
            if loan_match:
                value = self.clean_number(loan_match.group(1))
                if value is not None:
                    metrics["LOANS"] = self.normalize_value(value, "millions")
                    loan_row_start = max(0, loan_match.start() - 10)
                    loan_row_end = min(len(balance_block), loan_match.end() + 80)
                    evidence["LOANS"] = {
                        "source": "10-K selected balance sheet data block",
                        "row": balance_block[loan_row_start:loan_row_end].strip()[:300],
                        "current_year_value_used": value,
                        "unit": "millions; normalized to billions",
                    }

        nco_rate_row = self.get_row_after_label(
            credit_block,
            r"\bNet charge-off rate\b",
            [r"\bAs of\b", r"\([a-z]\)", r"\bRefer to\b"],
        )
        if nco_rate_row:
            rate_value = self.parse_first_percentage(re.sub(r"\bNet charge-off rate\b", "", nco_rate_row, count=1, flags=re.IGNORECASE))
            if rate_value is not None:
                evidence["NCO_rate_pct"] = {
                    "source": "10-K Credit quality metrics block",
                    "row": nco_rate_row[:300],
                    "current_year_value_used": rate_value,
                    "unit": "percentage",
                }

        allowance_ratio_row = self.get_row_after_label(
            credit_block,
            r"\bAllowance for loan losses to total retained loans\b",
            [r"\bNonperforming assets\b", r"\bNet charge-offs\b", r"\bNet charge-off rate\b"],
        )
        if allowance_ratio_row:
            ratio_value = self.parse_first_percentage(
                re.sub(r"\bAllowance for loan losses to total retained loans\b", "", allowance_ratio_row, count=1, flags=re.IGNORECASE)
            )
            if ratio_value is not None:
                evidence["Allowance_to_loans_pct"] = {
                    "source": "10-K Credit quality metrics block",
                    "row": allowance_ratio_row[:300],
                    "current_year_value_used": ratio_value,
                    "unit": "percentage",
                }

        return metrics, evidence

    def find_metric_in_table(self, df: pd.DataFrame, metric_keywords: List[str],
                             unit: str, min_value: float = None) -> Optional[float]:
        df = df.fillna("")
        results = []
        for row_idx, row in df.iterrows():
            row_text = " ".join(map(str, row)).lower()
            if all(kw.lower() in row_text for kw in metric_keywords):
                for col_idx, cell in enumerate(row):
                    value = self.clean_number(cell)
                    if value is None:
                        continue
                    normalized = self.normalize_value(value, unit)
                    if min_value and normalized is not None:
                        if normalized < min_value:
                            continue
                    results.append({
                        'value': normalized or value,
                        'row': row_idx,
                        'col': col_idx,
                        'raw': value,
                        'unit': unit
                    })
        if results:
            positive = [r['value'] for r in results if r['value'] is not None and r['value'] > 0]
            return positive[0] if positive else None
        return None

    def extract_metrics(self, html: str) -> Dict:
        credit_quality_metrics, evidence = self.extract_current_year_credit_quality_metrics(html)
        if all(credit_quality_metrics.get(k) is not None for k in ["NCO", "ACL", "LOANS", "NPA"]):
            self.last_evidence = evidence
            return credit_quality_metrics

        tables = self.extract_tables(html)
        metrics = {"NCO": None, "ACL": None, "LOANS": None, "NPA": None}

        for table_idx, df in enumerate(tables):
            if df.empty:
                continue
            table_text = self.table_to_text(df)
            unit = self.detect_unit(table_text)

            if metrics["NCO"] is None:
                for keywords in [["net", "charge", "off"], ["charge", "off", "loss"]]:
                    if all(kw in table_text for kw in keywords):
                        value = self.find_metric_in_table(df, keywords, unit, min_value=0.1)
                        if value:
                            metrics["NCO"] = value
                            break

            if metrics["ACL"] is None:
                for keywords in [["allowances", "credit", "losses"], ["allowances", "loan", "losses"], ["lending-related", "commitments"]]:
                    if all(kw in table_text for kw in keywords):
                        value = self.find_metric_in_table(df, keywords, unit, min_value=5)
                        if value:
                            metrics["ACL"] = value
                            break

            if metrics["LOANS"] is None:
                for keywords in [["total", "loan"], ["loan", "portfolio"], ["loans"]]:
                    if all(kw in table_text for kw in keywords):
                        value = self.find_metric_in_table(df, keywords, unit, min_value=100)
                        if value:
                            metrics["LOANS"] = value
                            break

            if metrics["NPA"] is None:
                for keywords in [["nonaccrual", "loan"], ["non", "accrual"], ["npa"], ["nonperforming"]]:
                    if any(kw in table_text for kw in keywords):
                        value = self.find_metric_in_table(df, keywords, unit, min_value=0.5)
                        if value:
                            metrics["NPA"] = value
                            break
        fallback_metrics = self.extract_metrics_from_text(html)
        for key, value in fallback_metrics.items():
            if metrics.get(key) is None and value is not None:
                metrics[key] = value
        self.last_evidence = evidence
        return metrics

    def extract_metrics_from_text(self, html: str) -> Dict:
        soup = BeautifulSoup(html, 'html.parser')
        text = soup.get_text(" ", strip=True)
        text = re.sub(r"\s+", " ", text)
        lower = text.lower()

        patterns = {
            "NCO": [
                r"net\s+charge[-\s]?offs?.{0,120}?(\$?\(?[\d,]+(?:\.\d+)?\)?)",
                r"charge[-\s]?offs?.{0,120}?(\$?\(?[\d,]+(?:\.\d+)?\)?)",
            ],
            "ACL": [
                r"allowance\s+for\s+credit\s+losses?.{0,120}?(\$?\(?[\d,]+(?:\.\d+)?\)?)",
                r"allowance\s+for\s+loan\s+losses?.{0,120}?(\$?\(?[\d,]+(?:\.\d+)?\)?)",
            ],
            "LOANS": [
                r"total\s+loans?.{0,120}?(\$?\(?[\d,]+(?:\.\d+)?\)?)",
                r"loans\s+retained.{0,120}?(\$?\(?[\d,]+(?:\.\d+)?\)?)",
            ],
            "NPA": [
                r"nonperforming\s+assets?.{0,120}?(\$?\(?[\d,]+(?:\.\d+)?\)?)",
                r"nonaccrual\s+loans?.{0,120}?(\$?\(?[\d,]+(?:\.\d+)?\)?)",
            ],
        }

        unit = self.detect_unit(lower)
        extracted = {}
        for metric, metric_patterns in patterns.items():
            candidates = []
            for pattern in metric_patterns:
                for match in re.findall(pattern, lower, re.IGNORECASE):
                    value = self.clean_number(match)
                    normalized = self.normalize_value(value, unit)
                    if normalized is not None and normalized > 0:
                        candidates.append(normalized)
            extracted[metric] = max(candidates) if candidates else None
        return extracted

    def calculate_ratios(self, metrics: Dict) -> Dict:
        result = metrics.copy()
        nco = metrics.get("NCO")
        npa = metrics.get("NPA")
        acl = metrics.get("ACL")
        loans = metrics.get("LOANS")

        result["NCO_rate_pct"] = (nco / loans) * 100 if nco and loans and loans > 0 else None
        result["NPA_ratio_pct"] = (npa / loans) * 100 if npa and loans and loans > 0 else None
        result["ACL_to_NPA_ratio"] = acl / npa if acl and npa and npa > 0 else None
        result["ACL_to_NCO_ratio"] = acl / nco if acl and nco and nco > 0 else None
        evidence = getattr(self, "last_evidence", {})
        if evidence.get("NCO_rate_pct", {}).get("current_year_value_used") is not None:
            result["NCO_rate_pct"] = evidence["NCO_rate_pct"]["current_year_value_used"]
        if evidence.get("Allowance_to_loans_pct", {}).get("current_year_value_used") is not None:
            result["Allowance_to_loans_pct"] = evidence["Allowance_to_loans_pct"]["current_year_value_used"]
        return result

    def parse_html(self, html: str) -> Dict:
        self.last_evidence = {}
        bank, year = self.detect_bank_and_year(html)
        raw_metrics = self.extract_metrics(html)
        final_metrics = self.calculate_ratios(raw_metrics)
        return {
            "bank": bank or "Unknown",
            "year": year or 0,
            "tables_processed": len(self.extract_tables(html)),
            "raw_extracted": raw_metrics,
            "normalized": final_metrics,
            "source_evidence": self.last_evidence,
            "success": any(raw_metrics.values())
        }
