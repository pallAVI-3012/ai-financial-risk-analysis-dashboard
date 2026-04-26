# FinSight — Financial Analysis Platform
### Professional Dashboard (Flask + Chart.js)

A modern, professional dashboard replacing the Streamlit interface.  
Features dark-gold design, interactive charts, risk scoring, and sector heatmaps.

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure API Keys

Edit the `.env` file:

```env
OPENAI_API_KEY=your-openai-api-key-here
```

### 3. Run the Server

```bash
python server.py
```

Then open your browser at: **http://localhost:5000**

---

## 📁 Project Structure

```
financial_dashboard/
├── server.py                    # Flask API server (replaces app.py)
├── requirements.txt             # Python dependencies
├── .env                         # API keys
├── templates/
│   └── index.html              # Full dashboard UI (single file)
├── banking_classification.py    # News sentiment engine
├── direct_html_parser.py        # 10-K HTML extractor
├── earnings_call.py             # Earnings call PDF analyzer
├── annual_reports.py            # Annual report PDF processor
└── banking_classification_prompt.txt
```

---

## 🎯 Features

### Dashboard Modules
| Module | Input | Output |
|--------|-------|--------|
| **10-K Filings** | SEC EDGAR HTML URLs | Credit metrics (NCO, ACL, NPA, Loans) + charts |
| **News Analysis** | Article URLs | Risk scores, sentiment, entity detection |
| **Annual Reports** | PDF uploads | Multi-year financial metrics, ROA/ROE/CET1 |
| **Earnings Calls** | PDF uploads | Risk scoring, sector heatmap, indicator breakdown |

### Visualizations
- **Risk Score Gauges** — Per-entity composite risk scoring (0–100)
- **Bar/Line Charts** — Year-over-year metric trends
- **Sector Heatmap** — Color-coded frequency maps for risk sectors
- **Tone Donut Chart** — Sentiment distribution across articles
- **Executive Summary** — Cross-source risk alerts and entity overview

---

## 🔧 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Dashboard UI |
| `POST` | `/api/analyze/10k` | Analyze 10-K HTML URLs |
| `POST` | `/api/analyze/news` | Analyze news article URLs |
| `POST` | `/api/analyze/annual-reports` | Process annual report PDFs |
| `POST` | `/api/analyze/earnings` | Process earnings call PDFs |
| `POST` | `/api/download` | Download results as ZIP |

---

## ⚙️ Requirements

- Python 3.8+
- OpenAI API key (for news analysis and annual reports)
- Internet connection (for 10-K URL fetching and news extraction)
