import os
import json
import tempfile
import zipfile
import io
from datetime import datetime
from flask import Flask, request, jsonify, send_file, render_template
from flask_cors import CORS
from dotenv import load_dotenv
import pandas as pd

load_dotenv()

from banking_classification import run_news_analysis
from direct_html_parser import DirectHTMLParser
from earnings_call import process_single_pdf, aggregate_articles
from annual_reports import process_multiple_annual_report_pdfs

app = Flask(__name__)
CORS(app)


def clean_year(year):
    try:
        if year is None or year == "":
            return "Unknown"
        return str(int(year))
    except Exception:
        return str(year)


def fmt_value(value, decimals=2):
    if value is None or value == "":
        return ""
    try:
        return f"{float(value):.{decimals}f}"
    except Exception:
        return str(value)


def serialize(obj):
    if hasattr(obj, "item"):
        return obj.item()
    if hasattr(obj, "tolist"):
        return obj.tolist()
    return str(obj)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/analyze/10k", methods=["POST"])
def analyze_10k():
    data = request.json
    urls = data.get("urls", [])
    if not urls:
        return jsonify({"error": "No URLs provided"}), 400

    parser = DirectHTMLParser()
    results_10k = []
    import requests as req

    for url in urls:
        try:
            headers = {"User-Agent": "Mozilla/5.0 Financial Analysis App contact@example.com"}
            response = req.get(url, headers=headers, timeout=30)
            response.raise_for_status()
            result = parser.parse_html(response.text)
            result["url"] = url
            results_10k.append(result)
        except Exception as e:
            results_10k.append({"url": url, "error": str(e), "success": False})

    return jsonify({"results": results_10k})


@app.route("/api/analyze/news", methods=["POST"])
def analyze_news():
    data = request.json
    urls = data.get("urls", [])
    if not urls:
        return jsonify({"error": "No URLs provided"}), 400

    analysis = run_news_analysis(urls)
    return jsonify(analysis)


@app.route("/api/analyze/annual-reports", methods=["POST"])
def analyze_annual_reports():
    if "files" not in request.files:
        return jsonify({"error": "No files provided"}), 400

    temp_paths = []
    try:
        for f in request.files.getlist("files"):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                f.save(tmp.name)
                temp_paths.append(tmp.name)

        analysis = process_multiple_annual_report_pdfs(temp_paths, entity="Annual_Report")
        return jsonify(analysis)
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        for p in temp_paths:
            try:
                os.unlink(p)
            except Exception:
                pass


@app.route("/api/analyze/earnings", methods=["POST"])
def analyze_earnings():
    if "files" not in request.files:
        return jsonify({"error": "No files provided"}), 400

    articles = []
    for f in request.files.getlist("files"):
        file_bytes = f.read()
        article = process_single_pdf(file_bytes, f.filename)
        articles.append(article)

    aggregated = aggregate_articles(articles)
    return jsonify({"aggregated": aggregated, "articles": articles})


@app.route("/api/download", methods=["POST"])
def download_results():
    data = request.json
    results = data.get("results", {})

    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("analysis_results.json", json.dumps(results, indent=2, default=serialize))
        for key in ["form_10k", "news", "annual_reports", "earnings", "earnings_raw"]:
            if key in results:
                zf.writestr(f"{key}_results.json", json.dumps(results[key], indent=2, default=serialize))

    zip_buffer.seek(0)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return send_file(
        zip_buffer,
        mimetype="application/zip",
        as_attachment=True,
        download_name=f"Financial_Analysis_{timestamp}.zip"
    )


if __name__ == "__main__":
    app.run(debug=True, port=5000)
