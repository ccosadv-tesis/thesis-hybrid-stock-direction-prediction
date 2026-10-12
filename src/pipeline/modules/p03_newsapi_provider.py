import os
import time
import requests
import pandas as pd
from datetime import datetime, timedelta
from dotenv import load_dotenv

from src.common.universe import get_company_relevance_terms


NEWS_EVENTS_COLUMNS = [
    "news_id",
    "published_date",
    "published_time",
    "ticker",
    "company_name",
    "source",
    "title",
    "summary",
    "url",
    "event_category",
    "event_scope",
    "relevance_score",
    "sentiment_label",
    "sentiment_score",
]


POSITIVE_TERMS = [
    "growth", "strong", "record", "beat", "beats", "surge", "surges",
    "rise", "rises", "up", "gain", "gains", "positive", "demand",
    "expansion", "upgrade", "outperform", "profit", "profits"
]

NEGATIVE_TERMS = [
    "fall", "falls", "drop", "drops", "decline", "declines", "weak",
    "miss", "misses", "lawsuit", "probe", "investigation", "antitrust",
    "ban", "restriction", "shortage", "delay", "risk", "loss",
    "losses", "down"
]

REQUIRED_TERMS_BY_TICKER = {
    ticker: [
        str(term).lower().strip()
        for term in terms
        if str(term).strip()
    ]
    for ticker, terms in get_company_relevance_terms(
        scope="pipeline"
    ).items()
}

def get_newsapi_key() -> str:
    load_dotenv()
    api_key = os.getenv("NEWSAPI_API_KEY")

    if not api_key:
        raise ValueError(
            "No se encontró NEWSAPI_API_KEY en el archivo .env. "
            "Crea .env y añade NEWSAPI_API_KEY=tu_api_key."
        )

    return api_key


def classify_sentiment(text: str) -> tuple[str, float]:
    text = str(text).lower()

    positive_hits = sum(1 for term in POSITIVE_TERMS if term in text)
    negative_hits = sum(1 for term in NEGATIVE_TERMS if term in text)

    if positive_hits > negative_hits:
        score = min(0.9, 0.3 + 0.1 * positive_hits)
        return "positive", score

    if negative_hits > positive_hits:
        score = max(-0.9, -0.3 - 0.1 * negative_hits)
        return "negative", score

    return "neutral", 0.0


def map_event_scope(event_category: str) -> str:
    category = str(event_category).lower().strip()

    if category in ["company", "earnings", "financial_news"]:
        return "corporate"

    if category in ["technology", "sector", "cloud"]:
        return "sector"

    if category in ["regulatory", "regulation"]:
        return "regulatory"

    if category in ["geopolitical", "country_risk"]:
        return "geopolitical"

    if category in ["macro"]:
        return "macro"

    if category in ["supply_chain", "weather", "climate"]:
        return "sector"

    return "corporate"


def calculate_relevance_score(article_text: str, query_text: str, ticker: str, company_name: str) -> float:
    article_text = str(article_text).lower()
    query_terms = str(query_text).lower().replace('"', "").split()

    hits = 0

    for term in query_terms:
        if len(term) > 2 and term in article_text:
            hits += 1

    if ticker.lower() in article_text:
        hits += 2

    company_tokens = str(company_name).lower().replace(".", "").split()

    for token in company_tokens:
        if len(token) > 2 and token in article_text:
            hits += 1

    score = min(1.0, 0.25 + hits * 0.10)
    return round(score, 2)


def build_query(query_term: str) -> str:
    query_term = str(query_term).strip()

    if " " in query_term:
        return f'"{query_term}"'

    return query_term

def passes_ticker_relevance_filter(article_text: str, ticker: str) -> bool:
    article_text = str(article_text).lower()
    ticker = str(ticker).upper().strip()
    required_terms = REQUIRED_TERMS_BY_TICKER.get(ticker, [])

    if not required_terms:
        return True

    return any(term in article_text for term in required_terms)

def fetch_newsapi_articles(
    ticker: str,
    company_name: str,
    event_category: str,
    query_term: str,
    source_config: dict,
    from_date=None,
    to_date=None,
) -> list[dict]:
    api_key = get_newsapi_key()

    base_url = source_config.get("base_url", "https://newsapi.org/v2/everything")
    language = source_config.get("language", "en")
    page_size = int(source_config.get("page_size", 100))
    max_pages = int(source_config.get("max_pages_per_query", 1))
    lookback_days = int(source_config.get("lookback_days", 30))

    if to_date is None:
        to_date_value = datetime.utcnow().date()
    else:
        to_date_value = pd.to_datetime(to_date).date()

    if from_date is None:
        from_date_value = to_date_value - timedelta(days=lookback_days)
    else:
        from_date_value = pd.to_datetime(from_date).date()

    q = build_query(query_term)

    all_records = []

    for page in range(1, max_pages + 1):
        params = {
            "q": q,
            "from": from_date_value.isoformat(),
            "to": to_date_value.isoformat(),
            "language": language,
            "sortBy": "publishedAt",
            "pageSize": page_size,
            "page": page,
            "apiKey": api_key,
        }

        response = requests.get(base_url, params=params, timeout=30)

        if response.status_code != 200:
            raise RuntimeError(
                f"Error NewsAPI {response.status_code}: {response.text}"
            )

        payload = response.json()

        if payload.get("status") != "ok":
            raise RuntimeError(f"Respuesta no OK de NewsAPI: {payload}")

        articles = payload.get("articles", [])

        if not articles:
            break

        for article in articles:
            published_at = article.get("publishedAt")

            if not published_at:
                continue

            published_dt = pd.to_datetime(published_at, errors="coerce")

            if pd.isna(published_dt):
                continue

            source_name = ""
            if isinstance(article.get("source"), dict):
                source_name = article.get("source", {}).get("name", "")

            excluded_sources = source_config.get("excluded_sources", [])

            if source_name in excluded_sources:
                continue

            title = article.get("title", "") or ""
            description = article.get("description", "") or ""
            content = article.get("content", "") or ""
            url = article.get("url", "") or ""

            combined_text = f"{title} {description} {content}"

            if not passes_ticker_relevance_filter(combined_text, ticker):
                continue

            sentiment_label, sentiment_score = classify_sentiment(combined_text)

            relevance_score = calculate_relevance_score(
                article_text=combined_text,
                query_text=query_term,
                ticker=ticker,
                company_name=company_name,
            )

            min_relevance_score = float(source_config.get("min_relevance_score", 0.0))

            if relevance_score < min_relevance_score:
                continue

            record = {
                "news_id": "",
                "published_date": published_dt.strftime("%Y-%m-%d"),
                "published_time": published_dt.strftime("%H:%M:%S"),
                "ticker": ticker,
                "company_name": company_name,
                "source": f"newsapi:{source_name}",
                "title": title,
                "summary": description,
                "url": url,
                "event_category": event_category,
                "event_scope": map_event_scope(event_category),
                "relevance_score": relevance_score,
                "sentiment_label": sentiment_label,
                "sentiment_score": sentiment_score,
            }

            all_records.append(record)

        time.sleep(0.2)

    return all_records