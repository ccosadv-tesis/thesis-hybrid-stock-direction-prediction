import os
import sys
import time
import hashlib
import argparse
from pathlib import Path
from datetime import datetime, timedelta

import pandas as pd
from google.cloud import bigquery


PROJECT_ROOT = Path(__file__).resolve().parents[3]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.universe import get_target_tickers, get_historical_start_date


PRICES_FILE = PROJECT_ROOT / "data" / "expansion" / "processed" / "prices_daily_target.csv"

OUTPUT_FILE = PROJECT_ROOT / "data" / "expansion" / "raw" / "news" / "news_events_gdelt_target.csv"
CONTROL_FILE = PROJECT_ROOT / "data" / "control" / "target_gdelt_bigquery_backfill_status.csv"

DIAGNOSTIC_DIR = PROJECT_ROOT / "reports" / "expansion" / "gdelt_bigquery_diagnostics"

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
CONTROL_FILE.parent.mkdir(parents=True, exist_ok=True)
DIAGNOSTIC_DIR.mkdir(parents=True, exist_ok=True)

PROJECT_ID = os.environ.get("GOOGLE_CLOUD_PROJECT")

MIN_RELEVANCE_SCORE = 0.85
DEFAULT_BLOCK_DAYS = 1
DEFAULT_LIMIT_PER_BLOCK = 50000

# Estos tickers ya tienen histórico descargado desde 2024-01-01
# en el pipeline original. Por tanto, este backfill target solo debe
# completar sus años faltantes anteriores a esa fecha.
EXISTING_TEXT_EVENT_COVERAGE_START = {
    "AAPL": "2024-01-01",
    "MSFT": "2024-01-01",
    "NVDA": "2024-01-01",
}


FINANCIAL_SOURCES = [
    "yahoo.com", "finance.yahoo.com", "seekingalpha.com", "marketwatch.com",
    "benzinga.com", "investors.com", "investing.com", "reuters.com",
    "bloomberg.com", "cnbc.com", "forbes.com", "financialpost.com",
    "thestreet.com", "barrons.com", "wsj.com", "fool.com", "nasdaq.com",
    "sharecast.com", "investorplace.com"
]

TECH_SOURCES = [
    "theregister.com", "engadget.com", "techcrunch.com", "theverge.com",
    "tweaktown.com", "tomshardware.com", "mactech.com", "9to5mac.com",
    "pcmag.com", "theinformation.com", "wired.com", "arstechnica.com"
]

BAD_SOURCE_PATTERNS = [
    "nvdaily.com",
    "forum.",
    "blog.",
    "spotlightnews.com",
    "dailycaller.com",
    "dailymail.co.uk",
    "thisismoney.co.uk",
    "oilprice.com",
    "americanthinker.com",
]

GENERIC_MARKET_PATTERNS = [
    "stock-market-today",
    "wall-street",
    "asian-markets",
    "market-report",
    "magnificent-7",
    "stocks-mostly",
    "sptsx",
    "dow-jones-futures",
]


TARGET_PATTERNS = {
    "AAPL": {
        "match_regex": r"\bapple inc\b|\baapl\b|apple stock|apple earnings|apple revenue|iphone production|app store regulation|apple antitrust|tim cook apple",
        "url_terms": ["apple", "aapl", "iphone", "app-store", "tim-cook"],
        "org_terms": ["apple inc", "apple"],
    },
    "MSFT": {
        "match_regex": r"\bmicrosoft corporation\b|\bmicrosoft\b|\bmsft\b|microsoft stock|microsoft earnings|microsoft revenue|azure growth|microsoft cloud|microsoft copilot|microsoft openai|satya nadella",
        "url_terms": ["microsoft", "msft", "azure", "copilot", "openai", "satya"],
        "org_terms": ["microsoft corporation", "microsoft"],
    },
    "NVDA": {
        "match_regex": r"\bnvidia corporation\b|\bnvidia\b|\bnvda\b|nvidia stock|nvidia earnings|nvidia revenue|nvidia blackwell|nvidia ai chips|ai chip demand|tsmc nvidia|semiconductor export controls|jensen huang",
        "url_terms": ["nvidia", "nvda", "blackwell", "gpu", "jensen-huang", "ai-chip"],
        "org_terms": ["nvidia corporation", "nvidia"],
    },
    "AMZN": {
        "match_regex": r"\bamazon\.com inc\b|\bamazon\b|\bamzn\b|amazon stock|amazon earnings|amazon revenue|aws growth|amazon web services|amazon prime|andy jassy",
        "url_terms": ["amazon", "amzn", "aws", "amazon-web-services", "prime", "andy-jassy"],
        "org_terms": ["amazon.com inc", "amazon"],
    },
    "GOOGL": {
        "match_regex": r"\balphabet inc\b|\balphabet\b|\bgoogle\b|\bgoogl\b|google stock|alphabet earnings|google earnings|google cloud|youtube revenue|gemini ai|sundar pichai",
        "url_terms": ["alphabet", "google", "googl", "google-cloud", "youtube", "gemini", "sundar-pichai"],
        "org_terms": ["alphabet inc", "alphabet", "google"],
    },
    "META": {
        "match_regex": r"\bmeta platforms\b|\bfacebook\b|\binstagram\b|\bwhatsapp\b|\bmark zuckerberg\b|meta stock|meta earnings|meta revenue|meta platforms stock|meta platforms earnings|facebook parent|metaverse",
        "url_terms": ["meta-platforms", "facebook", "instagram", "whatsapp", "zuckerberg", "metaverse"],
        "org_terms": ["meta platforms", "facebook"],
    },
    "AVGO": {
        "match_regex": r"\bbroadcom inc\b|\bbroadcom\b|\bavgo\b|broadcom stock|broadcom earnings|broadcom revenue|broadcom vmware|vmware acquisition|semiconductor broadcom",
        "url_terms": ["broadcom", "avgo", "vmware", "semiconductor"],
        "org_terms": ["broadcom inc", "broadcom", "vmware"],
    },
    "TSLA": {
        "match_regex": r"\btesla inc\b|\btesla\b|\btsla\b|tesla stock|tesla earnings|tesla revenue|electric vehicles|tesla deliveries|gigafactory|elon musk tesla",
        "url_terms": ["tesla", "tsla", "electric-vehicles", "gigafactory", "elon-musk"],
        "org_terms": ["tesla inc", "tesla"],
    },
    "AMD": {
        "match_regex": r"\badvanced micro devices\b|\bamd\b|amd stock|amd earnings|amd revenue|ryzen|epyc|instinct gpu|lisa su|amd ai chips",
        "url_terms": ["amd", "advanced-micro-devices", "ryzen", "epyc", "instinct", "lisa-su"],
        "org_terms": ["advanced micro devices", "amd"],
    },
    "NFLX": {
        "match_regex": r"\bnetflix inc\b|\bnetflix\b|\bnflx\b|netflix stock|netflix earnings|netflix revenue|subscriber growth|streaming competition|content spending",
        "url_terms": ["netflix", "nflx", "streaming", "subscribers", "content-spending"],
        "org_terms": ["netflix inc", "netflix"],
    },
}


TICKER_URL_EXCLUSION_TERMS = {
    "AMZN": [
        "amazon-of-africa",
        "amazon-rainforest",
        "amazon-river",
        "amazon-jungle",
    ],
    "AAPL": [
        "apple-pie",
        "apple-cider",
        "big-apple",
    ],
    "META": [
        "metadata",
        "metals",
        "metastatic",
        "metabolism",
    ],
    "GOOGL": [
        "google-trends",
        "google-trend",
        "googled",
    ],
}

CONTEXT_TERMS = [
    "stock", "shares", "nasdaq", "earnings", "revenue", "profit",
    "forecast", "guidance", "downgrade", "upgrade", "analyst",
    "antitrust", "regulation", "lawsuit", "export", "restriction",
    "chip", "semiconductor", "ai", "artificial intelligence", "cloud",
    "supply chain", "production", "demand", "blackwell", "gpu",
    "subscriber", "streaming", "electric vehicle", "deliveries",
    "data center", "margin", "outlook", "investor"
]


def require_project_id():
    if not PROJECT_ID:
        raise SystemExit(
            "No está definida GOOGLE_CLOUD_PROJECT.\n"
            "Ejemplo:\n"
            "export GOOGLE_CLOUD_PROJECT=tesis-gdelt-carlos"
        )


def get_end_date_from_prices():
    if not PRICES_FILE.exists():
        raise FileNotFoundError(f"No existe {PRICES_FILE}")

    prices = pd.read_csv(PRICES_FILE)

    if "date" not in prices.columns:
        raise ValueError("prices_daily_target.csv no tiene columna 'date'.")

    prices["date"] = pd.to_datetime(prices["date"], errors="coerce", utc=True).dt.tz_convert(None).dt.normalize()

    return prices["date"].max().date()


def date_blocks(start_date, end_date, block_days):
    current = pd.to_datetime(start_date).date()

    while current <= end_date:
        block_end = min(current + timedelta(days=block_days - 1), end_date)
        yield current, block_end
        current = block_end + timedelta(days=1)


def to_gdelt_datetime_start(date_value):
    return int(date_value.strftime("%Y%m%d") + "000000")


def to_gdelt_datetime_end(date_value):
    return int(date_value.strftime("%Y%m%d") + "235959")


def get_active_tickers_for_block(block_start, block_end, tickers):
    """
    Decide qué tickers deben consultarse en este bloque.

    AAPL/MSFT/NVDA:
      - se consultan antes de 2024-01-01 para completar histórico 2021-2023;
      - se omiten desde 2024-01-01 porque ya existen en el pipeline anterior.

    Resto de tickers:
      - se consultan desde 2021-01-01 hasta la fecha final.
    """
    active = []

    block_start_ts = pd.Timestamp(block_start).normalize()

    for ticker in tickers:
        existing_start = EXISTING_TEXT_EVENT_COVERAGE_START.get(ticker)

        if existing_start is None:
            active.append(ticker)
            continue

        existing_start_ts = pd.Timestamp(existing_start).normalize()

        if block_start_ts < existing_start_ts:
            active.append(ticker)

    return active


def build_case_statement(tickers):
    lines = []

    for ticker in tickers:
        pattern = TARGET_PATTERNS[ticker]["match_regex"]
        lines.append(
            f"      WHEN REGEXP_CONTAINS(search_text, r'{pattern}') THEN '{ticker}'"
        )

    return "\n".join(lines)


def build_query(start_date, end_date, tickers, limit_per_block):
    start_int = to_gdelt_datetime_start(start_date)
    end_int = to_gdelt_datetime_end(end_date)
    case_statement = build_case_statement(tickers)

    return f"""
WITH base AS (
  SELECT
    CAST(`DATE` AS STRING) AS gdelt_date,
    SourceCommonName,
    DocumentIdentifier,
    V2Organizations,
    V2Themes,
    V2Tone,
    LOWER(CONCAT(
      IFNULL(SourceCommonName, ''), ' ',
      IFNULL(DocumentIdentifier, ''), ' ',
      IFNULL(V2Organizations, ''), ' ',
      IFNULL(V2Themes, '')
    )) AS search_text,
    LOWER(IFNULL(DocumentIdentifier, '')) AS url_text,
    LOWER(IFNULL(SourceCommonName, '')) AS source_text,
    LOWER(IFNULL(V2Organizations, '')) AS org_text,
    LOWER(IFNULL(V2Themes, '')) AS theme_text
  FROM `gdelt-bq.gdeltv2.gkg_partitioned`
  WHERE DATE(_PARTITIONTIME) BETWEEN DATE('{start_date}') AND DATE('{end_date}')
    AND `DATE` BETWEEN {start_int} AND {end_int}
),
tagged AS (
  SELECT
    CASE
{case_statement}
      ELSE NULL
    END AS ticker,
    *
  FROM base
)
SELECT *
FROM tagged
WHERE ticker IS NOT NULL
LIMIT {limit_per_block}
"""


def initialize_or_update_control(start_date, end_date, block_days):
    desired_rows = []

    for block_start, block_end in date_blocks(start_date, end_date, block_days):
        desired_rows.append(
            {
                "block_start": block_start.isoformat(),
                "block_end": block_end.isoformat(),
                "block_days": block_days,
                "status": "pending",
                "attempts": 0,
                "gb_estimated": 0.0,
                "candidates": 0,
                "events_filtered": 0,
                "last_error": "",
                "updated_at": "",
            }
        )

    desired = pd.DataFrame(desired_rows)

    if CONTROL_FILE.exists():
        existing = pd.read_csv(CONTROL_FILE)

        for col in desired.columns:
            if col not in existing.columns:
                existing[col] = ""

        key_cols = ["block_start", "block_end", "block_days"]

        merged = desired.merge(
            existing,
            on=key_cols,
            how="left",
            suffixes=("", "_existing"),
        )

        for col in [
            "status",
            "attempts",
            "gb_estimated",
            "candidates",
            "events_filtered",
            "last_error",
            "updated_at",
        ]:
            existing_col = f"{col}_existing"
            if existing_col in merged.columns:
                merged[col] = merged[existing_col].combine_first(merged[col])

        control = merged[desired.columns].copy()
    else:
        control = desired.copy()

    control["status"] = control["status"].fillna("pending").astype(str)
    control["attempts"] = pd.to_numeric(control["attempts"], errors="coerce").fillna(0).astype(int)
    control["gb_estimated"] = pd.to_numeric(control["gb_estimated"], errors="coerce").fillna(0.0)
    control["candidates"] = pd.to_numeric(control["candidates"], errors="coerce").fillna(0).astype(int)
    control["events_filtered"] = pd.to_numeric(control["events_filtered"], errors="coerce").fillna(0).astype(int)
    control["last_error"] = control["last_error"].fillna("").astype(str)
    control["updated_at"] = control["updated_at"].fillna("").astype(str)

    control = control.sort_values(["block_start", "block_end"])
    control.to_csv(CONTROL_FILE, index=False)

    return control


def parse_tone(v2tone):
    try:
        return float(str(v2tone).split(",")[0])
    except Exception:
        return 0.0


def classify_sentiment(tone):
    if tone > 1:
        return "positive"
    if tone < -1:
        return "negative"
    return "neutral"


def has_any(text, terms):
    text = str(text).lower()
    return any(str(term).lower() in text for term in terms)


def source_quality(source):
    source = str(source).lower()

    if any(bad in source for bad in BAD_SOURCE_PATTERNS):
        return -0.30

    if any(src in source for src in FINANCIAL_SOURCES):
        return 0.25

    if any(src in source for src in TECH_SOURCES):
        return 0.15

    return 0.0


def relevance_score(row):
    ticker = row["ticker"]
    url = str(row["url_text"]).lower()
    source = str(row["source_text"]).lower()
    orgs = str(row["org_text"]).lower()
    themes = str(row["theme_text"]).lower()
    text = str(row["search_text"]).lower()

    score = 0.0

    target_terms = TARGET_PATTERNS.get(ticker, {})
    target_in_url = has_any(url, target_terms.get("url_terms", []))
    target_in_org = has_any(orgs, target_terms.get("org_terms", []))
    context_hits = sum(1 for term in CONTEXT_TERMS if term in text)

    if target_in_url:
        score += 0.35

    if target_in_org:
        score += 0.25

    score += min(0.25, context_hits * 0.04)
    score += source_quality(source)

    if "econ_stockmarket" in themes:
        score += 0.10

    if "tax_fncact_analyst" in themes or "tax_fncact_investor" in themes:
        score += 0.08

    if "regulation" in text or "antitrust" in text or "lawsuit" in text:
        score += 0.08

    if "semiconductor" in text or "export controls" in text or "china restrictions" in text:
        score += 0.10

    if not target_in_url and not target_in_org:
        score -= 0.35

    if has_any(url, GENERIC_MARKET_PATTERNS) and context_hits < 4:
        score -= 0.20

    if any(bad in source or bad in url for bad in BAD_SOURCE_PATTERNS):
        score -= 0.25

    return max(0.0, min(1.0, round(score, 3)))


def classify_category(row):
    text = str(row["search_text"]).lower()
    themes = str(row["theme_text"]).lower()

    if any(term in text for term in ["earnings", "revenue", "profit", "guidance", "downgrade", "upgrade", "analyst"]):
        return "company"

    if any(term in text for term in ["antitrust", "regulation", "lawsuit", "probe"]):
        return "regulatory"

    if any(term in text for term in ["export controls", "china restrictions", "sanctions"]):
        return "geopolitical"

    if any(term in text for term in ["chip", "semiconductor", "ai", "artificial intelligence", "cloud", "copilot", "blackwell", "gpu", "streaming", "electric vehicle"]):
        return "technology"

    if any(term in text for term in ["supply chain", "production", "tsmc", "foxconn", "deliveries"]):
        return "supply_chain"

    if "econ_stockmarket" in themes:
        return "company"

    return "company"


def make_news_id(row):
    raw = "|".join([
        "gdelt",
        str(row.get("ticker", "")),
        str(row.get("published_date", "")),
        str(row.get("title", "")),
        str(row.get("url", "")),
    ])
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


def direct_url_match(row):
    ticker = row["ticker"]
    url = str(row.get("url_text", "")).lower()

    terms = TARGET_PATTERNS.get(ticker, {}).get("url_terms", [])
    return has_any(url, terms)


def ticker_url_exclusion_match(row):
    ticker = row["ticker"]
    url = str(row.get("url_text", "")).lower()

    exclusions = TICKER_URL_EXCLUSION_TERMS.get(ticker, [])
    return has_any(url, exclusions)


def count_context_hits(row):
    text = str(row.get("search_text", "")).lower()
    return sum(1 for term in CONTEXT_TERMS if term in text)


def transform_to_news_events(df):
    if df.empty:
        return pd.DataFrame()

    df = df.copy()

    df["relevance_score"] = df.apply(relevance_score, axis=1)
    df["direct_url_match"] = df.apply(direct_url_match, axis=1)
    df["ticker_url_exclusion_match"] = df.apply(ticker_url_exclusion_match, axis=1)
    df["context_hits"] = df.apply(count_context_hits, axis=1)
    df["source_quality_score"] = df["source_text"].apply(source_quality)

    # Filtro de calidad v2:
    # 1. score mínimo más alto;
    # 2. exclusiones específicas;
    # 3. evidencia directa en URL/título.
    #
    # Esto reduce falsos positivos donde GDELT menciona una empresa solo como organización
    # secundaria o como comparación genérica.
    df = df[df["relevance_score"] >= MIN_RELEVANCE_SCORE].copy()
    df = df[~df["ticker_url_exclusion_match"]].copy()
    df = df[df["direct_url_match"]].copy()

    if df.empty:
        return pd.DataFrame()

    df["tone_score"] = df["V2Tone"].apply(parse_tone)
    df["sentiment_label"] = df["tone_score"].apply(classify_sentiment)
    df["event_category"] = df.apply(classify_category, axis=1)

    df["published_datetime"] = pd.to_datetime(
        df["gdelt_date"].astype(str).str[:14],
        format="%Y%m%d%H%M%S",
        errors="coerce",
    )

    df["published_date"] = df["published_datetime"].dt.date.astype(str)

    df["source"] = "gdelt:" + df["SourceCommonName"].fillna("unknown").astype(str)
    df["url"] = df["DocumentIdentifier"].fillna("").astype(str)

    df["title"] = df["url"].str.replace("https://", "", regex=False)
    df["title"] = df["title"].str.replace("http://", "", regex=False)
    df["title"] = df["title"].str.slice(0, 250)

    df["description"] = (
        "GDELT historical event | "
        + df["event_category"].astype(str)
        + " | tone="
        + df["tone_score"].round(4).astype(str)
    )

    df["event_scope"] = "historical"
    df["source_group"] = "historical_memory_news"
    df["provider"] = "gdelt_bigquery"
    df["language"] = "unknown"

    output_cols = [
        "ticker",
        "published_date",
        "published_datetime",
        "source",
        "title",
        "description",
        "url",
        "event_category",
        "event_scope",
        "sentiment_label",
        "tone_score",
        "relevance_score",
        "direct_url_match",
        "context_hits",
        "source_quality_score",
        "source_group",
        "provider",
        "language",
    ]

    out = df[output_cols].copy()
    out["news_id"] = out.apply(make_news_id, axis=1)

    return out


def append_to_output(events_df):
    if events_df.empty:
        return 0, 0

    if OUTPUT_FILE.exists():
        existing = pd.read_csv(OUTPUT_FILE)
        combined = pd.concat([existing, events_df], ignore_index=True)
    else:
        combined = events_df.copy()

    before = len(combined)
    combined = combined.drop_duplicates(subset=["news_id"]).copy()
    after = len(combined)

    combined = combined.sort_values(["published_date", "ticker", "source"]).reset_index(drop=True)
    combined.to_csv(OUTPUT_FILE, index=False)

    return before, after


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-blocks", type=int, default=5)
    parser.add_argument("--block-days", type=int, default=DEFAULT_BLOCK_DAYS)
    parser.add_argument("--limit-per-block", type=int, default=DEFAULT_LIMIT_PER_BLOCK)
    parser.add_argument("--max-gb-per-block", type=float, default=10.0)
    parser.add_argument("--sleep", type=float, default=0.5)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--start-date", type=str, default=None)
    parser.add_argument("--end-date", type=str, default=None)
    args = parser.parse_args()

    require_project_id()

    tickers = get_target_tickers()

    unsupported = [ticker for ticker in tickers if ticker not in TARGET_PATTERNS]
    if unsupported:
        raise ValueError(f"No hay patrones GDELT definidos para: {unsupported}")

    start_date = args.start_date or get_historical_start_date()
    end_date = pd.to_datetime(args.end_date).date() if args.end_date else get_end_date_from_prices()

    control = initialize_or_update_control(
        start_date=start_date,
        end_date=end_date,
        block_days=args.block_days,
    )

    eligible_statuses = ["pending"]
    if args.retry_failed:
        eligible_statuses.append("failed")

    tasks = control[control["status"].isin(eligible_statuses)].head(args.max_blocks).copy()

    print("=== DESCARGA HISTÓRICA GDELT TARGET / BIGQUERY ===")
    print("Proyecto:", PROJECT_ID)
    print("Tickers target:", tickers)
    print("Cobertura existente que NO se redescarga:", EXISTING_TEXT_EVENT_COVERAGE_START)
    print("Fecha inicio:", start_date)
    print("Fecha fin:", end_date)
    print("Block days:", args.block_days)
    print("Max blocks:", args.max_blocks)
    print("Limit per block:", args.limit_per_block)
    print("Max GB per block:", args.max_gb_per_block)
    print("Score mínimo:", MIN_RELEVANCE_SCORE)
    print("Control:", CONTROL_FILE)
    print("Salida:", OUTPUT_FILE)
    print("")
    print("Tareas elegibles:", len(control[control["status"].isin(eligible_statuses)]))
    print("Tareas a procesar:", len(tasks))

    if tasks.empty:
        print("No hay bloques pendientes.")
        return

    client = bigquery.Client(project=PROJECT_ID)

    total_candidates = 0
    total_events = 0
    completed_blocks = 0

    for idx, task in tasks.iterrows():
        block_start = pd.to_datetime(task["block_start"]).date()
        block_end = pd.to_datetime(task["block_end"]).date()

        print("")
        print("=" * 80)
        print("Bloque:", block_start, "a", block_end)
        print("=" * 80)

        try:
            active_tickers = get_active_tickers_for_block(
                block_start=block_start,
                block_end=block_end,
                tickers=tickers,
            )

            print("Tickers activos en este bloque:", active_tickers)

            if not active_tickers:
                print("No hay tickers pendientes para este bloque. Se marca como completed.")

                control.loc[idx, "status"] = "completed"
                control.loc[idx, "attempts"] = int(control.loc[idx, "attempts"]) + 1
                control.loc[idx, "gb_estimated"] = 0.0
                control.loc[idx, "candidates"] = 0
                control.loc[idx, "events_filtered"] = 0
                control.loc[idx, "last_error"] = ""
                control.loc[idx, "updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                control.to_csv(CONTROL_FILE, index=False)
                completed_blocks += 1
                continue

            query = build_query(
                start_date=block_start,
                end_date=block_end,
                tickers=active_tickers,
                limit_per_block=args.limit_per_block,
            )

            dry_config = bigquery.QueryJobConfig(
                dry_run=True,
                use_query_cache=False,
            )

            dry_job = client.query(query, job_config=dry_config)
            gb_estimated = dry_job.total_bytes_processed / (1024 ** 3)

            print("GB estimados:", round(gb_estimated, 3))

            if gb_estimated > args.max_gb_per_block:
                raise RuntimeError(
                    f"Bloque excede max_gb_per_block: {gb_estimated:.3f} GB > {args.max_gb_per_block:.3f} GB"
                )

            raw_df = client.query(query).to_dataframe()
            candidates = len(raw_df)

            print("Candidatos:", candidates)

            if candidates >= args.limit_per_block:
                print(
                    "ADVERTENCIA: candidatos alcanzaron limit_per_block. "
                    "Puede haber truncamiento de resultados en este bloque."
                )

            events_df = transform_to_news_events(raw_df)
            events_filtered = len(events_df)

            print("Eventos filtrados:", events_filtered)

            if not events_df.empty:
                print(events_df.groupby("ticker").size().to_string())
                before, after = append_to_output(events_df)
                print("Consolidado antes dedup:", before)
                print("Consolidado después dedup:", after)

            control.loc[idx, "status"] = "completed"
            control.loc[idx, "attempts"] = int(control.loc[idx, "attempts"]) + 1
            control.loc[idx, "gb_estimated"] = round(gb_estimated, 6)
            control.loc[idx, "candidates"] = candidates
            control.loc[idx, "events_filtered"] = events_filtered
            control.loc[idx, "last_error"] = ""
            control.loc[idx, "updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            total_candidates += candidates
            total_events += events_filtered
            completed_blocks += 1

        except Exception as exc:
            attempts = int(control.loc[idx, "attempts"]) + 1

            control.loc[idx, "attempts"] = attempts
            control.loc[idx, "last_error"] = str(exc)[:500]
            control.loc[idx, "updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            if attempts >= 3:
                control.loc[idx, "status"] = "failed"
            else:
                control.loc[idx, "status"] = "pending"

            print("ERROR:", exc)

        control.to_csv(CONTROL_FILE, index=False)
        time.sleep(args.sleep)

    print("")
    print("=" * 80)
    print("CORRIDA TERMINADA")
    print("=" * 80)

    control = pd.read_csv(CONTROL_FILE)

    print(control["status"].value_counts(dropna=False).to_string())
    print("")
    print("Bloques completados en esta corrida:", completed_blocks)
    print("Candidatos en esta corrida:", total_candidates)
    print("Eventos filtrados en esta corrida:", total_events)

    if OUTPUT_FILE.exists():
        final_df = pd.read_csv(OUTPUT_FILE)
        print("")
        print("Archivo generado:", OUTPUT_FILE)
        print("Eventos consolidados:", len(final_df))

        if not final_df.empty:
            print("")
            print("Por ticker:")
            print(final_df.groupby("ticker").size().to_string())

            print("")
            print("Fechas:")
            print("Min:", final_df["published_date"].min())
            print("Max:", final_df["published_date"].max())


if __name__ == "__main__":
    main()
