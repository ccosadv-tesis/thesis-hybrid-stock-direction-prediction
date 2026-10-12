import os
import sys
import hashlib
import yaml
import pandas as pd
from pathlib import Path
from datetime import datetime


PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.append(str(PROJECT_ROOT))

from src.pipeline.modules.p03_newsapi_provider import (
    fetch_newsapi_articles,
    NEWS_EVENTS_COLUMNS,
)

from src.common.universe import get_max_api_calls_per_run, get_target_tickers


def load_yaml(file_path: str) -> dict:
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"No existe el archivo: {file_path}")

    with open(file_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def build_news_id(row: pd.Series) -> str:
    raw_value = "|".join([
        str(row.get("source", "")),
        str(row.get("ticker", "")),
        str(row.get("published_date", "")),
        str(row.get("title", "")),
        str(row.get("url", "")),
    ])

    return hashlib.md5(raw_value.encode("utf-8")).hexdigest()


def normalize_existing_file(file_path: str) -> pd.DataFrame:
    if not os.path.exists(file_path):
        return pd.DataFrame(columns=NEWS_EVENTS_COLUMNS)

    df = pd.read_csv(file_path)

    for col in NEWS_EVENTS_COLUMNS:
        if col not in df.columns:
            df[col] = ""

    df = df[NEWS_EVENTS_COLUMNS].copy()

    return df


def get_enabled_sources(sources_config: dict) -> dict:
    sources = sources_config.get("sources", {})

    return {
        source_name: source_config
        for source_name, source_config in sources.items()
        if source_config.get("enabled", False)
    }


def download_from_newsapi(
    source_config: dict,
    queries_config: dict,
) -> pd.DataFrame:
    records = []

    active_tickers = get_target_tickers()
    max_api_calls = get_max_api_calls_per_run()
    api_calls_used = 0
    limit_reached = False

    print("Tickers activos para NewsAPI:", active_tickers)
    print("Máximo de consultas por ejecución:", max_api_calls)

    for ticker in active_tickers:
        ticker = str(ticker).upper().strip()
        ticker_config = queries_config.get(ticker, {})

        if not ticker_config:
            print(
                f"AVISO: no existen consultas configuradas para {ticker}."
            )
            continue

        company_name = ticker_config.get("company_name", ticker)

        for event_category, query_terms in ticker_config.items():
            if event_category == "company_name":
                continue

            if not isinstance(query_terms, list):
                continue

            for query_term in query_terms:
                if api_calls_used >= max_api_calls:
                    print(
                        "Límite máximo de consultas alcanzado: "
                        f"{api_calls_used}/{max_api_calls}"
                    )
                    limit_reached = True
                    break

                api_calls_used += 1

                print(
                    f"NewsAPI | {ticker} | {event_category} | "
                    f"query='{query_term}' | "
                    f"consulta {api_calls_used}/{max_api_calls}"
                )

                try:
                    query_records = fetch_newsapi_articles(
                        ticker=ticker,
                        company_name=company_name,
                        event_category=event_category,
                        query_term=query_term,
                        source_config=source_config,
                    )

                    records.extend(query_records)

                    print(
                        f"  Artículos obtenidos: {len(query_records)}"
                    )

                except Exception as exc:
                    print(
                        f"  ERROR en query '{query_term}': {exc}"
                    )

            if limit_reached:
                break

        if limit_reached:
            break

    print(
        "Consultas NewsAPI utilizadas:",
        f"{api_calls_used}/{max_api_calls}",
    )

    if not records:
        return pd.DataFrame(columns=NEWS_EVENTS_COLUMNS)

    return pd.DataFrame(records)


def main():
    sources_file = "config/news_sources.yaml"
    queries_file = "config/news_queries.yaml"
    output_file = "data/runtime/raw/news/news_events.csv"

    os.makedirs("data/runtime/raw/news", exist_ok=True)

    print("=== DESCARGA AUTOMÁTICA DE NOTICIAS Y EVENTOS ===")
    print(f"Inicio: {datetime.now()}")

    sources_config = load_yaml(sources_file)
    queries_config = load_yaml(queries_file)

    enabled_sources = get_enabled_sources(sources_config)

    print(f"Fuentes activas: {list(enabled_sources.keys())}")

    if not enabled_sources:
        print("No hay fuentes activas. No se descargaron noticias.")
        return

    all_new_dataframes = []

    if "newsapi" in enabled_sources:
        newsapi_df = download_from_newsapi(
            source_config=enabled_sources["newsapi"],
            queries_config=queries_config,
        )
        all_new_dataframes.append(newsapi_df)

    if not all_new_dataframes:
        print("No se generaron dataframes nuevos.")
        return

    new_df = pd.concat(all_new_dataframes, ignore_index=True)

    for col in NEWS_EVENTS_COLUMNS:
        if col not in new_df.columns:
            new_df[col] = ""

    new_df = new_df[NEWS_EVENTS_COLUMNS].copy()

    if new_df.empty:
        print("No se obtuvieron artículos nuevos.")
        return

    existing_df = normalize_existing_file(output_file)

    combined_df = pd.concat([existing_df, new_df], ignore_index=True)

    combined_df["news_id"] = combined_df.apply(build_news_id, axis=1)

    combined_df = combined_df.drop_duplicates(subset=["news_id"]).copy()

    combined_df = combined_df.sort_values(
        ["ticker", "published_date", "published_time", "source", "title"]
    ).reset_index(drop=True)

    combined_df.to_csv(output_file, index=False)

    print("\n=== RESUMEN DESCARGA ===")
    print(f"Archivo actualizado: {output_file}")
    print(f"Filas nuevas descargadas antes de deduplicar: {len(new_df)}")
    print(f"Filas totales acumuladas después de deduplicar: {len(combined_df)}")

    print("\nFilas por ticker:")
    print(combined_df.groupby("ticker").size())

    print("\nFilas por categoría:")
    print(combined_df.groupby("event_category").size())

    print("\nProceso terminado correctamente.")


if __name__ == "__main__":
    main()
