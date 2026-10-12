from __future__ import annotations

from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json
import time

import pandas as pd
import requests
import yaml


PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parents[3]
)

import sys

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(PROJECT_ROOT),
    )


from src.common.universe import (
    get_target_tickers,
)

from src.pipeline.modules.p03_newsapi_provider import (
    get_newsapi_key,
    build_query as build_newsapi_query,
    passes_ticker_relevance_filter,
    classify_sentiment,
    calculate_relevance_score,
    map_event_scope,
    NEWS_EVENTS_COLUMNS,
)

from src.pipeline.modules.p03_newsapi_events import (
    build_news_id,
)


RAW_EXISTING = (
    PROJECT_ROOT
    / "data/runtime/raw/news/news_events.csv"
)

SOURCES_CONFIG = (
    PROJECT_ROOT
    / "config/news_sources.yaml"
)

QUERIES_CONFIG = (
    PROJECT_ROOT
    / "config/news_queries.yaml"
)

CANDIDATE_DIR = (
    PROJECT_ROOT
    / "data/runtime/candidates"
    / "newsapi_backfill_candidate"
)

EVENTS_FILE = (
    CANDIDATE_DIR
    / "newsapi_events_candidate_t1.csv.gz"
)

INVENTORY_FILE = (
    CANDIDATE_DIR
    / "newsapi_query_inventory_t1.csv"
)

MANIFEST_FILE = (
    CANDIDATE_DIR
    / "newsapi_backfill_manifest_t1.json"
)


FROM_DATE = "2026-07-10"

# 8-ago es el último día que tratamos hoy
# como calendario completo bajo el delay
# de 24 h del plan Developer.
TO_DATE = "2026-08-08"

PAGE_SIZE = 100

EXPECTED_TICKERS = [
    "AAPL",
    "MSFT",
    "NVDA",
    "AMZN",
    "GOOGL",
    "META",
    "AVGO",
    "TSLA",
    "AMD",
    "NFLX",
]


def utc_iso():
    return datetime.now(
        timezone.utc
    ).isoformat()


def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        while True:

            chunk = handle.read(
                1024 * 1024
            )

            if not chunk:
                break

            digest.update(chunk)

    return digest.hexdigest()


def atomic_csv(
    frame,
    path,
):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temp = path.with_name(
        path.name + ".tmp"
    )

    compression = (
        "gzip"
        if path.name.endswith(".gz")
        else None
    )

    frame.to_csv(
        temp,
        index=False,
        compression=compression,
    )

    temp.replace(path)


def atomic_json(
    payload,
    path,
):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temp = path.with_name(
        path.name + ".tmp"
    )

    temp.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    temp.replace(path)


def load_yaml(path):

    return yaml.safe_load(
        path.read_text(
            encoding="utf-8"
        )
    )


def task_id(
    ticker,
    category,
    query_term,
):

    raw = "|".join(
        [
            ticker,
            category,
            query_term,
            FROM_DATE,
            TO_DATE,
        ]
    )

    return hashlib.sha256(
        raw.encode("utf-8")
    ).hexdigest()[:24]


def normalize_events(frame):

    frame = frame.copy()

    for column in NEWS_EVENTS_COLUMNS:

        if column not in frame.columns:
            frame[column] = ""

    frame = frame[
        NEWS_EVENTS_COLUMNS
    ].copy()

    frame["ticker"] = (
        frame["ticker"]
        .astype(str)
        .str.upper()
        .str.strip()
    )

    frame["title"] = (
        frame["title"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    frame["news_id"] = (
        frame["news_id"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    return frame


def append_records(
    existing,
    records,
):

    if not records:
        return existing.copy(), 0

    new = pd.DataFrame(
        records
    )

    new = normalize_events(
        new
    )

    new["news_id"] = new.apply(
        build_news_id,
        axis=1,
    )

    before_ids = set(
        existing[
            "news_id"
        ].astype(str)
    )

    combined = pd.concat(
        [
            existing,
            new,
        ],
        ignore_index=True,
    )

    combined = (
        combined
        .drop_duplicates(
            subset=["news_id"],
            keep="first",
        )
        .sort_values(
            [
                "ticker",
                "published_date",
                "published_time",
                "source",
                "title",
            ],
            kind="stable",
        )
        .reset_index(drop=True)
    )

    after_ids = set(
        combined[
            "news_id"
        ].astype(str)
    )

    return (
        combined,
        len(
            after_ids
            - before_ids
        ),
    )


def transform_articles(
    *,
    articles,
    ticker,
    company_name,
    event_category,
    query_term,
    source_config,
):

    records = []

    excluded_sources = (
        source_config.get(
            "excluded_sources",
            [],
        )
    )

    min_relevance = float(
        source_config.get(
            "min_relevance_score",
            0.0,
        )
    )

    for article in articles:

        published_at = article.get(
            "publishedAt"
        )

        if not published_at:
            continue

        published_dt = pd.to_datetime(
            published_at,
            errors="coerce",
        )

        if pd.isna(
            published_dt
        ):
            continue

        source_name = ""

        if isinstance(
            article.get("source"),
            dict,
        ):

            source_name = (
                article
                .get(
                    "source",
                    {},
                )
                .get(
                    "name",
                    "",
                )
                or ""
            )

        if source_name in excluded_sources:
            continue

        title = (
            article.get(
                "title",
                "",
            )
            or ""
        )

        description = (
            article.get(
                "description",
                "",
            )
            or ""
        )

        content = (
            article.get(
                "content",
                "",
            )
            or ""
        )

        url = (
            article.get(
                "url",
                "",
            )
            or ""
        )

        combined_text = (
            f"{title} "
            f"{description} "
            f"{content}"
        )

        if not passes_ticker_relevance_filter(
            combined_text,
            ticker,
        ):
            continue

        sentiment_label, sentiment_score = (
            classify_sentiment(
                combined_text
            )
        )

        relevance_score = (
            calculate_relevance_score(
                article_text=combined_text,
                query_text=query_term,
                ticker=ticker,
                company_name=company_name,
            )
        )

        if relevance_score < min_relevance:
            continue

        records.append(
            {
                "news_id":
                    "",

                "published_date":
                    published_dt.strftime(
                        "%Y-%m-%d"
                    ),

                "published_time":
                    published_dt.strftime(
                        "%H:%M:%S"
                    ),

                "ticker":
                    ticker,

                "company_name":
                    company_name,

                "source":
                    "newsapi:"
                    + source_name,

                "title":
                    title,

                "summary":
                    description,

                "url":
                    url,

                "event_category":
                    event_category,

                "event_scope":
                    map_event_scope(
                        event_category
                    ),

                "relevance_score":
                    relevance_score,

                "sentiment_label":
                    sentiment_label,

                "sentiment_score":
                    sentiment_score,
            }
        )

    return records


def build_tasks(
    queries_config,
):

    tasks = []

    for ticker in EXPECTED_TICKERS:

        ticker_config = (
            queries_config.get(
                ticker,
                {},
            )
        )

        company_name = (
            ticker_config.get(
                "company_name",
                ticker,
            )
        )

        for category, terms in (
            ticker_config.items()
        ):

            if category == "company_name":
                continue

            if not isinstance(
                terms,
                list,
            ):
                continue

            for query_term in terms:

                tasks.append(
                    {
                        "task_id":
                            task_id(
                                ticker,
                                category,
                                str(
                                    query_term
                                ),
                            ),

                        "ticker":
                            ticker,

                        "company_name":
                            company_name,

                        "event_category":
                            category,

                        "query_term":
                            str(
                                query_term
                            ),

                        "from_date":
                            FROM_DATE,

                        "to_date":
                            TO_DATE,
                    }
                )

    return tasks


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--max-calls",
        type=int,
        default=80,
    )

    parser.add_argument(
        "--reset",
        action="store_true",
    )

    args = parser.parse_args()

    print("=" * 100)
    print(
        "NEWSAPI — BACKFILL MÁXIMA COBERTURA "
        "— INVENTARIO RAÍZ"
    )
    print("=" * 100)

    if not RAW_EXISTING.exists():

        print(
            "ERROR: no existe:",
            RAW_EXISTING,
        )
        return

    tickers = list(
        get_target_tickers()
    )

    if tickers != EXPECTED_TICKERS:

        print(
            "ERROR: universo target inesperado."
        )

        print(
            "Actual:",
            tickers,
        )
        return

    sources = load_yaml(
        SOURCES_CONFIG
    )

    queries = load_yaml(
        QUERIES_CONFIG
    )

    source_config = (
        sources
        .get(
            "sources",
            {},
        )
        .get(
            "newsapi",
            {},
        )
    )

    if not source_config.get(
        "enabled",
        False,
    ):

        print(
            "ERROR: NewsAPI no está enabled."
        )
        return

    tasks = build_tasks(
        queries
    )

    print(
        "Query terms:",
        len(tasks),
    )

    if len(tasks) != 80:

        print(
            "ERROR: se esperaban "
            "80 query terms."
        )
        return

    CANDIDATE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    if args.reset:

        for path in [
            EVENTS_FILE,
            INVENTORY_FILE,
            MANIFEST_FILE,
        ]:

            if path.exists():
                path.unlink()

    if EVENTS_FILE.exists():

        events = normalize_events(
            pd.read_csv(
                EVENTS_FILE,
                low_memory=False,
            )
        )

    else:

        events = normalize_events(
            pd.read_csv(
                RAW_EXISTING,
                low_memory=False,
            )
        )

        events["news_id"] = events.apply(
            build_news_id,
            axis=1,
        )

        events = (
            events
            .drop_duplicates(
                subset=["news_id"],
                keep="first",
            )
            .copy()
        )

        atomic_csv(
            events,
            EVENTS_FILE,
        )

    initial_ids = set(
        events["news_id"]
        .astype(str)
    )

    if INVENTORY_FILE.exists():

        inventory = pd.read_csv(
            INVENTORY_FILE,
            low_memory=False,
        )

    else:

        inventory = pd.DataFrame(
            columns=[
                "task_id",
                "ticker",
                "company_name",
                "event_category",
                "query_term",
                "from_date",
                "to_date",
                "status",
                "http_status",
                "total_results",
                "articles_returned",
                "records_after_filter",
                "new_unique_records",
                "checked_utc",
                "error",
            ]
        )

    completed_statuses = {
        "complete_single_page",
        "overflow_first_page_saved",
    }

    already_done = set(
        inventory.loc[
            inventory[
                "status"
            ].isin(
                completed_statuses
            ),
            "task_id",
        ]
        .astype(str)
    )

    pending_tasks = [
        task
        for task in tasks
        if task["task_id"]
        not in already_done
    ]

    print(
        "Ventana:",
        FROM_DATE,
        "->",
        TO_DATE,
    )

    print(
        "pageSize:",
        PAGE_SIZE,
    )

    print(
        "Tasks totales:",
        len(tasks),
    )

    print(
        "Ya inventariadas:",
        len(already_done),
    )

    print(
        "Pendientes:",
        len(pending_tasks),
    )

    print(
        "Máximo calls esta ejecución:",
        args.max_calls,
    )

    api_key = get_newsapi_key()

    headers = {
        "X-Api-Key":
            api_key,
    }

    base_url = source_config.get(
        "base_url",
        "https://newsapi.org/v2/everything",
    )

    language = source_config.get(
        "language",
        "en",
    )

    calls_used = 0
    rate_limited = False

    for task in pending_tasks:

        if calls_used >= args.max_calls:
            break

        q = build_newsapi_query(
            task["query_term"]
        )

        params = {
            "q":
                q,

            "from":
                task["from_date"],

            "to":
                task["to_date"],

            "language":
                language,

            "sortBy":
                "publishedAt",

            "pageSize":
                PAGE_SIZE,

            "page":
                1,
        }

        print("")
        print(
            f"{task['ticker']} | "
            f"{task['event_category']} | "
            f"{task['query_term']}"
        )

        try:

            response = requests.get(
                base_url,
                headers=headers,
                params=params,
                timeout=30,
            )

            calls_used += 1

            try:
                payload = response.json()
            except Exception:
                payload = {}

            if response.status_code == 429:

                rate_limited = True

                status = (
                    "rate_limited"
                )

                error = str(
                    payload.get(
                        "message",
                        response.text,
                    )
                )

                print(
                    "RATE LIMIT:",
                    error,
                )

                row = {
                    **task,
                    "status":
                        status,
                    "http_status":
                        response.status_code,
                    "total_results":
                        None,
                    "articles_returned":
                        0,
                    "records_after_filter":
                        0,
                    "new_unique_records":
                        0,
                    "checked_utc":
                        utc_iso(),
                    "error":
                        error,
                }

                inventory = pd.concat(
                    [
                        inventory,
                        pd.DataFrame(
                            [row]
                        ),
                    ],
                    ignore_index=True,
                )

                atomic_csv(
                    inventory,
                    INVENTORY_FILE,
                )

                break

            if response.status_code != 200:

                error = str(
                    payload.get(
                        "message",
                        response.text,
                    )
                )

                print(
                    "ERROR:",
                    response.status_code,
                    error,
                )

                row = {
                    **task,
                    "status":
                        "error",
                    "http_status":
                        response.status_code,
                    "total_results":
                        None,
                    "articles_returned":
                        0,
                    "records_after_filter":
                        0,
                    "new_unique_records":
                        0,
                    "checked_utc":
                        utc_iso(),
                    "error":
                        error,
                }

                inventory = pd.concat(
                    [
                        inventory,
                        pd.DataFrame(
                            [row]
                        ),
                    ],
                    ignore_index=True,
                )

                atomic_csv(
                    inventory,
                    INVENTORY_FILE,
                )

                continue

            if payload.get(
                "status"
            ) != "ok":

                raise RuntimeError(
                    f"Respuesta no OK: "
                    f"{payload}"
                )

            total_results = int(
                payload.get(
                    "totalResults",
                    0,
                )
            )

            articles = payload.get(
                "articles",
                []
            )

            records = transform_articles(
                articles=articles,
                ticker=task[
                    "ticker"
                ],
                company_name=task[
                    "company_name"
                ],
                event_category=task[
                    "event_category"
                ],
                query_term=task[
                    "query_term"
                ],
                source_config=source_config,
            )

            events, new_unique = (
                append_records(
                    events,
                    records,
                )
            )

            if total_results <= PAGE_SIZE:

                status = (
                    "complete_single_page"
                )

            else:

                status = (
                    "overflow_first_page_saved"
                )

            print(
                "  totalResults:",
                total_results,
            )

            print(
                "  articles page1:",
                len(articles),
            )

            print(
                "  after filter:",
                len(records),
            )

            print(
                "  nuevos únicos:",
                new_unique,
            )

            print(
                "  status:",
                status,
            )

            row = {
                **task,

                "status":
                    status,

                "http_status":
                    response.status_code,

                "total_results":
                    total_results,

                "articles_returned":
                    len(articles),

                "records_after_filter":
                    len(records),

                "new_unique_records":
                    new_unique,

                "checked_utc":
                    utc_iso(),

                "error":
                    "",
            }

            # Mantener una única fila vigente
            # por task_id.
            inventory = inventory.loc[
                inventory[
                    "task_id"
                ].astype(str)
                .ne(
                    task["task_id"]
                )
            ].copy()

            inventory = pd.concat(
                [
                    inventory,
                    pd.DataFrame(
                        [row]
                    ),
                ],
                ignore_index=True,
            )

            atomic_csv(
                events,
                EVENTS_FILE,
            )

            atomic_csv(
                inventory,
                INVENTORY_FILE,
            )

            time.sleep(
                0.2
            )

        except Exception as exc:

            error = (
                f"{type(exc).__name__}: "
                f"{exc}"
            )

            print(
                "ERROR:",
                error,
            )

            row = {
                **task,
                "status":
                    "error",
                "http_status":
                    None,
                "total_results":
                    None,
                "articles_returned":
                    0,
                "records_after_filter":
                    0,
                "new_unique_records":
                    0,
                "checked_utc":
                    utc_iso(),
                "error":
                    error,
            }

            inventory = inventory.loc[
                inventory[
                    "task_id"
                ].astype(str)
                .ne(
                    task["task_id"]
                )
            ].copy()

            inventory = pd.concat(
                [
                    inventory,
                    pd.DataFrame(
                        [row]
                    ),
                ],
                ignore_index=True,
            )

            atomic_csv(
                inventory,
                INVENTORY_FILE,
            )

    events = normalize_events(
        pd.read_csv(
            EVENTS_FILE,
            low_memory=False,
        )
    )

    final_ids = set(
        events["news_id"]
        .astype(str)
    )

    inventory = pd.read_csv(
        INVENTORY_FILE,
        low_memory=False,
    )

    status_counts = (
        inventory[
            "status"
        ]
        .value_counts(
            dropna=False
        )
        .to_dict()
    )

    overflow = inventory.loc[
        inventory[
            "status"
        ].eq(
            "overflow_first_page_saved"
        )
    ].copy()

    completed = inventory.loc[
        inventory[
            "status"
        ].isin(
            completed_statuses
        )
    ]["task_id"].nunique()

    duplicate_ids = int(
        events[
            "news_id"
        ]
        .duplicated()
        .sum()
    )

    if duplicate_ids != 0:

        raise RuntimeError(
            f"Candidate terminó con "
            f"{duplicate_ids} duplicados."
        )

    root_inventory_complete = (
        completed == len(tasks)
    )

    manifest = {
        "created_utc":
            utc_iso(),

        "status":
            (
                "ROOT_INVENTORY_COMPLETE"
                if root_inventory_complete
                else "PARTIAL"
            ),

        "window": {
            "from":
                FROM_DATE,

            "to":
                TO_DATE,

            "note":
                (
                    "Último día completamente "
                    "verificable usado en esta "
                    "corrida bajo delay Developer."
                ),
        },

        "contract": {
            "ticker_count":
                10,

            "query_terms":
                80,

            "page_size":
                PAGE_SIZE,

            "page":
                1,

            "overflow_means_complete":
                False,

            "existing_observations_preserved":
                True,

            "semantic_use_ready":
                False,
        },

        "run": {
            "max_calls":
                args.max_calls,

            "calls_used":
                calls_used,

            "rate_limited":
                rate_limited,
        },

        "results": {
            "candidate_rows":
                int(
                    len(events)
                ),

            "new_unique_news_id":
                int(
                    len(
                        final_ids
                        - initial_ids
                    )
                ),

            "duplicate_news_id":
                duplicate_ids,

            "root_tasks_completed_or_inventoried":
                int(
                    completed
                ),

            "overflow_tasks":
                int(
                    len(overflow)
                ),

            "status_counts": {
                str(k):
                    int(v)
                for k, v
                in status_counts.items()
            },
        },

        "outputs": {
            "events":
                str(
                    EVENTS_FILE.relative_to(
                        PROJECT_ROOT
                    )
                ),

            "inventory":
                str(
                    INVENTORY_FILE.relative_to(
                        PROJECT_ROOT
                    )
                ),

            "events_sha256":
                sha256_file(
                    EVENTS_FILE
                ),
        },
    }

    atomic_json(
        manifest,
        MANIFEST_FILE,
    )

    print("")
    print("=" * 100)
    print("RESUMEN")
    print("=" * 100)

    print(
        "Requests usados:",
        calls_used,
    )

    print(
        "Rate limited:",
        rate_limited,
    )

    print(
        "Candidate filas:",
        f"{len(events):,}",
    )

    print(
        "Nuevos news_id:",
        f"{len(final_ids - initial_ids):,}",
    )

    print(
        "Duplicados:",
        duplicate_ids,
    )

    print(
        "Root tasks inventariadas:",
        f"{completed}/{len(tasks)}",
    )

    print(
        "Queries con overflow:",
        len(overflow),
    )

    print("")
    print(
        "Status:"
    )

    print(
        inventory[
            "status"
        ]
        .value_counts(
            dropna=False
        )
        .to_string()
    )

    if not overflow.empty:

        print("")
        print(
            "OVERFLOW — requieren "
            "subdivisión temporal:"
        )

        print(
            overflow[
                [
                    "ticker",
                    "event_category",
                    "query_term",
                    "total_results",
                    "records_after_filter",
                ]
            ]
            .sort_values(
                [
                    "ticker",
                    "total_results",
                ],
                ascending=[
                    True,
                    False,
                ],
            )
            .to_string(
                index=False
            )
        )

    print("")
    print(
        "Candidate:",
        EVENTS_FILE.relative_to(
            PROJECT_ROOT
        ),
    )

    print(
        "Inventory:",
        INVENTORY_FILE.relative_to(
            PROJECT_ROOT
        ),
    )

    print(
        "Manifest:",
        MANIFEST_FILE.relative_to(
            PROJECT_ROOT
        ),
    )

    print("")
    print(
        "RUN_STATUS:",
        (
            "ROOT_INVENTORY_COMPLETE"
            if root_inventory_complete
            else "PARTIAL"
        ),
    )


if __name__ == "__main__":
    main()
