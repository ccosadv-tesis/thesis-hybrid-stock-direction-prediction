from __future__ import annotations

from pathlib import Path
from datetime import datetime, timezone
from math import ceil
import argparse
import hashlib
import json
import re
import shutil
import sys
import time

import pandas as pd
import requests


PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parents[3]
)

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.pipeline.modules.p03_newsapi_provider import (
    get_newsapi_key,
    build_query as build_newsapi_query,
)

from src.pipeline.modules.p03_newsapi_backfill import (
    CANDIDATE_DIR,
    EVENTS_FILE,
    INVENTORY_FILE,
    SOURCES_CONFIG,
    load_yaml,
    normalize_events,
    append_records,
    transform_articles,
    utc_iso,
    atomic_csv,
    atomic_json,
)


SEGMENTS_FILE = (
    CANDIDATE_DIR
    / "newsapi_time_partition_segments_t1.csv"
)

MANIFEST_FILE = (
    CANDIDATE_DIR
    / "newsapi_time_partition_manifest_t1.json"
)

LEGACY_PAGE_FILE = (
    CANDIDATE_DIR
    / "newsapi_overflow_pages_t1.csv"
)

BACKUP_ROOT = (
    PROJECT_ROOT
    / "data/runtime/backups"
)


PAGE_SIZE = 100

# Dejamos margen para variación del número de resultados.
TARGET_RESULTS_PER_SEGMENT = 90


SEGMENT_COLUMNS = [
    "segment_id",
    "task_id",
    "task_order",
    "recovery_type",
    "ticker",
    "company_name",
    "event_category",
    "query_term",
    "start_ts",
    "end_ts",
    "parent_segment_id",
    "depth",
    "status",
    "attempts",
    "http_status",
    "total_results",
    "articles_returned",
    "records_after_filter",
    "new_unique_records",
    "checked_utc",
    "error",
]


def atomic_write_json(payload, path):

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


def create_backup():

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    backup = (
        BACKUP_ROOT
        / f"before_newsapi_time_partition_{stamp}"
    )

    backup.mkdir(
        parents=True,
        exist_ok=False,
    )

    for path in [
        EVENTS_FILE,
        INVENTORY_FILE,
        SEGMENTS_FILE,
        MANIFEST_FILE,
        LEGACY_PAGE_FILE,
    ]:
        if path.exists():
            shutil.copy2(
                path,
                backup / path.name,
            )

    return backup


def normalize_segments(frame):

    frame = frame.copy()

    for column in SEGMENT_COLUMNS:
        if column not in frame.columns:
            frame[column] = ""

    numeric = [
        "task_order",
        "depth",
        "attempts",
        "http_status",
        "total_results",
        "articles_returned",
        "records_after_filter",
        "new_unique_records",
    ]

    for column in numeric:
        frame[column] = pd.to_numeric(
            frame[column],
            errors="coerce",
        )

    for column in [
        "segment_id",
        "task_id",
        "recovery_type",
        "ticker",
        "company_name",
        "event_category",
        "query_term",
        "start_ts",
        "end_ts",
        "parent_segment_id",
        "status",
        "checked_utc",
        "error",
    ]:
        frame[column] = (
            frame[column]
            .astype("string")
            .fillna("")
        )

    return frame[SEGMENT_COLUMNS].copy()


def utc_timestamp(value):

    ts = pd.Timestamp(value)

    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")

    return ts


def root_interval(row):

    start = utc_timestamp(
        str(row["from_date"])
        + "T00:00:00"
    )

    end = utc_timestamp(
        str(row["to_date"])
        + "T23:59:59"
    )

    return start, end


def format_api_timestamp(ts):

    ts = utc_timestamp(ts)

    return ts.strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


def segment_id(
    task_id,
    start,
    end,
):

    raw = "|".join(
        [
            str(task_id),
            format_api_timestamp(start),
            format_api_timestamp(end),
        ]
    )

    return hashlib.sha256(
        raw.encode("utf-8")
    ).hexdigest()[:28]


def partition_interval(
    start,
    end,
    number,
):

    start = utc_timestamp(start)
    end = utc_timestamp(end)

    if end < start:
        raise ValueError(
            "Intervalo inválido."
        )

    number = max(
        1,
        int(number),
    )

    start_day = start.normalize()
    end_day = end.normalize()

    day_count = (
        end_day - start_day
    ).days + 1

    # Preferimos bloques de días completos.
    if (
        day_count >= number
        and start.time().isoformat()
        == "00:00:00"
        and end.time().isoformat()
        == "23:59:59"
    ):

        base = day_count // number
        remainder = day_count % number

        result = []

        cursor = start_day

        for i in range(number):

            size = (
                base
                + (
                    1
                    if i < remainder
                    else 0
                )
            )

            child_start = cursor

            child_end_day = (
                cursor
                + pd.Timedelta(
                    days=size - 1
                )
            )

            child_end = (
                child_end_day
                + pd.Timedelta(
                    hours=23,
                    minutes=59,
                    seconds=59,
                )
            )

            result.append(
                (
                    child_start,
                    child_end,
                )
            )

            cursor = (
                child_end_day
                + pd.Timedelta(days=1)
            )

        return result

    # Si un solo día sigue teniendo >100,
    # subdividimos por tiempo.
    total_seconds = int(
        (
            end - start
        ).total_seconds()
    ) + 1

    number = min(
        number,
        total_seconds,
    )

    base = total_seconds // number
    remainder = total_seconds % number

    result = []

    cursor = start

    for i in range(number):

        seconds = (
            base
            + (
                1
                if i < remainder
                else 0
            )
        )

        child_start = cursor

        child_end = (
            cursor
            + pd.Timedelta(
                seconds=seconds - 1
            )
        )

        result.append(
            (
                child_start,
                child_end,
            )
        )

        cursor = (
            child_end
            + pd.Timedelta(seconds=1)
        )

    return result


def build_recovery_tasks(inventory):

    inventory = inventory.copy()

    inventory["_task_order"] = range(
        len(inventory)
    )

    total = pd.to_numeric(
        inventory["total_results"],
        errors="coerce",
    ).fillna(0)

    returned = pd.to_numeric(
        inventory["articles_returned"],
        errors="coerce",
    ).fillna(0)

    overflow_mask = (
        inventory["status"]
        .eq("overflow_first_page_saved")
    )

    mismatch_mask = (
        inventory["status"]
        .eq("complete_single_page")
        & total.gt(returned)
    )

    rows = []

    for _, row in inventory.loc[
        overflow_mask
    ].iterrows():

        row = row.copy()
        row["_recovery_type"] = "overflow_gt_100"
        rows.append(row)

    for _, row in inventory.loc[
        mismatch_mask
    ].iterrows():

        row = row.copy()
        row["_recovery_type"] = (
            "source_count_mismatch"
        )
        rows.append(row)

    if not rows:
        return pd.DataFrame()

    result = pd.DataFrame(rows)

    # Primero overflow y después discrepancias menores.
    result["_priority"] = (
        result["_recovery_type"]
        .map(
            {
                "overflow_gt_100": 0,
                "source_count_mismatch": 1,
            }
        )
        .fillna(2)
    )

    return (
        result
        .sort_values(
            [
                "_priority",
                "_task_order",
            ],
            kind="stable",
        )
        .reset_index(drop=True)
    )


def add_segment(
    segments,
    *,
    task,
    start,
    end,
    parent="",
    depth=0,
):

    sid = segment_id(
        task["task_id"],
        start,
        end,
    )

    existing = set(
        segments["segment_id"]
        .astype(str)
    )

    if sid in existing:
        return segments

    row = {
        "segment_id":
            sid,

        "task_id":
            task["task_id"],

        "task_order":
            int(
                task["_task_order"]
            ),

        "recovery_type":
            task["_recovery_type"],

        "ticker":
            task["ticker"],

        "company_name":
            task["company_name"],

        "event_category":
            task["event_category"],

        "query_term":
            task["query_term"],

        "start_ts":
            format_api_timestamp(
                start
            ),

        "end_ts":
            format_api_timestamp(
                end
            ),

        "parent_segment_id":
            parent,

        "depth":
            depth,

        "status":
            "pending",

        "attempts":
            0,

        "http_status":
            pd.NA,

        "total_results":
            pd.NA,

        "articles_returned":
            pd.NA,

        "records_after_filter":
            pd.NA,

        "new_unique_records":
            pd.NA,

        "checked_utc":
            "",

        "error":
            "",
    }

    return normalize_segments(
        pd.concat(
            [
                segments,
                pd.DataFrame([row]),
            ],
            ignore_index=True,
        )
    )


def seed_segments(
    segments,
    tasks,
):

    for _, task in tasks.iterrows():

        existing_task = segments.loc[
            segments["task_id"]
            .astype(str)
            .eq(
                str(task["task_id"])
            )
        ]

        if not existing_task.empty:
            continue

        total = int(
            pd.to_numeric(
                task["total_results"],
                errors="coerce",
            )
        )

        if (
            task["_recovery_type"]
            == "overflow_gt_100"
        ):

            n = max(
                2,
                ceil(
                    total
                    / TARGET_RESULTS_PER_SEGMENT
                ),
            )

        else:

            # Para totalResults <=100 pero API devolvió
            # menos artículos, probamos dos intervalos.
            n = 2

        start, end = root_interval(
            task
        )

        pieces = partition_interval(
            start,
            end,
            n,
        )

        for child_start, child_end in pieces:

            segments = add_segment(
                segments,
                task=task,
                start=child_start,
                end=child_end,
                depth=0,
            )

    return segments


def set_segment_result(
    segments,
    sid,
    **values,
):

    mask = (
        segments["segment_id"]
        .astype(str)
        .eq(str(sid))
    )

    if int(mask.sum()) != 1:
        raise RuntimeError(
            f"segment_id inválido: {sid}"
        )

    for column, value in values.items():
        segments.loc[
            mask,
            column,
        ] = value

    return segments


def split_existing_segment(
    segments,
    task,
    segment,
    total_results,
):

    start = utc_timestamp(
        segment["start_ts"]
    )

    end = utc_timestamp(
        segment["end_ts"]
    )

    number = max(
        2,
        ceil(
            total_results
            / TARGET_RESULTS_PER_SEGMENT
        ),
    )

    pieces = partition_interval(
        start,
        end,
        number,
    )

    if (
        len(pieces) == 1
        and pieces[0][0] == start
        and pieces[0][1] == end
    ):
        return segments, False

    for child_start, child_end in pieces:

        segments = add_segment(
            segments,
            task=task,
            start=child_start,
            end=child_end,
            parent=segment[
                "segment_id"
            ],
            depth=int(
                segment["depth"]
            ) + 1,
        )

    return segments, True


def parse_oldest_allowed(
    message,
):

    match = re.search(
        r"as far back as "
        r"(\d{4}-\d{2}-\d{2})",
        str(message),
    )

    if not match:
        return None

    # En nuestra prueba el día citado por NewsAPI
    # todavía fue rechazado con fecha completa.
    # El primer día realmente aceptado fue el siguiente.
    return (
        pd.Timestamp(
            match.group(1),
            tz="UTC",
        )
        + pd.Timedelta(days=1)
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--max-calls",
        type=int,
        default=90,
    )

    args = parser.parse_args()

    print("=" * 100)
    print(
        "NEWSAPI — RECUPERACIÓN POR "
        "PARTICIÓN TEMPORAL"
    )
    print("=" * 100)

    if not EVENTS_FILE.exists():
        print(
            "ERROR: no existe candidate:",
            EVENTS_FILE,
        )
        return

    if not INVENTORY_FILE.exists():
        print(
            "ERROR: no existe inventory:",
            INVENTORY_FILE,
        )
        return

    events = normalize_events(
        pd.read_csv(
            EVENTS_FILE,
            low_memory=False,
        )
    )

    inventory = pd.read_csv(
        INVENTORY_FILE,
        low_memory=False,
    )

    tasks = build_recovery_tasks(
        inventory
    )

    print(
        "Tasks que necesitan recuperación:",
        len(tasks),
    )

    print(
        "  Overflow >100:",
        int(
            (
                tasks["_recovery_type"]
                == "overflow_gt_100"
            ).sum()
        )
        if not tasks.empty
        else 0,
    )

    print(
        "  Count mismatch:",
        int(
            (
                tasks["_recovery_type"]
                == "source_count_mismatch"
            ).sum()
        )
        if not tasks.empty
        else 0,
    )

    if tasks.empty:
        print(
            "RUN_STATUS: NOTHING_TO_RECOVER"
        )
        return

    if SEGMENTS_FILE.exists():

        segments = normalize_segments(
            pd.read_csv(
                SEGMENTS_FILE,
                low_memory=False,
            )
        )

    else:

        segments = normalize_segments(
            pd.DataFrame()
        )

    segments = seed_segments(
        segments,
        tasks,
    )

    atomic_csv(
        segments,
        SEGMENTS_FILE,
    )

    pending_statuses = {
        "pending",
        "error_retryable",
    }

    pending = segments.loc[
        segments["status"]
        .isin(pending_statuses)
    ].copy()

    if pending.empty:

        print(
            "No existen segmentos pendientes."
        )

        print(
            "RUN_STATUS: NO_UPDATE_NEEDED"
        )

        return

    backup = create_backup()

    print(
        "Backup:",
        backup.relative_to(
            PROJECT_ROOT
        ),
    )

    sources = load_yaml(
        SOURCES_CONFIG
    )

    source_config = (
        sources
        .get("sources", {})
        .get("newsapi", {})
    )

    base_url = source_config.get(
        "base_url",
        "https://newsapi.org/v2/everything",
    )

    language = source_config.get(
        "language",
        "en",
    )

    api_key = get_newsapi_key()

    headers = {
        "X-Api-Key": api_key,
    }

    calls_used = 0
    quota_stop = False

    while calls_used < args.max_calls:

        pending = segments.loc[
            segments["status"]
            .isin(pending_statuses)
        ].copy()

        if pending.empty:
            break

        # Lo más antiguo primero.
        # Overflow antes que discrepancias menores.
        priority_map = {
            "overflow_gt_100": 0,
            "source_count_mismatch": 1,
        }

        pending["_priority"] = (
            pending["recovery_type"]
            .map(priority_map)
            .fillna(2)
        )

        pending["_start"] = pd.to_datetime(
            pending["start_ts"],
            utc=True,
            errors="raise",
        )

        pending = pending.sort_values(
            [
                "_start",
                "_priority",
                "task_order",
                "depth",
            ],
            kind="stable",
        )

        segment = pending.iloc[0]

        task_matches = tasks.loc[
            tasks["task_id"]
            .astype(str)
            .eq(
                str(
                    segment["task_id"]
                )
            )
        ]

        if task_matches.empty:
            raise RuntimeError(
                "No se encontró task raíz "
                f"para {segment['task_id']}"
            )

        task = task_matches.iloc[0]

        sid = str(
            segment["segment_id"]
        )

        print("")
        print("-" * 100)

        print(
            f"{segment['ticker']} | "
            f"{segment['query_term']}"
        )

        print(
            "Ventana:",
            segment["start_ts"],
            "->",
            segment["end_ts"],
        )

        query = build_newsapi_query(
            str(
                segment["query_term"]
            )
        )

        params = {
            "q":
                query,

            "from":
                segment["start_ts"],

            "to":
                segment["end_ts"],

            "language":
                language,

            "sortBy":
                "publishedAt",

            "pageSize":
                PAGE_SIZE,

            # Nunca page 2 en Developer.
            "page":
                1,
        }

        attempts = int(
            pd.to_numeric(
                segment["attempts"],
                errors="coerce",
            )
            if pd.notna(
                segment["attempts"]
            )
            else 0
        ) + 1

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

            code = str(
                payload.get(
                    "code",
                    "",
                )
            )

            message = str(
                payload.get(
                    "message",
                    "",
                )
            )

            # ----------------------------------------------------
            # QUOTA
            # ----------------------------------------------------

            if (
                response.status_code == 429
                or code in {
                    "apiKeyExhausted",
                    "rateLimited",
                }
            ):

                segments = set_segment_result(
                    segments,
                    sid,
                    attempts=attempts,
                    http_status=(
                        response.status_code
                    ),
                    checked_utc=utc_iso(),
                    error=(
                        code
                        + ": "
                        + message
                    ),
                )

                atomic_csv(
                    segments,
                    SEGMENTS_FILE,
                )

                quota_stop = True

                print(
                    "CUOTA/RATE LIMIT:",
                    code,
                    message,
                )

                break

            # ----------------------------------------------------
            # VENTANA HISTÓRICA YA EXPIRADA
            # ----------------------------------------------------

            if (
                response.status_code == 426
                and code == "parameterInvalid"
                and "too far in the past"
                in message.lower()
            ):

                allowed = parse_oldest_allowed(
                    message
                )

                start = utc_timestamp(
                    segment["start_ts"]
                )

                end = utc_timestamp(
                    segment["end_ts"]
                )

                if (
                    allowed is not None
                    and allowed <= end
                ):

                    adjusted_start = max(
                        start,
                        allowed,
                    )

                    segments = set_segment_result(
                        segments,
                        sid,
                        status=(
                            "adjusted_for_plan_window"
                        ),
                        attempts=attempts,
                        http_status=(
                            response.status_code
                        ),
                        checked_utc=utc_iso(),
                        error=message,
                    )

                    segments = add_segment(
                        segments,
                        task=task,
                        start=adjusted_start,
                        end=end,
                        parent=sid,
                        depth=int(
                            segment["depth"]
                        ) + 1,
                    )

                    print(
                        "Parte antigua ya no recuperable."
                    )

                    print(
                        "Se continúa desde:",
                        format_api_timestamp(
                            adjusted_start
                        ),
                    )

                else:

                    segments = set_segment_result(
                        segments,
                        sid,
                        status=(
                            "unrecoverable_plan_window"
                        ),
                        attempts=attempts,
                        http_status=(
                            response.status_code
                        ),
                        checked_utc=utc_iso(),
                        error=message,
                    )

                    print(
                        "Intervalo ya no recuperable "
                        "con el plan actual."
                    )

                atomic_csv(
                    segments,
                    SEGMENTS_FILE,
                )

                continue

            # ----------------------------------------------------
            # OTROS ERRORES
            # ----------------------------------------------------

            if response.status_code != 200:

                segments = set_segment_result(
                    segments,
                    sid,
                    status="error_retryable",
                    attempts=attempts,
                    http_status=(
                        response.status_code
                    ),
                    checked_utc=utc_iso(),
                    error=(
                        code
                        + ": "
                        + message
                    ),
                )

                atomic_csv(
                    segments,
                    SEGMENTS_FILE,
                )

                print(
                    "ERROR:",
                    response.status_code,
                    code,
                    message,
                )

                continue

            if payload.get("status") != "ok":

                raise RuntimeError(
                    f"Respuesta no OK: {payload}"
                )

            # ----------------------------------------------------
            # RESPUESTA CORRECTA
            # ----------------------------------------------------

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
                ticker=str(
                    segment["ticker"]
                ),
                company_name=str(
                    segment["company_name"]
                ),
                event_category=str(
                    segment[
                        "event_category"
                    ]
                ),
                query_term=str(
                    segment["query_term"]
                ),
                source_config=source_config,
            )

            events, new_unique = (
                append_records(
                    events,
                    records,
                )
            )

            # ----------------------------------------------------
            # <=100: recuperable en una sola request
            # ----------------------------------------------------

            if total_results <= PAGE_SIZE:

                if len(articles) == total_results:

                    status = (
                        "complete_count_match"
                    )

                else:

                    # Guardamos todo lo que NewsAPI entregó,
                    # pero no ocultamos la discrepancia.
                    status = (
                        "complete_source_count_mismatch"
                    )

                segments = set_segment_result(
                    segments,
                    sid,
                    status=status,
                    attempts=attempts,
                    http_status=200,
                    total_results=(
                        total_results
                    ),
                    articles_returned=(
                        len(articles)
                    ),
                    records_after_filter=(
                        len(records)
                    ),
                    new_unique_records=(
                        new_unique
                    ),
                    checked_utc=utc_iso(),
                    error="",
                )

                print(
                    "totalResults:",
                    total_results,
                )

                print(
                    "articles:",
                    len(articles),
                )

                print(
                    "after filter:",
                    len(records),
                )

                print(
                    "nuevos únicos:",
                    new_unique,
                )

                print(
                    "status:",
                    status,
                )

            # ----------------------------------------------------
            # >100: subdividir el intervalo
            # ----------------------------------------------------

            else:

                segments, split_ok = (
                    split_existing_segment(
                        segments,
                        task,
                        segment,
                        total_results,
                    )
                )

                if split_ok:

                    status = (
                        "split_into_smaller_windows"
                    )

                else:

                    status = (
                        "unrecoverable_max100_"
                        "minimum_interval"
                    )

                segments = set_segment_result(
                    segments,
                    sid,
                    status=status,
                    attempts=attempts,
                    http_status=200,
                    total_results=(
                        total_results
                    ),
                    articles_returned=(
                        len(articles)
                    ),
                    records_after_filter=(
                        len(records)
                    ),
                    new_unique_records=(
                        new_unique
                    ),
                    checked_utc=utc_iso(),
                    error="",
                )

                print(
                    "totalResults:",
                    total_results,
                )

                print(
                    "Todavía >100."
                )

                print(
                    "status:",
                    status,
                )

            atomic_csv(
                events,
                EVENTS_FILE,
            )

            atomic_csv(
                segments,
                SEGMENTS_FILE,
            )

            time.sleep(0.2)

        except Exception as exc:

            error = (
                f"{type(exc).__name__}: "
                f"{exc}"
            )

            segments = set_segment_result(
                segments,
                sid,
                status="error_retryable",
                attempts=attempts,
                checked_utc=utc_iso(),
                error=error,
            )

            atomic_csv(
                segments,
                SEGMENTS_FILE,
            )

            print(
                "ERROR:",
                error,
            )

    # ============================================================
    # AUDITORÍA FINAL
    # ============================================================

    events = normalize_events(
        pd.read_csv(
            EVENTS_FILE,
            low_memory=False,
        )
    )

    segments = normalize_segments(
        pd.read_csv(
            SEGMENTS_FILE,
            low_memory=False,
        )
    )

    duplicate_ids = int(
        events["news_id"]
        .duplicated()
        .sum()
    )

    if duplicate_ids != 0:
        raise RuntimeError(
            f"Candidate contiene "
            f"{duplicate_ids} duplicados."
        )

    unresolved_statuses = {
        "pending",
        "error_retryable",
    }

    task_summary = []

    for _, task in tasks.iterrows():

        task_segments = segments.loc[
            segments["task_id"]
            .astype(str)
            .eq(
                str(task["task_id"])
            )
        ].copy()

        pending_count = int(
            task_segments["status"]
            .isin(
                unresolved_statuses
            )
            .sum()
        )

        expired = int(
            task_segments["status"]
            .eq(
                "unrecoverable_plan_window"
            )
            .sum()
        )

        adjusted = int(
            task_segments["status"]
            .eq(
                "adjusted_for_plan_window"
            )
            .sum()
        )

        source_mismatch = int(
            task_segments["status"]
            .eq(
                "complete_source_count_mismatch"
            )
            .sum()
        )

        impossible = int(
            task_segments["status"]
            .eq(
                "unrecoverable_max100_"
                "minimum_interval"
            )
            .sum()
        )

        if pending_count > 0:

            recovery_status = "PARTIAL"

        elif (
            expired > 0
            or adjusted > 0
            or impossible > 0
        ):

            recovery_status = (
                "COMPLETE_WITH_UNRECOVERABLE_GAPS"
            )

        elif source_mismatch > 0:

            recovery_status = (
                "COMPLETE_WITH_SOURCE_COUNT_MISMATCH"
            )

        else:

            recovery_status = (
                "COMPLETE_TIME_PARTITION"
            )

        task_summary.append(
            {
                "task_id":
                    task["task_id"],

                "ticker":
                    task["ticker"],

                "query_term":
                    task["query_term"],

                "recovery_type":
                    task["_recovery_type"],

                "segments_total":
                    len(task_segments),

                "pending":
                    pending_count,

                "expired":
                    expired,

                "adjusted":
                    adjusted,

                "source_mismatch":
                    source_mismatch,

                "minimum_interval_overflow":
                    impossible,

                "recovery_status":
                    recovery_status,
            }
        )

    summary = pd.DataFrame(
        task_summary
    )

    total_pending = int(
        summary["pending"].sum()
    )

    manifest = {
        "created_utc":
            utc_iso(),

        "strategy":
            (
                "time_partition_page1_only_"
                "developer_max100"
            ),

        "page_size":
            PAGE_SIZE,

        "page_used":
            1,

        "target_results_per_segment":
            TARGET_RESULTS_PER_SEGMENT,

        "calls_used_this_run":
            calls_used,

        "quota_stop":
            quota_stop,

        "candidate_rows":
            int(len(events)),

        "duplicate_news_id":
            duplicate_ids,

        "recovery_tasks":
            int(len(tasks)),

        "pending_segments":
            total_pending,

        "legacy_page2_attempt_file":
            (
                str(
                    LEGACY_PAGE_FILE.relative_to(
                        PROJECT_ROOT
                    )
                )
                if LEGACY_PAGE_FILE.exists()
                else None
            ),

        "task_status_counts":
            {
                str(k): int(v)
                for k, v
                in summary[
                    "recovery_status"
                ]
                .value_counts()
                .items()
            },
    }

    atomic_write_json(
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
        "Quota stop:",
        quota_stop,
    )

    print(
        "Candidate filas:",
        f"{len(events):,}",
    )

    print(
        "Duplicados:",
        duplicate_ids,
    )

    print(
        "Segmentos pendientes:",
        total_pending,
    )

    print("")
    print(
        summary[
            [
                "ticker",
                "query_term",
                "recovery_type",
                "segments_total",
                "pending",
                "expired",
                "source_mismatch",
                "recovery_status",
            ]
        ].to_string(
            index=False
        )
    )

    print("")
    print(
        "Segments control:",
        SEGMENTS_FILE.relative_to(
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
            "RECOVERY_COMPLETE"
            if total_pending == 0
            else (
                "QUOTA_STOP"
                if quota_stop
                else "PARTIAL"
            )
        ),
    )


if __name__ == "__main__":
    main()
