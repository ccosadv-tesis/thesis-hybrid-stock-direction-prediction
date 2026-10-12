from __future__ import annotations

from pathlib import Path
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
import argparse
import hashlib
import json
import os
import shutil
import sys
import time

import pandas as pd
from google.cloud import bigquery


PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parents[3]
)

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(PROJECT_ROOT),
    )


# T1_OPERATIONAL_GCP_PROJECT_BOOTSTRAP
# El project ID de Google Cloud es configuración estable del proyecto,
# no una credencial secreta.
#
# Debe existir ANTES de importar el productor histórico GDELT,
# porque ese módulo captura GOOGLE_CLOUD_PROJECT durante el import.
if not os.environ.get("GOOGLE_CLOUD_PROJECT"):
    os.environ["GOOGLE_CLOUD_PROJECT"] = "tesis-gdelt-carlos"


from src.common.universe import (
    get_target_tickers,
)

from src.pipeline.modules.p02_gdelt_ingestion import (
    build_query,
    transform_to_news_events,
)


STATE_DIR = (
    PROJECT_ROOT
    / "data/runtime"
)

EVENTS_FILE = (
    STATE_DIR
    / "gdelt_events_canonical_t1.csv.gz"
)

STATE_MANIFEST = (
    STATE_DIR
    / "gdelt_events_canonical_manifest_t1.json"
)

CONTROL_FILE = (
    STATE_DIR
    / "gdelt_acquisition_control_t1.csv"
)

BOOTSTRAP_CONTROL = (
    PROJECT_ROOT
    / "data/runtime/candidates"
    / "gdelt_operational_candidate"
    / "gdelt_operational_control_t1.csv"
)

BACKUP_ROOT = (
    PROJECT_ROOT
    / "data/runtime/backups"
)

RUN_MANIFEST_DIR = (
    PROJECT_ROOT
    / "manifests/runtime"
    / "gdelt_daily_updates"
)

OPERATIONAL_START = pd.Timestamp(
    "2026-07-10"
)

RESEARCH_CUTOFF = pd.Timestamp(
    "2026-07-09"
)

TIMEZONE_NAME = "America/New_York"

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

LIMIT_PER_BLOCK = 50_000
MAX_GB_PER_BLOCK = 10.0


def utc_iso() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


def sha256_file(path: Path) -> str:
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
    frame: pd.DataFrame,
    path: Path,
) -> None:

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
    payload: dict,
    path: Path,
) -> None:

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


def normalize_events(
    frame: pd.DataFrame,
) -> pd.DataFrame:

    frame = frame.copy()

    required = {
        "ticker",
        "published_date",
        "news_id",
    }

    missing = (
        required
        - set(frame.columns)
    )

    if missing:
        raise RuntimeError(
            "Faltan columnas GDELT: "
            f"{sorted(missing)}"
        )

    frame["ticker"] = (
        frame["ticker"]
        .astype(str)
        .str.upper()
        .str.strip()
    )

    frame["news_id"] = (
        frame["news_id"]
        .astype(str)
        .str.strip()
    )

    frame["published_date"] = (
        pd.to_datetime(
            frame["published_date"],
            errors="raise",
        )
        .dt.strftime("%Y-%m-%d")
    )

    if frame["news_id"].eq("").any():
        raise RuntimeError(
            "Hay news_id vacíos."
        )

    unexpected = sorted(
        set(
            frame["ticker"]
            .dropna()
            .unique()
        )
        - set(EXPECTED_TICKERS)
    )

    if unexpected:
        raise RuntimeError(
            "Tickers inesperados: "
            f"{unexpected}"
        )

    return frame


def normalize_control(
    frame: pd.DataFrame,
) -> pd.DataFrame:

    frame = frame.copy()

    text_columns = [
        "date",
        "status",
        "query_tickers",
        "last_error",
        "last_updated_utc",
    ]

    for column in text_columns:

        if column not in frame.columns:
            frame[column] = ""

        frame[column] = (
            frame[column]
            .astype("string")
            .fillna("")
        )

    numeric_columns = [
        "attempts",
        "candidate_rows",
        "event_rows",
    ]

    for column in numeric_columns:

        if column not in frame.columns:
            frame[column] = 0

        frame[column] = (
            pd.to_numeric(
                frame[column],
                errors="coerce",
            )
            .fillna(0)
            .astype("int64")
        )

    frame["date"] = (
        pd.to_datetime(
            frame["date"],
            errors="raise",
        )
        .dt.strftime("%Y-%m-%d")
    )

    return frame[
        [
            "date",
            "status",
            "query_tickers",
            "attempts",
            "candidate_rows",
            "event_rows",
            "last_error",
            "last_updated_utc",
        ]
    ].copy()



def automatic_target_resolution(
) -> tuple[pd.Timestamp, str]:
    """
    Resuelve el horizonte de adquisición GDELT.

    Antes de 16:15 ET:
      - solo se consolida hasta el día calendario anterior.

    Desde 16:15 ET en un día laborable:
      - se permite un snapshot del día actual;
      - ese snapshot NO se considera día calendario completo;
      - queda marcado como asof_market_close;
      - al día siguiente se vuelve a consultar y pasa
        a completed.

    La barrera semántica real sigue siendo 16:00 ET.
    El margen hasta 16:15 únicamente sincroniza la adquisición
    con la disponibilidad del cierre financiero diario.
    """

    tz = ZoneInfo(
        TIMEZONE_NAME
    )

    now_local = datetime.now(
        tz
    )

    today = pd.Timestamp(
        now_local.date()
    ).normalize()

    same_day_asof = bool(
        now_local.weekday() < 5
        and (
            now_local.hour > 16
            or (
                now_local.hour == 16
                and now_local.minute >= 15
            )
        )
    )

    if same_day_asof:

        return (
            today,
            "AUTOMATIC_MARKET_CLOSE_ASOF",
        )

    return (
        (
            today
            - pd.Timedelta(
                days=1
            )
        ).normalize(),
        "AUTOMATIC_LAST_CLOSED_CALENDAR_DAY",
    )


def coverage_satisfied_mask(
    control: pd.DataFrame,
    target_date: pd.Timestamp,
    target_mode: str,
) -> pd.Series:

    dates = (
        pd.to_datetime(
            control["date"],
            errors="raise",
        )
        .dt.normalize()
    )

    statuses = (
        control["status"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    satisfied = statuses.eq(
        "completed"
    )

    if (
        target_mode
        ==
        "AUTOMATIC_MARKET_CLOSE_ASOF"
    ):

        satisfied = (
            satisfied
            |
            (
                dates.eq(
                    target_date
                )
                & statuses.eq(
                    "asof_market_close"
                )
            )
        )

    return satisfied



def bootstrap_control() -> pd.DataFrame:

    if CONTROL_FILE.exists():

        return normalize_control(
            pd.read_csv(
                CONTROL_FILE,
                low_memory=False,
            )
        )

    if not BOOTSTRAP_CONTROL.exists():

        raise FileNotFoundError(
            "No existe el control validado "
            "para bootstrap: "
            f"{BOOTSTRAP_CONTROL}"
        )

    source = pd.read_csv(
        BOOTSTRAP_CONTROL,
        low_memory=False,
    )

    source["date"] = (
        pd.to_datetime(
            source["date"],
            errors="raise",
        )
        .dt.strftime("%Y-%m-%d")
    )

    rows = []

    for _, row in source.iterrows():

        original_status = (
            str(
                row.get(
                    "status",
                    "",
                )
            )
            .lower()
            .strip()
        )

        attempts = pd.to_numeric(
            pd.Series(
                [
                    row.get(
                        "attempts",
                        0,
                    )
                ]
            ),
            errors="coerce",
        ).fillna(0).iloc[0]

        event_rows = pd.to_numeric(
            pd.Series(
                [
                    row.get(
                        "total_rows_for_date",
                        0,
                    )
                ]
            ),
            errors="coerce",
        ).fillna(0).iloc[0]

        rows.append(
            {
                "date":
                    row["date"],

                "status":
                    (
                        "completed"
                        if original_status
                        == "completed"
                        else "pending"
                    ),

                "query_tickers":
                    ",".join(
                        EXPECTED_TICKERS
                    ),

                "attempts":
                    int(attempts),

                "candidate_rows":
                    0,

                "event_rows":
                    int(event_rows),

                "last_error":
                    "",

                "last_updated_utc":
                    utc_iso(),
            }
        )

    control = normalize_control(
        pd.DataFrame(rows)
    )

    if control.empty:
        raise RuntimeError(
            "Bootstrap control vacío."
        )

    bad = control.loc[
        control["status"]
        .ne("completed")
    ]

    if not bad.empty:

        raise RuntimeError(
            "El bootstrap validado contiene "
            "fechas no completadas:\n"
            + bad.to_string(
                index=False
            )
        )

    atomic_csv(
        control,
        CONTROL_FILE,
    )

    return control


def ensure_calendar_rows(
    control: pd.DataFrame,
    through_date: pd.Timestamp,
) -> pd.DataFrame:

    control = control.copy()

    if through_date < OPERATIONAL_START:
        return control

    expected_dates = pd.date_range(
        OPERATIONAL_START,
        through_date,
        freq="D",
    )

    existing = set(
        control["date"]
        .astype(str)
    )

    additions = []

    for day in expected_dates:

        date_string = day.strftime(
            "%Y-%m-%d"
        )

        if date_string in existing:
            continue

        additions.append(
            {
                "date":
                    date_string,

                "status":
                    "pending",

                "query_tickers":
                    ",".join(
                        EXPECTED_TICKERS
                    ),

                "attempts":
                    0,

                "candidate_rows":
                    0,

                "event_rows":
                    0,

                "last_error":
                    "",

                "last_updated_utc":
                    utc_iso(),
            }
        )

    if additions:

        control = pd.concat(
            [
                control,
                pd.DataFrame(additions),
            ],
            ignore_index=True,
        )

    control = normalize_control(
        control
    )

    control = (
        control
        .drop_duplicates(
            subset=["date"],
            keep="last",
        )
        .sort_values("date")
        .reset_index(drop=True)
    )

    return control


def append_events(
    current: pd.DataFrame,
    new: pd.DataFrame,
) -> pd.DataFrame:

    current = normalize_events(
        current
    )

    if new.empty:
        return current.copy()

    new = normalize_events(
        new
    )

    if (
        "operational_lineage"
        in current.columns
    ):
        new[
            "operational_lineage"
        ] = (
            "prospective_operational_gdelt"
        )

    columns = list(
        dict.fromkeys(
            current.columns.tolist()
            + new.columns.tolist()
        )
    )

    combined = pd.concat(
        [
            current.reindex(
                columns=columns
            ),
            new.reindex(
                columns=columns
            ),
        ],
        ignore_index=True,
        sort=False,
    )

    combined = (
        combined
        .drop_duplicates(
            subset=["news_id"],
            keep="first",
        )
        .copy()
    )

    sort_columns = [
        column
        for column in [
            "published_date",
            "ticker",
            "source",
            "title",
            "news_id",
        ]
        if column in combined.columns
    ]

    return (
        combined
        .sort_values(
            sort_columns,
            kind="stable",
            na_position="last",
        )
        .reset_index(drop=True)
    )


def historical_core_hash(
    events: pd.DataFrame,
) -> str:

    subset = events.loc[
        pd.to_datetime(
            events["published_date"],
            errors="raise",
        )
        <= RESEARCH_CUTOFF
    ].copy()

    columns = [
        c
        for c in [
            "news_id",
            "ticker",
            "published_date",
            "source",
            "title",
            "url",
        ]
        if c in subset.columns
    ]

    subset = subset[
        columns
    ].copy()

    for column in columns:

        subset[column] = (
            subset[column]
            .fillna("")
            .astype(str)
        )

    subset = (
        subset
        .sort_values(
            columns,
            kind="stable",
        )
        .reset_index(drop=True)
    )

    payload = subset.to_csv(
        index=False
    ).encode("utf-8")

    return hashlib.sha256(
        payload
    ).hexdigest()


def is_transient(
    exc: Exception,
) -> bool:

    text = (
        f"{type(exc).__name__}: {exc}"
        .lower()
    )

    tokens = [
        "503",
        "502",
        "504",
        "429",
        "no route to host",
        "failed to connect",
        "service unavailable",
        "deadline exceeded",
        "connection reset",
        "temporarily unavailable",
    ]

    return any(
        token in text
        for token in tokens
    )


def update_control_row(
    control: pd.DataFrame,
    *,
    date_string: str,
    status: str,
    attempts: int,
    candidate_rows: int,
    event_rows: int,
    error: str,
) -> None:

    mask = (
        control["date"]
        .eq(date_string)
    )

    if int(mask.sum()) != 1:

        raise RuntimeError(
            "Control inválido para "
            f"{date_string}: "
            f"filas={int(mask.sum())}"
        )

    control.loc[
        mask,
        "status",
    ] = status

    control.loc[
        mask,
        "query_tickers",
    ] = ",".join(
        EXPECTED_TICKERS
    )

    control.loc[
        mask,
        "attempts",
    ] = attempts

    control.loc[
        mask,
        "candidate_rows",
    ] = candidate_rows

    control.loc[
        mask,
        "event_rows",
    ] = event_rows

    control.loc[
        mask,
        "last_error",
    ] = error

    control.loc[
        mask,
        "last_updated_utc",
    ] = utc_iso()


def create_backup(
    run_stamp: str,
) -> Path:

    backup_dir = (
        BACKUP_ROOT
        / (
            "before_gdelt_daily_update_"
            + run_stamp
        )
    )

    backup_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    for path in [
        EVENTS_FILE,
        STATE_MANIFEST,
        CONTROL_FILE,
    ]:

        if path.exists():

            shutil.copy2(
                path,
                backup_dir / path.name,
            )

    return backup_dir


def main() -> None:

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--through-date",
        default=None,
        help=(
            "Override SOLO para auditoría/test. "
            "Uso normal: omitir."
        ),
    )

    parser.add_argument(
        "--retries",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--retry-seconds",
        type=int,
        default=5,
    )

    args = parser.parse_args()

    print("=" * 100)
    print(
        "GDELT CANÓNICO T1 — "
        "ACTUALIZACIÓN AUTOMÁTICA"
    )
    print("=" * 100)

    if not EVENTS_FILE.exists():

        print(
            "ERROR: no existe estado oficial:",
            EVENTS_FILE,
        )
        return

    project_id = os.environ.get(
        "GOOGLE_CLOUD_PROJECT"
    )

    if not project_id:

        print(
            "ERROR: GOOGLE_CLOUD_PROJECT "
            "no está definido."
        )
        return

    if args.through_date:

        target_date = pd.Timestamp(
            args.through_date
        ).normalize()

        target_mode = (
            "MANUAL_OVERRIDE_TEST"
        )

    else:

        (
            target_date,
            target_mode,
        ) = automatic_target_resolution()

    if target_date < OPERATIONAL_START:

        print(
            "ERROR: target anterior al "
            "inicio operacional."
        )
        return

    tickers = list(
        get_target_tickers()
    )

    if tickers != EXPECTED_TICKERS:

        print(
            "ERROR: universo inesperado."
        )

        print(
            "Esperado:",
            EXPECTED_TICKERS,
        )

        print(
            "Actual:",
            tickers,
        )
        return

    events = normalize_events(
        pd.read_csv(
            EVENTS_FILE,
            low_memory=False,
        )
    )

    initial_rows = len(
        events
    )

    initial_hash = sha256_file(
        EVENTS_FILE
    )

    initial_ids = set(
        events["news_id"]
        .astype(str)
    )

    initial_historical_hash = (
        historical_core_hash(
            events
        )
    )

    control = bootstrap_control()

    control = ensure_calendar_rows(
        control,
        target_date,
    )

    target_mask = (
        pd.to_datetime(
            control["date"],
            errors="raise",
        )
        <= target_date
    )

    satisfied_mask = (
        coverage_satisfied_mask(
            control,
            target_date,
            target_mode,
        )
    )

    pending = control.loc[
        target_mask
        & ~satisfied_mask
    ].copy()

    completed_dates = control.loc[
        target_mask
        & control["status"]
        .str.lower()
        .eq("completed"),
        "date",
    ]

    print(
        "Proyecto:",
        project_id,
    )

    print(
        "Timezone:",
        TIMEZONE_NAME,
    )

    print(
        "Modo fecha:",
        target_mode,
    )

    print(
        "Último día calendario objetivo:",
        target_date.date(),
    )

    if not completed_dates.empty:

        print(
            "Última fecha completed:",
            completed_dates.max(),
        )

    print(
        "Estado inicial:",
        f"{initial_rows:,}",
        "filas",
    )

    print(
        "SHA256 inicial:",
        initial_hash,
    )

    print("")
    print(
        "Fechas pendientes/nuevas:",
        len(pending),
    )

    if not pending.empty:

        print(
            pending["date"]
            .to_string(
                index=False
            )
        )


    # ============================================================
    # NO-OP / IDEMPOTENCIA
    # ============================================================

    if pending.empty:

        if not CONTROL_FILE.exists():

            atomic_csv(
                control,
                CONTROL_FILE,
            )

        final_hash = sha256_file(
            EVENTS_FILE
        )

        print("")
        print(
            "No hay fechas pendientes "
            "ni nuevas."
        )

        print(
            "Filas antes:",
            f"{initial_rows:,}",
        )

        print(
            "Filas después:",
            f"{initial_rows:,}",
        )

        print(
            "SHA256 antes:",
            initial_hash,
        )

        print(
            "SHA256 después:",
            final_hash,
        )

        print(
            "Hash del estado sin cambios:",
            initial_hash == final_hash,
        )

        print("")
        print(
            "RUN_STATUS: NO_UPDATE_NEEDED"
        )

        return


    # ============================================================
    # BACKUP
    # ============================================================

    run_stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    backup_dir = create_backup(
        run_stamp
    )

    print("")
    print(
        "Backup:",
        backup_dir.relative_to(
            PROJECT_ROOT
        ),
    )

    client = bigquery.Client(
        project=project_id
    )

    processed_dates = []
    failed_dates = []


    # ============================================================
    # PROCESAR ÚNICAMENTE PENDING / NUEVAS
    # ============================================================

    for _, task in pending.iterrows():

        date_string = str(
            task["date"]
        )

        day = pd.Timestamp(
            date_string
        ).date()

        print("")
        print("-" * 100)

        print(
            "Fecha:",
            date_string,
        )

        print(
            "Tickers consultados:",
            EXPECTED_TICKERS,
        )

        success = False
        last_error = ""

        for attempt in range(
            1,
            args.retries + 1,
        ):

            try:

                query = build_query(
                    start_date=day,
                    end_date=day,
                    tickers=EXPECTED_TICKERS,
                    limit_per_block=(
                        LIMIT_PER_BLOCK
                    ),
                )

                dry_config = (
                    bigquery.QueryJobConfig(
                        dry_run=True,
                        use_query_cache=False,
                    )
                )

                dry_job = client.query(
                    query,
                    job_config=dry_config,
                )

                gb = (
                    dry_job
                    .total_bytes_processed
                    / (1024 ** 3)
                )

                if gb > MAX_GB_PER_BLOCK:

                    raise RuntimeError(
                        "Consulta excede máximo: "
                        f"{gb:.3f} GB"
                    )

                query_job = client.query(
                    query
                )

                raw = (
                    query_job
                    .to_dataframe(
                        create_bqstorage_client=False
                    )
                )

                if (
                    len(raw)
                    >= LIMIT_PER_BLOCK
                ):

                    raise RuntimeError(
                        "Candidatos alcanzaron "
                        "limit_per_block."
                    )

                new_events = (
                    transform_to_news_events(
                        raw
                    )
                )

                if not new_events.empty:

                    new_events = (
                        normalize_events(
                            new_events
                        )
                    )

                    unexpected = sorted(
                        set(
                            new_events[
                                "ticker"
                            ].unique()
                        )
                        - set(
                            EXPECTED_TICKERS
                        )
                    )

                    if unexpected:

                        raise RuntimeError(
                            "Resultado contiene "
                            "tickers inesperados: "
                            f"{unexpected}"
                        )

                before_ids = set(
                    events["news_id"]
                    .astype(str)
                )

                events = append_events(
                    events,
                    new_events,
                )

                after_ids = set(
                    events["news_id"]
                    .astype(str)
                )

                unique_added = len(
                    after_ids
                    - before_ids
                )

                if not new_events.empty:

                    counts = (
                        new_events
                        .groupby("ticker")
                        .size()
                        .reindex(
                            EXPECTED_TICKERS,
                            fill_value=0,
                        )
                    )

                else:

                    counts = pd.Series(
                        0,
                        index=EXPECTED_TICKERS,
                    )

                success_status = (
                    "asof_market_close"
                    if (
                        target_mode
                        ==
                        "AUTOMATIC_MARKET_CLOSE_ASOF"
                        and
                        pd.Timestamp(
                            date_string
                        ).normalize()
                        ==
                        target_date
                    )
                    else
                    "completed"
                )

                update_control_row(
                    control,
                    date_string=date_string,
                    status=success_status,
                    attempts=attempt,
                    candidate_rows=len(raw),
                    event_rows=len(
                        new_events
                    ),
                    error="",
                )

                atomic_csv(
                    events,
                    EVENTS_FILE,
                )

                atomic_csv(
                    control,
                    CONTROL_FILE,
                )

                print(
                    f"OK intento={attempt} "
                    f"GB={gb:.3f} "
                    f"candidatos={len(raw):,} "
                    f"eventos={len(new_events):,} "
                    f"nuevos_unicos={unique_added:,}"
                )

                print("")
                print(
                    counts.to_string()
                )

                processed_dates.append(
                    date_string
                )

                success = True
                break

            except Exception as exc:

                last_error = (
                    f"{type(exc).__name__}: "
                    f"{exc}"
                )

                transient = (
                    is_transient(exc)
                )

                print(
                    f"ERROR intento={attempt} "
                    f"transient={transient}: "
                    f"{last_error}"
                )

                update_control_row(
                    control,
                    date_string=date_string,
                    status="pending",
                    attempts=attempt,
                    candidate_rows=0,
                    event_rows=0,
                    error=last_error,
                )

                atomic_csv(
                    control,
                    CONTROL_FILE,
                )

                if (
                    not transient
                    or attempt >= args.retries
                ):
                    break

                wait_seconds = (
                    args.retry_seconds
                    * attempt
                )

                print(
                    f"Retry en "
                    f"{wait_seconds}s..."
                )

                time.sleep(
                    wait_seconds
                )

        if not success:

            failed_dates.append(
                date_string
            )


    # ============================================================
    # AUDITORÍA POST-UPDATE
    # ============================================================

    events = normalize_events(
        pd.read_csv(
            EVENTS_FILE,
            low_memory=False,
        )
    )

    control = normalize_control(
        pd.read_csv(
            CONTROL_FILE,
            low_memory=False,
        )
    )

    final_rows = len(events)

    final_hash = sha256_file(
        EVENTS_FILE
    )

    final_ids = set(
        events["news_id"]
        .astype(str)
    )

    duplicate_ids = int(
        events["news_id"]
        .duplicated()
        .sum()
    )

    lost_initial_ids = (
        initial_ids
        - final_ids
    )

    final_historical_hash = (
        historical_core_hash(
            events
        )
    )

    historical_unchanged = (
        initial_historical_hash
        == final_historical_hash
    )

    control_target_mask = (
        pd.to_datetime(
            control["date"],
            errors="raise",
        )
        <= target_date
    )

    final_satisfied_mask = (
        coverage_satisfied_mask(
            control,
            target_date,
            target_mode,
        )
    )

    current_pending = control.loc[
        control_target_mask
        & ~final_satisfied_mask
    ].copy()

    expected_calendar = set(
        pd.date_range(
            OPERATIONAL_START,
            target_date,
            freq="D",
        )
        .strftime("%Y-%m-%d")
    )

    actual_calendar = set(
        control.loc[
            control_target_mask,
            "date",
        ].astype(str)
    )

    missing_control_dates = sorted(
        expected_calendar
        - actual_calendar
    )

    if duplicate_ids != 0:

        raise RuntimeError(
            "Estado final contiene "
            f"{duplicate_ids} news_id duplicados."
        )

    if lost_initial_ids:

        raise RuntimeError(
            "El update eliminó "
            f"{len(lost_initial_ids)} "
            "news_id existentes."
        )

    if not historical_unchanged:

        raise RuntimeError(
            "El histórico <= 2026-07-09 "
            "cambió durante el update."
        )

    if missing_control_dates:

        raise RuntimeError(
            "Faltan fechas en acquisition control: "
            f"{missing_control_dates}"
        )

    coverage = (
        events.assign(
            _date=pd.to_datetime(
                events["published_date"],
                errors="raise",
            )
        )
        .groupby("ticker")
        .agg(
            rows=(
                "news_id",
                "size",
            ),
            unique_news=(
                "news_id",
                "nunique",
            ),
            first_date=(
                "_date",
                "min",
            ),
            last_event_date=(
                "_date",
                "max",
            ),
        )
        .reindex(
            EXPECTED_TICKERS
        )
    )

    fully_completed_dates = (
        pd.to_datetime(
            control.loc[
                control_target_mask
                & control["status"]
                .astype("string")
                .str.strip()
                .str.lower()
                .eq("completed"),
                "date",
            ],
            errors="raise",
        )
        .dt.normalize()
    )

    completed_through = (
        None
        if fully_completed_dates.empty
        else str(
            fully_completed_dates.max().date()
        )
    )

    operational_coverage_through = (
        str(
            target_date.date()
        )
        if current_pending.empty
        else None
    )

    target_status_rows = control.loc[
        pd.to_datetime(
            control["date"],
            errors="raise",
        )
        .dt.normalize()
        .eq(
            target_date
        ),
        "status",
    ]

    target_status = (
        None
        if target_status_rows.empty
        else str(
            target_status_rows.iloc[0]
        )
    )

    run_status = (
        "VALIDATED_UPDATE"
        if current_pending.empty
        else "PARTIAL"
    )


    # ============================================================
    # ACTUALIZAR MANIFEST OFICIAL
    # ============================================================

    old_manifest = {}

    if STATE_MANIFEST.exists():

        try:

            old_manifest = json.loads(
                STATE_MANIFEST.read_text(
                    encoding="utf-8"
                )
            )

        except Exception:

            old_manifest = {}

    state_manifest = (
        old_manifest.copy()
    )

    state_manifest[
        "last_operational_update_utc"
    ] = utc_iso()

    state_manifest[
        "run_status"
    ] = (
        "validated_operational_state"
        if current_pending.empty
        else "partial_operational_state"
    )

    state_manifest[
        "operational_update_contract"
    ] = {
        "automatic_date_detection":
            True,

        "timezone":
            TIMEZONE_NAME,

        "normal_target":
            (
                "last_fully_closed_calendar_day_"
                "or_market_close_asof"
            ),

        "manual_through_date":
            "audit_override_only",

        "ticker_count":
            10,

        "tickers":
            EXPECTED_TICKERS,

        "acquisition_control":
            str(
                CONTROL_FILE
                .relative_to(
                    PROJECT_ROOT
                )
            ),

        "create_bqstorage_client":
            False,

        "gap_detection_basis":
            (
                "acquisition_control_"
                "not_event_presence"
            ),

        "zero_events_mean_gap":
            False,

        "historical_rebuild":
            False,

        "research_cutoff":
            "2026-07-09",

        "description_used_for_semantics":
            False,
    }

    state_manifest[
        "current_state"
    ] = {
        "rows":
            int(final_rows),

        "unique_news":
            int(
                events["news_id"]
                .nunique()
            ),

        "duplicate_news_id":
            duplicate_ids,

        "data_sha256":
            final_hash,

        "completed_through":
            completed_through,

        "operational_coverage_through":
            operational_coverage_through,

        "target_status":
            target_status,

        "pending_dates":
            current_pending[
                "date"
            ]
            .astype(str)
            .tolist(),

        "historical_core_unchanged":
            bool(
                historical_unchanged
            ),
    }

    atomic_json(
        state_manifest,
        STATE_MANIFEST,
    )


    # ============================================================
    # MANIFEST DE ESTA EJECUCIÓN
    # ============================================================

    RUN_MANIFEST_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    run_manifest_path = (
        RUN_MANIFEST_DIR
        / (
            "gdelt_daily_update_"
            + run_stamp
            + ".json"
        )
    )

    run_manifest = {
        "created_utc":
            utc_iso(),

        "status":
            run_status,

        "date_resolution": {
            "mode":
                target_mode,

            "timezone":
                TIMEZONE_NAME,

            "target_date":
                str(
                    target_date.date()
                ),
        },

        "initial": {
            "rows":
                int(initial_rows),

            "sha256":
                initial_hash,

            "historical_core_hash":
                initial_historical_hash,
        },

        "final": {
            "rows":
                int(final_rows),

            "sha256":
                final_hash,

            "historical_core_hash":
                final_historical_hash,

            "duplicate_news_id":
                duplicate_ids,
        },

        "delta": {
            "rows":
                int(
                    final_rows
                    - initial_rows
                ),

            "new_unique_news_id":
                int(
                    len(
                        final_ids
                        - initial_ids
                    )
                ),
        },

        "validation": {
            "historical_unchanged":
                bool(
                    historical_unchanged
                ),

            "lost_initial_news_id":
                int(
                    len(
                        lost_initial_ids
                    )
                ),

            "missing_control_dates":
                missing_control_dates,
        },

        "processed_dates":
            processed_dates,

        "failed_dates":
            failed_dates,

        "pending_dates":
            current_pending[
                "date"
            ]
            .astype(str)
            .tolist(),

        "backup":
            str(
                backup_dir
                .relative_to(
                    PROJECT_ROOT
                )
            ),
    }

    atomic_json(
        run_manifest,
        run_manifest_path,
    )


    # ============================================================
    # RESULTADO
    # ============================================================

    print("")
    print("=" * 100)
    print("RESUMEN FINAL")
    print("=" * 100)

    print(
        "Filas antes:",
        f"{initial_rows:,}",
    )

    print(
        "Filas después:",
        f"{final_rows:,}",
    )

    print(
        "Delta filas:",
        f"{final_rows - initial_rows:,}",
    )

    print(
        "Nuevos news_id:",
        f"{len(final_ids - initial_ids):,}",
    )

    print(
        "news_id perdidos:",
        len(lost_initial_ids),
    )

    print(
        "Duplicados:",
        duplicate_ids,
    )

    print(
        "Histórico <= 2026-07-09 intacto:",
        historical_unchanged,
    )

    print(
        "Fechas procesadas:",
        processed_dates,
    )

    print(
        "Fechas fallidas:",
        failed_dates,
    )

    print(
        "Pendientes hasta target:",
        len(current_pending),
    )

    print(
        "Fechas faltantes en control:",
        len(
            missing_control_dates
        ),
    )

    print("")
    print(
        "Cobertura por ticker:"
    )

    print(
        coverage.to_string()
    )

    print("")
    print(
        "SHA256 antes:",
        initial_hash,
    )

    print(
        "SHA256 después:",
        final_hash,
    )

    print("")
    print(
        "Control:",
        CONTROL_FILE.relative_to(
            PROJECT_ROOT
        ),
    )

    print(
        "Run manifest:",
        run_manifest_path.relative_to(
            PROJECT_ROOT
        ),
    )

    print("")
    print(
        "RUN_STATUS:",
        run_status,
    )


if __name__ == "__main__":
    main()
