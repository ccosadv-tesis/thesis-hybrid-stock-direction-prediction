#!/usr/bin/env python3
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import runpy
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd


# =============================================================================
# ROOT / CONFIG
# =============================================================================

ROOT = Path(__file__).resolve().parents[2]

STATE_DIR = (
    ROOT
    / "data/runtime"
)

MANIFEST_DIR = (
    ROOT
    / "manifests/runtime"
)

OUTPUT_DIR = (
    ROOT
    / "data/runtime/outputs"
)

LOG_DIR = (
    ROOT
    / "reports/logs/runtime"
)

RUN_MANIFEST_DIR = (
    MANIFEST_DIR
    / "daily_pipeline_runs"
)

LOCK_FILE = (
    STATE_DIR
    / ".run_daily_t1_operational.lock"
)


EXPECTED_TICKERS = {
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
}

OPERATIONAL_START = pd.Timestamp(
    "2026-08-10"
)

TIMEZONE_NAME = (
    "America/New_York"
)

CONFIG_IDS = {
    f"K{k}_A{a}"
    for k in [
        "01",
        "03",
        "05",
        "10",
        "20",
    ]
    for a in [
        "50",
        "70",
        "85",
    ]
}

EXPECTED_CONFIGS = len(
    CONFIG_IDS
)

EXPECTED_SHADOW_ROWS_PER_DATE = (
    len(EXPECTED_TICKERS)
    * EXPECTED_CONFIGS
)


# =============================================================================
# SCRIPTS
# =============================================================================

PHASES_DIR = (
    ROOT
    / "src/pipeline/phases"
)

MODULES_DIR = (
    ROOT
    / "src/pipeline/modules"
)

FINANCIAL_SCRIPT = (
    PHASES_DIR
    / "phase_01_financial.py"
)

GDELT_SCRIPT = (
    PHASES_DIR
    / "phase_02_gdelt.py"
)

NEWSAPI_SCRIPT = (
    PHASES_DIR
    / "phase_03_newsapi.py"
)

BASELINE_SCRIPT = (
    PHASES_DIR
    / "phase_04_baseline.py"
)

SEMANTIC_PROMOTION_SCRIPT = (
    PHASES_DIR
    / "phase_05_semantic.py"
)

SEMANTIC_VALIDATOR_SCRIPT = (
    MODULES_DIR
    / "p05_semantic_state_validator.py"
)

CHAMPION_SCRIPT = (
    PHASES_DIR
    / "phase_06_champion_challenger.py"
)

HYBRID_SCRIPT = (
    PHASES_DIR
    / "phase_07_hybrid_prediction.py"
)


# =============================================================================
# FILES
# =============================================================================

FINANCIAL_FILE = (
    STATE_DIR
    / "financial_features_daily_target_t1.csv"
)

BASELINE_FILE = (
    STATE_DIR
    / "baseline_predictions_operational_t1.csv"
)

BASELINE_CANONICAL_FILE = (
    STATE_DIR
    / "baseline_history_t1.csv"
)

SEMANTIC_MANIFEST = (
    MANIFEST_DIR
    / "semantic_state_manifest_t1.json"
)

REGISTRY_MANIFEST = (
    MANIFEST_DIR
    / "semantic_identity_registry_manifest_t1.json"
)

GDELT_CONTROL_FILE = (
    STATE_DIR
    / "gdelt_acquisition_control_t1.csv"
)

HYBRID_FILE = (
    STATE_DIR
    / "hybrid_predictions_operational_t1.csv"
)

def load_champion_contract_paths() -> dict[str, Path]:
    """
    Champion–Challenger es la fuente única de verdad
    para los nombres/rutas de sus propios artefactos.

    Importamos únicamente definiciones del script.
    main() no se ejecuta porque run_name != "__main__".
    """

    namespace = runpy.run_path(
        str(
            CHAMPION_SCRIPT
        ),
        run_name="__champion_contract__",
    )

    required = [
        "CHAMPION_STATE_FILE",
        "SHADOW_PREDICTIONS_FILE",
    ]

    missing = [
        name
        for name in required
        if name not in namespace
    ]

    if missing:

        raise RuntimeError(
            "Contrato Champion–Challenger "
            "incompleto. Faltan: "
            f"{missing}"
        )

    result = {}

    for name in required:

        value = Path(
            namespace[
                name
            ]
        ).expanduser()

        if not value.is_absolute():

            value = (
                ROOT
                / value
            )

        result[
            name
        ] = value.resolve()

    return result


CHAMPION_CONTRACT_PATHS = (
    load_champion_contract_paths()
)

CHAMPION_STATE_FILE = (
    CHAMPION_CONTRACT_PATHS[
        "CHAMPION_STATE_FILE"
    ]
)

SHADOW_FILE = (
    CHAMPION_CONTRACT_PATHS[
        "SHADOW_PREDICTIONS_FILE"
    ]
)

APP_FILE = (
    OUTPUT_DIR
    / "daily_decision_signals_t1.csv"
)

RESEARCH_MANIFEST = (
    ROOT
    / "artifacts/scientific/results"
    / "exhaustive_formula_search"
    / "exhaustive_20260728_053912"
    / "32_aligned_semantic_financial_similarity"
    / "00_manifest"
    / "semantic_financial_similarity_manifest_t1.json"
)


# =============================================================================
# UTILIDADES
# =============================================================================

def utc_now() -> str:

    return datetime.now(
        timezone.utc
    ).isoformat()


def sha256_file(
    path: Path,
) -> str:

    digest = hashlib.sha256()

    with path.open(
        "rb"
    ) as handle:

        for block in iter(
            lambda: handle.read(
                1024 * 1024
            ),
            b"",
        ):

            digest.update(
                block
            )

    return digest.hexdigest()


def load_json(
    path: Path,
) -> dict:

    if not path.exists():

        raise FileNotFoundError(
            path
        )

    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def atomic_json(
    path: Path,
    payload: dict,
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_name(
        path.name
        + ".tmp"
    )

    temporary.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )

    os.replace(
        temporary,
        path,
    )


def parse_date(
    series: pd.Series,
) -> pd.Series:

    return pd.to_datetime(
        series,
        format="mixed",
        errors="raise",
    ).dt.normalize()


def extract_run_status(
    output: str,
) -> str | None:

    statuses = []

    for line in output.splitlines():

        if line.strip().startswith(
            "RUN_STATUS:"
        ):

            statuses.append(
                line.split(
                    ":",
                    1,
                )[1].strip()
            )

    if not statuses:
        return None

    return statuses[
        -1
    ]


def concise_lines(
    output: str,
) -> list[str]:

    tokens = [
        "RUN_STATUS:",
        "SEMANTIC_",
        "HYBRID_OPERATIONAL_STATUS:",
        "CHAMPION_CHALLENGER_STATUS:",
        "Financial max:",
        "Financial state hasta:",
        "Target operacional seguro:",
        "Target incremental:",
        "Safe operational target:",
        "Fecha operacional derivada:",
        "Siguiente gap:",
        "Gaps pendientes:",
        "Gaps operacionales pendientes:",
        "Delta filas:",
        "Pendientes hasta target:",
        "Champion vigente:",
        "Review status:",
    ]

    result = []

    for line in output.splitlines():

        if any(
            token in line
            for token in tokens
        ):

            result.append(
                line
            )

    return result[
        -30:
    ]


# =============================================================================
# LOG
# =============================================================================

class PipelineLog:

    def __init__(
        self,
        path: Path,
    ):

        self.path = path

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

    def write(
        self,
        text: str,
    ) -> None:

        with self.path.open(
            "a",
            encoding="utf-8",
        ) as handle:

            handle.write(
                text
            )

            if (
                text
                and
                not text.endswith(
                    "\n"
                )
            ):

                handle.write(
                    "\n"
                )

    def info(
        self,
        text: str,
    ) -> None:

        print(
            text,
            flush=True,
        )

        self.write(
            text
        )


# =============================================================================
# LOCK
# =============================================================================

class PipelineLock:

    def __init__(
        self,
        path: Path,
    ):

        self.path = path
        self.handle = None

    def __enter__(
        self,
    ):

        self.path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.handle = self.path.open(
            "w",
            encoding="utf-8",
        )

        try:

            fcntl.flock(
                self.handle.fileno(),
                (
                    fcntl.LOCK_EX
                    |
                    fcntl.LOCK_NB
                ),
            )

        except BlockingIOError as exc:

            raise RuntimeError(
                "PIPELINE_ALREADY_RUNNING: "
                "ya existe otra actualización "
                "operacional en ejecución."
            ) from exc

        self.handle.write(
            json.dumps(
                {
                    "pid":
                        os.getpid(),

                    "started_at_utc":
                        utc_now(),
                }
            )
        )

        self.handle.flush()

        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):

        if self.handle is not None:

            try:

                fcntl.flock(
                    self.handle.fileno(),
                    fcntl.LOCK_UN,
                )

            finally:

                self.handle.close()

        try:

            self.path.unlink(
                missing_ok=True
            )

        except Exception:
            pass


# =============================================================================
# SUBPROCESS
# =============================================================================

# =============================================================================
# ESTADO PERSISTENTE DE EJECUCIÓN OPERACIONAL
# =============================================================================

RUNTIME_STATUS_FILE = (
    ROOT
    / "manifests/runtime"
    / "runtime_status_t1.json"
)


def _runtime_now() -> str:

    from datetime import (
        datetime as _datetime,
        timezone as _timezone,
    )

    return _datetime.now(
        _timezone.utc
    ).isoformat()


def _runtime_read() -> dict:

    import json as _json

    if not RUNTIME_STATUS_FILE.exists():

        return {}

    try:

        value = _json.loads(
            RUNTIME_STATUS_FILE.read_text(
                encoding="utf-8"
            )
        )

        if isinstance(
            value,
            dict,
        ):

            return value

    except Exception:

        pass

    return {}


def _runtime_write(
    payload: dict,
) -> None:

    import json as _json
    import os as _os

    RUNTIME_STATUS_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    payload[
        "updated_at_utc"
    ] = _runtime_now()

    temporary = (
        RUNTIME_STATUS_FILE
        .with_name(
            RUNTIME_STATUS_FILE.name
            + f".{_os.getpid()}.tmp"
        )
    )

    temporary.write_text(
        _json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    temporary.replace(
        RUNTIME_STATUS_FILE
    )


def _runtime_pid_alive(
    pid,
) -> bool:

    import subprocess as _subprocess

    try:

        pid = int(
            pid
        )

    except Exception:

        return False

    if pid <= 0:

        return False

    try:

        result = _subprocess.run(
            [
                "ps",
                "-p",
                str(
                    pid
                ),
                "-o",
                "command=",
            ],
            text=True,
            capture_output=True,
            timeout=5,
        )

    except Exception:

        return False

    return bool(
        result.returncode == 0
        and
        "run_daily_t1_operational.py"
        in result.stdout
    )


def _runtime_duration(
    start_value,
    end_value,
):

    from datetime import (
        datetime as _datetime,
    )

    if not start_value or not end_value:

        return None

    try:

        start = _datetime.fromisoformat(
            str(
                start_value
            ).replace(
                "Z",
                "+00:00",
            )
        )

        end = _datetime.fromisoformat(
            str(
                end_value
            ).replace(
                "Z",
                "+00:00",
            )
        )

        return max(
            0.0,
            (
                end
                - start
            ).total_seconds(),
        )

    except Exception:

        return None



def _runtime_csv_dates(
    path,
    column,
):

    try:

        import pandas as _pd

        if not path.exists():

            return []

        frame = _pd.read_csv(
            path,
            usecols=[
                column
            ],
            low_memory=False,
        )

        values = (
            _pd.to_datetime(
                frame[
                    column
                ],
                errors="coerce",
            )
            .dropna()
            .dt.normalize()
            .drop_duplicates()
            .sort_values()
        )

        return list(
            values
        )

    except Exception:

        return []


def _runtime_initial_reference_date():

    path = (
        ROOT
        / "data/runtime"
        / "hybrid_predictions_operational_t1.csv"
    )

    dates = (
        _runtime_csv_dates(
            path,
            "reference_date",
        )
    )

    if not dates:

        return None

    return dates[
        -1
    ].strftime(
        "%Y-%m-%d"
    )


def _runtime_progress_snapshot(
    payload,
    stage_name=None,
) -> dict:
    """
    Snapshot exclusivamente informativo para la UI.

    No controla safe_target, no modifica fechas,
    no decide qué jornadas procesa el pipeline y
    nunca debe bloquear la ejecución operacional.
    """

    try:

        import pandas as _pd
        import re as _re

        state_dir = (
            ROOT
            / "data/runtime"
        )

        prices_file = (
            state_dir
            / "prices_t1.csv"
        )

        hybrid_file = (
            state_dir
            / "hybrid_predictions_operational_t1.csv"
        )

        gdelt_control_file = (
            state_dir
            / "gdelt_acquisition_control_t1.csv"
        )


        initial_text = payload.get(
            "initial_reference_date"
        )

        if not initial_text:

            initial_text = (
                _runtime_initial_reference_date()
            )


        initial = _pd.to_datetime(
            initial_text,
            errors="coerce",
        )

        if _pd.isna(
            initial
        ):

            return {}

        initial = _pd.Timestamp(
            initial
        ).normalize()


        market_dates = (
            _runtime_csv_dates(
                prices_file,
                "date",
            )
        )

        if not market_dates:

            return {
                "initial_reference_date":
                    initial.strftime(
                        "%Y-%m-%d"
                    )
            }


        financial_max = market_dates[
            -1
        ]


        completed_dates = set()

        if gdelt_control_file.exists():

            try:

                control = _pd.read_csv(
                    gdelt_control_file,
                    low_memory=False,
                )

                if (
                    "date" in control.columns
                    and
                    "status"
                    in control.columns
                ):

                    control_dates = (
                        _pd.to_datetime(
                            control["date"],
                            errors="coerce",
                        )
                        .dt.normalize()
                    )
                    
                    control_status = (
                        control["status"]
                        .astype(str)
                        .str.strip()
                        .str.lower()
                    )
                    
                    # Cobertura informativa alineada con validate_gdelt_control():
                    # - fechas anteriores: completed;
                    # - propia fecha objetivo: puede ser asof_market_close.
                    mask = (
                        control_status.eq(
                            "completed"
                        )
                        |
                        (
                            control_dates.eq(
                                financial_max
                            )
                            & control_status.eq(
                                "asof_market_close"
                            )
                        )
                    )

                    values = _pd.to_datetime(
                        control.loc[
                            mask,
                            "date",
                        ],
                        errors="coerce",
                    ).dropna()

                    completed_dates = {
                        _pd.Timestamp(
                            value
                        ).normalize()
                        for value
                        in values
                    }

            except Exception:

                completed_dates = set()


        # --------------------------------------------------------------
        # Cobertura GDELT continua posterior al estado inicial.
        # Es deliberadamente conservadora y SOLO informativa.
        # --------------------------------------------------------------

        coverage_through = (
            initial
        )

        cursor = (
            initial
            + _pd.Timedelta(
                days=1
            )
        )

        while cursor <= financial_max:

            if cursor not in completed_dates:

                break

            coverage_through = cursor

            cursor = (
                cursor
                + _pd.Timedelta(
                    days=1
                )
            )


        safe_market_dates = [
            value
            for value in market_dates
            if value <= coverage_through
        ]

        safe_target = (
            safe_market_dates[
                -1
            ]
            if safe_market_dates
            else initial
        )


        pending_dates = [
            value
            for value in market_dates
            if (
                value > initial
                and
                value <= safe_target
            )
        ]


        blocked_market_dates = [
            value
            for value in market_dates
            if value > safe_target
        ]


        hybrid_dates = (
            _runtime_csv_dates(
                hybrid_file,
                "reference_date",
            )
        )

        current_hybrid = (
            hybrid_dates[
                -1
            ]
            if hybrid_dates
            else initial
        )


        current_reference = None

        stage_text = str(
            stage_name
            or ""
        )

        match = _re.search(
            r"\b(20\d{2}-\d{2}-\d{2})\b",
            stage_text,
        )

        if match:

            parsed_stage_date = _pd.to_datetime(
                match.group(
                    1
                ),
                errors="coerce",
            )

            if _pd.notna(
                parsed_stage_date
            ):

                current_reference = (
                    _pd.Timestamp(
                        parsed_stage_date
                    ).normalize()
                )


        elif stage_text.startswith(
            "5A."
        ):

            remaining = [
                value
                for value in pending_dates
                if value > current_hybrid
            ]

            if remaining:

                current_reference = (
                    remaining[
                        0
                    ]
                )


        elif (
            current_hybrid > initial
            and
            current_hybrid
            in pending_dates
        ):

            current_reference = (
                current_hybrid
            )


        current_index = None

        if (
            current_reference
            in pending_dates
        ):

            current_index = (
                pending_dates.index(
                    current_reference
                )
                + 1
            )


        return {
            "initial_reference_date":
                initial.strftime(
                    "%Y-%m-%d"
                ),

            "market_available_date":
                financial_max.strftime(
                    "%Y-%m-%d"
                ),

            "coverage_through_date":
                coverage_through.strftime(
                    "%Y-%m-%d"
                ),

            "safe_target_date":
                safe_target.strftime(
                    "%Y-%m-%d"
                ),

            "pending_dates":
                [
                    value.strftime(
                        "%Y-%m-%d"
                    )
                    for value
                    in pending_dates
                ],

            "total_dates":
                len(
                    pending_dates
                ),

            "current_reference_date":
                (
                    current_reference.strftime(
                        "%Y-%m-%d"
                    )
                    if current_reference
                    is not None
                    else None
                ),

            "current_index":
                current_index,

            "blocked_market_dates":
                [
                    value.strftime(
                        "%Y-%m-%d"
                    )
                    for value
                    in blocked_market_dates
                ],

            "blocked_count":
                len(
                    blocked_market_dates
                ),
        }

    except Exception:

        # Nunca permitir que una función informativa
        # bloquee el pipeline operacional.
        return {}


def _runtime_initialize() -> None:

    import os as _os

    previous = (
        _runtime_read()
    )

    previous_status = str(
        previous.get(
            "status",
            ""
        )
    ).upper()

    previous_pid = previous.get(
        "pid"
    )

    if (
        previous_status
        == "RUNNING"
        and
        _runtime_pid_alive(
            previous_pid
        )
        and
        int(
            previous_pid
        )
        != _os.getpid()
    ):

        raise RuntimeError(
            "Ya existe una actualización "
            "operacional activa con PID "
            f"{previous_pid}."
        )

    now = _runtime_now()

    initial_reference_date = (
        _runtime_initial_reference_date()
    )

    payload = {
        "schema_version":
            1,

        "status":
            "RUNNING",

        "pid":
            int(
                _os.getpid()
            ),

        "started_at_utc":
            now,

        "completed_at_utc":
            None,

        "duration_seconds":
            None,

        "current_stage":
            "Preparando actualización",

        "current_stage_started_at_utc":
            now,

        "last_stage":
            None,

        "completed_stages":
            [],

        "last_error":
            None,

        "initial_reference_date":
            initial_reference_date,
    }

    payload.update(
        _runtime_progress_snapshot(
            payload,
            "Preparando actualización",
        )
    )

    _runtime_write(
        payload
    )


def _runtime_stage_started(
    stage_name: str,
) -> None:

    import os as _os

    payload = (
        _runtime_read()
    )

    now = _runtime_now()

    payload.update(
        {
            "status":
                "RUNNING",

            "pid":
                int(
                    _os.getpid()
                ),

            "current_stage":
                str(
                    stage_name
                ),

            "current_stage_started_at_utc":
                now,

            "last_error":
                None,
        }
    )

    if not isinstance(
        payload.get(
            "completed_stages"
        ),
        list,
    ):

        payload[
            "completed_stages"
        ] = []

    payload.update(
        _runtime_progress_snapshot(
            payload,
            stage_name,
        )
    )

    _runtime_write(
        payload
    )



def _runtime_stage_completed(
    stage_name: str,
    result,
) -> None:

    payload = (
        _runtime_read()
    )

    completed_at = (
        _runtime_now()
    )

    started_at = (
        payload.get(
            "current_stage_started_at_utc"
        )
    )

    entry = {
        "name":
            str(
                stage_name
            ),

        "started_at_utc":
            started_at,

        "completed_at_utc":
            completed_at,

        "duration_seconds":
            _runtime_duration(
                started_at,
                completed_at,
            ),

        "failed":
            False,
    }

    if isinstance(
        result,
        dict,
    ):

        entry[
            "returncode"
        ] = result.get(
            "returncode"
        )

        entry[
            "run_status"
        ] = result.get(
            "run_status"
        )

        entry[
            "nonblocking"
        ] = result.get(
            "nonblocking"
        )

    completed = payload.get(
        "completed_stages"
    )

    if not isinstance(
        completed,
        list,
    ):

        completed = []

    completed.append(
        entry
    )

    payload.update(
        {
            "completed_stages":
                completed,

            "last_stage":
                str(
                    stage_name
                ),

            "current_stage":
                None,

            "current_stage_started_at_utc":
                None,
        }
    )

    payload.update(
        _runtime_progress_snapshot(
            payload,
            stage_name,
        )
    )

    _runtime_write(
        payload
    )



def _runtime_stage_failed(
    stage_name: str,
    error,
) -> None:

    payload = (
        _runtime_read()
    )

    completed_at = (
        _runtime_now()
    )

    started_at = (
        payload.get(
            "current_stage_started_at_utc"
        )
    )

    completed = payload.get(
        "completed_stages"
    )

    if not isinstance(
        completed,
        list,
    ):

        completed = []

    completed.append(
        {
            "name":
                str(
                    stage_name
                ),

            "started_at_utc":
                started_at,

            "completed_at_utc":
                completed_at,

            "duration_seconds":
                _runtime_duration(
                    started_at,
                    completed_at,
                ),

            "failed":
                True,

            "error":
                str(
                    error
                )[:3000],
        }
    )

    payload.update(
        {
            "status":
                "FAILED",

            "completed_stages":
                completed,

            "last_stage":
                str(
                    stage_name
                ),

            "current_stage":
                str(
                    stage_name
                ),

            "last_error":
                str(
                    error
                )[:3000],
        }
    )

    _runtime_write(
        payload
    )


def _runtime_finalize(
    status: str,
    *,
    error=None,
) -> None:

    payload = (
        _runtime_read()
    )

    completed_at = (
        _runtime_now()
    )

    started_at = payload.get(
        "started_at_utc"
    )

    payload.update(
        {
            "status":
                str(
                    status
                ).upper(),

            "completed_at_utc":
                completed_at,

            "duration_seconds":
                _runtime_duration(
                    started_at,
                    completed_at,
                ),

            "current_stage":
                None,

            "current_stage_started_at_utc":
                None,

            "last_error":
                (
                    str(
                        error
                    )[:5000]
                    if error is not None
                    else None
                ),
        }
    )

    _runtime_write(
        payload
    )


def _runtime_main_entrypoint() -> None:

    # Audit-only debe ser estrictamente no destructivo respecto al
    # estado persistente de ejecución. main() ya valida los artefactos
    # canónicos y retorna antes de ejecutar cualquier updater.
    if "--audit-only" in sys.argv[1:]:

        main()

        return

    _runtime_initialize()

    try:

        main()

    except BaseException as exc:

        _runtime_finalize(
            "FAILED",
            error=exc,
        )

        raise

    else:

        _runtime_finalize(
            "COMPLETED"
        )


def _run_stage_impl(
    *,
    name: str,
    command: list[str],
    environment: dict,
    log: PipelineLog,
    timeout: int,
    nonblocking: bool = False,
) -> dict:

    log.info(
        ""
    )

    log.info(
        "=" * 92
    )

    log.info(
        name
    )

    log.info(
        "=" * 92
    )

    started = utc_now()

    try:

        result = subprocess.run(
            command,
            cwd=ROOT,
            env=environment,
            text=True,
            capture_output=True,
            timeout=timeout,
        )

        output = (
            result.stdout
            + (
                "\n"
                if (
                    result.stdout
                    and
                    result.stderr
                )
                else ""
            )
            + result.stderr
        )

    except subprocess.TimeoutExpired as exc:

        output = (
            (exc.stdout or "")
            + "\n"
            + (exc.stderr or "")
        )

        log.write(
            output
        )

        if nonblocking:

            log.info(
                "WARNING: timeout no bloqueante "
                f"en {name}"
            )

            return {
                "name":
                    name,

                "returncode":
                    None,

                "run_status":
                    "TIMEOUT_NONBLOCKING",

                "started_at_utc":
                    started,

                "completed_at_utc":
                    utc_now(),

                "nonblocking":
                    True,
            }

        raise RuntimeError(
            f"TIMEOUT en {name}"
        ) from exc


    log.write(
        output
    )

    for line in concise_lines(
        output
    ):

        print(
            line,
            flush=True,
        )


    status = extract_run_status(
        output
    )


    if result.returncode != 0:

        if nonblocking:

            log.info(
                "WARNING: fallo no bloqueante "
                f"en {name}; "
                f"returncode={result.returncode}"
            )

            return {
                "name":
                    name,

                "returncode":
                    result.returncode,

                "run_status":
                    status
                    or "FAILED_NONBLOCKING",

                "started_at_utc":
                    started,

                "completed_at_utc":
                    utc_now(),

                "nonblocking":
                    True,
            }

        tail = "\n".join(
            output.splitlines()[
                -80:
            ]
        )

        print(
            tail,
            file=sys.stderr,
        )

        raise RuntimeError(
            f"{name} terminó con "
            f"returncode={result.returncode}"
        )


    return {
        "name":
            name,

        "returncode":
            result.returncode,

        "run_status":
            status,

        "started_at_utc":
            started,

        "completed_at_utc":
            utc_now(),

        "nonblocking":
            nonblocking,
    }


def run_stage(
    *,
    name: str,
    command: list[str],
    environment: dict,
    log: PipelineLog,
    timeout: int,
    nonblocking: bool = False,
) -> dict:

    _runtime_stage_started(
        name
    )

    try:

        result = _run_stage_impl(
            name=name,
            command=command,
            environment=environment,
            log=log,
            timeout=timeout,
            nonblocking=nonblocking,
        )

    except BaseException as exc:

        _runtime_stage_failed(
            name,
            exc,
        )

        raise

    _runtime_stage_completed(
        name,
        result,
    )

    return result



# =============================================================================
# FINANCIAL CLOCK
# =============================================================================

def load_financial_clock() -> dict:

    if not FINANCIAL_FILE.exists():

        raise FileNotFoundError(
            FINANCIAL_FILE
        )

    frame = pd.read_csv(
        FINANCIAL_FILE,
        usecols=[
            "ticker",
            "date",
        ],
        low_memory=False,
    )

    frame[
        "ticker"
    ] = (
        frame[
            "ticker"
        ]
        .astype(str)
        .str.upper()
        .str.strip()
    )

    frame[
        "date"
    ] = parse_date(
        frame[
            "date"
        ]
    )

    if frame.duplicated(
        [
            "ticker",
            "date",
        ]
    ).any():

        raise RuntimeError(
            "Financial contiene "
            "duplicados ticker-date."
        )

    if set(
        frame[
            "ticker"
        ].unique()
    ) != EXPECTED_TICKERS:

        raise RuntimeError(
            "Universo financiero inesperado."
        )

    latest_by_ticker = (
        frame.groupby(
            "ticker"
        )[
            "date"
        ]
        .max()
    )

    if latest_by_ticker.nunique() != 1:

        raise RuntimeError(
            "Los 10 tickers financieros "
            "no terminan en la misma fecha."
        )

    financial_max = pd.Timestamp(
        latest_by_ticker.iloc[
            0
        ]
    ).normalize()

    coverage = (
        frame.groupby(
            "date"
        )[
            "ticker"
        ]
        .nunique()
        .sort_index()
    )

    incomplete = coverage.loc[
        coverage.ne(
            len(
                EXPECTED_TICKERS
            )
        )
    ]

    if not incomplete.empty:

        raise RuntimeError(
            "Financial contiene sesiones "
            "incompletas."
        )

    # El updater financiero upstream ya controla cuándo una
    # sesión puede incorporarse al estado oficial y aplica
    # el margen de consolidación posterior al cierre.
    #
    # Por tanto, el reloj operacional no debe volver a
    # imponer "ayer calendario". La última fecha financiera
    # validada es la fuente de verdad del target seguro.
    safe_calendar_cutoff = pd.Timestamp(
        financial_max
    ).normalize()

    eligible = [
        pd.Timestamp(
            value
        ).normalize()
        for value in coverage.index
        if pd.Timestamp(
            value
        ).normalize()
        <= safe_calendar_cutoff
    ]

    if not eligible:

        raise RuntimeError(
            "No existe target operacional "
            "financiero elegible."
        )

    safe_target = max(
        eligible
    )

    market_dates = [
        pd.Timestamp(
            value
        ).normalize()
        for value in coverage.index
        if (
            pd.Timestamp(
                value
            ).normalize()
            >= OPERATIONAL_START
            and
            pd.Timestamp(
                value
            ).normalize()
            <= safe_target
        )
    ]

    return {
        "financial_max":
            financial_max,

        "safe_target":
            safe_target,

        "market_dates":
            market_dates,
    }


# =============================================================================
# STATE CLOCK
# =============================================================================

def max_reference_date(
    path: Path,
    date_column: str,
) -> pd.Timestamp | None:

    if not path.exists():

        return None

    frame = pd.read_csv(
        path,
        usecols=[
            date_column,
        ],
        low_memory=False,
    )

    if frame.empty:

        return None

    dates = parse_date(
        frame[
            date_column
        ]
    )

    operational = dates.loc[
        dates.ge(
            OPERATIONAL_START
        )
    ]

    if operational.empty:

        return None

    return pd.Timestamp(
        operational.max()
    ).normalize()


def state_clock() -> dict:

    financial = (
        load_financial_clock()
    )

    semantic_manifest = (
        load_json(
            SEMANTIC_MANIFEST
        )
    )

    registry_manifest = (
        load_json(
            REGISTRY_MANIFEST
        )
    )

    semantic_end = pd.Timestamp(
        semantic_manifest[
            "operational_extension_end"
        ]
    ).normalize()

    registry_end = pd.Timestamp(
        registry_manifest[
            "operational_end"
        ]
    ).normalize()

    if semantic_end != registry_end:

        raise RuntimeError(
            "Semantic state e identity registry "
            "no están alineados."
        )

    hybrid_end = max_reference_date(
        HYBRID_FILE,
        "reference_date",
    )

    shadow_end = max_reference_date(
        SHADOW_FILE,
        "reference_date",
    )

    baseline_end = max_reference_date(
        BASELINE_FILE,
        "reference_date",
    )

    return {
        **financial,

        "baseline_end":
            baseline_end,

        "semantic_end":
            semantic_end,

        "registry_end":
            registry_end,

        "hybrid_end":
            hybrid_end,

        "shadow_end":
            shadow_end,
    }


# =============================================================================
# PANEL VALIDATION
# =============================================================================

def validate_ten_ticker_panel(
    *,
    path: Path,
    date_column: str,
    expected_dates: list[pd.Timestamp],
    label: str,
) -> pd.DataFrame:

    frame = pd.read_csv(
        path,
        low_memory=False,
    )

    required = {
        "ticker",
        date_column,
    }

    missing = (
        required
        - set(
            frame.columns
        )
    )

    if missing:

        raise RuntimeError(
            f"{label}: faltan columnas "
            f"{sorted(missing)}"
        )

    frame[
        "ticker"
    ] = (
        frame[
            "ticker"
        ]
        .astype(str)
        .str.upper()
        .str.strip()
    )

    frame[
        date_column
    ] = parse_date(
        frame[
            date_column
        ]
    )

    operational = frame.loc[
        (
            frame[
                date_column
            ]
            >= OPERATIONAL_START
        )
        &
        (
            frame[
                date_column
            ]
            <= expected_dates[
                -1
            ]
        )
    ].copy()

    if operational.duplicated(
        [
            "ticker",
            date_column,
        ]
    ).any():

        raise RuntimeError(
            f"{label}: duplicados "
            "ticker-date."
        )

    actual_dates = set(
        operational[
            date_column
        ].unique()
    )

    expected_set = set(
        expected_dates
    )

    if actual_dates != expected_set:

        missing_dates = sorted(
            expected_set
            - actual_dates
        )

        unexpected_dates = sorted(
            actual_dates
            - expected_set
        )

        raise RuntimeError(
            f"{label}: cobertura temporal "
            "incorrecta. "
            f"missing={missing_dates}; "
            f"unexpected={unexpected_dates}"
        )

    coverage = (
        operational.groupby(
            date_column
        )[
            "ticker"
        ]
        .nunique()
    )

    if not coverage.eq(
        len(
            EXPECTED_TICKERS
        )
    ).all():

        raise RuntimeError(
            f"{label}: alguna fecha no tiene "
            "los 10 tickers."
        )

    for date_value, group in (
        operational.groupby(
            date_column
        )
    ):

        if set(
            group[
                "ticker"
            ]
        ) != EXPECTED_TICKERS:

            raise RuntimeError(
                f"{label}: universo incorrecto "
                f"en {date_value}."
            )

    return operational


# =============================================================================
# SHADOW VALIDATION
# =============================================================================

def validate_shadow(
    expected_dates: list[pd.Timestamp],
) -> pd.DataFrame:

    shadow = pd.read_csv(
        SHADOW_FILE,
        low_memory=False,
    )

    required = {
        "ticker",
        "reference_date",
        "config_id",
    }

    missing = (
        required
        - set(
            shadow.columns
        )
    )

    if missing:

        raise RuntimeError(
            "Shadow history sin columnas: "
            f"{sorted(missing)}"
        )

    shadow[
        "ticker"
    ] = (
        shadow[
            "ticker"
        ]
        .astype(str)
        .str.upper()
        .str.strip()
    )

    shadow[
        "config_id"
    ] = (
        shadow[
            "config_id"
        ]
        .astype(str)
        .str.strip()
    )

    shadow[
        "reference_date"
    ] = parse_date(
        shadow[
            "reference_date"
        ]
    )

    operational = shadow.loc[
        (
            shadow[
                "reference_date"
            ]
            >= OPERATIONAL_START
        )
        &
        (
            shadow[
                "reference_date"
            ]
            <= expected_dates[
                -1
            ]
        )
    ].copy()

    if operational.duplicated(
        [
            "config_id",
            "ticker",
            "reference_date",
        ]
    ).any():

        raise RuntimeError(
            "Shadow history contiene "
            "duplicados config-ticker-date."
        )

    actual_dates = set(
        operational[
            "reference_date"
        ].unique()
    )

    if actual_dates != set(
        expected_dates
    ):

        raise RuntimeError(
            "Shadow history no cubre "
            "exactamente las fechas esperadas."
        )

    for date_value, group in (
        operational.groupby(
            "reference_date"
        )
    ):

        if len(
            group
        ) != EXPECTED_SHADOW_ROWS_PER_DATE:

            raise RuntimeError(
                "Shadow rows incorrectas en "
                f"{date_value}: "
                f"{len(group)}"
            )

        if set(
            group[
                "config_id"
            ]
        ) != CONFIG_IDS:

            raise RuntimeError(
                "Configuraciones shadow "
                f"incompletas en {date_value}."
            )

        config_coverage = (
            group.groupby(
                "config_id"
            )[
                "ticker"
            ]
            .nunique()
        )

        if not config_coverage.eq(
            len(
                EXPECTED_TICKERS
            )
        ).all():

            raise RuntimeError(
                "Alguna configuración shadow "
                "no tiene los 10 tickers."
            )

    return operational


# =============================================================================
# OUTCOME VALIDATION
# =============================================================================

def validate_outcomes(
    *,
    frame: pd.DataFrame,
    date_column: str,
    latest_date: pd.Timestamp,
    label: str,
) -> None:

    if (
        "outcome_status"
        not in frame.columns
    ):

        return

    earlier = frame.loc[
        frame[
            date_column
        ]
        < latest_date
    ]

    latest = frame.loc[
        frame[
            date_column
        ]
        .eq(
            latest_date
        )
    ]

    if (
        not earlier.empty
        and
        not earlier[
            "outcome_status"
        ]
        .astype(str)
        .eq(
            "RESOLVED"
        )
        .all()
    ):

        bad = (
            earlier.loc[
                ~earlier[
                    "outcome_status"
                ]
                .astype(str)
                .eq(
                    "RESOLVED"
                )
            ]
        )

        raise RuntimeError(
            f"{label}: existen outcomes "
            "anteriores no resueltos. "
            f"rows={len(bad)}"
        )

    if not latest.empty:

        latest_status = (
            latest[
                "outcome_status"
            ]
            .astype(str)
            .str.strip()
        )

        latest_unique_status = set(
            latest_status.unique()
        )

        allowed_latest_status = {
            "PENDING_T1",
            "RESOLVED",
        }

        if (
            len(latest_unique_status) != 1
            or
            not latest_unique_status.issubset(
                allowed_latest_status
            )
        ):

            status_summary = (
                latest_status
                .value_counts(
                    dropna=False
                )
                .to_dict()
            )

            raise RuntimeError(
                f"{label}: estado inconsistente "
                "en la última predicción. "
                "Debe estar completamente "
                "PENDING_T1 o completamente "
                "RESOLVED. "
                f"status={status_summary}"
            )


# =============================================================================
# GDELT FINAL GATE
# =============================================================================


def validate_gdelt_control(
    safe_target: pd.Timestamp,
) -> None:

    if not GDELT_CONTROL_FILE.exists():

        raise FileNotFoundError(
            GDELT_CONTROL_FILE
        )

    control = pd.read_csv(
        GDELT_CONTROL_FILE,
        low_memory=False,
    )

    required = {
        "date",
        "status",
    }

    missing = (
        required
        - set(
            control.columns
        )
    )

    if missing:

        raise RuntimeError(
            "GDELT control sin columnas requeridas: "
            f"{sorted(missing)}"
        )

    control["date"] = (
        pd.to_datetime(
            control["date"],
            errors="raise",
        )
        .dt.normalize()
    )

    control["status"] = (
        control["status"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    safe_target = pd.Timestamp(
        safe_target
    ).normalize()

    operational_start = pd.Timestamp(
        "2026-07-10"
    )

    expected_dates = pd.date_range(
        operational_start,
        safe_target,
        freq="D",
    )

    actual = control.loc[
        control["date"].le(
            safe_target
        )
        & control["date"].ge(
            operational_start
        )
    ].copy()

    actual_dates = set(
        actual["date"]
    )

    missing_dates = sorted(
        set(expected_dates)
        - actual_dates
    )

    if missing_dates:

        raise RuntimeError(
            "GDELT carece de fechas de control "
            "hasta el target seguro: "
            + ", ".join(
                value.strftime("%Y-%m-%d")
                for value in missing_dates
            )
        )

    # completed es obligatorio para todas las fechas anteriores.
    #
    # Únicamente la propia fecha objetivo puede utilizar
    # asof_market_close. Ese snapshot es suficiente para la
    # predicción de t+1 porque la capa semántica aplica
    # posteriormente el cutoff de 16:00 ET.
    accepted = (
        actual["status"].eq(
            "completed"
        )
        |
        (
            actual["date"].eq(
                safe_target
            )
            & actual["status"].eq(
                "asof_market_close"
            )
        )
    )

    invalid = actual.loc[
        ~accepted,
        [
            "date",
            "status",
        ],
    ].copy()

    if not invalid.empty:

        invalid["date"] = (
            invalid["date"]
            .dt.strftime(
                "%Y-%m-%d"
            )
        )

        raise RuntimeError(
            "GDELT contiene fechas sin cobertura "
            "operacional válida hasta el target seguro:\n"
            + invalid.to_string(
                index=False
            )
        )



# =============================================================================
# AUDITORÍA FINAL
# =============================================================================

def final_audit() -> dict:

    clock = state_clock()

    safe_target = clock[
        "safe_target"
    ]

    expected_dates = clock[
        "market_dates"
    ]

    if not expected_dates:

        raise RuntimeError(
            "No existen fechas operacionales "
            "para auditar."
        )

    if expected_dates[
        -1
    ] != safe_target:

        raise RuntimeError(
            "Calendario financiero y safe target "
            "no terminan en la misma sesión."
        )

    if clock[
        "baseline_end"
    ] != safe_target:

        raise RuntimeError(
            "Baseline no termina en safe target."
        )

    if clock[
        "semantic_end"
    ] != safe_target:

        raise RuntimeError(
            "Semantic state no termina "
            "en safe target."
        )

    if clock[
        "registry_end"
    ] != safe_target:

        raise RuntimeError(
            "Identity registry no termina "
            "en safe target."
        )

    if clock[
        "hybrid_end"
    ] != safe_target:

        raise RuntimeError(
            "Hybrid no termina "
            "en safe target."
        )

    if clock[
        "shadow_end"
    ] != safe_target:

        raise RuntimeError(
            "Shadow no termina "
            "en safe target."
        )

    validate_gdelt_control(
        safe_target
    )

    baseline = validate_ten_ticker_panel(
        path=
            BASELINE_FILE,

        date_column=
            "reference_date",

        expected_dates=
            expected_dates,

        label=
            "Baseline",
    )

    hybrid = validate_ten_ticker_panel(
        path=
            HYBRID_FILE,

        date_column=
            "reference_date",

        expected_dates=
            expected_dates,

        label=
            "Hybrid",
    )

    app = validate_ten_ticker_panel(
        path=
            APP_FILE,

        date_column=
            "reference_date",

        expected_dates=
            expected_dates,

        label=
            "App",
    )

    shadow = validate_shadow(
        expected_dates
    )

    validate_outcomes(
        frame=
            baseline,

        date_column=
            "reference_date",

        latest_date=
            safe_target,

        label=
            "Baseline",
    )

    validate_outcomes(
        frame=
            hybrid,

        date_column=
            "reference_date",

        latest_date=
            safe_target,

        label=
            "Hybrid",
    )

    validate_outcomes(
        frame=
            shadow,

        date_column=
            "reference_date",

        latest_date=
            safe_target,

        label=
            "Shadow",
    )

    champion = load_json(
        CHAMPION_STATE_FILE
    )

    current_champion = str(
        champion[
            "current_champion"
        ]
    )

    if current_champion not in CONFIG_IDS:

        raise RuntimeError(
            "Champion vigente no pertenece "
            "a las 15 configuraciones."
        )

    semantic_manifest = load_json(
        SEMANTIC_MANIFEST
    )

    if (
        semantic_manifest.get(
            "research_modified"
        )
        is not False
    ):

        raise RuntimeError(
            "Semantic manifest declara "
            "research_modified != False."
        )

    return {
        "financial_max":
            clock[
                "financial_max"
            ].strftime(
                "%Y-%m-%d"
            ),

        "safe_target":
            safe_target.strftime(
                "%Y-%m-%d"
            ),

        "market_sessions":
            len(
                expected_dates
            ),

        "baseline_rows_operational":
            len(
                baseline
            ),

        "hybrid_rows_operational":
            len(
                hybrid
            ),

        "shadow_rows_operational":
            len(
                shadow
            ),

        "app_rows_operational":
            len(
                app
            ),

        "current_champion":
            current_champion,

        "latest_prediction_status":
            "PENDING_T1",

        "research_modified":
            False,
    }


# =============================================================================
# PREFLIGHT
# =============================================================================

def preflight() -> None:

    required = [
        FINANCIAL_SCRIPT,
        GDELT_SCRIPT,
        BASELINE_SCRIPT,
        SEMANTIC_PROMOTION_SCRIPT,
        SEMANTIC_VALIDATOR_SCRIPT,
        CHAMPION_SCRIPT,
        HYBRID_SCRIPT,
        FINANCIAL_FILE,
        BASELINE_FILE,
        BASELINE_CANONICAL_FILE,
        SEMANTIC_MANIFEST,
        REGISTRY_MANIFEST,
        HYBRID_FILE,
        SHADOW_FILE,
        CHAMPION_STATE_FILE,
        APP_FILE,
        RESEARCH_MANIFEST,
    ]

    missing = [
        str(
            path.relative_to(
                ROOT
            )
        )
        for path in required
        if not path.exists()
    ]

    if missing:

        raise FileNotFoundError(
            "Faltan componentes del pipeline:\n"
            + "\n".join(
                missing
            )
        )

    semantic_python = (
        ROOT
        / ".venv_semantic"
        / "bin/python"
    )

    if not semantic_python.exists():

        raise FileNotFoundError(
            "No existe el entorno semántico: "
            f"{semantic_python}"
        )


# =============================================================================
# ARGS
# =============================================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description=(
            "Pipeline operacional T+1 autónomo. "
            "No recibe fechas."
        )
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=int(
            os.environ.get(
                "THESIS_WORKERS",
                "4",
            )
        ),
        help=(
            "Workers de runtime. "
            "No es parámetro metodológico."
        ),
    )

    parser.add_argument(
        "--audit-only",
        action="store_true",
        help=(
            "Valida el estado actual sin ejecutar "
            "updaters ni modificar estados."
        ),
    )

    return parser.parse_args()


# =============================================================================
# MAIN
# =============================================================================

def main():

    args = parse_args()

    if args.workers < 1:

        raise RuntimeError(
            "--workers debe ser >= 1."
        )

    preflight()

    run_stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    log_file = (
        LOG_DIR
        / (
            "daily_t1_operational_"
            + run_stamp
            + ".log"
        )
    )

    log = PipelineLog(
        log_file
    )

    environment = os.environ.copy()

    environment[
        "THESIS_WORKERS"
    ] = str(
        args.workers
    )

    environment[
        "PYTHONUNBUFFERED"
    ] = "1"

    normal_python = sys.executable

    started_at = utc_now()

    with PipelineLock(
        LOCK_FILE
    ):

        log.info(
            "=" * 100
        )

        log.info(
            "PIPELINE DIARIO OPERACIONAL T+1"
        )

        log.info(
            "=" * 100
        )

        log.info(
            "Fechas manuales: NO"
        )

        log.info(
            f"Workers runtime: {args.workers}"
        )

        log.info(
            "Workers metodológicos: NO"
        )

        log.info(
            f"Audit only: {args.audit_only}"
        )

        log.info(
            "Research: INMUTABLE"
        )

        log.info(
            f"Log: {log_file.relative_to(ROOT)}"
        )

        research_hash_before = sha256_file(
            RESEARCH_MANIFEST
        )

        baseline_canonical_hash_before = (
            sha256_file(
                BASELINE_CANONICAL_FILE
            )
        )

        initial_clock = state_clock()

        log.info(
            ""
        )

        log.info(
            "ESTADO INICIAL"
        )

        log.info(
            "Financial max: "
            + str(
                initial_clock[
                    "financial_max"
                ].date()
            )
        )

        log.info(
            "Safe target: "
            + str(
                initial_clock[
                    "safe_target"
                ].date()
            )
        )

        log.info(
            "Baseline end: "
            + str(
                initial_clock[
                    "baseline_end"
                ].date()
                if initial_clock[
                    "baseline_end"
                ] is not None
                else None
            )
        )

        log.info(
            "Semantic end: "
            + str(
                initial_clock[
                    "semantic_end"
                ].date()
            )
        )

        log.info(
            "Hybrid end: "
            + str(
                initial_clock[
                    "hybrid_end"
                ].date()
                if initial_clock[
                    "hybrid_end"
                ] is not None
                else None
            )
        )


        # =====================================================================
        # AUDIT ONLY
        # =====================================================================

        if args.audit_only:

            audit = final_audit()

            if (
                sha256_file(
                    RESEARCH_MANIFEST
                )
                != research_hash_before
            ):

                raise RuntimeError(
                    "Research cambió durante audit-only."
                )

            if (
                sha256_file(
                    BASELINE_CANONICAL_FILE
                )
                != baseline_canonical_hash_before
            ):

                raise RuntimeError(
                    "Baseline canónico cambió "
                    "durante audit-only."
                )

            log.info(
                ""
            )

            log.info(
                "AUDITORÍA OPERACIONAL: VALIDADA"
            )

            log.info(
                json.dumps(
                    audit,
                    indent=2,
                    ensure_ascii=False,
                )
            )

            log.info(
                ""
            )

            log.info(
                "RUN_STATUS: "
                "VALIDATED_OPERATIONAL_AUDIT_ONLY"
            )

            return


        stages = []


        # =====================================================================
        # 1. FINANCIAL
        # =====================================================================

        stages.append(
            run_stage(
                name=
                    "1. ACTUALIZACIÓN FINANCIERA · YAHOO FINANCE",

                command=[
                    normal_python,
                    str(
                        FINANCIAL_SCRIPT
                    ),
                ],

                environment=
                    environment,

                log=
                    log,

                timeout=
                    1800,
            )
        )


        # =====================================================================
        # 2. GDELT
        # =====================================================================

        gdelt_result = run_stage(
            name=
                "2. ACTUALIZACIÓN DE NOTICIAS · GDELT",

            command=[
                normal_python,
                str(
                    GDELT_SCRIPT
                ),
            ],

            environment=
                environment,

            log=
                log,

            timeout=
                3600,
        )

        stages.append(
            gdelt_result
        )

        if gdelt_result[
            "run_status"
        ] == "PARTIAL":

            raise RuntimeError(
                "GDELT quedó PARTIAL. "
                "No se permite avanzar semántica."
            )


        # =====================================================================
        # 3. NEWSAPI — COMPLEMENTARIO / NO BLOQUEANTE
        # =====================================================================

        if NEWSAPI_SCRIPT.exists():

            stages.append(
                run_stage(
                    name=
                        "3. NOTICIAS COMPLEMENTARIAS · NEWSAPI",

                    command=[
                        normal_python,
                        str(
                            NEWSAPI_SCRIPT
                        ),
                    ],

                    environment=
                        environment,

                    log=
                        log,

                    timeout=
                        1800,

                    nonblocking=
                        True,
                )
            )


        # =====================================================================
        # 4. BASELINE
        # =====================================================================

        stages.append(
            run_stage(
                name=
                    "4. ACTUALIZACIÓN BASELINE",

                command=[
                    normal_python,
                    str(
                        BASELINE_SCRIPT
                    ),
                ],

                environment=
                    environment,

                log=
                    log,

                timeout=
                    7200,
            )
        )


        # =====================================================================
        # 5. CLOCK DESPUÉS DE UPSTREAM
        # =====================================================================

        clock = state_clock()

        safe_target = clock[
            "safe_target"
        ]

        if (
            clock[
                "baseline_end"
            ]
            != safe_target
        ):

            raise RuntimeError(
                "Baseline no llegó al target seguro. "
                f"baseline={clock['baseline_end']}, "
                f"safe_target={safe_target.date()}"
            )

        validate_gdelt_control(
            safe_target
        )


        # =====================================================================
        # 6. LOOP CRONOLÓGICO
        #
        # Invariante:
        #
        # hybrid nunca puede quedar por delante de semantic.
        #
        # semantic solo puede estar:
        #   - igual a hybrid
        #   - exactamente una sesión por delante mientras se genera
        #     shadow + active prediction.
        # =====================================================================

        max_cycles = max(
            10,
            len(
                clock[
                    "market_dates"
                ]
            )
            + 10,
        )

        cycles = 0

        while True:

            cycles += 1

            if cycles > max_cycles:

                raise RuntimeError(
                    "PIPELINE_STALLED: "
                    "se excedió el máximo de ciclos."
                )

            clock = state_clock()

            semantic_end = clock[
                "semantic_end"
            ]

            hybrid_end = clock[
                "hybrid_end"
            ]

            shadow_end = clock[
                "shadow_end"
            ]

            safe_target = clock[
                "safe_target"
            ]


            if hybrid_end is None:

                raise RuntimeError(
                    "No existe historial híbrido "
                    "operacional."
                )


            if hybrid_end > semantic_end:

                raise RuntimeError(
                    "LEAKAGE_GUARD: hybrid está "
                    "por delante de semantic."
                )


            if (
                shadow_end is not None
                and
                shadow_end < hybrid_end
            ):

                raise RuntimeError(
                    "Shadow history está por detrás "
                    "del hybrid ya emitido."
                )


            # -----------------------------------------------------------------
            # A. SEMANTIC YA ESTÁ UNA SESIÓN POR DELANTE:
            #    completar shadow + hybrid ANTES de avanzar semantic.
            # -----------------------------------------------------------------

            if hybrid_end < semantic_end:

                log.info(
                    ""
                )

                log.info(
                    "CICLO CRONOLÓGICO: "
                    f"cerrar predicción "
                    f"{semantic_end.date()}"
                )

                champion_result = run_stage(
                    name=
                        (
                            "5B. CHAMPION–CHALLENGER "
                            f"{semantic_end.date()}"
                        ),

                    command=[
                        normal_python,
                        str(
                            CHAMPION_SCRIPT
                        ),
                    ],

                    environment=
                        environment,

                    log=
                        log,

                    timeout=
                        7200,
                )

                stages.append(
                    champion_result
                )


                after_champion = state_clock()

                if (
                    after_champion[
                        "shadow_end"
                    ]
                    != semantic_end
                ):

                    raise RuntimeError(
                        "Champion–Challenger no dejó "
                        "shadow completo para "
                        f"{semantic_end.date()}."
                    )


                hybrid_result = run_stage(
                    name=
                        (
                            "5C. PREDICCIÓN HÍBRIDA "
                            f"{semantic_end.date()}"
                        ),

                    command=[
                        normal_python,
                        str(
                            HYBRID_SCRIPT
                        ),
                    ],

                    environment=
                        environment,

                    log=
                        log,

                    timeout=
                        7200,
                )

                stages.append(
                    hybrid_result
                )


                after_hybrid = state_clock()

                if (
                    after_hybrid[
                        "hybrid_end"
                    ]
                    != semantic_end
                ):

                    raise RuntimeError(
                        "Hybrid no avanzó exactamente "
                        "hasta semantic end."
                    )

                continue


            # -----------------------------------------------------------------
            # B. SEMANTIC/HYBRID ALINEADOS, PERO AÚN FALTA TARGET:
            #    semantic avanza SOLO UNA sesión.
            # -----------------------------------------------------------------

            if semantic_end < safe_target:

                log.info(
                    ""
                )

                log.info(
                    "CICLO CRONOLÓGICO: "
                    "avanzar semantic una sesión"
                )

                before_semantic = (
                    semantic_end
                )

                semantic_result = run_stage(
                    name=
                        "5A. PROMOCIÓN SEMÁNTICA "
                        "INCREMENTAL",

                    command=[
                        normal_python,
                        str(
                            SEMANTIC_PROMOTION_SCRIPT
                        ),
                        "--workers",
                        str(
                            args.workers
                        ),
                    ],

                    environment=
                        environment,

                    log=
                        log,

                    timeout=
                        14400,
                )

                stages.append(
                    semantic_result
                )


                after_semantic = state_clock()

                if (
                    after_semantic[
                        "semantic_end"
                    ]
                    <= before_semantic
                ):

                    raise RuntimeError(
                        "PIPELINE_STALLED: semantic "
                        "no avanzó."
                    )


                if (
                    after_semantic[
                        "registry_end"
                    ]
                    != after_semantic[
                        "semantic_end"
                    ]
                ):

                    raise RuntimeError(
                        "Registry y semantic quedaron "
                        "desalineados después "
                        "de promoción."
                    )


                # Debe haber avanzado una única
                # sesión de mercado.
                market_dates = after_semantic[
                    "market_dates"
                ]

                future_dates = [
                    value
                    for value in market_dates
                    if value > before_semantic
                ]

                if not future_dates:

                    raise RuntimeError(
                        "No existe siguiente sesión "
                        "financiera para semantic."
                    )

                expected_next = min(
                    future_dates
                )

                if (
                    after_semantic[
                        "semantic_end"
                    ]
                    != expected_next
                ):

                    raise RuntimeError(
                        "Semantic avanzó más de una "
                        "sesión. "
                        f"expected={expected_next.date()}, "
                        "actual="
                        f"{after_semantic['semantic_end'].date()}"
                    )

                continue


            # -----------------------------------------------------------------
            # C. TODO ALINEADO
            # -----------------------------------------------------------------

            if (
                semantic_end == safe_target
                and
                hybrid_end == safe_target
            ):

                break


            raise RuntimeError(
                "Estado operacional no contemplado: "
                f"semantic={semantic_end}, "
                f"hybrid={hybrid_end}, "
                f"safe={safe_target}"
            )


        # =====================================================================
        # VALIDACIÓN FINAL CHAMPION / SHADOW
        #
        # Champion–Challenger ya se ejecuta dentro de cada jornada
        # antes de producir la predicción híbrida.
        # Aquí solo se verifica el estado final; no se reejecuta.
        # =====================================================================

        final_cycle_clock = state_clock()

        if (
            final_cycle_clock["semantic_end"]
            != safe_target
        ):
            raise RuntimeError(
                "FINAL_STATE_GUARD: semantic no está "
                "alineado con safe_target. "
                f"semantic={final_cycle_clock['semantic_end']}, "
                f"safe_target={safe_target}"
            )

        if (
            final_cycle_clock["hybrid_end"]
            != safe_target
        ):
            raise RuntimeError(
                "FINAL_STATE_GUARD: hybrid no está "
                "alineado con safe_target. "
                f"hybrid={final_cycle_clock['hybrid_end']}, "
                f"safe_target={safe_target}"
            )

        if (
            final_cycle_clock["shadow_end"]
            != safe_target
        ):
            raise RuntimeError(
                "FINAL_STATE_GUARD: Champion–Challenger "
                "no dejó shadow alineado con safe_target. "
                f"shadow={final_cycle_clock['shadow_end']}, "
                f"safe_target={safe_target}"
            )

        if not CHAMPION_STATE_FILE.is_file():
            raise FileNotFoundError(
                CHAMPION_STATE_FILE
            )

        champion_state = json.loads(
            CHAMPION_STATE_FILE.read_text(
                encoding="utf-8"
            )
        )

        if (
            champion_state.get("status")
            != "validated_operational_state"
        ):
            raise RuntimeError(
                "FINAL_STATE_GUARD: estado "
                "Champion–Challenger no validado."
            )

        current_champion = (
            champion_state.get(
                "current_champion"
            )
        )

        candidate_configurations = set(
            champion_state.get(
                "candidate_configurations"
            )
            or []
        )

        if (
            not current_champion
            or
            current_champion
            not in candidate_configurations
        ):
            raise RuntimeError(
                "FINAL_STATE_GUARD: champion vigente "
                "ausente o fuera de las configuraciones "
                "permitidas."
            )

        log.info(
            "VALIDACIÓN FINAL CHAMPION/SHADOW: OK"
        )


        # =====================================================================
        # 8. VALIDADORES FINALES NO-WRITE
        # =====================================================================

        stages.append(
            run_stage(
                name=
                    "6A. VALIDACIÓN BASELINE AS-OF",

                command=[
                    normal_python,
                    str(
                        BASELINE_SCRIPT
                    ),
                    "--validate-only",
                ],

                environment=
                    environment,

                log=
                    log,

                timeout=
                    7200,
            )
        )


        semantic_validation = run_stage(
            name=
                "6B. VALIDACIÓN SEMÁNTICA",

            command=[
                normal_python,
                str(
                    SEMANTIC_VALIDATOR_SCRIPT
                ),
                "--validate-only",
            ],

            environment=
                environment,

            log=
                log,

            timeout=
                3600,
        )

        stages.append(
            semantic_validation
        )


        final_hybrid_check = run_stage(
            name=
                "6C. VALIDACIÓN HYBRID NO-GAP",

            command=[
                normal_python,
                str(
                    HYBRID_SCRIPT
                ),
            ],

            environment=
                environment,

            log=
                log,

            timeout=
                7200,
        )

        stages.append(
            final_hybrid_check
        )

        if (
            final_hybrid_check[
                "run_status"
            ]
            != "NO_UPDATE_NEEDED"
        ):

            raise RuntimeError(
                "Hybrid todavía detecta "
                "una predicción pendiente."
            )


        # =====================================================================
        # 9. AUDITORÍA GLOBAL
        # =====================================================================

        audit = final_audit()


        # =====================================================================
        # 10. INMUTABILIDAD CIENTÍFICA
        # =====================================================================

        research_hash_after = sha256_file(
            RESEARCH_MANIFEST
        )

        baseline_canonical_hash_after = (
            sha256_file(
                BASELINE_CANONICAL_FILE
            )
        )

        if (
            research_hash_after
            != research_hash_before
        ):

            raise RuntimeError(
                "RESEARCH_IMMUTABILITY_FAILED: "
                "cambió el manifest científico K20."
            )

        if (
            baseline_canonical_hash_after
            != baseline_canonical_hash_before
        ):

            raise RuntimeError(
                "BASELINE_CANONICAL_IMMUTABILITY_FAILED"
            )


        # =====================================================================
        # 11. RESULTADO / MANIFEST
        # =====================================================================

        final_clock = state_clock()

        # El pipeline solo puede declararse válido cuando
        # todas las capas operacionales han convergido al
        # mismo target seguro.
        operationally_aligned = (
            final_clock[
                "financial_max"
            ]
            == final_clock[
                "safe_target"
            ]
            and
            final_clock[
                "baseline_end"
            ]
            == final_clock[
                "safe_target"
            ]
            and
            final_clock[
                "semantic_end"
            ]
            == final_clock[
                "safe_target"
            ]
            and
            final_clock[
                "hybrid_end"
            ]
            == final_clock[
                "safe_target"
            ]
        )

        if not operationally_aligned:

            raise RuntimeError(
                "OPERATIONAL_ALIGNMENT_FAILED: "
                "el pipeline terminó sin convergencia. "
                f"financial={final_clock['financial_max']}, "
                f"safe_target={final_clock['safe_target']}, "
                f"baseline={final_clock['baseline_end']}, "
                f"semantic={final_clock['semantic_end']}, "
                f"hybrid={final_clock['hybrid_end']}"
            )

        changed = (
            final_clock[
                "financial_max"
            ]
            != initial_clock[
                "financial_max"
            ]
            or
            final_clock[
                "baseline_end"
            ]
            != initial_clock[
                "baseline_end"
            ]
            or
            final_clock[
                "semantic_end"
            ]
            != initial_clock[
                "semantic_end"
            ]
            or
            final_clock[
                "hybrid_end"
            ]
            != initial_clock[
                "hybrid_end"
            ]
        )

        final_status = (
            "VALIDATED_OPERATIONAL_UPDATE"
            if changed
            else "NO_UPDATE_NEEDED"
        )

        manifest = {
            "artifact":
                "daily_t1_operational_pipeline",

            "status":
                final_status,

            "started_at_utc":
                started_at,

            "completed_at_utc":
                utc_now(),

            "automatic_date_detection":
                True,

            "manual_dates_used":
                False,

            "workers":
                args.workers,

            "workers_are_methodological_parameter":
                False,

            "initial_clock": {
                key:
                    (
                        value.strftime(
                            "%Y-%m-%d"
                        )
                        if isinstance(
                            value,
                            pd.Timestamp,
                        )
                        else value
                    )
                for key, value in (
                    initial_clock.items()
                )
                if key != "market_dates"
            },

            "final_clock": {
                key:
                    (
                        value.strftime(
                            "%Y-%m-%d"
                        )
                        if isinstance(
                            value,
                            pd.Timestamp,
                        )
                        else value
                    )
                for key, value in (
                    final_clock.items()
                )
                if key != "market_dates"
            },

            "audit":
                audit,

            "stages":
                stages,

            "scientific_immutability": {
                "research_manifest":
                    str(
                        RESEARCH_MANIFEST
                        .relative_to(
                            ROOT
                        )
                    ),

                "research_sha256_before":
                    research_hash_before,

                "research_sha256_after":
                    research_hash_after,

                "research_unchanged":
                    True,

                "baseline_canonical_sha256_before":
                    baseline_canonical_hash_before,

                "baseline_canonical_sha256_after":
                    baseline_canonical_hash_after,

                "baseline_canonical_unchanged":
                    True,
            },

            "newsapi_role":
                "complementary_nonblocking",

            "gdelt_role":
                "primary_blocking_acquisition_gate",

            "semantic_increment":
                "one_market_session_per_cycle",

            "retroactive_prediction_rewrite":
                False,

            "description_used_for_semantics":
                False,

            "log_file":
                str(
                    log_file.relative_to(
                        ROOT
                    )
                ),
        }


        RUN_MANIFEST_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        run_manifest = (
            RUN_MANIFEST_DIR
            / (
                "daily_t1_operational_"
                + run_stamp
                + ".json"
            )
        )

        atomic_json(
            run_manifest,
            manifest,
        )

        atomic_json(
            MANIFEST_DIR
            / "daily_pipeline_manifest_t1.json",
            manifest,
        )


        # =====================================================================
        # RESULTADO VISIBLE
        # =====================================================================

        log.info(
            ""
        )

        log.info(
            "=" * 100
        )

        log.info(
            "AUDITORÍA FINAL"
        )

        log.info(
            "=" * 100
        )

        log.info(
            "Financial max: "
            + audit[
                "financial_max"
            ]
        )

        log.info(
            "Safe target: "
            + audit[
                "safe_target"
            ]
        )

        log.info(
            "Sesiones operacionales: "
            + str(
                audit[
                    "market_sessions"
                ]
            )
        )

        log.info(
            "Baseline rows: "
            + str(
                audit[
                    "baseline_rows_operational"
                ]
            )
        )

        log.info(
            "Hybrid rows: "
            + str(
                audit[
                    "hybrid_rows_operational"
                ]
            )
        )

        log.info(
            "Shadow rows: "
            + str(
                audit[
                    "shadow_rows_operational"
                ]
            )
        )

        log.info(
            "Champion: "
            + audit[
                "current_champion"
            ]
        )

        log.info(
            "Última predicción: PENDING_T1"
        )

        log.info(
            "Research modificado: NO"
        )

        log.info(
            "Fechas manuales usadas: NO"
        )

        log.info(
            f"Manifest: {run_manifest.relative_to(ROOT)}"
        )

        log.info(
            f"Log: {log_file.relative_to(ROOT)}"
        )

        log.info(
            ""
        )

        log.info(
            "RUN_STATUS: "
            + final_status
        )


if __name__ == "__main__":

    try:

        _runtime_main_entrypoint()

    except Exception as exc:

        print(
            "",
            file=sys.stderr,
        )

        print(
            "!" * 100,
            file=sys.stderr,
        )

        print(
            "PIPELINE OPERACIONAL ABORTADO",
            file=sys.stderr,
        )

        print(
            "!" * 100,
            file=sys.stderr,
        )

        print(
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )

        print(
            "",
            file=sys.stderr,
        )

        print(
            "RUN_STATUS: "
            "OPERATIONAL_UPDATE_FAILED",
            file=sys.stderr,
        )

        raise
