#!/usr/bin/env python3

from __future__ import annotations

import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from src.common.universe import get_target_tickers
from src.pipeline.modules.p01_yahoo_finance_ingestion import download_prices
import pandas_market_calendars as mcal


STATE_DIR = (
    ROOT
    / "data/runtime"
)

MANIFEST_DIR = (
    ROOT
    / "manifests/runtime"
)

FINANCIAL_FILE = (
    STATE_DIR
    / "financial_features_daily_target_t1.csv"
)

BASELINE_INPUT_FILE = (
    STATE_DIR
    / "baseline_financial_features_t1.csv"
)

RAW_PRICE_FILE = (
    STATE_DIR
    / "prices_t1.csv"
)

MANIFEST_FILE = (
    MANIFEST_DIR
    / "financial_update_manifest_t1.json"
)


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


BASELINE_FEATURES = [
    "daily_return",
    "log_return",
    "volatility_20d",
    "ma_5",
    "ma_20",
    "ma_50",
    "return_lag_1",
    "return_lag_3",
    "return_lag_5",
    "return_lag_7",
    "volume",
]


FLOAT_AUDIT_COLUMNS = [
    # Alias de compatibilidad.
    "return_1d",
    "log_return_1d",

    # Contrato canónico del baseline.
    "daily_return",
    "log_return",
    "volatility_20d",
    "ma_5",
    "ma_20",
    "ma_50",
    "return_lag_1",
    "return_lag_3",
    "return_lag_5",
    "return_lag_7",
    "volume",

    # Target continuo t+1.
    "target_return_1d",
]


TOLERANCE = 1e-8


def utc_now():
    return datetime.now(
        timezone.utc
    ).isoformat()




def latest_closed_market_cutoff():
    """
    Devuelve la última sesión NASDAQ que puede
    incorporarse al estado financiero diario.

    Se usa el calendario real de mercado, incluidos
    festivos y cierres anticipados. Se conserva un
    margen de 15 minutos después del cierre oficial
    antes de considerar la vela diaria consolidada.
    """

    now_ny = datetime.now(
        ZoneInfo(
            "America/New_York"
        )
    )


    today_ny = pd.Timestamp(
        now_ny.date()
    ).normalize()


    calendar = mcal.get_calendar(
        "NASDAQ"
    )


    schedule = calendar.schedule(
        start_date=(
            today_ny
            - pd.Timedelta(
                days=15
            )
        ).date(),

        end_date=
            today_ny.date(),
    )


    if schedule.empty:

        raise RuntimeError(
            "No se encontraron sesiones NASDAQ "
            "recientes."
        )


    now_utc = (
        pd.Timestamp(
            now_ny
        )
        .tz_convert(
            "UTC"
        )
    )


    eligible = []


    for session_date, row in schedule.iterrows():

        operational_close = (
            pd.Timestamp(
                row[
                    "market_close"
                ]
            )
            + pd.Timedelta(
                minutes=15
            )
        )


        if now_utc >= operational_close:

            eligible.append(
                pd.Timestamp(
                    session_date
                ).normalize()
            )


    if not eligible:

        raise RuntimeError(
            "No existe una sesión NASDAQ "
            "recientemente cerrada."
        )


    return max(
        eligible
    )



def atomic_csv(
    frame,
    path,
):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_name(
        path.name + ".tmp"
    )

    frame.to_csv(
        temporary,
        index=False,
    )

    temporary.replace(path)


def atomic_json(
    payload,
    path,
):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_name(
        path.name + ".tmp"
    )

    temporary.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )

    temporary.replace(path)


def normalize_ticker(
    series,
):
    return (
        series
        .astype(str)
        .str.upper()
        .str.strip()
    )


def resolve_adjusted_close(
    frame,
):
    if "adjusted_close" in frame.columns:
        return pd.to_numeric(
            frame["adjusted_close"],
            errors="coerce",
        )

    if "adj_close" in frame.columns:
        return pd.to_numeric(
            frame["adj_close"],
            errors="coerce",
        )

    return pd.to_numeric(
        frame["close"],
        errors="coerce",
    )


def extract_price_history(
    financial,
):
    required = {
        "ticker",
        "date",
        "open",
        "high",
        "low",
        "close",
        "volume",
    }

    missing = sorted(
        required
        - set(financial.columns)
    )

    if missing:
        raise RuntimeError(
            "El bootstrap financiero no contiene "
            f"las columnas de precio necesarias: {missing}"
        )

    prices = financial[
        [
            "ticker",
            "date",
            "open",
            "high",
            "low",
            "close",
            "volume",
        ]
    ].copy()

    prices["adjusted_close"] = (
        resolve_adjusted_close(
            financial
        )
    )

    prices["ticker"] = (
        normalize_ticker(
            prices["ticker"]
        )
    )

    prices["date"] = pd.to_datetime(
        prices["date"],
        errors="raise",
    ).dt.normalize()

    numeric = [
        "open",
        "high",
        "low",
        "close",
        "adjusted_close",
        "volume",
    ]

    for column in numeric:
        prices[column] = (
            pd.to_numeric(
                prices[column],
                errors="coerce",
            )
        )

    prices = (
        prices
        .dropna(
            subset=[
                "ticker",
                "date",
                "close",
            ]
        )
        .drop_duplicates(
            [
                "ticker",
                "date",
            ],
            keep="last",
        )
        .sort_values(
            [
                "ticker",
                "date",
            ]
        )
        .reset_index(drop=True)
    )

    return prices


def update_prices(
    existing_prices,
):
    """
    Actualización incremental y fail-safe.

    Reglas:
    - El histórico existente nunca se sustituye.
    - La última fecha existente se usa como ancla.
    - Yahoo Finance se reintenta ante fallos transitorios.
    - Si un ticker no puede actualizarse/validarse, la ejecución falla.
    - Los diez tickers deben terminar con la misma cobertura operacional.
    """

    import time

    frames = []
    failures = []

    closed_session_cutoff = (
        latest_closed_market_cutoff()
    )

    existing_dates = pd.to_datetime(
        existing_prices[
            "date"
        ],
        errors="raise",
    ).dt.normalize()

    invalid_existing = (
        existing_dates
        >
        closed_session_cutoff
    )

    if invalid_existing.any():

        invalid_dates = sorted(
            existing_dates.loc[
                invalid_existing
            ]
            .dt.strftime(
                "%Y-%m-%d"
            )
            .unique()
            .tolist()
        )

        raise RuntimeError(
            "El estado financiero contiene "
            "jornadas posteriores al último "
            "cierre bursátil admisible. "
            f"Corte={closed_session_cutoff.date()} | "
            f"Fechas={invalid_dates}"
        )

    print("")
    print(
        "Última sesión cerrada admisible:",
        closed_session_cutoff.date(),
    )

    end_date = (
        date.today()
        + timedelta(days=1)
    ).isoformat()

    retry_delays = [
        0,
        5,
        15,
        30,
    ]

    operational_cutoff = pd.Timestamp(
        "2026-07-09"
    ).normalize()

    for ticker in EXPECTED_TICKERS:

        old = (
            existing_prices.loc[
                existing_prices[
                    "ticker"
                ].eq(ticker)
            ]
            .copy()
            .sort_values("date")
            .reset_index(drop=True)
        )

        if old.empty:
            raise RuntimeError(
                f"No existe historia inicial para {ticker}."
            )

        latest_timestamp = pd.Timestamp(
            old["date"].max()
        ).normalize()

        latest_date = (
            latest_timestamp.date()
        )

        anchor_old = old.loc[
            old["date"].eq(
                latest_timestamp
            )
        ].copy()

        if len(anchor_old) != 1:
            raise RuntimeError(
                f"{ticker}: ancla histórica inválida "
                f"para {latest_date}. "
                f"Filas={len(anchor_old)}"
            )

        anchor_validated = pd.to_numeric(
            anchor_old[
                "adjusted_close"
            ],
            errors="coerce",
        ).iloc[0]

        if (
            not np.isfinite(
                anchor_validated
            )
            or anchor_validated <= 0
        ):
            raise RuntimeError(
                f"{ticker}: adjusted_close "
                f"histórico inválido en {latest_date}."
            )

        start_date = (
            latest_date.isoformat()
        )

        print("")
        print(
            f"{ticker}: "
            f"{latest_date} -> {end_date}"
        )

        downloaded = None
        last_error = None

        # ----------------------------------------------------
        # REINTENTOS DE FUENTE
        # ----------------------------------------------------

        for attempt, delay in enumerate(
            retry_delays,
            start=1,
        ):

            if delay:
                print(
                    f"  reintento {attempt}/"
                    f"{len(retry_delays)} "
                    f"en {delay}s..."
                )
                time.sleep(delay)

            try:

                candidate = download_prices(
                    ticker=ticker,
                    start_date=start_date,
                    end_date=end_date,
                )

            except Exception as exc:

                last_error = (
                    f"{type(exc).__name__}: {exc}"
                )

                print(
                    f"  intento {attempt}: "
                    f"ERROR: {last_error}"
                )

                continue

            if candidate is None or candidate.empty:

                last_error = (
                    "Yahoo devolvió respuesta vacía"
                )

                print(
                    f"  intento {attempt}: "
                    "respuesta vacía."
                )

                continue

            candidate = (
                candidate.copy()
            )

            candidate[
                "ticker"
            ] = normalize_ticker(
                candidate[
                    "ticker"
                ]
            )

            candidate[
                "date"
            ] = pd.to_datetime(
                candidate[
                    "date"
                ],
                errors="raise",
            ).dt.normalize()

            candidate = (
                candidate
                .drop_duplicates(
                    [
                        "ticker",
                        "date",
                    ],
                    keep="last",
                )
                .sort_values("date")
                .reset_index(drop=True)
            )

            # Necesitamos obligatoriamente
            # la fecha de anclaje.
            anchor_candidate = (
                candidate.loc[
                    candidate[
                        "date"
                    ].eq(
                        latest_timestamp
                    )
                ]
            )

            if len(anchor_candidate) != 1:

                last_error = (
                    "la descarga no contiene "
                    f"el ancla {latest_date}"
                )

                print(
                    f"  intento {attempt}: "
                    f"{last_error}."
                )

                continue

            downloaded = candidate

            if attempt > 1:
                print(
                    f"  recuperación correcta "
                    f"en intento {attempt}."
                )

            break

        # ----------------------------------------------------
        # SI FALLA UN TICKER, NO ACEPTAMOS ACTUALIZACIÓN PARCIAL
        # ----------------------------------------------------

        if downloaded is None:

            failures.append(
                {
                    "ticker": ticker,
                    "latest_local_date":
                        str(latest_date),
                    "error":
                        last_error
                        or "fallo desconocido",
                }
            )

            print(
                "  ERROR: no fue posible "
                "obtener una descarga válida."
            )

            frames.append(old)

            continue

        downloaded[
            "_downloaded_adjusted_close"
        ] = resolve_adjusted_close(
            downloaded
        )

        anchor_download = (
            downloaded.loc[
                downloaded[
                    "date"
                ].eq(
                    latest_timestamp
                )
            ]
            .copy()
        )

        anchor_current = pd.to_numeric(
            anchor_download[
                "_downloaded_adjusted_close"
            ],
            errors="coerce",
        ).iloc[0]

        if (
            not np.isfinite(
                anchor_current
            )
            or anchor_current <= 0
        ):

            failures.append(
                {
                    "ticker": ticker,
                    "latest_local_date":
                        str(latest_date),
                    "error":
                        "ancla ajustada descargada inválida",
                }
            )

            frames.append(old)

            continue

        scale_factor = float(
            anchor_validated
            / anchor_current
        )

        future = (
            downloaded.loc[
                (
                    downloaded[
                        "date"
                    ]
                    >
                    latest_timestamp
                )
                &
                (
                    downloaded[
                        "date"
                    ]
                    <=
                    closed_session_cutoff
                )
            ]
            .copy()
        )

        if future.empty:

            print(
                "  descarga:",
                len(downloaded),
                "filas | nuevas: 0"
            )

            print(
                "  histórico preservado hasta:",
                latest_date,
            )

            frames.append(old)

            continue

        future[
            "adjusted_close"
        ] = (
            pd.to_numeric(
                future[
                    "_downloaded_adjusted_close"
                ],
                errors="coerce",
            )
            * scale_factor
        )

        required_future_columns = [
            "ticker",
            "date",
            "open",
            "high",
            "low",
            "close",
            "adjusted_close",
            "volume",
        ]

        missing = [
            column
            for column
            in required_future_columns
            if column
            not in future.columns
        ]

        if missing:

            failures.append(
                {
                    "ticker": ticker,
                    "latest_local_date":
                        str(latest_date),
                    "error":
                        f"faltan columnas {missing}",
                }
            )

            frames.append(old)

            continue

        future = (
            future[
                required_future_columns
            ]
            .copy()
        )

        for column in [
            "open",
            "high",
            "low",
            "close",
            "adjusted_close",
            "volume",
        ]:

            future[column] = pd.to_numeric(
                future[column],
                errors="coerce",
            )

        if future[
            [
                "close",
                "adjusted_close",
            ]
        ].isna().any().any():

            failures.append(
                {
                    "ticker": ticker,
                    "latest_local_date":
                        str(latest_date),
                    "error":
                        "precios nuevos nulos",
                }
            )

            frames.append(old)

            continue

        combined = pd.concat(
            [
                old,
                future,
            ],
            ignore_index=True,
        )

        if combined.duplicated(
            [
                "ticker",
                "date",
            ]
        ).any():

            raise RuntimeError(
                f"{ticker}: duplicados "
                "ticker/fecha después de actualizar."
            )

        combined = (
            combined
            .sort_values("date")
            .reset_index(drop=True)
        )

        # ----------------------------------------------------
        # INMUTABILIDAD DEL HISTÓRICO PREEXISTENTE
        # ----------------------------------------------------

        historical_after = (
            combined.loc[
                combined[
                    "date"
                ]
                <=
                latest_timestamp
            ]
            .copy()
        )

        if len(
            historical_after
        ) != len(old):

            raise RuntimeError(
                f"{ticker}: cambió el número "
                "de filas históricas."
            )

        print(
            "  descarga:",
            len(downloaded),
            "filas"
        )

        print(
            "  nuevas incorporadas:",
            len(future),
        )

        print(
            "  factor continuidad:",
            f"{scale_factor:.12f}",
        )

        print(
            "  nueva última fecha:",
            future[
                "date"
            ].max().date(),
        )

        frames.append(
            combined
        )

    # ========================================================
    # PROHIBIDO CONTINUAR CON FALLAS DE FUENTE
    # ========================================================

    if failures:

        lines = [
            "No se completó la actualización "
            "de los diez tickers.",
            "",
        ]

        for item in failures:
            lines.append(
                f"- {item['ticker']}: "
                f"último local="
                f"{item['latest_local_date']} | "
                f"{item['error']}"
            )

        lines.extend(
            [
                "",
                "No se escribirá ningún estado nuevo.",
                "Vuelve a ejecutar cuando la fuente "
                "esté disponible.",
            ]
        )

        raise RuntimeError(
            "\n".join(lines)
        )

    result = pd.concat(
        frames,
        ignore_index=True,
    )

    result.sort_values(
        [
            "ticker",
            "date",
        ],
        inplace=True,
    )

    result.reset_index(
        drop=True,
        inplace=True,
    )

    # ========================================================
    # VALIDACIÓN DE COBERTURA FINAL
    # ========================================================

    latest_by_ticker = (
        result.groupby(
            "ticker"
        )["date"]
        .max()
        .sort_index()
    )

    unique_latest = (
        latest_by_ticker
        .dropna()
        .unique()
    )

    print("")
    print(
        "=" * 80
    )
    print(
        "COBERTURA FINAL POR TICKER"
    )
    print(
        "=" * 80
    )

    for ticker, latest in (
        latest_by_ticker.items()
    ):
        print(
            f"{ticker:6s} "
            f"{pd.Timestamp(latest).date()}"
        )

    if len(unique_latest) != 1:

        raise RuntimeError(
            "Los diez tickers no terminan "
            "en la misma fecha de mercado. "
            "No se escribirá el estado."
        )

    # Además, desde el corte científico todos los
    # tickers deben contener exactamente las mismas
    # sesiones de mercado.
    date_sets = {}

    for ticker in EXPECTED_TICKERS:

        dates = set(
            result.loc[
                result["ticker"].eq(ticker)
                & (
                    result["date"]
                    >
                    operational_cutoff
                ),
                "date",
            ]
            .dt.strftime("%Y-%m-%d")
            .tolist()
        )

        date_sets[ticker] = dates

    reference_ticker = (
        EXPECTED_TICKERS[0]
    )

    reference_dates = (
        date_sets[
            reference_ticker
        ]
    )

    coverage_errors = []

    for ticker in EXPECTED_TICKERS[1:]:

        missing_dates = sorted(
            reference_dates
            - date_sets[ticker]
        )

        extra_dates = sorted(
            date_sets[ticker]
            - reference_dates
        )

        if (
            missing_dates
            or extra_dates
        ):

            coverage_errors.append(
                {
                    "ticker": ticker,
                    "missing":
                        missing_dates,
                    "extra":
                        extra_dates,
                }
            )

    if coverage_errors:

        details = []

        for item in coverage_errors:

            details.append(
                f"{item['ticker']}: "
                f"missing={item['missing']} "
                f"extra={item['extra']}"
            )

        raise RuntimeError(
            "Cobertura de jornadas desigual "
            "desde 2026-07-10:\n"
            + "\n".join(details)
        )

    print("")
    print(
        "OK: los 10 tickers tienen "
        "la misma cobertura operacional."
    )

    return result



def build_financial_contract(
    prices,
):
    """
    Construye exactamente el contrato financiero canónico
    financial_features_v1 utilizado por el baseline científico.

    Reglas:
    - daily_return: retorno simple de adjusted_close.
    - log_return: retorno logarítmico.
    - volatility_20d: std muestral de log_return.
    - ma_5/20/50: medias de adjusted_close.
    - return_lag_1/3/5/7: lags de log_return.
    - target_return_1d: retorno logarítmico t -> t+1.
    - target_direction_1d: target_return_1d > 0.

    return_1d y log_return_1d se mantienen únicamente como
    aliases de compatibilidad con componentes operacionales antiguos.
    """

    frames = []

    for ticker, group in prices.groupby(
        "ticker",
        sort=False,
    ):

        g = (
            group
            .sort_values("date")
            .copy()
            .reset_index(drop=True)
        )

        close_for_features = (
            pd.to_numeric(
                g["adjusted_close"],
                errors="coerce",
            )
            .fillna(
                pd.to_numeric(
                    g["close"],
                    errors="coerce",
                )
            )
        )

        if (
            close_for_features.isna().any()
        ):

            raise RuntimeError(
                f"{ticker}: existen cierres nulos "
                "para construir features."
            )

        if (
            close_for_features <= 0
        ).any():

            raise RuntimeError(
                f"{ticker}: existen cierres <= 0."
            )

        # --------------------------------------------------------
        # RETORNOS CANÓNICOS
        # --------------------------------------------------------

        g["daily_return"] = (
            close_for_features
            .pct_change(1)
        )

        g["log_return"] = np.log(
            close_for_features
            / close_for_features.shift(1)
        )

        # Aliases de compatibilidad.
        g["return_1d"] = (
            g["daily_return"]
        )

        g["log_return_1d"] = (
            g["log_return"]
        )

        # --------------------------------------------------------
        # VOLATILIDAD CANÓNICA
        #
        # IMPORTANTE:
        # std de log_return, NO de daily_return.
        # --------------------------------------------------------

        g["volatility_20d"] = (
            g["log_return"]
            .rolling(
                window=20,
                min_periods=20,
            )
            .std(ddof=1)
        )

        # --------------------------------------------------------
        # MEDIAS MÓVILES
        # --------------------------------------------------------

        for window in [
            5,
            20,
            50,
        ]:

            g[
                f"ma_{window}"
            ] = (
                close_for_features
                .rolling(
                    window=window,
                    min_periods=window,
                )
                .mean()
            )

        # --------------------------------------------------------
        # LAGS CANÓNICOS
        #
        # IMPORTANTE:
        # proceden de log_return.
        # --------------------------------------------------------

        for lag in [
            1,
            3,
            5,
            7,
        ]:

            g[
                f"return_lag_{lag}"
            ] = (
                g["log_return"]
                .shift(lag)
            )

        # --------------------------------------------------------
        # TARGET t+1 CANÓNICO
        # --------------------------------------------------------

        g["target_date_1d"] = (
            g["date"]
            .shift(-1)
        )

        next_close = (
            close_for_features
            .shift(-1)
        )

        g["target_return_1d"] = np.log(
            next_close
            / close_for_features
        )

        direction = pd.Series(
            pd.NA,
            index=g.index,
            dtype="Int64",
        )

        known = (
            g["target_return_1d"]
            .notna()
        )

        direction.loc[known] = (
            g.loc[
                known,
                "target_return_1d",
            ]
            .gt(0)
            .astype("Int64")
        )

        g[
            "target_direction_1d"
        ] = direction

        frames.append(
            g
        )

    result = pd.concat(
        frames,
        ignore_index=True,
    )

    result.sort_values(
        [
            "ticker",
            "date",
        ],
        inplace=True,
    )

    result.reset_index(
        drop=True,
        inplace=True,
    )

    return result


def audit_against_bootstrap(
    old,
    rebuilt,
):
    """
    Comprueba que reconstruir el histórico existente con
    el contrato canónico no altera ninguna observación validada.

    Excepción permitida y estrictamente controlada:
    la última fila histórica de cada ticker puede pasar de target t+1
    pendiente a target resuelto cuando se incorpora la siguiente sesión
    de mercado. Esta transición no modifica una predicción histórica;
    únicamente incorpora el outcome que antes todavía no era observable.
    """

    print("")
    print("=" * 80)
    print(
        "AUDITORÍA CONTRA ESTADO FINANCIERO "
        "CANÓNICO VALIDADO"
    )
    print("=" * 80)

    old = old.copy()
    rebuilt = rebuilt.copy()

    for frame in [
        old,
        rebuilt,
    ]:

        frame["ticker"] = normalize_ticker(
            frame["ticker"]
        )

        frame["date"] = pd.to_datetime(
            frame["date"],
            errors="raise",
        ).dt.normalize()

    if old.duplicated(
        [
            "ticker",
            "date",
        ]
    ).any():

        raise RuntimeError(
            "El estado histórico contiene "
            "duplicados ticker-date."
        )

    if rebuilt.duplicated(
        [
            "ticker",
            "date",
        ]
    ).any():

        raise RuntimeError(
            "La reconstrucción contiene "
            "duplicados ticker-date."
        )

    compare_columns = [
        column
        for column
        in FLOAT_AUDIT_COLUMNS
        if (
            column in old.columns
            and column in rebuilt.columns
        )
    ]

    if not compare_columns:

        raise RuntimeError(
            "No existen columnas comunes "
            "para validar la reconstrucción."
        )

    left = old[
        [
            "ticker",
            "date",
            *compare_columns,
        ]
    ].copy()

    right = rebuilt[
        [
            "ticker",
            "date",
            *compare_columns,
        ]
    ].copy()

    overlap = left.merge(
        right,
        on=[
            "ticker",
            "date",
        ],
        how="inner",
        suffixes=(
            "_old",
            "_new",
        ),
        validate="one_to_one",
    )

    if len(overlap) != len(old):

        raise RuntimeError(
            "La reconstrucción no conserva "
            "todas las claves históricas. "
            f"Estado={len(old):,}, "
            f"overlap={len(overlap):,}"
        )

    # ------------------------------------------------------------
    # TRANSICIONES t+1 LEGÍTIMAS: PENDIENTE -> RESUELTO
    # ------------------------------------------------------------

    required_target_columns = [
        "target_date_1d",
        "target_return_1d",
        "target_direction_1d",
    ]

    missing_target_columns = [
        column
        for column in required_target_columns
        if (
            column not in old.columns
            or column not in rebuilt.columns
        )
    ]

    if missing_target_columns:

        raise RuntimeError(
            "Faltan columnas target necesarias "
            "para auditar resolución t+1: "
            f"{missing_target_columns}"
        )

    target_state = old[
        [
            "ticker",
            "date",
            *required_target_columns,
        ]
    ].merge(
        rebuilt[
            [
                "ticker",
                "date",
                *required_target_columns,
            ]
        ],
        on=[
            "ticker",
            "date",
        ],
        how="inner",
        suffixes=(
            "_old",
            "_new",
        ),
        validate="one_to_one",
    )

    old_target_date = pd.to_datetime(
        target_state[
            "target_date_1d_old"
        ],
        errors="coerce",
    ).dt.normalize()

    new_target_date = pd.to_datetime(
        target_state[
            "target_date_1d_new"
        ],
        errors="coerce",
    ).dt.normalize()

    old_target = pd.to_numeric(
        target_state[
            "target_return_1d_old"
        ],
        errors="coerce",
    )

    new_target = pd.to_numeric(
        target_state[
            "target_return_1d_new"
        ],
        errors="coerce",
    )

    old_direction = pd.to_numeric(
        target_state[
            "target_direction_1d_old"
        ],
        errors="coerce",
    )

    new_direction = pd.to_numeric(
        target_state[
            "target_direction_1d_new"
        ],
        errors="coerce",
    )

    old_last_date_by_ticker = (
        old.groupby(
            "ticker"
        )["date"]
        .max()
        .to_dict()
    )

    target_state[
        "_is_last_old_row"
    ] = [
        current_date
        == old_last_date_by_ticker.get(
            ticker
        )
        for ticker, current_date
        in zip(
            target_state["ticker"],
            target_state["date"],
        )
    ]

    rebuilt_dates = rebuilt[
        [
            "ticker",
            "date",
        ]
    ].copy()

    rebuilt_dates.sort_values(
        [
            "ticker",
            "date",
        ],
        inplace=True,
    )

    rebuilt_dates[
        "_expected_next_date"
    ] = (
        rebuilt_dates.groupby(
            "ticker"
        )["date"]
        .shift(-1)
    )

    target_state = target_state.merge(
        rebuilt_dates,
        on=[
            "ticker",
            "date",
        ],
        how="left",
        validate="one_to_one",
    )

    target_state[
        "_old_target_date"
    ] = old_target_date

    target_state[
        "_new_target_date"
    ] = new_target_date

    target_state[
        "_old_target"
    ] = old_target

    target_state[
        "_new_target"
    ] = new_target

    target_state[
        "_old_direction"
    ] = old_direction

    target_state[
        "_new_direction"
    ] = new_direction

    target_state[
        "_legitimate_resolution"
    ] = (
        target_state[
            "_is_last_old_row"
        ]
        & target_state[
            "_old_target"
        ].isna()
        & target_state[
            "_new_target"
        ].notna()
        & target_state[
            "_old_target_date"
        ].isna()
        & target_state[
            "_new_target_date"
        ].notna()
        & target_state[
            "_old_direction"
        ].isna()
        & target_state[
            "_new_direction"
        ].notna()
        & (
            target_state[
                "_new_target_date"
            ]
            ==
            target_state[
                "_expected_next_date"
            ]
        )
        & (
            target_state[
                "_new_target_date"
            ]
            >
            target_state[
                "date"
            ]
        )
    )

    resolved_keys = set(
        zip(
            target_state.loc[
                target_state[
                    "_legitimate_resolution"
                ],
                "ticker",
            ],
            target_state.loc[
                target_state[
                    "_legitimate_resolution"
                ],
                "date",
            ],
        )
    )

    resolved_pending_targets = len(
        resolved_keys
    )

    print(
        "Targets pendientes resueltos "
        "legítimamente:",
        resolved_pending_targets,
    )

    max_differences = {
        "resolved_pending_targets":
            resolved_pending_targets,
    }

    # ------------------------------------------------------------
    # FEATURES Y TARGET CONTINUO
    # ------------------------------------------------------------

    for column in compare_columns:

        old_values = pd.to_numeric(
            overlap[
                f"{column}_old"
            ],
            errors="coerce",
        )

        new_values = pd.to_numeric(
            overlap[
                f"{column}_new"
            ],
            errors="coerce",
        )

        nan_mismatch_mask = (
            old_values.isna()
            ^ new_values.isna()
        )

        if column == "target_return_1d":

            allowed_mask = pd.Series(
                [
                    (
                        ticker,
                        current_date,
                    )
                    in resolved_keys
                    for ticker, current_date
                    in zip(
                        overlap["ticker"],
                        overlap["date"],
                    )
                ],
                index=overlap.index,
                dtype=bool,
            )

            invalid_nan_mismatch = (
                nan_mismatch_mask
                & ~allowed_mask
            )

        else:

            invalid_nan_mismatch = (
                nan_mismatch_mask
            )

        invalid_count = int(
            invalid_nan_mismatch.sum()
        )

        if invalid_count:

            raise RuntimeError(
                "La reconstrucción altera "
                "la disponibilidad histórica. "
                f"Columna={column}, "
                f"NaN mismatch no permitido="
                f"{invalid_count}"
            )

        valid = (
            old_values.notna()
            & new_values.notna()
        )

        if valid.any():

            maximum = float(
                (
                    old_values[valid]
                    - new_values[valid]
                )
                .abs()
                .max()
            )

        else:
            maximum = 0.0

        max_differences[
            column
        ] = maximum

        tolerance = (
            1e-8
            if column.startswith("ma_")
            else TOLERANCE
        )

        print(
            f"{column:24s} "
            f"max_diff={maximum:.12g}"
        )

        if maximum > tolerance:

            raise RuntimeError(
                "La reconstrucción financiera "
                "NO reproduce el estado canónico. "
                f"Columna={column}, "
                f"max_diff={maximum}"
            )

    # ------------------------------------------------------------
    # TARGET DATE
    # ------------------------------------------------------------

    target_date_mismatch_mask = (
        old_target_date.fillna(
            pd.Timestamp("1900-01-01")
        )
        !=
        new_target_date.fillna(
            pd.Timestamp("1900-01-01")
        )
    )

    target_date_allowed_mask = pd.Series(
        [
            (
                ticker,
                current_date,
            )
            in resolved_keys
            for ticker, current_date
            in zip(
                target_state["ticker"],
                target_state["date"],
            )
        ],
        index=target_state.index,
        dtype=bool,
    )

    invalid_target_date_mismatch = int(
        (
            target_date_mismatch_mask
            & ~target_date_allowed_mask
        ).sum()
    )

    print(
        "target_date_1d mismatches "
        "no permitidos:",
        invalid_target_date_mismatch,
    )

    if invalid_target_date_mismatch:

        raise RuntimeError(
            "target_date_1d cambia fuera "
            "de una resolución t+1 legítima."
        )

    max_differences[
        "target_date_mismatches"
    ] = invalid_target_date_mismatch

    # ------------------------------------------------------------
    # TARGET DIRECCIONAL
    # ------------------------------------------------------------

    pending_mismatch_mask = (
        old_direction.isna()
        ^ new_direction.isna()
    )

    direction_allowed_mask = pd.Series(
        [
            (
                ticker,
                current_date,
            )
            in resolved_keys
            for ticker, current_date
            in zip(
                target_state["ticker"],
                target_state["date"],
            )
        ],
        index=target_state.index,
        dtype=bool,
    )

    invalid_pending_mismatch = int(
        (
            pending_mismatch_mask
            & ~direction_allowed_mask
        ).sum()
    )

    if invalid_pending_mismatch:

        raise RuntimeError(
            "Cambió la disponibilidad "
            "del target direccional fuera "
            "de una resolución t+1 legítima. "
            f"NaN mismatch no permitido="
            f"{invalid_pending_mismatch}"
        )

    known = (
        old_direction.notna()
        & new_direction.notna()
    )

    mismatch = int(
        (
            old_direction[known].astype(int)
            !=
            new_direction[known].astype(int)
        ).sum()
    )

    print(
        "target_direction_1d mismatches:",
        mismatch,
    )

    if mismatch != 0:

        raise RuntimeError(
            "El target t+1 reconstruido "
            "no coincide con el validado."
        )

    max_differences[
        "target_direction_mismatches"
    ] = mismatch

    print("")
    print(
        "OK: contrato financiero canónico "
        "histórico reproducido; únicamente "
        "se resolvieron outcomes t+1 antes pendientes."
    )

    return max_differences

def validate_final(
    financial,
):
    tickers = sorted(
        financial[
            "ticker"
        ].unique()
    )

    if tickers != sorted(
        EXPECTED_TICKERS
    ):
        raise RuntimeError(
            "Universo financiero incorrecto.\n"
            f"Esperado: {sorted(EXPECTED_TICKERS)}\n"
            f"Encontrado: {tickers}"
        )

    if financial.duplicated(
        [
            "ticker",
            "date",
        ]
    ).any():
        raise RuntimeError(
            "Existen duplicados ticker-date."
        )

    missing_features = [
        column
        for column
        in BASELINE_FEATURES
        if column
        not in financial.columns
    ]

    if missing_features:
        raise RuntimeError(
            "Faltan features baseline: "
            f"{missing_features}"
        )

    for ticker in EXPECTED_TICKERS:

        g = financial.loc[
            financial[
                "ticker"
            ].eq(ticker)
        ]

        if g.empty:
            raise RuntimeError(
                f"Sin datos para {ticker}."
            )

        latest = (
            g.sort_values("date")
            .iloc[-1]
        )

        # La última jornada todavía no
        # debe tener t+1 conocido.
        if pd.notna(
            latest[
                "target_direction_1d"
            ]
        ):
            raise RuntimeError(
                f"{ticker}: la última jornada "
                "tiene target futuro informado."
            )


def main():

    if not FINANCIAL_FILE.exists():
        raise FileNotFoundError(
            FINANCIAL_FILE
        )

    configured = (
        get_target_tickers()
    )

    if sorted(configured) != sorted(
        EXPECTED_TICKERS
    ):
        raise RuntimeError(
            "target_tickers no coincide "
            "con el universo congelado."
        )

    print(
        "=" * 84
    )
    print(
        "ACTUALIZACIÓN FINANCIERA OPERACIONAL T+1"
    )
    print(
        "=" * 84
    )

    bootstrap = pd.read_csv(
        FINANCIAL_FILE,
        low_memory=False,
    )

    bootstrap["date"] = pd.to_datetime(
        bootstrap["date"],
        errors="raise",
    ).dt.normalize()

    bootstrap[
        "ticker"
    ] = normalize_ticker(
        bootstrap[
            "ticker"
        ]
    )

    old_rows = len(
        bootstrap
    )

    old_max = (
        bootstrap[
            "date"
        ].max()
    )

    print(
        "Estado inicial:",
        f"{old_rows:,}",
        "filas | hasta",
        old_max.date(),
    )

    prices = extract_price_history(
        bootstrap
    )

    updated_prices = update_prices(
        prices
    )

    rebuilt = build_financial_contract(
        updated_prices
    )

    max_differences = (
        audit_against_bootstrap(
            bootstrap,
            rebuilt,
        )
    )

    validate_final(
        rebuilt
    )

    # Las filas nuevas se identifican por clave ticker/fecha.
    # Esto permite recuperar correctamente un ticker atrasado
    # aunque otros ya hayan alcanzado una fecha posterior.
    existing_keys = set(
        zip(
            bootstrap["ticker"].astype(str),
            bootstrap["date"],
        )
    )

    new_mask = [
        (
            ticker,
            current_date,
        )
        not in existing_keys

        for ticker, current_date
        in zip(
            rebuilt["ticker"].astype(str),
            rebuilt["date"],
        )
    ]

    new_rows = (
        rebuilt.loc[
            new_mask
        ]
        .copy()
    )

    new_max = (
        rebuilt[
            "date"
        ].max()
    )

    print("")
    print(
        "Nuevas filas financieras:",
        len(new_rows),
    )

    print(
        "Nueva fecha máxima:",
        new_max.date(),
    )

    print("")
    print(
        "Filas nuevas por ticker:"
    )

    if new_rows.empty:
        print(
            "  ninguna"
        )
    else:
        print(
            new_rows.groupby(
                "ticker"
            )
            .size()
            .to_string()
        )

    # Estado financiero completo.
    atomic_csv(
        rebuilt,
        FINANCIAL_FILE,
    )

    # Histórico de precios operacional.
    atomic_csv(
        updated_prices,
        RAW_PRICE_FILE,
    )

    # Contrato exacto que consumirá
    # el baseline operacional.
    baseline_columns = [
        "ticker",
        "date",
        "target_date_1d",
        "target_return_1d",
        "target_direction_1d",
        *BASELINE_FEATURES,
    ]

    baseline_input = (
        rebuilt[
            baseline_columns
        ]
        .copy()
    )

    atomic_csv(
        baseline_input,
        BASELINE_INPUT_FILE,
    )

    manifest = {
        "artifact":
            "t1_operational_financial_update",

        "created_at_utc":
            utc_now(),

        "tickers":
            EXPECTED_TICKERS,

        "horizon":
            1,

        "old_rows":
            old_rows,

        "new_rows":
            int(
                len(
                    new_rows
                )
            ),

        "final_rows":
            int(
                len(
                    rebuilt
                )
            ),

        "old_max_date":
            str(
                old_max.date()
            ),

        "new_max_date":
            str(
                new_max.date()
            ),

        "historical_contract_validation":
            "passed",

        "historical_max_differences":
            max_differences,

        "lag_contract":
            (
                "return_lag_1/3/5/7 "
                "are historical shifts of return_1d"
            ),

        "future_information_used":
            False,

        "research_artifacts_modified":
            False,

        "legacy_pipeline_modified":
            False,
    }

    # CANONICAL_FINANCIAL_CONTRACT_MANIFEST_V1
    manifest[
        "financial_contract_version"
    ] = "financial_features_v1_canonical_aligned"

    manifest[
        "financial_contract"
    ] = {
        "daily_return":
            "pct_change(adjusted_close)",

        "log_return":
            "log(adjusted_close_t/adjusted_close_t-1)",

        "volatility_20d":
            "rolling_std_20(log_return, ddof=1)",

        "moving_averages":
            "rolling_mean(adjusted_close, 5/20/50)",

        "return_lags":
            "shift(log_return, 1/3/5/7)",

        "target_return_1d":
            "log(adjusted_close_t1/adjusted_close_t)",

        "target_direction_1d":
            "target_return_1d > 0",
    }

    manifest[
        "contract_alignment_status"
    ] = "canonical_baseline_contract"

    atomic_json(
        manifest,
        MANIFEST_FILE,
    )

    print("")
    print(
        "=" * 84
    )
    print(
        "RESULTADO"
    )
    print(
        "=" * 84
    )

    print(
        "Filas:",
        f"{len(rebuilt):,}",
    )

    print(
        "Tickers:",
        rebuilt[
            "ticker"
        ].nunique(),
    )

    print(
        "Rango:",
        rebuilt[
            "date"
        ].min().date(),
        "->",
        rebuilt[
            "date"
        ].max().date(),
    )

    print(
        "Targets t+1 conocidos:",
        int(
            rebuilt[
                "target_direction_1d"
            ].notna().sum()
        ),
    )

    print(
        "Targets pendientes:",
        int(
            rebuilt[
                "target_direction_1d"
            ].isna().sum()
        ),
    )

    print("")
    print(
        "Research modificado: NO"
    )

    print(
        "Legacy modificado: NO"
    )

    print("")
    print(
        "OK: estado financiero T+1 actualizado."
    )


if __name__ == "__main__":
    main()
