#!/usr/bin/env python3

from __future__ import annotations

import argparse
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import hashlib
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

from xgboost import (
    XGBClassifier,
    XGBRegressor,
)


ROOT = Path(__file__).resolve().parents[3]

STATE_DIR = (
    ROOT
    / "data/runtime"
)

MANIFEST_DIR = (
    ROOT
    / "manifests/runtime"
)

INPUT_FILE = (
    STATE_DIR
    / "baseline_financial_features_t1.csv"
)

CANONICAL_FILE = (
    STATE_DIR
    / "baseline_history_t1.csv"
)

OUTPUT_FILE = (
    STATE_DIR
    / "baseline_predictions_operational_t1.csv"
)

METRICS_FILE = (
    STATE_DIR
    / "baseline_operational_metrics_t1.csv"
)

AUDIT_FILE = (
    MANIFEST_DIR
    / "baseline_canonical_reproduction_t1.json"
)

MANIFEST_FILE = (
    MANIFEST_DIR
    / "baseline_update_manifest_t1.json"
)

MODEL_DIR = (
    ROOT
    / "models/runtime/baseline"
)


EXPECTED_CANONICAL_SHA256 = (
    "09acaa1ca7c8023d17fc706856958165"
    "e69db8a542d49927a1c681d6675dd493"
)

CANONICAL_LAST_REFERENCE_DATE = pd.Timestamp(
    "2026-07-09"
)

MODEL_TYPE = "baseline_financial"

MODEL_VERSION = (
    "baseline_xgboost_v1_walk_forward_t1"
)

FEATURE_SET_VERSION = (
    "financial_features_v1"
)

MIN_TRAIN_ROWS = 100
RETRAIN_EVERY = 20

# Runtime únicamente. No forma parte de la metodología del modelo.
WORKERS = int(
    os.environ.get(
        "THESIS_WORKERS",
        "4",
    )
)

TIMEZONE_NAME = "America/New_York"

FEATURE_COLUMNS = [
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

TARGET_RETURN = "target_return_1d"
TARGET_DIRECTION = "target_direction_1d"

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


def utc_now():
    return datetime.now(
        timezone.utc
    ).isoformat()


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(
                1024 * 1024
            ),
            b"",
        ):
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


def atomic_joblib(
    model,
    path,
):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_name(
        path.name + ".tmp"
    )

    joblib.dump(
        model,
        temporary,
    )

    temporary.replace(path)


def create_models():

    regressor = XGBRegressor(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.05,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=1,
        verbosity=0,
    )

    classifier = XGBClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.05,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=1,
        verbosity=0,
    )

    return (
        regressor,
        classifier,
    )


def normalize_financial(
    frame,
):

    df = frame.copy()

    df.columns = [
        str(column).strip().lower()
        for column in df.columns
    ]

    required = [
        "ticker",
        "date",
        "target_date_1d",
        TARGET_RETURN,
        TARGET_DIRECTION,
        *FEATURE_COLUMNS,
    ]

    missing = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing:
        raise RuntimeError(
            f"Faltan columnas financieras: {missing}"
        )

    df["ticker"] = (
        df["ticker"]
        .astype(str)
        .str.upper()
        .str.strip()
    )

    df["date"] = pd.to_datetime(
        df["date"],
        errors="raise",
    ).dt.normalize()

    df["target_date"] = pd.to_datetime(
        df["target_date_1d"],
        errors="coerce",
    ).dt.normalize()

    for column in [
        *FEATURE_COLUMNS,
        TARGET_RETURN,
        TARGET_DIRECTION,
    ]:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    df = (
        df
        .sort_values(
            [
                "ticker",
                "date",
            ]
        )
        .reset_index(drop=True)
    )

    actual = sorted(
        df["ticker"]
        .unique()
        .tolist()
    )

    if actual != sorted(
        EXPECTED_TICKERS
    ):
        raise RuntimeError(
            "Universo financiero incorrecto.\n"
            f"Esperado={sorted(EXPECTED_TICKERS)}\n"
            f"Encontrado={actual}"
        )

    if df.duplicated(
        [
            "ticker",
            "date",
        ]
    ).any():
        raise RuntimeError(
            "Existen duplicados ticker/date."
        )

    return df


def prepare_resolved(
    ticker_data,
    maximum_reference_date=None,
):

    g = (
        ticker_data
        .copy()
        .sort_values("date")
    )

    if maximum_reference_date is not None:
        g = g.loc[
            g["date"]
            <= maximum_reference_date
        ].copy()

    required = [
        *FEATURE_COLUMNS,
        TARGET_RETURN,
        TARGET_DIRECTION,
        "target_date",
    ]

    g = (
        g
        .dropna(
            subset=required
        )
        .reset_index(drop=True)
    )

    g[
        TARGET_DIRECTION
    ] = (
        g[
            TARGET_DIRECTION
        ].astype(int)
    )

    return g


def generate_walk_forward_history(
    ticker,
    ticker_data,
    maximum_reference_date,
):

    prepared = prepare_resolved(
        ticker_data,
        maximum_reference_date,
    )

    if len(prepared) <= MIN_TRAIN_ROWS:
        raise RuntimeError(
            f"{ticker}: historia insuficiente."
        )

    prediction_blocks = []

    retrain_sequence = 0

    for block_start in range(
        MIN_TRAIN_ROWS,
        len(prepared),
        RETRAIN_EVERY,
    ):

        block_end = min(
            block_start
            + RETRAIN_EVERY,
            len(prepared),
        )

        train = (
            prepared.iloc[
                :block_start
            ]
            .copy()
        )

        prediction_block = (
            prepared.iloc[
                block_start:block_end
            ]
            .copy()
        )

        regressor, classifier = (
            create_models()
        )

        X_train = (
            train[
                FEATURE_COLUMNS
            ]
            .astype(float)
        )

        X_prediction = (
            prediction_block[
                FEATURE_COLUMNS
            ]
            .astype(float)
        )

        regressor.fit(
            X_train,
            train[
                TARGET_RETURN
            ].astype(float),
        )

        classifier.fit(
            X_train,
            train[
                TARGET_DIRECTION
            ].astype(int),
        )

        y_pred_return = (
            regressor.predict(
                X_prediction
            )
        )

        y_pred_direction = (
            classifier.predict(
                X_prediction
            )
            .astype(int)
        )

        probability_up = (
            classifier.predict_proba(
                X_prediction
            )[:, 1]
        )

        retrain_sequence += 1

        block = pd.DataFrame(
            {
                "ticker":
                    ticker,

                "reference_date":
                    prediction_block[
                        "date"
                    ].to_numpy(),

                "target_date":
                    prediction_block[
                        "target_date"
                    ].to_numpy(),

                "retrain_sequence":
                    retrain_sequence,

                "training_rows":
                    len(train),

                "train_start_date":
                    train[
                        "date"
                    ].min(),

                "train_end_date":
                    train[
                        "date"
                    ].max(),

                "y_pred_return":
                    y_pred_return,

                "y_pred_direction":
                    y_pred_direction,

                "probability_up":
                    probability_up,
            }
        )

        prediction_blocks.append(
            block
        )

    return pd.concat(
        prediction_blocks,
        ignore_index=True,
    )


def canonical_worker(
    ticker,
    ticker_data,
):
    generated = (
        generate_walk_forward_history(
            ticker,
            ticker_data,
            CANONICAL_LAST_REFERENCE_DATE,
        )
    )

    return (
        ticker,
        generated,
    )


def run_canonical_reproduction(
    financial,
    canonical,
):

    print("")
    print(
        "=" * 84
    )
    print(
        "AUDITORÍA ÚNICA — REPRODUCCIÓN "
        "DEL BASELINE CANÓNICO"
    )
    print(
        "=" * 84
    )

    context = mp.get_context(
        "spawn"
    )

    generated_frames = []

    worker_count = min(
        WORKERS,
        len(EXPECTED_TICKERS),
    )

    with ProcessPoolExecutor(
        max_workers=worker_count,
        mp_context=context,
    ) as executor:

        futures = {}

        for ticker in EXPECTED_TICKERS:

            ticker_data = financial.loc[
                financial[
                    "ticker"
                ].eq(ticker)
            ].copy()

            future = executor.submit(
                canonical_worker,
                ticker,
                ticker_data,
            )

            futures[future] = ticker

        for future in as_completed(
            futures
        ):

            ticker = futures[future]

            try:
                _, generated = (
                    future.result()
                )

            except Exception as exc:
                raise RuntimeError(
                    f"Error auditando {ticker}: {exc}"
                ) from exc

            generated_frames.append(
                generated
            )

            print(
                ticker,
                "reproducido:",
                len(generated),
                "predicciones",
            )

    generated = (
        pd.concat(
            generated_frames,
            ignore_index=True,
        )
        .sort_values(
            [
                "ticker",
                "reference_date",
            ]
        )
        .reset_index(drop=True)
    )

    reference = (
        canonical.copy()
        .sort_values(
            [
                "ticker",
                "reference_date",
            ]
        )
        .reset_index(drop=True)
    )

    if len(generated) != len(reference):
        raise RuntimeError(
            "La reproducción no tiene "
            "el mismo número de filas.\n"
            f"Generadas={len(generated):,}\n"
            f"Canónicas={len(reference):,}"
        )

    merged = reference.merge(
        generated,
        on=[
            "ticker",
            "reference_date",
        ],
        how="outer",
        suffixes=(
            "_canonical",
            "_generated",
        ),
        indicator=True,
        validate="one_to_one",
    )

    if not merged[
        "_merge"
    ].eq("both").all():

        raise RuntimeError(
            "Las claves ticker/reference_date "
            "no coinciden con el baseline canónico."
        )

    integer_columns = [
        "retrain_sequence",
        "training_rows",
        "y_pred_direction",
    ]

    for column in integer_columns:

        a = pd.to_numeric(
            merged[
                f"{column}_canonical"
            ],
            errors="coerce",
        )

        b = pd.to_numeric(
            merged[
                f"{column}_generated"
            ],
            errors="coerce",
        )

        mismatch = int(
            (
                a.astype(int)
                != b.astype(int)
            ).sum()
        )

        print(
            f"{column:24s} mismatches={mismatch}"
        )

        if mismatch:
            raise RuntimeError(
                f"No coincide {column}."
            )

    float_results = {}

    for column in [
        "y_pred_return",
        "probability_up",
    ]:

        a = pd.to_numeric(
            merged[
                f"{column}_canonical"
            ],
            errors="coerce",
        )

        b = pd.to_numeric(
            merged[
                f"{column}_generated"
            ],
            errors="coerce",
        )

        diff = (
            a - b
        ).abs()

        max_diff = float(
            diff.max()
        )

        float_results[
            column
        ] = max_diff

        print(
            f"{column:24s} "
            f"max_diff={max_diff:.12g}"
        )

        if not np.allclose(
            a,
            b,
            rtol=1e-7,
            atol=1e-9,
            equal_nan=True,
        ):
            raise RuntimeError(
                f"No coincide {column}."
            )

    for column in [
        "target_date",
        "train_start_date",
        "train_end_date",
    ]:

        a = pd.to_datetime(
            merged[
                f"{column}_canonical"
            ],
            errors="coerce",
        )

        b = pd.to_datetime(
            merged[
                f"{column}_generated"
            ],
            errors="coerce",
        )

        mismatch = int(
            (
                a != b
            ).sum()
        )

        print(
            f"{column:24s} mismatches={mismatch}"
        )

        if mismatch:
            raise RuntimeError(
                f"No coincide {column}."
            )

    payload = {
        "artifact":
            "baseline_canonical_reproduction",

        "validated_at_utc":
            utc_now(),

        "canonical_sha256":
            sha256_file(
                CANONICAL_FILE
            ),

        "rows":
            len(reference),

        "tickers":
            EXPECTED_TICKERS,

        "model_version":
            MODEL_VERSION,

        "initial_train_rows":
            MIN_TRAIN_ROWS,

        "retrain_every":
            RETRAIN_EVERY,

        "workers":
            WORKERS,

        "maximum_float_differences":
            float_results,

        "status":
            "validated",
    }

    atomic_json(
        payload,
        AUDIT_FILE,
    )

    print("")
    print(
        "OK: las 12,350 predicciones "
        "canónicas fueron reproducidas."
    )


def ensure_canonical_audit(
    financial,
    canonical,
):

    canonical_hash = sha256_file(
        CANONICAL_FILE
    )

    if (
        canonical_hash
        != EXPECTED_CANONICAL_SHA256
    ):
        raise RuntimeError(
            "El baseline canónico cambió."
        )

    if AUDIT_FILE.exists():

        audit = json.loads(
            AUDIT_FILE.read_text(
                encoding="utf-8"
            )
        )

        if (
            audit.get("status")
            == "validated"
            and audit.get(
                "canonical_sha256"
            )
            == canonical_hash
        ):

            print(
                "Auditoría canónica previa: VALIDADA."
            )

            return

    run_canonical_reproduction(
        financial,
        canonical,
    )


def normalize_predictions(
    frame,
):

    df = frame.copy()

    for column in [
        "reference_date",
        "target_date",
        "train_start_date",
        "train_end_date",
    ]:

        if column in df.columns:
            df[column] = pd.to_datetime(
                df[column],
                errors="coerce",
            ).dt.normalize()

    df["ticker"] = (
        df["ticker"]
        .astype(str)
        .str.upper()
        .str.strip()
    )

    if "is_evaluated" not in df.columns:

        df["is_evaluated"] = (
            pd.to_numeric(
                df[
                    "y_true_direction"
                ],
                errors="coerce",
            )
            .notna()
        )

    if (
        "prediction_origin"
        not in df.columns
    ):
        df[
            "prediction_origin"
        ] = "canonical_scientific"

    if (
        "prediction_created_at_utc"
        not in df.columns
    ):
        df[
            "prediction_created_at_utc"
        ] = ""

    return df


def validate_canonical_immutability(
    predictions,
    canonical,
):

    historical = predictions.loc[
        predictions[
            "reference_date"
        ]
        <=
        CANONICAL_LAST_REFERENCE_DATE
    ].copy()

    if len(historical) != len(
        canonical
    ):
        raise RuntimeError(
            "El histórico operacional "
            "no conserva exactamente "
            "las 12,350 filas canónicas."
        )

    compare = canonical.merge(
        historical,
        on=[
            "ticker",
            "reference_date",
        ],
        suffixes=(
            "_canonical",
            "_operational",
        ),
        validate="one_to_one",
    )

    for column in [
        "y_pred_direction",
        "retrain_sequence",
        "training_rows",
    ]:

        a = pd.to_numeric(
            compare[
                f"{column}_canonical"
            ],
            errors="coerce",
        )

        b = pd.to_numeric(
            compare[
                f"{column}_operational"
            ],
            errors="coerce",
        )

        if not (
            a.astype(int)
            ==
            b.astype(int)
        ).all():
            raise RuntimeError(
                "El histórico canónico "
                f"fue alterado: {column}."
            )

    for column in [
        "y_pred_return",
        "probability_up",
    ]:

        a = pd.to_numeric(
            compare[
                f"{column}_canonical"
            ],
            errors="coerce",
        )

        b = pd.to_numeric(
            compare[
                f"{column}_operational"
            ],
            errors="coerce",
        )

        if not np.allclose(
            a,
            b,
            rtol=1e-10,
            atol=1e-12,
            equal_nan=True,
        ):
            raise RuntimeError(
                "El histórico canónico "
                f"fue alterado: {column}."
            )


def resolve_existing_outcomes(
    predictions,
    financial,
):

    truth = financial[
        [
            "ticker",
            "date",
            "target_date",
            TARGET_RETURN,
            TARGET_DIRECTION,
        ]
    ].copy()

    truth = truth.rename(
        columns={
            "date":
                "reference_date",

            "target_date":
                "_truth_target_date",

            TARGET_RETURN:
                "_truth_return",

            TARGET_DIRECTION:
                "_truth_direction",
        }
    )

    merged = predictions.merge(
        truth,
        on=[
            "ticker",
            "reference_date",
        ],
        how="left",
        validate="many_to_one",
    )

    previous_evaluated = (
        merged[
            "is_evaluated"
        ]
        .fillna(False)
        .astype(bool)
    )

    truth_available = (
        pd.to_numeric(
            merged[
                "_truth_direction"
            ],
            errors="coerce",
        )
        .notna()
    )

    newly_resolved = (
        ~previous_evaluated
        & truth_available
    )

    count = int(
        newly_resolved.sum()
    )

    if count:

        merged.loc[
            newly_resolved,
            "target_date",
        ] = merged.loc[
            newly_resolved,
            "_truth_target_date",
        ]

        merged.loc[
            newly_resolved,
            "y_true_return",
        ] = pd.to_numeric(
            merged.loc[
                newly_resolved,
                "_truth_return",
            ],
            errors="coerce",
        )

        merged.loc[
            newly_resolved,
            "y_true_direction",
        ] = pd.to_numeric(
            merged.loc[
                newly_resolved,
                "_truth_direction",
            ],
            errors="coerce",
        )

        merged.loc[
            newly_resolved,
            "direction_correct",
        ] = (
            pd.to_numeric(
                merged.loc[
                    newly_resolved,
                    "y_pred_direction",
                ],
                errors="coerce",
            ).astype(int)
            ==
            pd.to_numeric(
                merged.loc[
                    newly_resolved,
                    "_truth_direction",
                ],
                errors="coerce",
            ).astype(int)
        )

        merged.loc[
            newly_resolved,
            "is_evaluated",
        ] = True

    merged.drop(
        columns=[
            "_truth_target_date",
            "_truth_return",
            "_truth_direction",
        ],
        inplace=True,
    )

    return (
        merged,
        count,
    )


def generate_missing_for_ticker(
    ticker,
    ticker_data,
    missing_dates,
    persist_models=True,
):

    g = (
        ticker_data
        .copy()
        .sort_values("date")
        .reset_index(drop=True)
    )

    feature_valid = (
        g[
            FEATURE_COLUMNS
        ]
        .notna()
        .all(axis=1)
    )

    eligible = (
        g.loc[
            feature_valid
        ]
        .copy()
        .reset_index(drop=True)
    )

    pending = eligible.loc[
        eligible[
            TARGET_DIRECTION
        ].isna()
    ].copy()

    if len(pending) > 1:

        raise RuntimeError(
            f"{ticker}: existen "
            f"{len(pending)} targets pendientes."
        )

    if len(pending) == 1:

        if (
            pending.iloc[0][
                "date"
            ]
            !=
            eligible[
                "date"
            ].max()
        ):
            raise RuntimeError(
                f"{ticker}: existe un target "
                "pendiente que no es la última jornada."
            )

    resolved = (
        eligible.loc[
            eligible[
                TARGET_DIRECTION
            ].notna()
            & eligible[
                TARGET_RETURN
            ].notna()
            & eligible[
                "target_date"
            ].notna()
        ]
        .copy()
        .reset_index(drop=True)
    )

    position_by_date = {
        pd.Timestamp(row.date):
            position

        for position, row
        in enumerate(
            eligible.itertuples(
                index=False
            )
        )
    }

    rows_by_block = {}

    for date_value in missing_dates:

        reference_date = pd.Timestamp(
            date_value
        ).normalize()

        if (
            reference_date
            not in position_by_date
        ):
            raise RuntimeError(
                f"{ticker}: fecha no elegible "
                f"{reference_date.date()}."
            )

        position = (
            position_by_date[
                reference_date
            ]
        )

        if position < MIN_TRAIN_ROWS:
            raise RuntimeError(
                f"{ticker}: posición "
                f"{position} inferior al "
                "entrenamiento inicial."
            )

        block_start = (
            MIN_TRAIN_ROWS
            +
            (
                (
                    position
                    - MIN_TRAIN_ROWS
                )
                // RETRAIN_EVERY
            )
            * RETRAIN_EVERY
        )

        rows_by_block.setdefault(
            block_start,
            [],
        ).append(
            reference_date
        )

    output_frames = []

    last_regressor = None
    last_classifier = None
    last_block_start = None

    for block_start in sorted(
        rows_by_block
    ):

        if block_start > len(
            resolved
        ):
            raise RuntimeError(
                f"{ticker}: se requerirían "
                "outcomes futuros para entrenar "
                f"el bloque {block_start}."
            )

        train = (
            resolved.iloc[
                :block_start
            ]
            .copy()
        )

        dates = (
            rows_by_block[
                block_start
            ]
        )

        prediction_rows = (
            eligible.loc[
                eligible[
                    "date"
                ].isin(dates)
            ]
            .copy()
            .sort_values("date")
        )

        regressor, classifier = (
            create_models()
        )

        X_train = (
            train[
                FEATURE_COLUMNS
            ]
            .astype(float)
        )

        X_prediction = (
            prediction_rows[
                FEATURE_COLUMNS
            ]
            .astype(float)
        )

        regressor.fit(
            X_train,
            train[
                TARGET_RETURN
            ].astype(float),
        )

        classifier.fit(
            X_train,
            train[
                TARGET_DIRECTION
            ].astype(int),
        )

        predicted_return = (
            regressor.predict(
                X_prediction
            )
        )

        predicted_direction = (
            classifier.predict(
                X_prediction
            )
            .astype(int)
        )

        probability_up = (
            classifier.predict_proba(
                X_prediction
            )[:, 1]
        )

        retrain_sequence = (
            (
                block_start
                - MIN_TRAIN_ROWS
            )
            // RETRAIN_EVERY
            + 1
        )

        block = pd.DataFrame(
            {
                "ticker":
                    ticker,

                "reference_date":
                    prediction_rows[
                        "date"
                    ].to_numpy(),

                "target_date":
                    prediction_rows[
                        "target_date"
                    ].to_numpy(),

                "model_type":
                    MODEL_TYPE,

                "model_version":
                    MODEL_VERSION,

                "feature_set_version":
                    FEATURE_SET_VERSION,

                "horizon":
                    1,

                "retrain_sequence":
                    retrain_sequence,

                "retrain_every_sessions":
                    RETRAIN_EVERY,

                "training_rows":
                    len(train),

                "train_start_date":
                    train[
                        "date"
                    ].min(),

                "train_end_date":
                    train[
                        "date"
                    ].max(),

                "y_true_return":
                    prediction_rows[
                        TARGET_RETURN
                    ].to_numpy(),

                "y_pred_return":
                    predicted_return,

                "y_true_direction":
                    prediction_rows[
                        TARGET_DIRECTION
                    ].to_numpy(),

                "y_pred_direction":
                    predicted_direction,

                "probability_up":
                    probability_up,
            }
        )

        block[
            "direction_correct"
        ] = pd.NA

        known = (
            pd.to_numeric(
                block[
                    "y_true_direction"
                ],
                errors="coerce",
            )
            .notna()
        )

        block.loc[
            known,
            "direction_correct",
        ] = (
            pd.to_numeric(
                block.loc[
                    known,
                    "y_true_direction",
                ],
                errors="coerce",
            ).astype(int)
            ==
            pd.to_numeric(
                block.loc[
                    known,
                    "y_pred_direction",
                ],
                errors="coerce",
            ).astype(int)
        )

        block[
            "is_evaluated"
        ] = known

        block[
            "prediction_origin"
        ] = "operational_forward"

        block[
            "prediction_created_at_utc"
        ] = utc_now()

        output_frames.append(
            block
        )

        if (
            last_block_start is None
            or block_start
            >= last_block_start
        ):
            last_block_start = (
                block_start
            )

            last_regressor = (
                regressor
            )

            last_classifier = (
                classifier
            )

    if (
        last_regressor is not None
        and persist_models
    ):

        atomic_joblib(
            last_regressor,
            MODEL_DIR
            / f"{ticker}_h1_regressor.joblib",
        )

        atomic_joblib(
            last_classifier,
            MODEL_DIR
            / f"{ticker}_h1_classifier.joblib",
        )

    if not output_frames:
        return pd.DataFrame()

    return pd.concat(
        output_frames,
        ignore_index=True,
    )


def metric_row(
    frame,
    scope,
):

    evaluated = frame.loc[
        pd.to_numeric(
            frame[
                "y_true_direction"
            ],
            errors="coerce",
        ).notna()
    ].copy()

    if evaluated.empty:
        return {
            "scope": scope,
            "rows": 0,
        }

    y_true = pd.to_numeric(
        evaluated[
            "y_true_direction"
        ],
        errors="raise",
    ).astype(int)

    y_pred = pd.to_numeric(
        evaluated[
            "y_pred_direction"
        ],
        errors="raise",
    ).astype(int)

    return {
        "scope":
            scope,

        "rows":
            len(evaluated),

        "accuracy":
            float(
                accuracy_score(
                    y_true,
                    y_pred,
                )
            ),

        "balanced_accuracy":
            float(
                balanced_accuracy_score(
                    y_true,
                    y_pred,
                )
            ),

        "precision_up":
            float(
                precision_score(
                    y_true,
                    y_pred,
                    zero_division=0,
                )
            ),

        "recall_up":
            float(
                recall_score(
                    y_true,
                    y_pred,
                    zero_division=0,
                )
            ),

        "f1_up":
            float(
                f1_score(
                    y_true,
                    y_pred,
                    zero_division=0,
                )
            ),

        "start_date":
            evaluated[
                "reference_date"
            ].min(),

        "end_date":
            evaluated[
                "reference_date"
            ].max(),
    }


def parse_args():

    parser = argparse.ArgumentParser(
        description=(
            "Actualiza el baseline operacional T+1 "
            "detectando automáticamente el estado, "
            "gaps y target seguro."
        )
    )

    parser.add_argument(
        "--validate-only",
        action="store_true",
        help=(
            "Ejecuta controles sin escribir "
            "predicciones, métricas, manifests "
            "ni modelos."
        ),
    )

    return parser.parse_args()

def safe_target_date(
    financial,
):

    now_ny = datetime.now(
        ZoneInfo(
            TIMEZONE_NAME
        )
    )

    today = pd.Timestamp(
        now_ny.date()
    ).normalize()

    market_closed = (
        (
            now_ny.hour,
            now_ny.minute,
            now_ny.second,
        )
        >=
        (
            16,
            0,
            0,
        )
    )

    if market_closed:
        safe_calendar_cutoff = today

    else:
        safe_calendar_cutoff = (
            today
            - pd.Timedelta(
                days=1
            )
        )

    available = (
        financial.loc[
            financial[
                "date"
            ].le(
                safe_calendar_cutoff
            ),
            "date",
        ]
        .dropna()
        .drop_duplicates()
        .sort_values()
    )

    if available.empty:
        raise RuntimeError(
            "No existe ninguna jornada financiera "
            "cerrada disponible para el corte "
            "operacional de New York."
        )

    return pd.Timestamp(
        available.iloc[-1]
    ).normalize()


def main():

    args = parse_args()

    if WORKERS < 1:
        raise RuntimeError(
            "THESIS_WORKERS debe ser >= 1."
        )

    for path in [
        INPUT_FILE,
        CANONICAL_FILE,
    ]:

        if not path.exists():
            raise FileNotFoundError(
                path
            )

    print(
        "=" * 88
    )
    print(
        "BASELINE OPERACIONAL WALK-FORWARD T+1"
    )
    print(
        "=" * 88
    )

    raw_financial = pd.read_csv(
        INPUT_FILE,
        low_memory=False,
    )

    financial = normalize_financial(
        raw_financial
    )

    financial_state_max = pd.Timestamp(
        financial[
            "date"
        ].max()
    ).normalize()

    safe_target = safe_target_date(
        financial
    )

    # =========================================================
    # RELOJ OPERACIONAL AUTOMÁTICO
    #
    # No se reciben fechas desde CLI.
    # El updater inspecciona el estado financiero y determina
    # automáticamente hasta dónde puede avanzar.
    # =========================================================

    target_reference_date = (
        safe_target
    )

    outcome_as_of = (
        target_reference_date
    )

    financial_run = (
        financial.loc[
            financial[
                "date"
            ].le(
                target_reference_date
            )
        ]
        .copy()
        .reset_index(
            drop=True
        )
    )

    # ---------------------------------------------------------
    # CRÍTICO:
    # Aunque el fichero financiero completo ya conozca t+1,
    # una ejecución as-of t NO puede verlo todavía.
    #
    # Conservamos target_date porque la sesión siguiente del
    # calendario es información conocida, pero ocultamos el
    # retorno y la dirección mientras target_date > as-of.
    # ---------------------------------------------------------

    outcome_not_known_yet = (
        financial_run[
            "target_date"
        ].isna()
        |
        financial_run[
            "target_date"
        ].gt(
            outcome_as_of
        )
    )

    financial_run.loc[
        outcome_not_known_yet,
        [
            TARGET_RETURN,
            TARGET_DIRECTION,
        ],
    ] = np.nan

    canonical = pd.read_csv(
        CANONICAL_FILE,
        low_memory=False,
    )

    canonical = normalize_predictions(
        canonical
    )

    print(
        "Finanzas:",
        len(financial),
        "filas | hasta",
        financial[
            "date"
        ].max().date(),
    )

    print(
        "Baseline canónico:",
        len(canonical),
        "predicciones | hasta",
        canonical[
            "reference_date"
        ].max().date(),
    )

    print("")
    print(
        "Financial state max:",
        financial_state_max.date(),
    )

    print(
        "Safe operational target:",
        safe_target.date(),
    )

    print(
        "Target reference date:",
        target_reference_date.date(),
    )

    print(
        "Outcome as-of:",
        outcome_as_of.date(),
    )

    print(
        "Workers runtime:",
        WORKERS,
    )

    print(
        "Workers metodológicos:",
        "NO",
    )

    print(
        "Validate only:",
        args.validate_only,
    )

    # ========================================================
    # AUDITORÍA CANÓNICA — SOLO LA PRIMERA VEZ
    # ========================================================

    ensure_canonical_audit(
        financial,
        canonical,
    )

    # ========================================================
    # ESTADO EXISTENTE O BOOTSTRAP CANÓNICO
    # ========================================================

    if OUTPUT_FILE.exists():

        predictions = pd.read_csv(
            OUTPUT_FILE,
            low_memory=False,
        )

        predictions = normalize_predictions(
            predictions
        )

        print(
            "Estado baseline existente:",
            len(predictions),
            "filas",
        )

    else:

        predictions = (
            canonical.copy()
        )

        predictions[
            "is_evaluated"
        ] = True

        predictions[
            "prediction_origin"
        ] = "canonical_scientific"

        predictions[
            "prediction_created_at_utc"
        ] = ""

        print(
            "Inicializando estado baseline "
            "desde las 12,350 predicciones canónicas."
        )

    validate_canonical_immutability(
        predictions,
        canonical,
    )

    existing_operational = (
        predictions.loc[
            predictions[
                "reference_date"
            ]
            >
            CANONICAL_LAST_REFERENCE_DATE
        ]
        .copy()
    )

    if not existing_operational.empty:

        existing_operational_max = (
            pd.Timestamp(
                existing_operational[
                    "reference_date"
                ].max()
            ).normalize()
        )

        if (
            existing_operational_max
            >
            target_reference_date
        ):
            raise RuntimeError(
                "BASELINE_STATE_AHEAD_OF_TARGET: "
                f"estado={existing_operational_max.date()} "
                f"target={target_reference_date.date()}. "
                "No se permite ejecutar hacia atrás."
            )

    # ========================================================
    # RESOLVER OUTCOMES QUE AHORA YA EXISTEN
    # ========================================================

    predictions, outcomes_resolved = (
        resolve_existing_outcomes(
            predictions,
            financial_run,
        )
    )

    print(
        "Outcomes pendientes resueltos:",
        outcomes_resolved,
    )

    # ========================================================
    # FECHAS PREDICTIBLES PROSPECTIVAS
    # ========================================================

    existing_keys = set(
        zip(
            predictions[
                "ticker"
            ].astype(str),
            predictions[
                "reference_date"
            ],
        )
    )

    new_prediction_frames = []

    for ticker in EXPECTED_TICKERS:

        ticker_data = financial_run.loc[
            financial_run[
                "ticker"
            ].eq(ticker)
        ].copy()

        eligible = (
            ticker_data.loc[
                ticker_data[
                    FEATURE_COLUMNS
                ]
                .notna()
                .all(axis=1)
                &
                (
                    ticker_data[
                        "date"
                    ]
                    >
                    CANONICAL_LAST_REFERENCE_DATE
                )
            ]
            .copy()
        )

        missing_dates = []

        for reference_date in (
            eligible["date"]
            .sort_values()
            .tolist()
        ):

            key = (
                ticker,
                pd.Timestamp(
                    reference_date
                ).normalize(),
            )

            if key not in existing_keys:
                missing_dates.append(
                    reference_date
                )

        print(
            f"{ticker}: "
            f"predicciones faltantes="
            f"{len(missing_dates)}"
        )

        if not missing_dates:
            continue

        new_frame = (
            generate_missing_for_ticker(
                ticker,
                ticker_data,
                missing_dates,
                persist_models=(
                    not args.validate_only
                ),
            )
        )

        if not new_frame.empty:
            new_prediction_frames.append(
                new_frame
            )

    if new_prediction_frames:

        new_predictions = pd.concat(
            new_prediction_frames,
            ignore_index=True,
        )

        predictions = pd.concat(
            [
                predictions,
                new_predictions,
            ],
            ignore_index=True,
        )

    else:

        new_predictions = pd.DataFrame()

    predictions = normalize_predictions(
        predictions
    )

    predictions = (
        predictions
        .sort_values(
            [
                "ticker",
                "reference_date",
            ]
        )
        .reset_index(drop=True)
    )

    if predictions.duplicated(
        [
            "ticker",
            "reference_date",
        ]
    ).any():

        raise RuntimeError(
            "Existen predicciones duplicadas."
        )

    validate_canonical_immutability(
        predictions,
        canonical,
    )

    # ========================================================
    # VALIDACIÓN DE COBERTURA OPERACIONAL
    # ========================================================

    latest_financial = (
        financial_run.groupby(
            "ticker"
        )["date"]
        .max()
    )

    latest_prediction = (
        predictions.groupby(
            "ticker"
        )[
            "reference_date"
        ]
        .max()
    )

    print("")
    print(
        "=" * 88
    )
    print(
        "COBERTURA BASELINE OPERACIONAL"
    )
    print(
        "=" * 88
    )

    coverage_errors = []

    for ticker in EXPECTED_TICKERS:

        fdate = pd.Timestamp(
            latest_financial[
                ticker
            ]
        ).normalize()

        pdate = pd.Timestamp(
            latest_prediction[
                ticker
            ]
        ).normalize()

        print(
            f"{ticker:6s} "
            f"finanzas={fdate.date()} "
            f"predicción={pdate.date()}"
        )

        if fdate != pdate:

            coverage_errors.append(
                ticker
            )

    if coverage_errors:

        raise RuntimeError(
            "Baseline atrasado para: "
            f"{coverage_errors}"
        )

    # Debe existir exactamente una predicción
    # pendiente de outcome por ticker.
    pending = predictions.loc[
        ~predictions[
            "is_evaluated"
        ].fillna(False)
    ].copy()

    pending_counts = (
        pending.groupby(
            "ticker"
        )
        .size()
        .reindex(
            EXPECTED_TICKERS,
            fill_value=0,
        )
    )

    if not (
        pending_counts == 1
    ).all():

        raise RuntimeError(
            "Se esperaba exactamente "
            "una predicción pendiente por ticker.\n"
            + pending_counts.to_string()
        )

    # ========================================================
    # MÉTRICAS
    # ========================================================

    metrics = []

    metrics.append(
        metric_row(
            predictions,
            "all_evaluated",
        )
    )

    operational_evaluated = (
        predictions.loc[
            predictions[
                "reference_date"
            ]
            >
            CANONICAL_LAST_REFERENCE_DATE
        ]
        .copy()
    )

    metrics.append(
        metric_row(
            operational_evaluated,
            "operational_only",
        )
    )

    for ticker in EXPECTED_TICKERS:

        metrics.append(
            metric_row(
                operational_evaluated.loc[
                    operational_evaluated[
                        "ticker"
                    ].eq(ticker)
                ],
                f"operational_{ticker}",
            )
        )

    metrics = pd.DataFrame(
        metrics
    )

    # ========================================================
    # VALIDATE ONLY — NO WRITE
    # ========================================================

    if args.validate_only:

        print("")
        print(
            "=" * 88
        )

        print(
            "VALIDACIÓN AS-OF"
        )

        print(
            "=" * 88
        )

        print(
            "Target:",
            target_reference_date.date(),
        )

        print(
            "Outcome as-of:",
            outcome_as_of.date(),
        )

        print(
            "Nuevas predicciones simuladas:",
            len(
                new_predictions
            ),
        )

        print(
            "Outcomes simulados resueltos:",
            outcomes_resolved,
        )

        print(
            "Pendientes simulados:",
            len(
                pending
            ),
        )

        print(
            "Estado modificado:",
            "NO",
        )

        print(
            "Modelos modificados:",
            "NO",
        )

        print(
            "Research modificado:",
            "NO",
        )

        print("")
        print(
            "BASELINE_ASOF_STATUS: VALIDATED_NO_WRITE"
        )

        print(
            "RUN_STATUS: "
            "VALIDATED_BASELINE_ASOF_NO_WRITE"
        )

        return

    # ========================================================
    # ESCRITURA ATÓMICA
    # ========================================================

    atomic_csv(
        predictions,
        OUTPUT_FILE,
    )

    atomic_csv(
        metrics,
        METRICS_FILE,
    )

    manifest = {
        "artifact":
            "baseline_operational_walk_forward_t1",

        "created_at_utc":
            utc_now(),

        "model_type":
            MODEL_TYPE,

        "model_version":
            MODEL_VERSION,

        "feature_set_version":
            FEATURE_SET_VERSION,

        "initial_train_rows":
            MIN_TRAIN_ROWS,

        "retrain_every_sessions":
            RETRAIN_EVERY,

        "workers":
            WORKERS,

        "workers_are_methodological_parameter":
            False,

        "financial_state_max":
            str(
                financial_state_max.date()
            ),

        "safe_operational_target":
            str(
                safe_target.date()
            ),

        "target_reference_date":
            str(
                target_reference_date.date()
            ),

        "outcome_as_of_date":
            str(
                outcome_as_of.date()
            ),

        "asof_outcome_masking":
            True,

        "canonical_rows":
            len(canonical),

        "new_predictions_this_run":
            int(
                len(
                    new_predictions
                )
            ),

        "outcomes_resolved_this_run":
            outcomes_resolved,

        "total_prediction_rows":
            len(predictions),

        "evaluated_rows":
            int(
                predictions[
                    "is_evaluated"
                ]
                .fillna(False)
                .sum()
            ),

        "pending_rows":
            int(
                (
                    ~predictions[
                        "is_evaluated"
                    ]
                    .fillna(False)
                ).sum()
            ),

        "latest_reference_date":
            str(
                predictions[
                    "reference_date"
                ].max().date()
            ),

        "canonical_reproduction":
            "validated",

        "future_information_used":
            False,

        "retroactive_predictions_modified":
            False,

        "research_artifacts_modified":
            False,

        "legacy_pipeline_modified":
            False,
    }

    atomic_json(
        manifest,
        MANIFEST_FILE,
    )

    print("")
    print(
        "=" * 88
    )
    print(
        "RESULTADO BASELINE OPERACIONAL"
    )
    print(
        "=" * 88
    )

    print(
        "Nuevas predicciones:",
        len(new_predictions),
    )

    print(
        "Predicciones totales:",
        len(predictions),
    )

    print(
        "Evaluadas:",
        int(
            predictions[
                "is_evaluated"
            ]
            .fillna(False)
            .sum()
        ),
    )

    print(
        "Pendientes:",
        len(pending),
    )

    print(
        "Última fecha:",
        predictions[
            "reference_date"
        ].max().date(),
    )

    print("")
    print(
        metrics[
            [
                column
                for column in [
                    "scope",
                    "rows",
                    "accuracy",
                    "balanced_accuracy",
                    "f1_up",
                ]
                if column
                in metrics.columns
            ]
        ].to_string(
            index=False
        )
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
        "OK: baseline operacional T+1 actualizado."
    )


if __name__ == "__main__":
    main()
