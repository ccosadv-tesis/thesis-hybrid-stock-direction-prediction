from __future__ import annotations

import hashlib
import json
import shutil
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier, XGBRegressor


ROOT = Path(__file__).resolve().parents[2]

RUN_ID = "run_20260728_021603"

CONFIG_FILE = (
    ROOT
    / "config"
    / "pipeline_config_t1.json"
)

RUN_DIRECTORY = (
    ROOT
    / "artifacts/scientific/results/runs"
    / RUN_ID
)

HYBRID_FILE = (
    RUN_DIRECTORY
    / "05_hybrid_dataset"
    / "hybrid_financial_semantic_features_daily_target_t1.csv.gz"
)

HYBRID_MANIFEST_FILE = (
    RUN_DIRECTORY
    / "00_manifest"
    / "hybrid_dataset_manifest_t1.json"
)

BASELINE_FILE = (
    ROOT
    / "data/scientific/inputs/source_snapshot_t1_v1"
    / "baseline_walk_forward_predictions_t1.csv"
)

INPUT_MANIFEST_FILE = (
    ROOT
    / "data/scientific/inputs/source_snapshot_t1_v1"
    / "input_sources_manifest_t1.json"
)

EXPECTED_HYBRID_MANIFEST_SHA256 = (
    "6448596252b63b09b789cd37c0e04354"
    "11a6372d22ae1cb3a4038312c8cf9523"
)

OUTPUT_DIRECTORY = (
    RUN_DIRECTORY
    / "06_hybrid_walk_forward"
)

STAGING_DIRECTORY = (
    RUN_DIRECTORY
    / ".staging_06_hybrid_walk_forward"
)

MODEL_DIRECTORY = (
    STAGING_DIRECTORY
    / "models"
)

PREDICTIONS_NAME = (
    "hybrid_walk_forward_predictions_t1.csv.gz"
)

METRICS_NAME = (
    "hybrid_walk_forward_metrics_t1.csv"
)

FEATURES_NAME = (
    "hybrid_walk_forward_feature_contract_t1.json"
)

SUMMARY_NAME = (
    "hybrid_walk_forward_summary_t1.json"
)

FINAL_PREDICTIONS_FILE = (
    OUTPUT_DIRECTORY
    / PREDICTIONS_NAME
)

FINAL_METRICS_FILE = (
    OUTPUT_DIRECTORY
    / METRICS_NAME
)

FINAL_FEATURES_FILE = (
    OUTPUT_DIRECTORY
    / FEATURES_NAME
)

FINAL_SUMMARY_FILE = (
    OUTPUT_DIRECTORY
    / SUMMARY_NAME
)

FINAL_MANIFEST_FILE = (
    RUN_DIRECTORY
    / "00_manifest"
    / "hybrid_walk_forward_manifest_t1.json"
)

FINAL_REPORT_FILE = (
    RUN_DIRECTORY
    / "08_reports"
    / "hybrid_walk_forward_report_t1.txt"
)

EXPECTED_HYBRID_ROWS = 13_840
EXPECTED_PREDICTIONS = 12_350
EXPECTED_KNOWN_TARGETS = 12_340
EXPECTED_PREDICTIONS_PER_TICKER = 1_235
EXPECTED_SEMANTIC_FEATURES = 63

FIRST_PREDICTION_DATE = "2021-08-06"
LAST_PREDICTION_DATE = "2026-07-09"

MIN_TRAIN_ROWS = 100
RETRAIN_EVERY = 20
WORKERS = 4

FINANCIAL_FEATURES = [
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
REFERENCE_DATE = "date"
TARGET_DATE = "target_date_1d"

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


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def relative(path: Path) -> str:
    return str(path.relative_to(ROOT))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def atomic_json(
    path: Path,
    payload: dict[str, Any],
) -> None:
    temporary = path.with_name(path.name + ".tmp")

    temporary.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    temporary.replace(path)


def atomic_csv(
    path: Path,
    frame: pd.DataFrame,
) -> None:
    temporary = path.with_name(path.name + ".tmp")

    compression = None

    if path.name.endswith(".gz"):
        compression = {
            "method": "gzip",
            "compresslevel": 6,
            "mtime": 0,
        }

    frame.to_csv(
        temporary,
        index=False,
        encoding="utf-8",
        lineterminator="\n",
        compression=compression,
    )

    temporary.replace(path)


def atomic_joblib(
    path: Path,
    model: object,
) -> None:
    temporary = path.with_name(path.name + ".tmp")

    joblib.dump(
        model,
        temporary,
    )

    temporary.replace(path)


def resolve_column(
    columns: list[str],
    candidates: list[str],
    description: str,
) -> str:
    matches = [
        candidate
        for candidate in candidates
        if candidate in columns
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"No se pudo resolver {description}. "
            f"Coincidencias={matches}"
        )

    return matches[0]


def add_baseline_financial_features(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """
    Reconstruye exactamente el contrato financiero
    utilizado por el baseline histórico.

    Los desplazamientos son siempre hacia atrás:
    nunca utilizan información posterior.
    """

    required_source_columns = [
        "ticker",
        REFERENCE_DATE,
        "return_1d",
        "log_return_1d",
    ]

    missing = sorted(
        set(required_source_columns)
        - set(frame.columns)
    )

    if missing:
        raise RuntimeError(
            "No se pueden reconstruir las variables "
            "financieras del baseline. Faltan: "
            f"{missing}"
        )

    result = frame.copy()

    result["daily_return"] = pd.to_numeric(
        result["return_1d"],
        errors="coerce",
    )

    result["log_return"] = pd.to_numeric(
        result["log_return_1d"],
        errors="coerce",
    )

    result["__original_row_order"] = np.arange(
        len(result),
        dtype=np.int64,
    )

    result.sort_values(
        [
            "ticker",
            REFERENCE_DATE,
            "__original_row_order",
        ],
        inplace=True,
    )

    grouped_daily_return = result.groupby(
        "ticker",
        sort=False,
        observed=True,
    )["daily_return"]

    for lag in [1, 3, 5, 7]:
        result[
            f"return_lag_{lag}"
        ] = grouped_daily_return.shift(lag)

    result.sort_values(
        "__original_row_order",
        inplace=True,
    )

    result.drop(
        columns=[
            "__original_row_order",
        ],
        inplace=True,
    )

    result.reset_index(
        drop=True,
        inplace=True,
    )

    if not np.allclose(
        result["daily_return"].to_numpy(
            dtype=float
        ),
        pd.to_numeric(
            result["return_1d"],
            errors="coerce",
        ).to_numpy(
            dtype=float
        ),
        equal_nan=True,
    ):
        raise RuntimeError(
            "daily_return no coincide con return_1d."
        )

    if not np.allclose(
        result["log_return"].to_numpy(
            dtype=float
        ),
        pd.to_numeric(
            result["log_return_1d"],
            errors="coerce",
        ).to_numpy(
            dtype=float
        ),
        equal_nan=True,
    ):
        raise RuntimeError(
            "log_return no coincide con "
            "log_return_1d."
        )

    print(
        "Contrato financiero del baseline "
        "reconstruido:"
    )

    print(
        "  daily_return <- return_1d"
    )

    print(
        "  log_return <- log_return_1d"
    )

    print(
        "  return_lag_1/3/5/7 <- "
        "shift histórico de return_1d"
    )

    print(
        "Información futura usada para lags:",
        False,
    )

    return result


def find_source_hash(
    manifest: dict[str, Any],
    *,
    filename: str,
    source_token: str,
) -> str:
    candidates: list[str] = []

    for source_name, entry in (
        manifest.get("sources", {}).items()
    ):
        if not isinstance(entry, dict):
            continue

        serialized = json.dumps(
            entry,
            ensure_ascii=False,
        )

        relevant = (
            source_token.lower()
            in source_name.lower()
            or filename in serialized
        )

        if not relevant:
            continue

        for hash_key in [
            "snapshot_sha256",
            "sha256",
            "file_sha256",
        ]:
            value = entry.get(hash_key)

            if (
                isinstance(value, str)
                and len(value) == 64
            ):
                candidates.append(value)

    candidates = sorted(set(candidates))

    if len(candidates) != 1:
        raise RuntimeError(
            f"No se pudo resolver el hash de "
            f"{filename}. Candidatos={candidates}"
        )

    return candidates[0]


def create_models() -> tuple[
    XGBRegressor,
    XGBClassifier,
]:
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

    return regressor, classifier


def calculate_metrics(
    predictions: pd.DataFrame,
    scope: str,
) -> dict[str, Any]:
    evaluated = predictions.dropna(
        subset=["y_true_direction"]
    ).copy()

    if evaluated.empty:
        raise RuntimeError(
            f"{scope}: no existen targets evaluables."
        )

    y_true = (
        evaluated["y_true_direction"]
        .astype(int)
        .to_numpy()
    )

    y_pred = (
        evaluated["y_pred_direction"]
        .astype(int)
        .to_numpy()
    )

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    return {
        "scope": scope,
        "prediction_rows": int(
            len(predictions)
        ),
        "evaluated_rows": int(
            len(evaluated)
        ),
        "missing_target_rows": int(
            predictions[
                "y_true_direction"
            ].isna().sum()
        ),
        "prediction_start_date": str(
            predictions[
                "reference_date"
            ].min()
        ),
        "prediction_end_date": str(
            predictions[
                "reference_date"
            ].max()
        ),
        "retrain_count": int(
            predictions[
                "retrain_sequence"
            ].max()
        ),
        "accuracy": float(
            accuracy_score(
                y_true,
                y_pred,
            )
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(
                y_true,
                y_pred,
            )
        ),
        "precision_up": float(
            precision_score(
                y_true,
                y_pred,
                pos_label=1,
                zero_division=0,
            )
        ),
        "recall_up": float(
            recall_score(
                y_true,
                y_pred,
                pos_label=1,
                zero_division=0,
            )
        ),
        "f1_up": float(
            f1_score(
                y_true,
                y_pred,
                pos_label=1,
                zero_division=0,
            )
        ),
        "precision_down": float(
            precision_score(
                y_true,
                y_pred,
                pos_label=0,
                zero_division=0,
            )
        ),
        "recall_down": float(
            recall_score(
                y_true,
                y_pred,
                pos_label=0,
                zero_division=0,
            )
        ),
        "f1_down": float(
            f1_score(
                y_true,
                y_pred,
                pos_label=0,
                zero_division=0,
            )
        ),
        "precision_macro": float(
            precision_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )
        ),
        "recall_macro": float(
            recall_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )
        ),
        "f1_macro": float(
            f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )
        ),
        "actual_up_rate": float(
            y_true.mean()
        ),
        "predicted_up_rate": float(
            y_pred.mean()
        ),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def load_inputs() -> tuple[
    dict[str, Any],
    pd.DataFrame,
    pd.DataFrame,
    list[str],
    list[str],
]:
    required_files = [
        CONFIG_FILE,
        HYBRID_FILE,
        HYBRID_MANIFEST_FILE,
        BASELINE_FILE,
        INPUT_MANIFEST_FILE,
    ]

    missing = [
        relative(path)
        for path in required_files
        if not path.exists()
    ]

    if missing:
        raise FileNotFoundError(
            "Faltan archivos:\n"
            + "\n".join(missing)
        )

    hybrid_manifest_hash = sha256_file(
        HYBRID_MANIFEST_FILE
    )

    if (
        hybrid_manifest_hash
        != EXPECTED_HYBRID_MANIFEST_SHA256
    ):
        raise RuntimeError(
            "El manifiesto híbrido no coincide "
            "con la ejecución validada."
        )

    hybrid_manifest = json.loads(
        HYBRID_MANIFEST_FILE.read_text(
            encoding="utf-8"
        )
    )

    if (
        hybrid_manifest.get("status")
        != "completed_and_validated"
    ):
        raise RuntimeError(
            "El dataset híbrido no está validado."
        )

    expected_hybrid_hash = (
        hybrid_manifest[
            "outputs"
        ][
            "hybrid_dataset"
        ][
            "sha256"
        ]
    )

    if (
        sha256_file(HYBRID_FILE)
        != expected_hybrid_hash
    ):
        raise RuntimeError(
            "El dataset híbrido no coincide "
            "con su manifiesto."
        )

    input_manifest = json.loads(
        INPUT_MANIFEST_FILE.read_text(
            encoding="utf-8"
        )
    )

    expected_baseline_hash = find_source_hash(
        input_manifest,
        filename=BASELINE_FILE.name,
        source_token="baseline",
    )

    if (
        sha256_file(BASELINE_FILE)
        != expected_baseline_hash
    ):
        raise RuntimeError(
            "Las predicciones del baseline no "
            "coinciden con el snapshot congelado."
        )

    config = json.loads(
        CONFIG_FILE.read_text(
            encoding="utf-8"
        )
    )

    hybrid = pd.read_csv(
        HYBRID_FILE,
        low_memory=False,
    )

    baseline = pd.read_csv(
        BASELINE_FILE,
        low_memory=False,
    )

    if len(hybrid) != EXPECTED_HYBRID_ROWS:
        raise RuntimeError(
            f"Filas híbridas inesperadas: "
            f"{len(hybrid)}"
        )

    if len(baseline) != EXPECTED_PREDICTIONS:
        raise RuntimeError(
            f"Filas baseline inesperadas: "
            f"{len(baseline)}"
        )

    required_hybrid_columns = [
        "ticker",
        REFERENCE_DATE,
        TARGET_DATE,
        TARGET_RETURN,
        TARGET_DIRECTION,
        "return_1d",
        "log_return_1d",
        "volatility_20d",
        "ma_5",
        "ma_20",
        "ma_50",
        "volume",
    ]

    missing_hybrid_columns = sorted(
        set(required_hybrid_columns)
        - set(hybrid.columns)
    )

    if missing_hybrid_columns:
        raise RuntimeError(
            "Faltan columnas híbridas:\n"
            + "\n".join(missing_hybrid_columns)
        )

    semantic_features = [
        column
        for column in hybrid.columns
        if column.startswith("sem_")
    ]

    if (
        len(semantic_features)
        != EXPECTED_SEMANTIC_FEATURES
    ):
        raise RuntimeError(
            "Número inesperado de variables "
            f"semánticas: {len(semantic_features)}"
        )

    model_features = [
        *FINANCIAL_FEATURES,
        *semantic_features,
    ]

    if len(model_features) != 74:
        raise RuntimeError(
            "El modelo híbrido debe contener "
            f"74 variables, no {len(model_features)}."
        )

    hybrid["ticker"] = (
        hybrid["ticker"]
        .astype("string")
        .str.upper()
        .str.strip()
    )

    hybrid[REFERENCE_DATE] = pd.to_datetime(
        hybrid[REFERENCE_DATE],
        errors="raise",
    ).dt.normalize()

    hybrid[TARGET_DATE] = pd.to_datetime(
        hybrid[TARGET_DATE],
        errors="coerce",
    ).dt.normalize()

    hybrid = add_baseline_financial_features(
        hybrid
    )

    for column in [
        *model_features,
        TARGET_RETURN,
        TARGET_DIRECTION,
    ]:
        hybrid[column] = pd.to_numeric(
            hybrid[column],
            errors="coerce",
        )

    invalid_targets = hybrid[
        hybrid[TARGET_DIRECTION].notna()
        & ~hybrid[TARGET_DIRECTION].isin(
            [0, 1]
        )
    ]

    if not invalid_targets.empty:
        raise RuntimeError(
            "El target contiene valores "
            "distintos de 0 y 1."
        )

    baseline_ticker_column = resolve_column(
        baseline.columns.tolist(),
        ["ticker", "Ticker", "symbol"],
        "ticker del baseline",
    )

    baseline_date_column = resolve_column(
        baseline.columns.tolist(),
        [
            "reference_date",
            "date",
            "Date",
        ],
        "fecha del baseline",
    )

    baseline_schedule = baseline[
        [
            baseline_ticker_column,
            baseline_date_column,
        ]
    ].copy()

    baseline_schedule.columns = [
        "ticker",
        "reference_date",
    ]

    baseline_schedule["ticker"] = (
        baseline_schedule["ticker"]
        .astype("string")
        .str.upper()
        .str.strip()
    )

    baseline_schedule[
        "reference_date"
    ] = pd.to_datetime(
        baseline_schedule[
            "reference_date"
        ],
        errors="raise",
    ).dt.normalize()

    if (
        baseline_schedule
        .duplicated(
            ["ticker", "reference_date"]
        )
        .any()
    ):
        raise RuntimeError(
            "El baseline contiene fechas "
            "duplicadas por ticker."
        )

    observed_tickers = sorted(
        baseline_schedule[
            "ticker"
        ].unique().tolist()
    )

    if observed_tickers != sorted(
        EXPECTED_TICKERS
    ):
        raise RuntimeError(
            "Universo baseline inesperado: "
            f"{observed_tickers}"
        )

    ticker_counts = (
        baseline_schedule[
            "ticker"
        ].value_counts()
    )

    if (
        ticker_counts
        .ne(
            EXPECTED_PREDICTIONS_PER_TICKER
        )
        .any()
    ):
        raise RuntimeError(
            "El baseline no contiene "
            "1,235 predicciones por ticker:\n"
            f"{ticker_counts.to_dict()}"
        )

    if (
        baseline_schedule[
            "reference_date"
        ].min().strftime("%Y-%m-%d")
        != FIRST_PREDICTION_DATE
    ):
        raise RuntimeError(
            "Fecha inicial baseline inesperada."
        )

    if (
        baseline_schedule[
            "reference_date"
        ].max().strftime("%Y-%m-%d")
        != LAST_PREDICTION_DATE
    ):
        raise RuntimeError(
            "Fecha final baseline inesperada."
        )

    if (
        hybrid[
            ["ticker", REFERENCE_DATE]
        ].duplicated().any()
    ):
        raise RuntimeError(
            "El dataset híbrido contiene "
            "duplicados ticker-fecha."
        )

    return (
        config,
        hybrid,
        baseline_schedule,
        semantic_features,
        model_features,
    )


def process_ticker(
    ticker: str,
    ticker_data: pd.DataFrame,
    ticker_schedule: pd.DataFrame,
    model_features: list[str],
) -> pd.DataFrame:
    ticker_data = (
        ticker_data
        .sort_values(REFERENCE_DATE)
        .reset_index(drop=True)
        .copy()
    )

    prediction_dates = (
        ticker_schedule[
            "reference_date"
        ]
        .sort_values()
        .tolist()
    )

    numeric_features = ticker_data[
        model_features
    ].to_numpy(dtype=float)

    feature_complete = (
        ticker_data[
            model_features
        ].notna().all(axis=1)
        & np.isfinite(
            numeric_features
        ).all(axis=1)
    )

    eligible = (
        ticker_data.loc[
            feature_complete
        ]
        .copy()
        .sort_values(REFERENCE_DATE)
        .reset_index(drop=True)
    )

    available_dates = set(
        eligible[
            REFERENCE_DATE
        ].tolist()
    )

    missing_prediction_dates = [
        date
        for date in prediction_dates
        if date not in available_dates
    ]

    if missing_prediction_dates:
        raise RuntimeError(
            f"{ticker}: existen fechas baseline "
            "sin variables híbridas completas. "
            f"Muestra={missing_prediction_dates[:10]}"
        )

    first_prediction_date = (
        prediction_dates[0]
    )

    initial_train = eligible[
        (
            eligible[REFERENCE_DATE]
            < first_prediction_date
        )
        & eligible[TARGET_RETURN].notna()
        & eligible[TARGET_DIRECTION].notna()
        & eligible[TARGET_DATE].notna()
        & (
            eligible[TARGET_DATE]
            <= first_prediction_date
        )
    ]

    if len(initial_train) != MIN_TRAIN_ROWS:
        raise RuntimeError(
            f"{ticker}: entrenamiento inicial "
            f"esperado={MIN_TRAIN_ROWS}; "
            f"encontrado={len(initial_train)}."
        )

    indexed = eligible.set_index(
        REFERENCE_DATE,
        drop=False,
    )

    prediction_blocks: list[
        pd.DataFrame
    ] = []

    last_regressor = None
    last_classifier = None
    retrain_sequence = 0

    for block_start in range(
        0,
        len(prediction_dates),
        RETRAIN_EVERY,
    ):
        block_dates = prediction_dates[
            block_start:
            block_start + RETRAIN_EVERY
        ]

        block_reference_date = (
            block_dates[0]
        )

        train = eligible[
            (
                eligible[REFERENCE_DATE]
                < block_reference_date
            )
            & eligible[TARGET_RETURN].notna()
            & eligible[TARGET_DIRECTION].notna()
            & eligible[TARGET_DATE].notna()
            & (
                eligible[TARGET_DATE]
                <= block_reference_date
            )
        ].copy()

        if len(train) < MIN_TRAIN_ROWS:
            raise RuntimeError(
                f"{ticker}: entrenamiento "
                f"insuficiente en "
                f"{block_reference_date.date()}."
            )

        if (
            train[TARGET_DIRECTION]
            .nunique()
            < 2
        ):
            raise RuntimeError(
                f"{ticker}: entrenamiento "
                "sin ambas clases."
            )

        if (
            train[TARGET_DATE].max()
            > block_reference_date
        ):
            raise RuntimeError(
                f"{ticker}: se detectó leakage "
                "en el entrenamiento."
            )

        prediction_block = (
            indexed.loc[
                block_dates
            ]
            .copy()
            .reset_index(drop=True)
        )

        regressor, classifier = (
            create_models()
        )

        X_train = train[
            model_features
        ].astype(float)

        X_prediction = prediction_block[
            model_features
        ].astype(float)

        regressor.fit(
            X_train,
            train[TARGET_RETURN].astype(float),
        )

        classifier.fit(
            X_train,
            train[TARGET_DIRECTION].astype(int),
        )

        predicted_return = regressor.predict(
            X_prediction
        )

        predicted_direction = (
            classifier.predict(
                X_prediction
            ).astype(int)
        )

        probability_up = (
            classifier.predict_proba(
                X_prediction
            )[:, 1]
        )

        retrain_sequence += 1

        block = pd.DataFrame(
            {
                "ticker": ticker,
                "reference_date": (
                    prediction_block[
                        REFERENCE_DATE
                    ].dt.strftime("%Y-%m-%d")
                ),
                "target_date": (
                    prediction_block[
                        TARGET_DATE
                    ].dt.strftime("%Y-%m-%d")
                ),
                "model_type": (
                    "hybrid_xgboost_direct"
                ),
                "model_version": (
                    "hybrid_xgboost_v1_"
                    "walk_forward_t1"
                ),
                "feature_set_version": (
                    "financial_v1_plus_"
                    "semantic_patterns_t1"
                ),
                "horizon": 1,
                "retrain_sequence": (
                    retrain_sequence
                ),
                "retrain_every_sessions": (
                    RETRAIN_EVERY
                ),
                "training_rows": len(train),
                "train_start_date": (
                    train[
                        REFERENCE_DATE
                    ].min().strftime("%Y-%m-%d")
                ),
                "train_end_date": (
                    train[
                        REFERENCE_DATE
                    ].max().strftime("%Y-%m-%d")
                ),
                "train_target_end_date": (
                    train[
                        TARGET_DATE
                    ].max().strftime("%Y-%m-%d")
                ),
                "financial_feature_count": (
                    len(FINANCIAL_FEATURES)
                ),
                "semantic_feature_count": (
                    len(
                        model_features
                    )
                    - len(
                        FINANCIAL_FEATURES
                    )
                ),
                "total_feature_count": (
                    len(model_features)
                ),
                "y_true_return": (
                    prediction_block[
                        TARGET_RETURN
                    ].to_numpy()
                ),
                "y_pred_return": (
                    predicted_return
                ),
                "y_true_direction": (
                    prediction_block[
                        TARGET_DIRECTION
                    ].to_numpy()
                ),
                "y_pred_direction": (
                    predicted_direction
                ),
                "probability_up": (
                    probability_up
                ),
            }
        )

        block["direction_correct"] = pd.Series(
            pd.NA,
            index=block.index,
            dtype="boolean",
        )

        known = block[
            "y_true_direction"
        ].notna()

        block.loc[
            known,
            "direction_correct",
        ] = (
            block.loc[
                known,
                "y_true_direction",
            ]
            .astype(int)
            .to_numpy()
            == block.loc[
                known,
                "y_pred_direction",
            ]
            .astype(int)
            .to_numpy()
        )

        prediction_blocks.append(block)

        last_regressor = regressor
        last_classifier = classifier

    predictions = pd.concat(
        prediction_blocks,
        ignore_index=True,
    )

    if (
        len(predictions)
        != EXPECTED_PREDICTIONS_PER_TICKER
    ):
        raise RuntimeError(
            f"{ticker}: predicciones esperadas="
            f"{EXPECTED_PREDICTIONS_PER_TICKER}; "
            f"encontradas={len(predictions)}."
        )

    if (
        last_regressor is None
        or last_classifier is None
    ):
        raise RuntimeError(
            f"{ticker}: no se generaron modelos."
        )

    atomic_joblib(
        MODEL_DIRECTORY
        / f"{ticker}_hybrid_t1_regressor.joblib",
        last_regressor,
    )

    atomic_joblib(
        MODEL_DIRECTORY
        / f"{ticker}_hybrid_t1_classifier.joblib",
        last_classifier,
    )

    print(
        f"Terminado {ticker}: "
        f"{len(predictions):,} predicciones | "
        f"{retrain_sequence} reentrenamientos",
        flush=True,
    )

    return predictions


def main() -> None:
    started_at = utc_now()

    if OUTPUT_DIRECTORY.exists():
        raise FileExistsError(
            "Ya existe la ejecución híbrida final:\n"
            f"{relative(OUTPUT_DIRECTORY)}"
        )

    if FINAL_MANIFEST_FILE.exists():
        raise FileExistsError(
            "Ya existe el manifiesto híbrido:\n"
            f"{relative(FINAL_MANIFEST_FILE)}"
        )

    if STAGING_DIRECTORY.exists():
        backup_staging = (
            STAGING_DIRECTORY.with_name(
                STAGING_DIRECTORY.name
                + ".backup_"
                + utc_now().strftime(
                    "%Y%m%d_%H%M%S"
                )
            )
        )

        STAGING_DIRECTORY.rename(
            backup_staging
        )

        print(
            "Staging anterior respaldado:",
            relative(backup_staging),
        )

    MODEL_DIRECTORY.mkdir(
        parents=True,
        exist_ok=False,
    )

    (
        config,
        hybrid,
        baseline_schedule,
        semantic_features,
        model_features,
    ) = load_inputs()

    print(
        "=== WALK-FORWARD HÍBRIDO FINAL T+1 ==="
    )

    print(
        "Filas híbridas:",
        f"{len(hybrid):,}",
    )

    print(
        "Fechas baseline comparables:",
        f"{len(baseline_schedule):,}",
    )

    print(
        "Variables financieras:",
        len(FINANCIAL_FEATURES),
    )

    print(
        "Variables semánticas:",
        len(semantic_features),
    )

    print(
        "Variables totales:",
        len(model_features),
    )

    print(
        "Entrenamiento inicial:",
        MIN_TRAIN_ROWS,
    )

    print(
        "Reentrenamiento cada:",
        RETRAIN_EVERY,
        "sesiones",
    )

    print(
        "Workers:",
        WORKERS,
    )

    print(
        "Baseline usado como feature:",
        False,
    )

    print(
        "Procesamiento walk-forward:",
        True,
    )

    print(
        "Información futura utilizada:",
        False,
    )

    with threadpool_limits(limits=1):
        results = Parallel(
            n_jobs=WORKERS,
            prefer="threads",
            verbose=10,
        )(
            delayed(process_ticker)(
                ticker,
                hybrid[
                    hybrid["ticker"] == ticker
                ].copy(),
                baseline_schedule[
                    baseline_schedule[
                        "ticker"
                    ]
                    == ticker
                ].copy(),
                model_features,
            )
            for ticker in EXPECTED_TICKERS
        )

    predictions = pd.concat(
        results,
        ignore_index=True,
    )

    predictions.sort_values(
        [
            "ticker",
            "reference_date",
        ],
        inplace=True,
    )

    predictions.reset_index(
        drop=True,
        inplace=True,
    )

    if len(predictions) != EXPECTED_PREDICTIONS:
        raise RuntimeError(
            "Número inesperado de predicciones: "
            f"{len(predictions)}"
        )

    if (
        predictions[
            ["ticker", "reference_date"]
        ].duplicated().any()
    ):
        raise RuntimeError(
            "Existen predicciones duplicadas."
        )

    expected_keys = (
        baseline_schedule.copy()
    )

    expected_keys[
        "reference_date"
    ] = expected_keys[
        "reference_date"
    ].dt.strftime("%Y-%m-%d")

    key_check = expected_keys.merge(
        predictions[
            ["ticker", "reference_date"]
        ],
        on=[
            "ticker",
            "reference_date",
        ],
        how="outer",
        indicator=True,
        validate="one_to_one",
    )

    missing_keys = int(
        (
            key_check["_merge"]
            == "left_only"
        ).sum()
    )

    extra_keys = int(
        (
            key_check["_merge"]
            == "right_only"
        ).sum()
    )

    if missing_keys or extra_keys:
        raise RuntimeError(
            "Las fechas del híbrido no coinciden "
            "con el baseline. "
            f"Faltantes={missing_keys}; "
            f"sobrantes={extra_keys}."
        )

    known_targets = int(
        predictions[
            "y_true_direction"
        ].notna().sum()
    )

    missing_targets = int(
        predictions[
            "y_true_direction"
        ].isna().sum()
    )

    if known_targets != EXPECTED_KNOWN_TARGETS:
        raise RuntimeError(
            "Número inesperado de targets "
            f"conocidos: {known_targets}"
        )

    if missing_targets != 10:
        raise RuntimeError(
            "Se esperaban 10 predicciones "
            "finales sin target."
        )

    if (
        predictions[
            "train_target_end_date"
        ]
        > predictions[
            "reference_date"
        ]
    ).any():
        raise RuntimeError(
            "Existe entrenamiento con información "
            "posterior a la fecha predicha."
        )

    metric_records = []

    for ticker in EXPECTED_TICKERS:
        metric_records.append(
            calculate_metrics(
                predictions[
                    predictions[
                        "ticker"
                    ]
                    == ticker
                ],
                ticker,
            )
        )

    metric_records.append(
        calculate_metrics(
            predictions,
            "GLOBAL",
        )
    )

    metrics = pd.DataFrame(
        metric_records
    )

    feature_contract = {
        "artifact":
            "hybrid_walk_forward_feature_contract_t1",
        "financial_features":
            FINANCIAL_FEATURES,
        "semantic_features":
            semantic_features,
        "financial_feature_count":
            len(FINANCIAL_FEATURES),
        "semantic_feature_count":
            len(semantic_features),
        "total_feature_count":
            len(model_features),
        "feature_selection_performed":
            False,
        "hyperparameter_tuning_performed":
            False,
        "baseline_predictions_used_as_features":
            False,
        "baseline_errors_used":
            False,
        "xgboost": {
            "n_estimators": 100,
            "max_depth": 3,
            "learning_rate": 0.05,
            "random_state": 42,
            "n_jobs": 1,
        },
        "walk_forward": {
            "initial_train_rows":
                MIN_TRAIN_ROWS,
            "retrain_every_sessions":
                RETRAIN_EVERY,
            "evaluation_schedule_source":
                relative(BASELINE_FILE),
        },
    }

    staging_predictions = (
        STAGING_DIRECTORY
        / PREDICTIONS_NAME
    )

    staging_metrics = (
        STAGING_DIRECTORY
        / METRICS_NAME
    )

    staging_features = (
        STAGING_DIRECTORY
        / FEATURES_NAME
    )

    staging_summary = (
        STAGING_DIRECTORY
        / SUMMARY_NAME
    )

    atomic_csv(
        staging_predictions,
        predictions,
    )

    atomic_csv(
        staging_metrics,
        metrics,
    )

    atomic_json(
        staging_features,
        feature_contract,
    )

    global_metrics = (
        metrics[
            metrics["scope"] == "GLOBAL"
        ]
        .iloc[0]
        .to_dict()
    )

    summary = {
        "artifact":
            "hybrid_walk_forward_summary_t1",
        "project_id":
            "thesis_final_t1",
        "run_id":
            RUN_ID,
        "status":
            "completed_and_validated",
        "created_at_utc":
            utc_now().isoformat(),
        "prediction_rows":
            int(len(predictions)),
        "evaluated_rows":
            known_targets,
        "missing_target_rows":
            missing_targets,
        "start_date":
            FIRST_PREDICTION_DATE,
        "end_date":
            LAST_PREDICTION_DATE,
        "tickers":
            EXPECTED_TICKERS,
        "model": {
            "financial_features":
                len(FINANCIAL_FEATURES),
            "semantic_features":
                len(semantic_features),
            "total_features":
                len(model_features),
            "initial_train_rows":
                MIN_TRAIN_ROWS,
            "retrain_every_sessions":
                RETRAIN_EVERY,
            "workers":
                WORKERS,
        },
        "global_metrics": {
            key: (
                value.item()
                if hasattr(value, "item")
                else value
            )
            for key, value in (
                global_metrics.items()
            )
        },
        "validation": {
            "same_baseline_prediction_keys":
                True,
            "missing_baseline_keys":
                missing_keys,
            "extra_hybrid_keys":
                extra_keys,
            "baseline_used_as_feature":
                False,
            "baseline_errors_used":
                False,
            "feature_selection_performed":
                False,
            "hyperparameter_tuning_performed":
                False,
            "future_information_used":
                False,
            "hypothesis_evaluated":
                False,
        },
    }

    atomic_json(
        staging_summary,
        summary,
    )

    STAGING_DIRECTORY.rename(
        OUTPUT_DIRECTORY
    )

    manifest = {
        "artifact":
            "hybrid_walk_forward_manifest_t1",
        "project_id":
            "thesis_final_t1",
        "run_id":
            RUN_ID,
        "status":
            "completed_and_validated",
        "started_at_utc":
            started_at.isoformat(),
        "finished_at_utc":
            utc_now().isoformat(),
        "sources": {
            "hybrid_dataset": {
                "path":
                    relative(HYBRID_FILE),
                "sha256":
                    sha256_file(HYBRID_FILE),
            },
            "hybrid_manifest": {
                "path":
                    relative(
                        HYBRID_MANIFEST_FILE
                    ),
                "sha256":
                    sha256_file(
                        HYBRID_MANIFEST_FILE
                    ),
            },
            "baseline_evaluation_schedule": {
                "path":
                    relative(BASELINE_FILE),
                "sha256":
                    sha256_file(BASELINE_FILE),
                "used_only_for_keys":
                    True,
            },
        },
        "implementation": {
            "script":
                relative(
                    Path(__file__).resolve()
                ),
            "script_sha256":
                sha256_file(
                    Path(__file__).resolve()
                ),
            "initial_train_rows":
                MIN_TRAIN_ROWS,
            "retrain_every_sessions":
                RETRAIN_EVERY,
            "workers":
                WORKERS,
            "model_features":
                len(model_features),
            "chronological":
                True,
        },
        "outputs": {
            "predictions": {
                "path":
                    relative(
                        FINAL_PREDICTIONS_FILE
                    ),
                "sha256":
                    sha256_file(
                        FINAL_PREDICTIONS_FILE
                    ),
                "rows":
                    int(len(predictions)),
            },
            "metrics": {
                "path":
                    relative(
                        FINAL_METRICS_FILE
                    ),
                "sha256":
                    sha256_file(
                        FINAL_METRICS_FILE
                    ),
            },
            "feature_contract": {
                "path":
                    relative(
                        FINAL_FEATURES_FILE
                    ),
                "sha256":
                    sha256_file(
                        FINAL_FEATURES_FILE
                    ),
            },
            "summary": {
                "path":
                    relative(
                        FINAL_SUMMARY_FILE
                    ),
                "sha256":
                    sha256_file(
                        FINAL_SUMMARY_FILE
                    ),
            },
        },
        "validation":
            summary["validation"],
    }

    atomic_json(
        FINAL_MANIFEST_FILE,
        manifest,
    )

    temporary_report = (
        FINAL_REPORT_FILE.with_name(
            FINAL_REPORT_FILE.name
            + ".tmp"
        )
    )

    temporary_report.write_text(
        "\n".join(
            [
                "WALK-FORWARD HÍBRIDO FINAL T+1",
                "",
                f"Run: {RUN_ID}",
                (
                    "Predicciones: "
                    f"{len(predictions):,}"
                ),
                (
                    "Targets evaluables: "
                    f"{known_targets:,}"
                ),
                (
                    "Targets faltantes finales: "
                    f"{missing_targets}"
                ),
                (
                    "Variables financieras: "
                    f"{len(FINANCIAL_FEATURES)}"
                ),
                (
                    "Variables semánticas: "
                    f"{len(semantic_features)}"
                ),
                (
                    "Variables totales: "
                    f"{len(model_features)}"
                ),
                "",
                (
                    "Accuracy: "
                    f"{global_metrics['accuracy']:.6f}"
                ),
                (
                    "Balanced accuracy: "
                    f"{global_metrics['balanced_accuracy']:.6f}"
                ),
                (
                    "Precision UP: "
                    f"{global_metrics['precision_up']:.6f}"
                ),
                (
                    "Recall UP: "
                    f"{global_metrics['recall_up']:.6f}"
                ),
                (
                    "F1 UP: "
                    f"{global_metrics['f1_up']:.6f}"
                ),
                (
                    "F1 macro: "
                    f"{global_metrics['f1_macro']:.6f}"
                ),
                "",
                "Fechas iguales al baseline: True",
                "Baseline usado como feature: False",
                "Errores del baseline usados: False",
                "Selección de features: False",
                "Ajuste de hiperparámetros: False",
                "Información futura utilizada: False",
                "",
                (
                    "Estado: COMPLETADO Y "
                    "PENDIENTE DE COMPARACIÓN FINAL"
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    temporary_report.replace(
        FINAL_REPORT_FILE
    )

    timestamp = utc_now().strftime(
        "%Y%m%d_%H%M%S"
    )

    config_backup = CONFIG_FILE.with_name(
        CONFIG_FILE.name
        + (
            ".backup_before_hybrid_"
            f"walk_forward_{timestamp}"
        )
    )

    shutil.copy2(
        CONFIG_FILE,
        config_backup,
    )

    config[
        "hybrid_walk_forward"
    ] = {
        "status":
            "completed_and_validated",
        "run_id":
            RUN_ID,
        "predictions":
            relative(
                FINAL_PREDICTIONS_FILE
            ),
        "metrics":
            relative(
                FINAL_METRICS_FILE
            ),
        "feature_contract":
            relative(
                FINAL_FEATURES_FILE
            ),
        "summary":
            relative(
                FINAL_SUMMARY_FILE
            ),
        "manifest":
            relative(
                FINAL_MANIFEST_FILE
            ),
        "prediction_rows":
            EXPECTED_PREDICTIONS,
        "evaluated_rows":
            EXPECTED_KNOWN_TARGETS,
        "financial_feature_count":
            len(FINANCIAL_FEATURES),
        "semantic_feature_count":
            len(semantic_features),
        "total_feature_count":
            len(model_features),
        "initial_train_rows":
            MIN_TRAIN_ROWS,
        "retrain_every_sessions":
            RETRAIN_EVERY,
        "same_baseline_dates":
            True,
        "baseline_used_as_feature":
            False,
        "baseline_modified":
            False,
        "future_information_used":
            False,
    }

    config[
        "configuration_status"
    ] = (
        "hybrid_walk_forward_completed_"
        "final_comparison_pending"
    )

    atomic_json(
        CONFIG_FILE,
        config,
    )

    print("")
    print(
        "=== WALK-FORWARD HÍBRIDO "
        "T+1 VALIDADO ==="
    )

    print(
        "Predicciones:",
        f"{len(predictions):,}",
    )

    print(
        "Targets evaluables:",
        f"{known_targets:,}",
    )

    print(
        "Targets faltantes:",
        missing_targets,
    )

    print(
        "Fechas faltantes respecto al baseline:",
        missing_keys,
    )

    print(
        "Fechas adicionales respecto al baseline:",
        extra_keys,
    )

    print(
        "Variables financieras:",
        len(FINANCIAL_FEATURES),
    )

    print(
        "Variables semánticas:",
        len(semantic_features),
    )

    print(
        "Variables totales:",
        len(model_features),
    )

    print(
        "Accuracy global:",
        global_metrics["accuracy"],
    )

    print(
        "Balanced accuracy global:",
        global_metrics[
            "balanced_accuracy"
        ],
    )

    print(
        "Precision UP:",
        global_metrics["precision_up"],
    )

    print(
        "Recall UP:",
        global_metrics["recall_up"],
    )

    print(
        "F1 UP:",
        global_metrics["f1_up"],
    )

    print(
        "F1 macro:",
        global_metrics["f1_macro"],
    )

    print(
        "Baseline usado como feature:",
        False,
    )

    print(
        "Errores del baseline utilizados:",
        False,
    )

    print(
        "Información futura utilizada:",
        False,
    )

    print(
        "Predicciones:",
        relative(
            FINAL_PREDICTIONS_FILE
        ),
    )

    print(
        "Métricas:",
        relative(
            FINAL_METRICS_FILE
        ),
    )

    print(
        "Manifiesto:",
        relative(
            FINAL_MANIFEST_FILE
        ),
    )

    print(
        "SHA-256 del manifiesto:",
        sha256_file(
            FINAL_MANIFEST_FILE
        ),
    )

    print(
        "Backup de configuración:",
        relative(config_backup),
    )

    print("")
    print(
        "OK: modelo híbrido listo para "
        "la comparación final contra el baseline."
    )


if __name__ == "__main__":
    try:
        main()

    except Exception as exception:
        print("")
        print("!" * 72)
        print(
            "ERROR CONTROLADO EN EL "
            "WALK-FORWARD HÍBRIDO"
        )
        print("!" * 72)
        print(
            type(exception).__name__
            + ":",
            exception,
        )
        print("")
        traceback.print_exc()
        print("")
        print(
            "No se modificó el baseline."
        )
        print(
            "No se sobrescribieron "
            "resultados validados."
        )
        sys.exit(1)
