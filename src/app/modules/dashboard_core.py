"""
Backend de datos y ejecución para decision_dashboard.py.

Responsabilidades:
- carga y normalización de datos;
- histórico comparativo;
- estado operacional;
- lectura del runtime persistente;
- ejecución del pipeline diario T+1.

Este módulo no contiene renderización de interfaz.
Streamlit se conserva únicamente para @st.cache_data.
"""

from __future__ import annotations

from pathlib import Path
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[3]


STATE_DIR = (
    PROJECT_ROOT
    / "data/runtime"
)


MANIFEST_DIR = (
    PROJECT_ROOT
    / "manifests/runtime"
)


OUTPUT_DIR = (
    PROJECT_ROOT
    / "data/runtime/outputs"
)


SIGNALS_FILE = (
    OUTPUT_DIR
    / "daily_decision_signals_t1.csv"
)


EVIDENCE_FILE = (
    STATE_DIR
    / "semantic_episode_evidence_operational_t1.csv.gz"
)


FINANCIAL_FILE = (
    STATE_DIR
    / "financial_features_daily_target_t1.csv"
)


BASELINE_FILE = (
    STATE_DIR
    / "baseline_predictions_operational_t1.csv"
)


SEMANTIC_MANIFEST_FILE = (
    MANIFEST_DIR
    / "semantic_state_manifest_t1.json"
)


RESEARCH_STAGE = (
    PROJECT_ROOT
    / "artifacts/scientific/results"
    / "exhaustive_formula_search"
    / "exhaustive_20260728_053912"
    / "32_aligned_semantic_financial_similarity"
)


K20_PRE2026_FILE = (
    RESEARCH_STAGE
    / "01_selection_pre2026"
    / "best_configuration_daily_predictions_pre2026_t1.csv.gz"
)


K20_2026_FILE = (
    RESEARCH_STAGE
    / "02_predictions_2026"
    / "semantic_financial_predictions_2026_no_outcomes_t1.csv.gz"
)


K20_BRIDGE_FILE = (
    PROJECT_ROOT
    / "data/runtime/history"
    / "k20_transition_bridge_t1.csv.gz"
)


T1_REFRESH_PIPELINE = (
    PROJECT_ROOT
    / "src/pipeline"
    / "run_daily_t1_operational.py"
)


FIRST_RESEARCH_PREDICTION = pd.Timestamp(
    "2021-08-06"
)


SCIENTIFIC_CUTOFF = pd.Timestamp(
    "2026-07-09"
)


BRIDGE_START = pd.Timestamp(
    "2026-07-10"
)


BRIDGE_END = pd.Timestamp(
    "2026-08-07"
)


OPERATIONAL_START = pd.Timestamp(
    "2026-08-10"
)


TICKERS = [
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


def parse_dates(
    series: pd.Series,
) -> pd.Series:

    return pd.to_datetime(
        series.astype("string").str.strip(),
        format="mixed",
        errors="coerce",
    ).dt.normalize()


def load_json(
    path: Path,
) -> dict:

    if not path.exists():
        return {}

    try:

        return json.loads(
            path.read_text(
                encoding="utf-8"
            )
        )

    except Exception:

        return {}


def normalize_ticker(
    series: pd.Series,
) -> pd.Series:

    return (
        series
        .astype(str)
        .str.upper()
        .str.strip()
    )


def require_columns(
    frame: pd.DataFrame,
    columns: list[str],
    label: str,
) -> None:

    missing = [
        column
        for column in columns
        if column not in frame.columns
    ]

    if missing:

        raise RuntimeError(
            f"{label}: faltan columnas "
            f"{missing}"
        )


@st.cache_data(
    show_spinner=False
)
def load_signals() -> pd.DataFrame:

    if not SIGNALS_FILE.exists():

        raise FileNotFoundError(
            SIGNALS_FILE
        )

    frame = pd.read_csv(
        SIGNALS_FILE,
        low_memory=False,
    )

    require_columns(
        frame,
        [
            "ticker",
            "reference_date",
            "baseline_predicted_direction",
            "final_predicted_direction",
        ],
        "daily_decision_signals_t1",
    )

    frame[
        "reference_date"
    ] = parse_dates(
        frame[
            "reference_date"
        ]
    )

    if (
        "outcome_known_date"
        in frame.columns
    ):

        frame[
            "outcome_known_date"
        ] = parse_dates(
            frame[
                "outcome_known_date"
            ]
        )

    frame[
        "ticker"
    ] = normalize_ticker(
        frame[
            "ticker"
        ]
    )

    return (
        frame
        .sort_values(
            [
                "reference_date",
                "ticker",
            ]
        )
        .reset_index(
            drop=True
        )
    )


@st.cache_data(
    show_spinner=False
)
def load_evidence() -> pd.DataFrame:

    if not EVIDENCE_FILE.exists():

        return pd.DataFrame()

    frame = pd.read_csv(
        EVIDENCE_FILE,
        low_memory=False,
    )

    if "reference_date" in frame.columns:

        frame[
            "reference_date"
        ] = parse_dates(
            frame[
                "reference_date"
            ]
        )

    if "ticker" in frame.columns:

        frame[
            "ticker"
        ] = normalize_ticker(
            frame[
                "ticker"
            ]
        )

    return frame


@st.cache_data(
    show_spinner=False
)
def load_financial_outcomes() -> pd.DataFrame:

    if not FINANCIAL_FILE.exists():

        raise FileNotFoundError(
            FINANCIAL_FILE
        )

    frame = pd.read_csv(
        FINANCIAL_FILE,
        low_memory=False,
    )

    require_columns(
        frame,
        [
            "ticker",
            "date",
            "target_direction_1d",
        ],
        "financial_features_daily_target_t1",
    )

    frame[
        "ticker"
    ] = normalize_ticker(
        frame[
            "ticker"
        ]
    )

    frame[
        "date"
    ] = parse_dates(
        frame[
            "date"
        ]
    )

    frame[
        "actual_direction"
    ] = pd.to_numeric(
        frame[
            "target_direction_1d"
        ],
        errors="coerce",
    )

    return (
        frame[
            [
                "ticker",
                "date",
                "actual_direction",
            ]
        ]
        .drop_duplicates(
            [
                "ticker",
                "date",
            ]
        )
        .rename(
            columns={
                "date":
                    "reference_date"
            }
        )
    )


@st.cache_data(
    show_spinner=False
)
def load_baseline_history() -> pd.DataFrame:

    if not BASELINE_FILE.exists():

        raise FileNotFoundError(
            BASELINE_FILE
        )

    frame = pd.read_csv(
        BASELINE_FILE,
        low_memory=False,
    )

    require_columns(
        frame,
        [
            "ticker",
            "reference_date",
            "y_pred_direction",
        ],
        "baseline_predictions_operational_t1",
    )

    frame[
        "ticker"
    ] = normalize_ticker(
        frame[
            "ticker"
        ]
    )

    frame[
        "reference_date"
    ] = parse_dates(
        frame[
            "reference_date"
        ]
    )

    frame[
        "baseline_prediction"
    ] = pd.to_numeric(
        frame[
            "y_pred_direction"
        ],
        errors="coerce",
    )

    if (
        "probability_up"
        in frame.columns
    ):

        frame[
            "baseline_probability_up"
        ] = pd.to_numeric(
            frame[
                "probability_up"
            ],
            errors="coerce",
        )

    else:

        frame[
            "baseline_probability_up"
        ] = np.nan

    frame = frame.loc[
        frame[
            "reference_date"
        ].ge(
            FIRST_RESEARCH_PREDICTION
        )
    ].copy()

    if frame.duplicated(
        [
            "ticker",
            "reference_date",
        ]
    ).any():

        raise RuntimeError(
            "Baseline histórico contiene "
            "duplicados ticker-fecha."
        )

    return frame[
        [
            "ticker",
            "reference_date",
            "baseline_prediction",
            "baseline_probability_up",
        ]
    ].copy()


def normalize_k20_frame(
    frame: pd.DataFrame,
    source_label: str,
) -> pd.DataFrame:

    date_column = next(
        (
            column
            for column
            in [
                "date",
                "reference_date",
            ]
            if column in frame.columns
        ),
        None,
    )

    if date_column is None:

        raise RuntimeError(
            f"{source_label}: "
            "no encuentro columna de fecha."
        )

    if "ticker" not in frame.columns:

        raise RuntimeError(
            f"{source_label}: "
            "no encuentro ticker."
        )

    semantic_column = next(
        (
            column
            for column
            in [
                "semantic_prediction",
                "hybrid_prediction",
                "prediction",
            ]
            if column in frame.columns
        ),
        None,
    )

    if semantic_column is None:

        raise RuntimeError(
            f"{source_label}: "
            "no encuentro semantic_prediction."
        )

    result = pd.DataFrame(
        {
            "ticker":
                normalize_ticker(
                    frame[
                        "ticker"
                    ]
                ),

            "reference_date":
                parse_dates(
                    frame[
                        date_column
                    ]
                ),

            "k20_semantic_prediction":
                pd.to_numeric(
                    frame[
                        semantic_column
                    ],
                    errors="coerce",
                ),
        }
    )

    if "selected_confidence" in frame.columns:

        result[
            "k20_confidence"
        ] = (
            frame[
                "selected_confidence"
            ]
            .astype("string")
            .str.strip()
            .str.lower()
        )

    else:

        result[
            "k20_confidence"
        ] = pd.Series(
            pd.NA,
            index=result.index,
            dtype="string",
        )

    result = result.dropna(
        subset=[
            "ticker",
            "reference_date",
            "k20_semantic_prediction",
        ]
    ).copy()

    invalid = (
        ~result[
            "k20_semantic_prediction"
        ].isin(
            [
                0,
                1,
            ]
        )
    )

    if invalid.any():

        raise RuntimeError(
            f"{source_label}: "
            "predicciones semánticas "
            "no binarias."
        )

    return result


@st.cache_data(
    show_spinner=False
)
def load_k20_history() -> pd.DataFrame:

    missing = [
        path
        for path
        in [
            K20_PRE2026_FILE,
            K20_2026_FILE,
        ]
        if not path.exists()
    ]

    if missing:

        raise FileNotFoundError(
            "Faltan artefactos K20:\n"
            + "\n".join(
                str(path)
                for path
                in missing
            )
        )

    pre = pd.read_csv(
        K20_PRE2026_FILE,
        low_memory=False,
    )

    y2026 = pd.read_csv(
        K20_2026_FILE,
        low_memory=False,
    )

    pre = normalize_k20_frame(
        pre,
        "K20 pre-2026",
    )

    y2026 = normalize_k20_frame(
        y2026,
        "K20 2026",
    )

    combined = pd.concat(
        [
            pre,
            y2026,
        ],
        ignore_index=True,
    )

    combined = combined.loc[
        combined[
            "reference_date"
        ].between(
            FIRST_RESEARCH_PREDICTION,
            SCIENTIFIC_CUTOFF,
        )
    ].copy()

    duplicates = combined.duplicated(
        [
            "ticker",
            "reference_date",
        ],
        keep=False,
    )

    if duplicates.any():

        audit = (
            combined.loc[
                duplicates
            ]
            .groupby(
                [
                    "ticker",
                    "reference_date",
                ]
            )[
                "k20_semantic_prediction"
            ]
            .nunique()
        )

        if (
            audit
            > 1
        ).any():

            raise RuntimeError(
                "K20 contiene predicciones "
                "contradictorias en una misma "
                "empresa-fecha."
            )

        combined = (
            combined
            .drop_duplicates(
                [
                    "ticker",
                    "reference_date",
                ],
                keep="last",
            )
        )

    return (
        combined
        .sort_values(
            [
                "ticker",
                "reference_date",
            ]
        )
        .reset_index(
            drop=True
        )
    )


@st.cache_data(
    show_spinner=False
)
def load_k20_transition_bridge() -> pd.DataFrame:

    if not K20_BRIDGE_FILE.exists():

        raise FileNotFoundError(
            "Falta el bridge K20 de continuidad:\n"
            f"{K20_BRIDGE_FILE}"
        )

    frame = pd.read_csv(
        K20_BRIDGE_FILE,
        low_memory=False,
    )

    required = {
        "ticker",
        "reference_date",
        "baseline_prediction",
        "k20_overlay_prediction",
        "actual_direction",
        "future_information_used",
        "history_role",
    }

    missing = (
        required
        - set(frame.columns)
    )

    if missing:

        raise RuntimeError(
            "Bridge K20: faltan columnas "
            f"{sorted(missing)}"
        )

    frame[
        "ticker"
    ] = normalize_ticker(
        frame[
            "ticker"
        ]
    )

    frame[
        "reference_date"
    ] = parse_dates(
        frame[
            "reference_date"
        ]
    )

    frame[
        "baseline_prediction"
    ] = pd.to_numeric(
        frame[
            "baseline_prediction"
        ],
        errors="raise",
    )

    frame[
        "k20_overlay_prediction"
    ] = pd.to_numeric(
        frame[
            "k20_overlay_prediction"
        ],
        errors="raise",
    )

    frame[
        "actual_direction"
    ] = pd.to_numeric(
        frame[
            "actual_direction"
        ],
        errors="coerce",
    )

    # -------------------------------------------------------------
    # Confidence del bridge:
    # se utiliza únicamente si el artefacto la conserva.
    # Nunca se reconstruye ni se inventa.
    # -------------------------------------------------------------

    confidence_column = next(
        (
            column
            for column in [
                "selected_confidence",
                "k20_confidence",
                "confidence",
            ]
            if column in frame.columns
        ),
        None,
    )

    if confidence_column is not None:

        frame[
            "k20_confidence"
        ] = (
            frame[
                confidence_column
            ]
            .astype("string")
            .str.strip()
            .str.lower()
        )

    else:

        frame[
            "k20_confidence"
        ] = pd.Series(
            pd.NA,
            index=frame.index,
            dtype="string",
        )

    # -------------------------------------------------------------
    # SEÑAL SEMÁNTICA REAL DEL BRIDGE ENRIQUECIDO
    #
    # El bridge ya conserva:
    # - k20_semantic_prediction
    # - semantic_used
    # - selected_confidence / k20_confidence
    #
    # Esto permite diferenciar:
    #   señal que CONFIRMA baseline
    #   señal que CAMBIA baseline
    #   ausencia real de señal / fallback
    # -------------------------------------------------------------

    bridge_semantic_required = {
        "k20_semantic_prediction",
        "semantic_used",
    }

    bridge_semantic_missing = (
        bridge_semantic_required
        - set(
            frame.columns
        )
    )

    if bridge_semantic_missing:

        raise RuntimeError(
            "Bridge K20 enriquecido incompleto. "
            "Faltan columnas: "
            f"{sorted(bridge_semantic_missing)}. "
            "Debe utilizarse el bridge generado por "
            "backfill_k20_bridge_evidence_t1.py."
        )


    frame[
        "k20_semantic_prediction"
    ] = pd.to_numeric(
        frame[
            "k20_semantic_prediction"
        ],
        errors="coerce",
    )


    semantic_raw = frame[
        "semantic_used"
    ]


    if pd.api.types.is_bool_dtype(
        semantic_raw
    ):

        semantic_used = (
            semantic_raw
            .fillna(False)
            .astype(bool)
        )

    else:

        semantic_text = (
            semantic_raw
            .astype("string")
            .fillna("")
            .str.strip()
            .str.lower()
        )

        allowed_true = {
            "true",
            "1",
            "yes",
            "si",
            "sí",
        }

        allowed_false = {
            "false",
            "0",
            "no",
            "",
            "nan",
            "none",
        }

        invalid_semantic_flag = (
            set(
                semantic_text.unique()
            )
            - allowed_true
            - allowed_false
        )

        if invalid_semantic_flag:

            raise RuntimeError(
                "Bridge K20 contiene valores "
                "inesperados en semantic_used: "
                f"{sorted(invalid_semantic_flag)}"
            )

        semantic_used = (
            semantic_text.isin(
                allowed_true
            )
        )


    actual_semantic_signal = (
        frame[
            "k20_semantic_prediction"
        ]
        .isin(
            [
                0,
                1,
            ]
        )
    )


    if not actual_semantic_signal.equals(
        semantic_used
    ):

        mismatch = frame.loc[
            actual_semantic_signal
            != semantic_used,
            [
                "ticker",
                "reference_date",
                "k20_semantic_prediction",
                "semantic_used",
            ],
        ].head(30)

        raise RuntimeError(
            "Bridge K20: semantic_used no coincide "
            "con k20_semantic_prediction.\n"
            + mismatch.to_string(
                index=False
            )
        )


    frame[
        "semantic_used"
    ] = semantic_used


    # Toda señal K20 debe conservar confidence.
    if frame.loc[
        semantic_used,
        "k20_confidence",
    ].isna().any():

        sample = frame.loc[
            semantic_used
            &
            frame[
                "k20_confidence"
            ].isna(),
            [
                "ticker",
                "reference_date",
                "k20_semantic_prediction",
            ],
        ].head(30)

        raise RuntimeError(
            "Bridge K20 enriquecido contiene "
            "señales semánticas sin confidence.\n"
            + sample.to_string(
                index=False
            )
        )


    # El overlay congelado debe seguir siendo:
    # semantic_prediction cuando existe señal;
    # baseline cuando no existe.
    reconstructed_overlay = (
        frame[
            "k20_semantic_prediction"
        ]
        .where(
            semantic_used,
            frame[
                "baseline_prediction"
            ],
        )
    )


    frozen_mismatch = (
        pd.to_numeric(
            reconstructed_overlay,
            errors="raise",
        ).astype(int)
        !=
        pd.to_numeric(
            frame[
                "k20_overlay_prediction"
            ],
            errors="raise",
        ).astype(int)
    )


    if frozen_mismatch.any():

        sample = frame.loc[
            frozen_mismatch,
            [
                "ticker",
                "reference_date",
                "baseline_prediction",
                "k20_semantic_prediction",
                "k20_overlay_prediction",
            ],
        ].head(30)

        raise RuntimeError(
            "Bridge K20 enriquecido no reproduce "
            "la predicción congelada.\n"
            + sample.to_string(
                index=False
            )
        )


    # -------------------------------------------------------------
    # Validación robusta del flag de leakage.
    # Pandas puede leerlo como bool o como string.
    # -------------------------------------------------------------

    future_raw = frame[
        "future_information_used"
    ]

    if pd.api.types.is_bool_dtype(
        future_raw
    ):

        future_used = (
            future_raw
            .fillna(False)
            .astype(bool)
        )

    else:

        future_used = (
            future_raw
            .astype("string")
            .fillna("")
            .str.strip()
            .str.lower()
            .isin(
                [
                    "true",
                    "1",
                    "yes",
                    "si",
                    "sí",
                ]
            )
        )

    if future_used.any():

        raise RuntimeError(
            "El bridge declara uso "
            "de información futura."
        )

    if frame.duplicated(
        [
            "ticker",
            "reference_date",
        ]
    ).any():

        raise RuntimeError(
            "Bridge K20 contiene "
            "duplicados ticker-fecha."
        )

    if not frame[
        "reference_date"
    ].between(
        BRIDGE_START,
        BRIDGE_END,
    ).all():

        raise RuntimeError(
            "Bridge K20 contiene fechas "
            "fuera de 10-jul-2026 -> 07-ago-2026."
        )

    expected_sessions = (
        frame[
            "reference_date"
        ].nunique()
    )

    expected_rows = (
        expected_sessions
        * len(TICKERS)
    )

    if len(frame) != expected_rows:

        raise RuntimeError(
            "Cobertura incompleta del bridge: "
            f"filas={len(frame):,}, "
            f"esperadas={expected_rows:,}."
        )

    coverage = (
        frame.groupby(
            "reference_date"
        )[
            "ticker"
        ]
        .nunique()
    )

    if not (
        coverage == 10
    ).all():

        raise RuntimeError(
            "No existen los 10 tickers "
            "en todas las fechas del bridge."
        )

    return (
        frame
        .sort_values(
            [
                "ticker",
                "reference_date",
            ]
        )
        .reset_index(
            drop=True
        )
    )


@st.cache_data(
    show_spinner=False
)
def load_comparison_history() -> pd.DataFrame:

    baseline = load_baseline_history()

    outcomes = load_financial_outcomes()

    k20 = load_k20_history()

    bridge = load_k20_transition_bridge()

    operational = load_signals()


    # =================================================================
    # BASE = TODAS LAS PREDICCIONES DEL BASELINE
    # =================================================================

    history = baseline.merge(
        outcomes,
        on=[
            "ticker",
            "reference_date",
        ],
        how="left",
        validate="one_to_one",
    )

    history[
        "hybrid_prediction"
    ] = np.nan

    history[
        "hybrid_configuration"
    ] = pd.NA

    history[
        "history_phase"
    ] = "Sin clasificación"

    history[
        "historical_confidence"
    ] = pd.Series(
        pd.NA,
        index=history.index,
        dtype="string",
    )


    # =================================================================
    # 1. K20 CIENTÍFICO
    #    06-ago-2021 -> 09-jul-2026
    # =================================================================

    history = history.merge(
        k20[
            [
                "ticker",
                "reference_date",
                "k20_semantic_prediction",
                "k20_confidence",
            ]
        ],
        on=[
            "ticker",
            "reference_date",
        ],
        how="left",
        validate="one_to_one",
    )

    research_mask = (
        history[
            "reference_date"
        ].between(
            FIRST_RESEARCH_PREDICTION,
            SCIENTIFIC_CUTOFF,
        )
    )

    # La configuración K20 completa utiliza baseline como fallback
    # cuando no existe señal semántica.
    history.loc[
        research_mask,
        "hybrid_prediction",
    ] = (
        history.loc[
            research_mask,
            "k20_semantic_prediction",
        ]
        .where(
            history.loc[
                research_mask,
                "k20_semantic_prediction",
            ].notna(),
            history.loc[
                research_mask,
                "baseline_prediction",
            ],
        )
    )

    history.loc[
        research_mask,
        "hybrid_configuration",
    ] = "K20_A70"

    history.loc[
        research_mask,
        "history_phase",
    ] = "Investigación histórica"

    history.loc[
        research_mask,
        "historical_confidence",
    ] = history.loc[
        research_mask,
        "k20_confidence",
    ]


    # =================================================================
    # 2. CONTINUIDAD K20 AS-OF
    #    10-jul-2026 -> 07-ago-2026
    # =================================================================

    bridge_overlay = (
        bridge[
            [
                "ticker",
                "reference_date",
                "k20_overlay_prediction",
                "k20_semantic_prediction",
                "semantic_used",
                "k20_confidence",
            ]
        ]
        .rename(
            columns={
                "k20_overlay_prediction":
                    "_bridge_prediction",

                "k20_semantic_prediction":
                    "_bridge_semantic_prediction",

                "semantic_used":
                    "_bridge_semantic_used",

                "k20_confidence":
                    "_bridge_confidence",
            }
        )
    )

    history = history.merge(
        bridge_overlay,
        on=[
            "ticker",
            "reference_date",
        ],
        how="left",
        validate="one_to_one",
    )

    bridge_mask = (
        history[
            "reference_date"
        ].between(
            BRIDGE_START,
            BRIDGE_END,
        )
    )

    missing_bridge = (
        bridge_mask
        & history[
            "_bridge_prediction"
        ].isna()
    )

    if missing_bridge.any():

        sample = (
            history.loc[
                missing_bridge,
                [
                    "ticker",
                    "reference_date",
                ]
            ]
            .head(20)
            .to_string(
                index=False
            )
        )

        raise RuntimeError(
            "Faltan predicciones del bridge K20.\n"
            f"{sample}"
        )

    history.loc[
        bridge_mask,
        "hybrid_prediction",
    ] = history.loc[
        bridge_mask,
        "_bridge_prediction",
    ]

    history.loc[
        bridge_mask,
        "hybrid_configuration",
    ] = "K20_A70"

    history.loc[
        bridge_mask,
        "history_phase",
    ] = "Continuidad K20"

    # Señal semántica K20 REAL del bridge.
    #
    # IMPORTANTE:
    # puede coincidir con baseline y aun así existir
    # una señal semántica. No inferimos la existencia
    # de señal a partir de si cambió la decisión final.
    history.loc[
        bridge_mask,
        "k20_semantic_prediction",
    ] = history.loc[
        bridge_mask,
        "_bridge_semantic_prediction",
    ]

    history.loc[
        bridge_mask,
        "historical_confidence",
    ] = history.loc[
        bridge_mask,
        "_bridge_confidence",
    ]


    # =================================================================
    # 3. CHAMPION OPERACIONAL
    #    desde 10-ago-2026
    # =================================================================

    operational = operational.loc[
        operational[
            "reference_date"
        ].ge(
            OPERATIONAL_START
        )
    ].copy()

    if not operational.empty:

        require_columns(
            operational,
            [
                "ticker",
                "reference_date",
                "final_predicted_direction",
                "config_id",
            ],
            "predicciones operacionales",
        )

        if (
            "selected_confidence"
            not in operational.columns
        ):

            operational[
                "selected_confidence"
            ] = pd.NA

        op = (
            operational[
                [
                    "ticker",
                    "reference_date",
                    "final_predicted_direction",
                    "config_id",
                    "selected_confidence",
                ]
            ]
            .rename(
                columns={
                    "final_predicted_direction":
                        "_operational_prediction",

                    "config_id":
                        "_operational_configuration",

                    "selected_confidence":
                        "_operational_confidence",
                }
            )
        )

        if op.duplicated(
            [
                "ticker",
                "reference_date",
            ]
        ).any():

            raise RuntimeError(
                "Predicción operacional duplicada."
            )

        history = history.merge(
            op,
            on=[
                "ticker",
                "reference_date",
            ],
            how="left",
            validate="one_to_one",
        )

        # El baseline puede estar temporalmente por delante del
        # componente híbrido cuando todavía no existe una predicción
        # operacional completa para la jornada más reciente.
        #
        # Solo se considera tramo operacional cubierto hasta la última
        # fecha que realmente tiene una predicción operacional guardada.

        operational_end = (
            op["reference_date"]
            .max()
        )

        operational_mask = (
            history[
                "reference_date"
            ].ge(
                OPERATIONAL_START
            )
            & history[
                "reference_date"
            ].le(
                operational_end
            )
        )

        missing_operational = (
            operational_mask
            & history[
                "_operational_prediction"
            ].isna()
        )

        if missing_operational.any():

            sample = (
                history.loc[
                    missing_operational,
                    [
                        "ticker",
                        "reference_date",
                    ]
                ]
                .head(20)
                .to_string(
                    index=False
                )
            )

            raise RuntimeError(
                "Hay fechas dentro del periodo "
                "operacional cubierto sin predicción "
                "guardada.\n"
                f"{sample}"
            )

        history.loc[
            operational_mask,
            "hybrid_prediction",
        ] = history.loc[
            operational_mask,
            "_operational_prediction",
        ]

        history.loc[
            operational_mask,
            "hybrid_configuration",
        ] = history.loc[
            operational_mask,
            "_operational_configuration",
        ]

        history.loc[
            operational_mask,
            "history_phase",
        ] = "Seguimiento operacional"

        history.loc[
            operational_mask,
            "historical_confidence",
        ] = history.loc[
            operational_mask,
            "_operational_confidence",
        ]


    # =================================================================
    # GUARDRAIL DE CONTINUIDAD
    # =================================================================

    expected_mask = (
        history[
            "reference_date"
        ].ge(
            FIRST_RESEARCH_PREDICTION
        )
    )

    # --------------------------------------------------------------
    # Limitar comparación a la última fecha operacional completa.
    # El baseline financiero puede estar temporalmente por delante
    # del híbrido mientras no exista cobertura semántica válida.
    # Las fechas posteriores no son gaps del modelo híbrido.
    # --------------------------------------------------------------
    if "operational_end" in locals():
        history = (
            history.loc[
                history["reference_date"].le(
                    operational_end
                )
            ]
            .copy()
        )

    gaps = history.loc[
        expected_mask
        & history[
            "hybrid_prediction"
        ].isna()
    ].copy()

    if not gaps.empty:

        sample = (
            gaps[
                [
                    "ticker",
                    "reference_date",
                ]
            ]
            .head(30)
            .to_string(
                index=False
            )
        )

        raise RuntimeError(
            "Se detectaron gaps en la serie "
            "'Modelo con noticias'.\n"
            f"Gaps={len(gaps):,}\n"
            f"{sample}"
        )


    # =================================================================
    # TIPOS
    # =================================================================

    history[
        "baseline_prediction"
    ] = pd.to_numeric(
        history[
            "baseline_prediction"
        ],
        errors="coerce",
    )

    history[
        "hybrid_prediction"
    ] = pd.to_numeric(
        history[
            "hybrid_prediction"
        ],
        errors="coerce",
    )

    history[
        "actual_direction"
    ] = pd.to_numeric(
        history[
            "actual_direction"
        ],
        errors="coerce",
    )

    for column in [
        "baseline_prediction",
        "hybrid_prediction",
        "actual_direction",
    ]:

        values = set(
            history[
                column
            ]
            .dropna()
            .astype(int)
            .unique()
        )

        if not values.issubset(
            {
                0,
                1,
            }
        ):

            raise RuntimeError(
                f"{column} contiene "
                f"valores no binarios: {values}"
            )


    # =================================================================
    # CONFIDENCE
    # =================================================================

    normalized_confidence = (
        history[
            "historical_confidence"
        ]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    valid_confidence = {
        "high",
        "medium",
        "low",
        "very_low",
    }

    invalid_confidence = (
        normalized_confidence.notna()
        &
        ~normalized_confidence.isin(
            valid_confidence
        )
    )

    if invalid_confidence.any():

        bad_values = sorted(
            normalized_confidence.loc[
                invalid_confidence
            ]
            .dropna()
            .unique()
            .tolist()
        )

        raise RuntimeError(
            "Confidence histórica contiene "
            f"valores inesperados: {bad_values}"
        )

    history[
        "historical_confidence"
    ] = normalized_confidence


    # =================================================================
    # LIMPIEZA
    # =================================================================

    history.drop(
        columns=[
            column
            for column
            in [
                "_bridge_prediction",
                "_bridge_semantic_prediction",
                "_bridge_semantic_used",
                "_bridge_confidence",
                "_operational_prediction",
                "_operational_configuration",
                "_operational_confidence",
            ]
            if column
            in history.columns
        ],
        inplace=True,
    )

    if history.duplicated(
        [
            "ticker",
            "reference_date",
        ]
    ).any():

        raise RuntimeError(
            "Histórico unificado contiene "
            "duplicados ticker-fecha."
        )

    return (
        history
        .sort_values(
            [
                "ticker",
                "reference_date",
            ]
        )
        .reset_index(
            drop=True
        )
    )


def file_max_date(
    path: Path,
    date_column: str,
):

    if not path.exists():
        return pd.NaT

    try:

        frame = pd.read_csv(
            path,
            usecols=[
                date_column
            ],
        )

        return parse_dates(
            frame[
                date_column
            ]
        ).max()

    except Exception:

        return pd.NaT


def data_status(
    signals: pd.DataFrame,
) -> dict:

    prediction_date = (
        signals[
            "reference_date"
        ].max()
        if not signals.empty
        else pd.NaT
    )

    market_date = file_max_date(
        FINANCIAL_FILE,
        "date",
    )

    baseline_date = file_max_date(
        BASELINE_FILE,
        "reference_date",
    )

    semantic_manifest = load_json(
        SEMANTIC_MANIFEST_FILE
    )

    semantic_date = pd.to_datetime(
        semantic_manifest.get(
            "operational_extension_end"
        ),
        errors="coerce",
    )

    dates = [
        market_date,
        baseline_date,
        semantic_date,
        prediction_date,
    ]

    valid_dates = [
        pd.Timestamp(
            value
        ).normalize()
        for value
        in dates
        if pd.notna(
            value
        )
    ]

    aligned = bool(
        valid_dates
        and len(
            set(
                valid_dates
            )
        )
        == 1
    )

    return {
        "market":
            market_date,

        "baseline":
            baseline_date,

        "semantic":
            semantic_date,

        "prediction":
            prediction_date,

        "aligned":
            aligned,
    }


def _runtime_status_path():

    return (
        PROJECT_ROOT
        / "manifests/runtime"
        / "runtime_status_t1.json"
    )


def _runtime_process_alive(
    pid,
) -> bool:

    import subprocess

    try:

        pid = int(
            pid
        )

    except Exception:

        return False

    if pid <= 0:

        return False

    try:

        result = subprocess.run(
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


def get_runtime_status() -> dict:

    import json

    path = (
        _runtime_status_path()
    )

    if not path.exists():

        return {
            "status":
                "IDLE",

            "effective_status":
                "IDLE",

            "pid":
                None,

            "pid_alive":
                False,
        }

    try:

        payload = json.loads(
            path.read_text(
                encoding="utf-8"
            )
        )

    except Exception as exc:

        return {
            "status":
                "CORRUPT",

            "effective_status":
                "CORRUPT",

            "pid":
                None,

            "pid_alive":
                False,

            "last_error":
                str(
                    exc
                ),
        }

    if not isinstance(
        payload,
        dict,
    ):

        return {
            "status":
                "CORRUPT",

            "effective_status":
                "CORRUPT",

            "pid":
                None,

            "pid_alive":
                False,
        }

    raw_status = str(
        payload.get(
            "status",
            "UNKNOWN",
        )
    ).upper()

    pid_alive = bool(
        _runtime_process_alive(
            payload.get(
                "pid"
            )
        )
        if raw_status
        == "RUNNING"
        else False
    )

    if (
        raw_status
        == "RUNNING"
        and not pid_alive
    ):

        effective_status = (
            "INTERRUPTED"
        )

    else:

        effective_status = (
            raw_status
        )

    payload[
        "effective_status"
    ] = effective_status

    payload[
        "pid_alive"
    ] = pid_alive

    return payload


def run_refresh_pipeline(
    progress_callback=None,
    status_callback=None,
) -> dict:

    import queue
    import re
    import threading
    import time

    if not T1_REFRESH_PIPELINE.exists():

        return {
            "ok":
                False,

            "missing":
                True,

            "stdout":
                "",

            "stderr":
                (
                    "El orquestador diario T+1 "
                    "todavía no está conectado."
                ),

            "total_seconds":
                0.0,

            "activity_timings":
                {},

            "processed_dates":
                [],
        }


    # =====================================================================
    # CONFIGURACIÓN DE ETAPAS
    # =====================================================================

    progress_events = [
        (
            "PIPELINE DIARIO OPERACIONAL T+1",
            5,
            "preparation",
            "Preparación",
            "Iniciando comprobación operacional...",
        ),
        (
            '1. ACTUALIZACIÓN FINANCIERA · YAHOO FINANCE',
            15,
            "financial",
            "Datos financieros",
            "Comprobando datos de mercado...",
        ),
        (
            '2. ACTUALIZACIÓN DE NOTICIAS · GDELT',
            30,
            "gdelt",
            "Noticias GDELT",
            "Comprobando noticias y eventos...",
        ),
        (
            '3. NOTICIAS COMPLEMENTARIAS · NEWSAPI',
            40,
            "newsapi",
            "Fuentes complementarias",
            "Comprobando fuentes complementarias...",
        ),
        (
            "4. ACTUALIZACIÓN BASELINE",
            50,
            "baseline",
            "Baseline financiero",
            "Validando el modelo financiero...",
        ),
        (
            '5A. PROMOCIÓN SEMÁNTICA',
            52,
            "semantic",
            "Procesamiento semántico",
            "Procesando información semántica...",
        ),
        (
            '5B. CHAMPION',
            60,
            "champion",
            "Champion–Challenger",
            "Evaluando señales disponibles...",
        ),
        (
            '5C. PREDICCIÓN HÍBRIDA',
            70,
            "hybrid",
            "Predicción híbrida",
            "Generando predicción híbrida...",
        ),
        (
            "7. CHAMPION",
            87,
            "champion_final",
            "Champion–Challenger final",
            "Comprobando Champion–Challenger...",
        ),
        (
            '6A. VALIDACIÓN BASELINE',
            90,
            "validation_baseline",
            "Validación baseline",
            "Validando resultados financieros...",
        ),
        (
            '6B. VALIDACIÓN SEMÁNTICA',
            93,
            "validation_semantic",
            "Validación semántica",
            "Validando información semántica...",
        ),
        (
            '6C. VALIDACIÓN HYBRID',
            95,
            "validation_hybrid",
            "Validación híbrida",
            "Validando predicciones...",
        ),
        (
            "AUDITORÍA FINAL",
            98,
            "audit",
            "Auditoría final",
            "Realizando auditoría final...",
        ),
    ]


    # =====================================================================
    # ESTADO DE EJECUCIÓN
    # =====================================================================

    total_started = time.monotonic()

    last_progress = 0
    last_message = "Preparando la actualización..."

    current_activity_key = "preparation"
    current_activity_label = "Preparación"
    current_activity_started = total_started

    activity_totals = {}

    current_date = None
    current_date_index = None

    pending_dates = []
    observed_dates = []

    last_status_emit = 0.0


    # =====================================================================
    # HELPERS DE TIEMPO
    # =====================================================================

    def snapshot_activity_timings(
        now=None,
    ) -> dict:

        if now is None:
            now = time.monotonic()

        snapshot = dict(
            activity_totals
        )

        if (
            current_activity_label
            and
            current_activity_started
            is not None
        ):

            elapsed = max(
                0.0,
                now
                - current_activity_started,
            )

            snapshot[
                current_activity_label
            ] = (
                snapshot.get(
                    current_activity_label,
                    0.0,
                )
                + elapsed
            )

        return snapshot


    def close_current_activity(
        now=None,
    ) -> None:

        nonlocal current_activity_started

        if now is None:
            now = time.monotonic()

        if (
            current_activity_label
            and
            current_activity_started
            is not None
        ):

            elapsed = max(
                0.0,
                now
                - current_activity_started,
            )

            activity_totals[
                current_activity_label
            ] = (
                activity_totals.get(
                    current_activity_label,
                    0.0,
                )
                + elapsed
            )

        current_activity_started = None


    # =====================================================================
    # JORNADAS PENDIENTES
    #
    # Se calculan al iniciar el primer ciclo cronológico.
    # Baseline ya está actualizado en ese momento.
    # =====================================================================

    def ensure_pending_dates() -> None:

        nonlocal pending_dates

        if pending_dates:
            return

        baseline_file = (
            PROJECT_ROOT
            / "data"
            / "current"
            / "t1_operational"
            / "state"
            / "baseline_predictions_operational_t1.csv"
        )

        hybrid_file = (
            PROJECT_ROOT
            / "data"
            / "current"
            / "t1_operational"
            / "state"
            / "hybrid_predictions_operational_t1.csv"
        )

        try:

            if not baseline_file.exists():
                return

            baseline_dates = pd.read_csv(
                baseline_file,
                usecols=[
                    "reference_date",
                ],
            )

            baseline_dates[
                "reference_date"
            ] = pd.to_datetime(
                baseline_dates[
                    "reference_date"
                ],
                errors="coerce",
            ).dt.normalize()

            baseline_dates = (
                baseline_dates[
                    "reference_date"
                ]
                .dropna()
                .drop_duplicates()
                .sort_values()
            )

            if hybrid_file.exists():

                hybrid_dates = pd.read_csv(
                    hybrid_file,
                    usecols=[
                        "reference_date",
                    ],
                )

                hybrid_dates[
                    "reference_date"
                ] = pd.to_datetime(
                    hybrid_dates[
                        "reference_date"
                    ],
                    errors="coerce",
                ).dt.normalize()

                hybrid_end = (
                    hybrid_dates[
                        "reference_date"
                    ]
                    .dropna()
                    .max()
                )

            else:

                hybrid_end = pd.NaT


            if pd.isna(
                hybrid_end
            ):

                candidate_dates = (
                    baseline_dates
                )

            else:

                candidate_dates = (
                    baseline_dates.loc[
                        baseline_dates.gt(
                            hybrid_end
                        )
                    ]
                )


            pending_dates = [
                pd.Timestamp(
                    value
                ).strftime(
                    "%Y-%m-%d"
                )
                for value
                in candidate_dates
            ]

        except Exception:

            # La detección de jornada es únicamente
            # informativa para la UI.
            # Nunca debe bloquear el pipeline.
            pending_dates = []


    # =====================================================================
    # PROGRESO
    # =====================================================================

    def cycle_percentage(
        activity_key: str,
        fallback: int,
    ) -> int:

        if (
            current_date_index is None
            or
            not pending_dates
        ):

            return fallback

        total_dates = len(
            pending_dates
        )

        stage_fraction = {
            "semantic":
                0.15,

            "champion":
                0.50,

            "hybrid":
                0.85,
        }.get(
            activity_key
        )

        if stage_fraction is None:

            return fallback

        overall_fraction = (
            (
                current_date_index
                - 1
                + stage_fraction
            )
            / total_dates
        )

        calculated = (
            50
            + int(
                35
                * overall_fraction
            )
        )

        return min(
            85,
            max(
                50,
                calculated,
            ),
        )


    def emit_progress(
        value: int,
        message: str,
    ) -> None:

        nonlocal last_progress
        nonlocal last_message

        value = max(
            last_progress,
            int(value),
        )

        last_progress = value
        last_message = message

        if callable(
            progress_callback
        ):

            progress_callback(
                value,
                message,
            )


    def emit_status(
        force=False,
    ) -> None:

        nonlocal last_status_emit

        if not callable(
            status_callback
        ):
            return

        now = time.monotonic()

        if (
            not force
            and
            now
            - last_status_emit
            < 0.5
        ):

            return

        last_status_emit = now

        activity_elapsed = 0.0

        if (
            current_activity_started
            is not None
        ):

            activity_elapsed = max(
                0.0,
                now
                - current_activity_started,
            )

        status_callback(
            {
                "percentage":
                    last_progress,

                "message":
                    last_message,

                "activity_key":
                    current_activity_key,

                "activity":
                    current_activity_label,

                "activity_elapsed":
                    activity_elapsed,

                "total_elapsed":
                    max(
                        0.0,
                        now
                        - total_started,
                    ),

                "activity_timings":
                    snapshot_activity_timings(
                        now
                    ),

                "current_date":
                    current_date,

                "current_index":
                    current_date_index,

                "total_dates":
                    (
                        len(
                            pending_dates
                        )
                        if pending_dates
                        else None
                    ),
            }
        )


    def set_activity(
        key: str,
        label: str,
        percentage: int,
        message: str,
    ) -> None:

        nonlocal current_activity_key
        nonlocal current_activity_label
        nonlocal current_activity_started

        now = time.monotonic()

        if key != current_activity_key:

            close_current_activity(
                now
            )

            current_activity_key = key
            current_activity_label = label
            current_activity_started = now

        percentage = cycle_percentage(
            key,
            percentage,
        )

        emit_progress(
            percentage,
            message,
        )

        emit_status(
            force=True
        )


    # =====================================================================
    # DETECCIÓN DE FECHA
    # =====================================================================

    date_patterns = [
        re.compile(
            r"Target incremental:\s*"
            r"(\d{4}-\d{2}-\d{2})"
        ),
        re.compile(
            r"CICLO CRONOLÓGICO:\s*"
            r"cerrar predicción\s+"
            r"(\d{4}-\d{2}-\d{2})"
        ),
        re.compile(
            r"Siguiente gap:\s*"
            r"(\d{4}-\d{2}-\d{2})"
        ),
        re.compile(
            r"Fecha operacional derivada:\s*"
            r"(\d{4}-\d{2}-\d{2})"
        ),
    ]


    def inspect_output_line(
        line: str,
    ) -> None:

        nonlocal current_date
        nonlocal current_date_index

        for pattern in date_patterns:

            match = pattern.search(
                line
            )

            if not match:
                continue

            date_value = (
                match.group(1)
            )

            current_date = (
                date_value
            )

            if (
                date_value
                not in observed_dates
            ):

                observed_dates.append(
                    date_value
                )

            ensure_pending_dates()

            if (
                pending_dates
                and
                date_value
                in pending_dates
            ):

                current_date_index = (
                    pending_dates.index(
                        date_value
                    )
                    + 1
                )

            emit_progress(
                cycle_percentage(
                    current_activity_key,
                    last_progress,
                ),
                last_message,
            )

            emit_status(
                force=True
            )

            break


        for (
            token,
            percentage,
            activity_key,
            activity_label,
            message,
        ) in progress_events:

            if token in line:

                set_activity(
                    activity_key,
                    activity_label,
                    percentage,
                    message,
                )

                break


    # =====================================================================
    # EJECUCIÓN
    # =====================================================================

    emit_progress(
        2,
        "Preparando la actualización...",
    )

    emit_status(
        force=True
    )

    process = subprocess.Popen(
        [
            sys.executable,
            str(
                T1_REFRESH_PIPELINE
            ),
        ],
        cwd=PROJECT_ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=1,
    )

    output_lines = []

    if process.stdout is None:

        raise RuntimeError(
            "No se pudo capturar la salida "
            "del pipeline operacional."
        )


    # ---------------------------------------------------------------------
    # Reader thread:
    # únicamente captura stdout.
    #
    # La UI sigue actualizándose desde el hilo principal.
    # ---------------------------------------------------------------------

    line_queue = queue.Queue()

    stream_finished = object()


    def stdout_reader() -> None:

        try:

            for output_line in process.stdout:

                line_queue.put(
                    output_line
                )

        finally:

            line_queue.put(
                stream_finished
            )


    reader_thread = threading.Thread(
        target=stdout_reader,
        daemon=True,
    )

    reader_thread.start()


    while True:

        try:

            item = line_queue.get(
                timeout=0.5
            )

        except queue.Empty:

            # Heartbeat:
            # permite que los cronómetros sigan
            # avanzando incluso cuando una etapa
            # no imprime nada durante unos segundos.
            emit_status()

            continue


        if item is stream_finished:

            break


        line = str(
            item
        )

        output_lines.append(
            line
        )

        inspect_output_line(
            line
        )

        emit_status()


    returncode = process.wait()

    close_current_activity()

    total_seconds = max(
        0.0,
        time.monotonic()
        - total_started,
    )

    stdout = "".join(
        output_lines
    )


    if returncode == 0:

        if (
            "RUN_STATUS: NO_UPDATE_NEEDED"
            in stdout
        ):

            final_message = (
                "Comprobación completada. "
                "Los datos ya estaban actualizados."
            )

        else:

            final_message = (
                "Actualización completada correctamente."
            )

        emit_progress(
            100,
            final_message,
        )

    else:

        emit_progress(
            max(
                last_progress,
                5,
            ),
            "La actualización se detuvo por un error.",
        )


    return {
        "ok":
            returncode == 0,

        "missing":
            False,

        "stdout":
            stdout,

        "stderr":
            "",

        "returncode":
            returncode,

        "total_seconds":
            total_seconds,

        "activity_timings":
            dict(
                activity_totals
            ),

        "processed_dates":
            list(
                observed_dates
            ),

        "pending_dates":
            list(
                pending_dates
            ),
    }
