#!/usr/bin/env python3
from __future__ import annotations

import gc
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path.cwd()

EMB_RUN = (
    ROOT
    / "artifacts/scientific/results"
    / "runs/run_20260727_203300"
)

SEM_RUN = (
    ROOT
    / "artifacts/scientific/results"
    / "runs/run_20260728_021603"
)

EXH = (
    ROOT
    / "artifacts/scientific/results"
    / "exhaustive_formula_search/exhaustive_20260728_053912"
)

EMBEDDINGS_FILE = (
    EMB_RUN
    / "02_embeddings"
    / "semantic_title_embeddings_t1.npy"
)

EPISODES_FILE = (
    SEM_RUN
    / "03_semantic_construction"
    / "semantic_episodes_t1.csv.gz"
)

ACTIVATIONS_FILE = (
    SEM_RUN
    / "03_semantic_construction"
    / "semantic_motif_activations_t1.csv.gz"
)

FINANCIAL_FILE = (
    ROOT
    / "data/scientific/inputs/baseline_aligned_financial_t1_v1"
    / "financial_features_baseline_contract_t1.csv"
)

BASELINE_FILE = (
    ROOT
    / "artifacts/scientific/baseline_walk_forward"
    / "baseline_walk_forward_t1_predictions.csv"
)

SIGNIFICANT_FILE = (
    EXH
    / "12_movement_first_news_inventory"
    / "02_significant_dates"
    / "significant_movement_dates_master_t1.csv.gz"
)

OUT = (
    EXH
    / "34_aligned_semantic_financial_sensitivity_2026/_source_replay"
)

EXPECTED_EMBEDDINGS_SHA256 = (
    "37dbb27425264067f30bd600810aa76a"
    "a6f6f13bbca02d73ca79af3f933b5a7a"
)

EXPECTED_BASELINE_SHA256 = (
    "09acaa1ca7c8023d17fc706856958165"
    "e69db8a542d49927a1c681d6675dd493"
)

FIRST_SELECTION_DATE = pd.Timestamp("2021-08-06")
FREEZE_DATE = pd.Timestamp("2025-12-31")
EVALUATION_START = pd.Timestamp("2026-01-01")

# --------------------------------------------
# La búsqueda NO filtra por confidence.
#
# k = número de antecedentes comparables
# alpha = peso semántico.
# 1-alpha = peso del contexto financiero.
# --------------------------------------------

K_VALUES = [1, 3, 5, 10, 20]
ALPHA_VALUES = [0.50, 0.70, 0.85]

SEMANTIC_POOL = 200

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

CONFIDENCE_RANK = {
    "very_low": 1,
    "low": 2,
    "medium": 3,
    "high": 4,
}


def utc_now():
    return datetime.now(
        timezone.utc
    ).isoformat()


def sha256_file(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def confidence_class(
    effective_support,
    consistency,
):
    if (
        effective_support >= 6
        and consistency >= 0.80
    ):
        return "high"

    if (
        effective_support >= 4
        and consistency >= 0.50
    ):
        return "medium"

    if effective_support >= 2:
        return "low"

    return "very_low"


def balanced_accuracy(
    y_true,
    y_pred,
):
    y_true = np.asarray(
        y_true,
        dtype=int,
    )

    y_pred = np.asarray(
        y_pred,
        dtype=int,
    )

    pos = y_true == 1
    neg = y_true == 0

    if (
        pos.sum() == 0
        or neg.sum() == 0
    ):
        return np.nan

    recall_up = (
        y_pred[pos] == 1
    ).mean()

    recall_down = (
        y_pred[neg] == 0
    ).mean()

    return float(
        (recall_up + recall_down)
        / 2
    )


def accuracy(
    y_true,
    y_pred,
):
    return float(
        (
            np.asarray(y_true)
            == np.asarray(y_pred)
        ).mean()
    )


def normalize_bool(series):
    return (
        series
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(
            [
                "true",
                "1",
                "yes",
                "y",
            ]
        )
    )


def config_id(k, alpha):
    return (
        f"K{k:02d}_A"
        f"{int(round(alpha * 100)):02d}"
    )


def aggregate_daily(frame):
    if frame.empty:
        return pd.DataFrame()

    records = []

    for (
        ticker,
        date,
    ), group in frame.groupby(
        [
            "ticker",
            "date",
        ],
        sort=True,
    ):

        weights = (
            pd.to_numeric(
                group[
                    "episode_evidence_strength"
                ],
                errors="coerce",
            )
            .fillna(0)
            .to_numpy(
                dtype=float
            )
        )

        weights = np.maximum(
            weights,
            1e-8,
        )

        scores = group[
            "episode_direction_score"
        ].to_numpy(
            dtype=float
        )

        daily_score = float(
            np.average(
                scores,
                weights=weights,
            )
        )

        if daily_score > 1e-12:
            pred = 1
            has_direction = True

        elif daily_score < -1e-12:
            pred = 0
            has_direction = True

        else:
            pred = np.nan
            has_direction = False

        max_rank = int(
            group[
                "confidence_rank"
            ].max()
        )

        selected_confidence = (
            group.loc[
                group[
                    "confidence_rank"
                ].eq(
                    max_rank
                ),
                "confidence",
            ]
            .iloc[0]
        )

        records.append(
            {
                "ticker":
                    ticker,

                "date":
                    date,

                "semantic_prediction":
                    pred,

                "has_direction":
                    has_direction,

                "semantic_score":
                    daily_score,

                "selected_confidence":
                    selected_confidence,

                "episode_count":
                    int(
                        group[
                            "episode_id"
                        ].nunique()
                    ),

                "maximum_effective_support":
                    float(
                        group[
                            "effective_support"
                        ].max()
                    ),

                "maximum_consistency":
                    float(
                        group[
                            "weighted_consistency"
                        ].max()
                    ),

                "mean_semantic_similarity":
                    float(
                        group[
                            "mean_semantic_similarity"
                        ].mean()
                    ),

                "mean_financial_similarity":
                    float(
                        group[
                            "mean_financial_similarity"
                        ].mean()
                    ),

                "mean_combined_similarity":
                    float(
                        group[
                            "mean_combined_similarity"
                        ].mean()
                    ),

                "mean_significant_antecedent_share":
                    float(
                        group[
                            "significant_antecedent_share"
                        ].mean()
                    ),
            }
        )

    return pd.DataFrame(
        records
    )


# ================================================================
# 1. VALIDAR FUENTES
# ================================================================

for path in [
    EMBEDDINGS_FILE,
    EPISODES_FILE,
    ACTIVATIONS_FILE,
    FINANCIAL_FILE,
    BASELINE_FILE,
    SIGNIFICANT_FILE,
]:
    if not path.exists():
        raise FileNotFoundError(path)


if (
    sha256_file(
        EMBEDDINGS_FILE
    )
    != EXPECTED_EMBEDDINGS_SHA256
):
    raise RuntimeError(
        "La matriz de embeddings "
        "no coincide con la validada."
    )


if (
    sha256_file(
        BASELINE_FILE
    )
    != EXPECTED_BASELINE_SHA256
):
    raise RuntimeError(
        "El baseline canónico cambió."
    )


# ================================================================
# 2. EMBEDDINGS
# ================================================================

embeddings = np.load(
    EMBEDDINGS_FILE,
    mmap_mode="r",
)

if embeddings.shape[1] != 384:
    raise RuntimeError(
        "Dimensión inesperada "
        "de embeddings."
    )


# ================================================================
# 3. FINANZAS — CONTRATO CANÓNICO EXACTO DEL BASELINE
#
# Alineación metodológica:
# baseline = F
# modelo semántico-financiero = F + texto
#
# No se reconstruyen lags con retorno simple.
# Se consumen directamente las 11 features que realmente
# alimentaron el baseline walk-forward canónico.
# ================================================================

fin = pd.read_csv(
    FINANCIAL_FILE,
    low_memory=False,
)

fin["ticker"] = (
    fin["ticker"]
    .astype(str)
    .str.upper()
    .str.strip()
)

fin["date"] = pd.to_datetime(
    fin["date"],
    errors="raise",
).dt.normalize()

fin.sort_values(
    [
        "ticker",
        "date",
    ],
    inplace=True,
)

fin.reset_index(
    drop=True,
    inplace=True,
)


required_financial_columns = [
    "adjusted_close",
    *FINANCIAL_FEATURES,
    "target_return_1d",
    "target_direction_1d",
]

missing_financial_columns = [
    column
    for column in required_financial_columns
    if column not in fin.columns
]

if missing_financial_columns:
    raise RuntimeError(
        "El snapshot alineado no contiene "
        f"las columnas requeridas: "
        f"{missing_financial_columns}"
    )


for column in [
    *FINANCIAL_FEATURES,
    "target_return_1d",
    "target_direction_1d",
]:
    fin[column] = pd.to_numeric(
        fin[column],
        errors="coerce",
    )


# ---------------------------------------------------------------
# GUARDRAIL 1:
# volatility_20d debe proceder de log_return.
# ---------------------------------------------------------------

_expected_volatility = (
    fin.groupby(
        "ticker",
        sort=False,
    )[
        "log_return"
    ]
    .rolling(
        window=20,
        min_periods=20,
    )
    .std(ddof=1)
    .reset_index(
        level=0,
        drop=True,
    )
)

_vol_valid = (
    fin[
        "volatility_20d"
    ].notna()
    & _expected_volatility.notna()
)

_vol_diff = (
    fin.loc[
        _vol_valid,
        "volatility_20d",
    ]
    -
    _expected_volatility.loc[
        _vol_valid
    ]
).abs()

if (
    len(_vol_diff)
    and float(
        _vol_diff.max()
    )
    > 1e-10
):
    raise RuntimeError(
        "volatility_20d no reproduce "
        "std20(log_return)."
    )


# ---------------------------------------------------------------
# GUARDRAIL 2:
# return_lag_1/3/5/7 deben proceder de log_return.
# ---------------------------------------------------------------

for _lag in [
    1,
    3,
    5,
    7,
]:

    _expected_lag = (
        fin.groupby(
            "ticker",
            sort=False,
        )[
            "log_return"
        ]
        .shift(_lag)
    )

    _stored_lag = fin[
        f"return_lag_{_lag}"
    ]

    _valid_lag = (
        _stored_lag.notna()
        & _expected_lag.notna()
    )

    _lag_diff = (
        _stored_lag.loc[
            _valid_lag
        ]
        -
        _expected_lag.loc[
            _valid_lag
        ]
    ).abs()

    if (
        len(_lag_diff)
        and float(
            _lag_diff.max()
        )
        > 1e-10
    ):
        raise RuntimeError(
            f"return_lag_{_lag} no procede "
            "de log_return."
        )


print(
    "Contrato financiero alineado:",
    "VALIDADO",
)

print(
    "  volatility_20d <- std20(log_return)"
)

print(
    "  return_lag_1/3/5/7 <- shift(log_return)"
)


# Fecha en la que realmente se conoce t+1.
fin[
    "outcome_known_date"
] = (
    fin.groupby(
        "ticker",
        sort=False,
    )[
        "date"
    ]
    .shift(-1)
)


# Desviaciones históricas disponibles ANTES de t.
std_frames = []

for ticker, group in fin.groupby(
    "ticker",
    sort=False,
):

    block = group.copy()

    X = block[
        FINANCIAL_FEATURES
    ].astype(float)

    std = (
        X.expanding(
            min_periods=20
        )
        .std(ddof=0)
        .shift(1)
    )

    for feature in FINANCIAL_FEATURES:

        block[
            f"context_std__{feature}"
        ] = std[
            feature
        ]

    std_frames.append(
        block
    )


fin = pd.concat(
    std_frames,
    ignore_index=True,
)

del std_frames
gc.collect()


# ================================================================
# 4. MARCAR MOVIMIENTOS SIGNIFICATIVOS
#
# No se usan como filtro.
# Solo se conservan como atributo/auditoría.
# ================================================================

sig = pd.read_csv(
    SIGNIFICANT_FILE,
    low_memory=False,
)

sig["ticker"] = (
    sig["ticker"]
    .astype(str)
    .str.upper()
    .str.strip()
)

sig["date"] = pd.to_datetime(
    sig["date"],
    errors="raise",
).dt.normalize()

if (
    "is_significant_movement"
    in sig.columns
):
    sig = sig.loc[
        normalize_bool(
            sig[
                "is_significant_movement"
            ]
        )
    ].copy()


sig = (
    sig[
        [
            "ticker",
            "date",
        ]
    ]
    .drop_duplicates()
)

sig[
    "is_significant_movement"
] = True


fin = fin.merge(
    sig,
    on=[
        "ticker",
        "date",
    ],
    how="left",
    validate="one_to_one",
)

fin[
    "is_significant_movement"
] = (
    fin[
        "is_significant_movement"
    ]
    .fillna(False)
    .astype(bool)
)


# ================================================================
# 5. EPISODIOS / ACTIVACIONES
# ================================================================

episodes = pd.read_csv(
    EPISODES_FILE,
    low_memory=False,
)

activations = pd.read_csv(
    ACTIVATIONS_FILE,
    low_memory=False,
)


episodes["ticker"] = (
    episodes["ticker"]
    .astype(str)
    .str.upper()
    .str.strip()
)

activations["ticker"] = (
    activations["ticker"]
    .astype(str)
    .str.upper()
    .str.strip()
)

activations[
    "reference_date"
] = pd.to_datetime(
    activations[
        "reference_date"
    ],
    errors="raise",
).dt.normalize()


episodes[
    "representative_embedding_row"
] = pd.to_numeric(
    episodes[
        "representative_embedding_row"
    ],
    errors="raise",
).astype(int)


if (
    episodes[
        "representative_embedding_row"
    ].min()
    < 0
    or
    episodes[
        "representative_embedding_row"
    ].max()
    >= embeddings.shape[0]
):
    raise RuntimeError(
        "Índice de embedding fuera "
        "de rango."
    )


occ = (
    activations[
        [
            "ticker",
            "reference_date",
            "episode_id",
            "motif_id",
        ]
    ]
    .merge(
        episodes[
            [
                "ticker",
                "episode_id",
                "representative_embedding_row",
                "representative_title",
            ]
        ],
        on=[
            "ticker",
            "episode_id",
        ],
        how="left",
        validate="many_to_one",
    )
    .rename(
        columns={
            "reference_date":
                "date"
        }
    )
)


occ = (
    occ
    .sort_values(
        [
            "ticker",
            "date",
            "episode_id",
        ]
    )
    .drop_duplicates(
        [
            "ticker",
            "date",
            "episode_id",
        ]
    )
    .reset_index(
        drop=True
    )
)


financial_merge_columns = [
    "ticker",
    "date",
    *FINANCIAL_FEATURES,
    "target_direction_1d",
    "outcome_known_date",
    "is_significant_movement",
    *[
        f"context_std__{x}"
        for x in FINANCIAL_FEATURES
    ],
]


occ = occ.merge(
    fin[
        financial_merge_columns
    ],
    on=[
        "ticker",
        "date",
    ],
    how="left",
    validate="many_to_one",
)


occ[
    "target_direction_1d"
] = pd.to_numeric(
    occ[
        "target_direction_1d"
    ],
    errors="coerce",
)


feature_complete = (
    occ[
        FINANCIAL_FEATURES
    ]
    .notna()
    .all(axis=1)
)

occ[
    "feature_complete"
] = feature_complete


# ================================================================
# 6. CONFIGURACIONES
# ================================================================

configs = []

for alpha in ALPHA_VALUES:
    for k in K_VALUES:
        configs.append(
            {
                "config_id":
                    config_id(
                        k,
                        alpha,
                    ),

                "k":
                    k,

                "alpha":
                    alpha,
            }
        )


records_by_config = {
    cfg[
        "config_id"
    ]: []
    for cfg in configs
}


self_leakage_count = 0
future_candidate_count = 0


# ================================================================
# 7. RETRIEVAL TEMPORAL
#
# MISMO TICKER.
# NO exige mismo motif_id.
# ================================================================

for ticker, group in occ.groupby(
    "ticker",
    sort=True,
):

    block = (
        group
        .sort_values(
            [
                "date",
                "episode_id",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    n = len(block)

    if n == 0:
        continue

    embed_rows = (
        block[
            "representative_embedding_row"
        ]
        .to_numpy(
            dtype=int
        )
    )

    E = np.asarray(
        embeddings[
            embed_rows
        ],
        dtype=np.float32,
    )

    # Embeddings L2-normalizados:
    # producto punto = coseno.
    S = E @ E.T

    X = block[
        FINANCIAL_FEATURES
    ].to_numpy(
        dtype=float
    )

    target = block[
        "target_direction_1d"
    ].to_numpy(
        dtype=float
    )

    signed_target = np.where(
        target == 1,
        1.0,
        -1.0,
    )

    known_dates = pd.to_datetime(
        block[
            "outcome_known_date"
        ]
    ).to_numpy(
        dtype="datetime64[ns]"
    )

    query_dates = pd.to_datetime(
        block[
            "date"
        ]
    ).to_numpy(
        dtype="datetime64[ns]"
    )

    complete = block[
        "feature_complete"
    ].to_numpy(
        dtype=bool
    )

    significant = block[
        "is_significant_movement"
    ].to_numpy(
        dtype=bool
    )

    std_matrix = block[
        [
            f"context_std__{x}"
            for x in FINANCIAL_FEATURES
        ]
    ].to_numpy(
        dtype=float
    )


    for i in range(n):

        qdate = pd.Timestamp(
            query_dates[i]
        )

        if qdate < FIRST_SELECTION_DATE:
            continue

        if not complete[i]:
            continue

        current_std = (
            std_matrix[i]
        )

        if not np.isfinite(
            current_std
        ).all():
            continue

        current_std = np.where(
            np.abs(
                current_std
            )
            > 1e-12,
            current_std,
            1.0,
        )

        valid = (
            complete
            & np.isfinite(
                target
            )
            & (
                known_dates
                <= query_dates[i]
            )
        )

        if valid[i]:
            self_leakage_count += 1

        valid[i] = False

        candidate_idx = (
            np.flatnonzero(
                valid
            )
        )

        if len(
            candidate_idx
        ) == 0:
            continue

        if (
            known_dates[
                candidate_idx
            ]
            > query_dates[i]
        ).any():
            future_candidate_count += 1

        similarities = (
            S[
                i,
                candidate_idx
            ]
        )

        pool_size = min(
            SEMANTIC_POOL,
            len(
                candidate_idx
            ),
        )

        if (
            len(candidate_idx)
            > pool_size
        ):
            part = np.argpartition(
                similarities,
                -pool_size,
            )[
                -pool_size:
            ]

            pool_idx = (
                candidate_idx[
                    part
                ]
            )

            sem = similarities[
                part
            ]

        else:
            pool_idx = (
                candidate_idx
            )

            sem = (
                similarities
            )

        order = np.argsort(
            sem
        )[::-1]

        pool_idx = pool_idx[
            order
        ]

        sem = sem[
            order
        ]

        sem = np.clip(
            sem.astype(float),
            0.0,
            1.0,
        )


        # Contexto financiero:
        # ambos puntos se comparan usando
        # la dispersión histórica conocida
        # antes de la fecha actual.
        diff = (
            X[
                pool_idx
            ]
            - X[i]
        ) / current_std

        mean_sq = np.mean(
            np.square(
                np.clip(
                    diff,
                    -10.0,
                    10.0,
                )
            ),
            axis=1,
        )

        fin_sim = np.exp(
            -0.5
            * mean_sq
        )

        hist_signed = signed_target[
            pool_idx
        ]

        hist_significant = significant[
            pool_idx
        ].astype(float)


        for alpha in ALPHA_VALUES:

            combined = (
                alpha
                * sem
                + (
                    1.0
                    - alpha
                )
                * fin_sim
            )

            combined_order = (
                np.argsort(
                    combined
                )[::-1]
            )

            for k in K_VALUES:

                cid = config_id(
                    k,
                    alpha,
                )

                kk = min(
                    k,
                    len(
                        combined_order
                    ),
                )

                selected = (
                    combined_order[
                        :kk
                    ]
                )

                weights = (
                    combined[
                        selected
                    ]
                    .astype(float)
                )

                weights = np.maximum(
                    weights,
                    1e-8,
                )

                values = hist_signed[
                    selected
                ]

                sum_w = float(
                    weights.sum()
                )

                score = float(
                    np.dot(
                        weights,
                        values,
                    )
                    / sum_w
                )

                if score > 1e-12:
                    direction = 1

                elif score < -1e-12:
                    direction = -1

                else:
                    direction = 0

                if direction == 0:
                    consistency = 0.5

                else:
                    consistency = float(
                        weights[
                            values
                            == direction
                        ].sum()
                        / sum_w
                    )

                effective_support = float(
                    (
                        sum_w ** 2
                    )
                    / np.square(
                        weights
                    ).sum()
                )

                confidence = (
                    confidence_class(
                        effective_support,
                        consistency,
                    )
                )

                records_by_config[
                    cid
                ].append(
                    {
                        "ticker":
                            ticker,

                        "date":
                            qdate,

                        "episode_id":
                            block.loc[
                                i,
                                "episode_id",
                            ],

                        "motif_id_trace_only":
                            block.loc[
                                i,
                                "motif_id",
                            ],

                        "representative_title":
                            block.loc[
                                i,
                                "representative_title",
                            ],

                        "episode_direction_score":
                            score,

                        "episode_evidence_strength":
                            float(
                                np.mean(
                                    weights
                                )
                            ),

                        "effective_support":
                            effective_support,

                        "weighted_consistency":
                            consistency,

                        "confidence":
                            confidence,

                        "confidence_rank":
                            CONFIDENCE_RANK[
                                confidence
                            ],

                        "mean_semantic_similarity":
                            float(
                                np.mean(
                                    sem[
                                        selected
                                    ]
                                )
                            ),

                        "max_semantic_similarity":
                            float(
                                np.max(
                                    sem[
                                        selected
                                    ]
                                )
                            ),

                        "mean_financial_similarity":
                            float(
                                np.mean(
                                    fin_sim[
                                        selected
                                    ]
                                )
                            ),

                        "mean_combined_similarity":
                            float(
                                np.mean(
                                    weights
                                )
                            ),

                        "significant_antecedent_share":
                            float(
                                np.average(
                                    hist_significant[
                                        selected
                                    ],
                                    weights=weights,
                                )
                            ),

                        "k":
                            k,

                        "alpha":
                            alpha,
                    }
                )

    del S
    del E
    del X
    gc.collect()


if self_leakage_count != 0:
    raise RuntimeError(
        "Se detectó self-leakage."
    )

if future_candidate_count != 0:
    raise RuntimeError(
        "Se detectaron antecedentes futuros."
    )


# ================================================================
# 8. CONSOLIDAR EMPRESA-FECHA
# ================================================================

daily_by_config = {}

for cfg in configs:

    cid = cfg[
        "config_id"
    ]

    episode_frame = pd.DataFrame(
        records_by_config[
            cid
        ]
    )

    daily = aggregate_daily(
        episode_frame
    )

    if not daily.empty:
        daily = daily.loc[
            daily[
                "has_direction"
            ]
        ].copy()

        daily[
            "semantic_prediction"
        ] = (
            daily[
                "semantic_prediction"
            ]
            .astype(int)
        )

    daily_by_config[
        cid
    ] = daily


# ================================================================
# 9. BASELINE CANÓNICO
# ================================================================

baseline = pd.read_csv(
    BASELINE_FILE,
    low_memory=False,
)

baseline[
    "reference_date"
] = pd.to_datetime(
    baseline[
        "reference_date"
    ],
    errors="raise",
).dt.normalize()

baseline[
    "y_true_direction"
] = pd.to_numeric(
    baseline[
        "y_true_direction"
    ],
    errors="coerce",
)

baseline[
    "y_pred_direction"
] = pd.to_numeric(
    baseline[
        "y_pred_direction"
    ],
    errors="coerce",
)


baseline_valid = baseline.loc[
    baseline[
        "y_true_direction"
    ].isin(
        [0, 1]
    )
    & baseline[
        "y_pred_direction"
    ].isin(
        [0, 1]
    )
].copy()


baseline_valid[
    "y_true_direction"
] = baseline_valid[
    "y_true_direction"
].astype(int)

baseline_valid[
    "y_pred_direction"
] = baseline_valid[
    "y_pred_direction"
].astype(int)


selection_base = baseline_valid.loc[
    baseline_valid[
        "reference_date"
    ].ge(
        FIRST_SELECTION_DATE
    )
    & baseline_valid[
        "reference_date"
    ].le(
        FREEZE_DATE
    )
].copy()


if selection_base.empty:
    raise RuntimeError(
        "No hay baseline 2021-2025."
    )


baseline_selection_ba = (
    balanced_accuracy(
        selection_base[
            "y_true_direction"
        ],
        selection_base[
            "y_pred_direction"
        ],
    )
)

baseline_selection_acc = (
    accuracy(
        selection_base[
            "y_true_direction"
        ],
        selection_base[
            "y_pred_direction"
        ],
    )
)


# ================================================================
# 10. SELECCIÓN SOLO 2021–2025
# ================================================================

selection_rows = []

for cfg in configs:

    cid = cfg[
        "config_id"
    ]

    daily = (
        daily_by_config[
            cid
        ]
    )

    daily_pre = daily.loc[
        daily[
            "date"
        ].le(
            FREEZE_DATE
        )
    ].copy()


    evaluation = (
        selection_base[
            [
                "ticker",
                "reference_date",
                "y_true_direction",
                "y_pred_direction",
            ]
        ]
        .rename(
            columns={
                "reference_date":
                    "date",

                "y_pred_direction":
                    "baseline_prediction",

                "y_true_direction":
                    "target_direction",
            }
        )
        .merge(
            daily_pre[
                [
                    "ticker",
                    "date",
                    "semantic_prediction",
                ]
            ],
            on=[
                "ticker",
                "date",
            ],
            how="left",
            validate="one_to_one",
        )
    )


    evaluation[
        "semantic_activated"
    ] = (
        evaluation[
            "semantic_prediction"
        ]
        .notna()
    )


    evaluation[
        "overlay_prediction"
    ] = np.where(
        evaluation[
            "semantic_activated"
        ],
        evaluation[
            "semantic_prediction"
        ],
        evaluation[
            "baseline_prediction"
        ],
    ).astype(int)


    overlay_ba = balanced_accuracy(
        evaluation[
            "target_direction"
        ],
        evaluation[
            "overlay_prediction"
        ],
    )

    overlay_acc = accuracy(
        evaluation[
            "target_direction"
        ],
        evaluation[
            "overlay_prediction"
        ],
    )


    activated = evaluation.loc[
        evaluation[
            "semantic_activated"
        ]
    ].copy()


    if activated.empty:
        semantic_ba = np.nan
        semantic_acc = np.nan
    else:
        semantic_ba = balanced_accuracy(
            activated[
                "target_direction"
            ],
            activated[
                "semantic_prediction"
            ].astype(int),
        )

        semantic_acc = accuracy(
            activated[
                "target_direction"
            ],
            activated[
                "semantic_prediction"
            ].astype(int),
        )


    yearly_deltas = []

    positive_years = 0

    for year, year_group in evaluation.groupby(
        evaluation[
            "date"
        ].dt.year,
        sort=True,
    ):

        base_ba = balanced_accuracy(
            year_group[
                "target_direction"
            ],
            year_group[
                "baseline_prediction"
            ],
        )

        hybrid_ba = balanced_accuracy(
            year_group[
                "target_direction"
            ],
            year_group[
                "overlay_prediction"
            ],
        )

        delta = (
            hybrid_ba
            - base_ba
        )

        yearly_deltas.append(
            delta
        )

        if delta > 0:
            positive_years += 1


    selection_rows.append(
        {
            "config_id":
                cid,

            "k":
                cfg[
                    "k"
                ],

            "alpha_semantic":
                cfg[
                    "alpha"
                ],

            "alpha_financial":
                1.0
                - cfg[
                    "alpha"
                ],

            "rows":
                len(
                    evaluation
                ),

            "activated_rows":
                len(
                    activated
                ),

            "coverage":
                len(
                    activated
                )
                / len(
                    evaluation
                ),

            "baseline_accuracy":
                baseline_selection_acc,

            "overlay_accuracy":
                overlay_acc,

            "delta_overlay_accuracy":
                overlay_acc
                - baseline_selection_acc,

            "baseline_balanced_accuracy":
                baseline_selection_ba,

            "overlay_balanced_accuracy":
                overlay_ba,

            "delta_overlay_balanced_accuracy":
                overlay_ba
                - baseline_selection_ba,

            "semantic_accuracy_activated":
                semantic_acc,

            "semantic_balanced_accuracy_activated":
                semantic_ba,

            "mean_year_delta_ba":
                float(
                    np.nanmean(
                        yearly_deltas
                    )
                ),

            "positive_years":
                positive_years,
        }
    )


selection = pd.DataFrame(
    selection_rows
)


selection.sort_values(
    [
        "delta_overlay_balanced_accuracy",
        "mean_year_delta_ba",
        "positive_years",
        "coverage",
        "k",
    ],
    ascending=[
        False,
        False,
        False,
        False,
        True,
    ],
    inplace=True,
)

selection.reset_index(
    drop=True,
    inplace=True,
)


best = selection.iloc[
    0
].to_dict()

BEST_ID = str(
    best[
        "config_id"
    ]
)


# ================================================================
# 11. PREDICCIONES 2026 CON CONFIG YA SELECCIONADA
#
# NO CALCULAR MÉTRICAS.
# ================================================================

best_daily = (
    daily_by_config[
        BEST_ID
    ]
    .copy()
)


baseline_2026_keys = (
    baseline.loc[
        baseline[
            "reference_date"
        ].ge(
            EVALUATION_START
        ),
        [
            "ticker",
            "reference_date",
        ],
    ]
    .drop_duplicates()
    .rename(
        columns={
            "reference_date":
                "date"
        }
    )
)


pred_2026 = (
    best_daily.loc[
        best_daily[
            "date"
        ].ge(
            EVALUATION_START
        )
    ]
    .merge(
        baseline_2026_keys,
        on=[
            "ticker",
            "date",
        ],
        how="inner",
        validate="one_to_one",
    )
)


if any(
    col
    in pred_2026.columns
    for col in [
        "target_direction_1d",
        "y_true_direction",
        "target_direction",
    ]
):
    raise RuntimeError(
        "El output 2026 contiene target."
    )


coverage_2026 = (
    len(
        pred_2026
    )
    / len(
        baseline_2026_keys
    )
)


confidence_2026 = (
    pred_2026[
        "selected_confidence"
    ]
    .value_counts()
    .reindex(
        [
            "high",
            "medium",
            "low",
            "very_low",
        ],
        fill_value=0,
    )
)


# ================================================================
# 12. GUARDAR
# ================================================================

for directory in [
    OUT / "00_manifest",
    OUT / "01_selection_pre2026",
    OUT / "02_predictions_2026",
    OUT / "03_audit",
]:
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )


selection.to_csv(
    OUT
    / "01_selection_pre2026"
    / "semantic_financial_configuration_selection_t1.csv",
    index=False,
)


best_daily.loc[
    best_daily[
        "date"
    ].le(
        FREEZE_DATE
    )
].to_csv(
    OUT
    / "01_selection_pre2026"
    / "best_configuration_daily_predictions_pre2026_t1.csv.gz",
    index=False,
    compression="gzip",
)


pred_2026.to_csv(
    OUT
    / "02_predictions_2026"
    / "semantic_financial_predictions_2026_no_outcomes_t1.csv.gz",
    index=False,
    compression="gzip",
)


best_episode_frame = pd.DataFrame(
    records_by_config[
        BEST_ID
    ]
)

best_episode_frame.loc[
    best_episode_frame[
        "date"
    ].ge(
        EVALUATION_START
    )
].drop(
    columns=[],
    errors="ignore",
).to_csv(
    OUT
    / "03_audit"
    / "semantic_financial_episode_predictions_2026_t1.csv.gz",
    index=False,
    compression="gzip",
)


manifest = {
    "artifact":
        "semantic_financial_similarity_aligned_t1",

    "created_at_utc":
        utc_now(),

    "semantic_method":
        (
            "continuous nearest-neighbor "
            "episode similarity"
        ),

    "same_motif_required":
        False,

    "same_ticker_required":
        True,

    "semantic_pool":
        SEMANTIC_POOL,

    "embedding_model":
        (
            "sentence-transformers/"
            "paraphrase-multilingual-MiniLM-L12-v2"
        ),

    "embedding_dimension":
        384,

    "embedding_sha256":
        EXPECTED_EMBEDDINGS_SHA256,

    "financial_features":
        FINANCIAL_FEATURES,

    "baseline_sha256":
        EXPECTED_BASELINE_SHA256,

    "configuration_count":
        len(
            configs
        ),

    "selection_period":
        {
            "start":
                str(
                    FIRST_SELECTION_DATE.date()
                ),

            "end":
                str(
                    FREEZE_DATE.date()
                ),
        },

    "2026_used_for_configuration_selection":
        False,

    "best_configuration":
        {
            "config_id":
                BEST_ID,

            "k":
                int(
                    best[
                        "k"
                    ]
                ),

            "alpha_semantic":
                float(
                    best[
                        "alpha_semantic"
                    ]
                ),

            "alpha_financial":
                float(
                    best[
                        "alpha_financial"
                    ]
                ),
        },

    "confidence_used_as_filter":
        False,

    "significant_movement_used_as_filter":
        False,

    "motif_id_used_for_matching":
        False,

    "2026_predictions":
        int(
            len(
                pred_2026
            )
        ),

    "2026_denominator":
        int(
            len(
                baseline_2026_keys
            )
        ),

    "2026_structural_coverage":
        float(
            coverage_2026
        ),

    "2026_metrics_calculated":
        False,

    "current_target_used_for_own_prediction":
        False,

    "future_candidates_used":
        False,
}


(
    OUT
    / "00_manifest"
    / "semantic_financial_similarity_manifest_t1.json"
).write_text(
    json.dumps(
        manifest,
        ensure_ascii=False,
        indent=2,
    )
    + "\n",
    encoding="utf-8",
)


# ================================================================
# 13. SALIDA CORTA
# ================================================================

print("=" * 78)
print("SIMILITUD SEMÁNTICA + CONTEXTO FINANCIERO")
print("=" * 78)

print("")
print("SELECCIÓN 2021–2025")
print(
    "Configuraciones evaluadas:",
    len(configs),
)

print(
    "Mejor configuración:",
    BEST_ID,
)

print(
    "k:",
    int(
        best["k"]
    ),
)

print(
    "Peso semántico:",
    f"{best['alpha_semantic']:.2f}",
)

print(
    "Peso financiero:",
    f"{best['alpha_financial']:.2f}",
)

print(
    "Baseline BA:",
    f"{best['baseline_balanced_accuracy']:.6f}",
)

print(
    "Overlay BA:",
    f"{best['overlay_balanced_accuracy']:.6f}",
)

print(
    "Delta BA:",
    f"{best['delta_overlay_balanced_accuracy']:+.6f}",
)

print(
    "Cobertura interna:",
    f"{best['coverage']:.2%}",
)

print(
    "Años con delta BA positivo:",
    int(
        best["positive_years"]
    ),
)


print("")
print("APLICACIÓN 2026 — SIN MÉTRICAS")

print(
    "Universo empresa-fecha:",
    f"{len(baseline_2026_keys):,}",
)

print(
    "Predicciones semántico-financieras:",
    f"{len(pred_2026):,}",
)

print(
    "Cobertura:",
    f"{coverage_2026:.2%}",
)

print("")
print("Confianza:")

for label in [
    "high",
    "medium",
    "low",
    "very_low",
]:
    print(
        f"  {label:9s}",
        int(
            confidence_2026[
                label
            ]
        ),
    )


print("")
print("CONTROLES")

print(
    "Mismo motif_id requerido:",
    "NO",
)

print(
    "Confidence usada como filtro:",
    "NO",
)

print(
    "Movimiento significativo usado como filtro:",
    "NO",
)

print(
    "2026 usado para seleccionar configuración:",
    "NO",
)

print(
    "Target actual usado en su propia predicción:",
    "NO",
)

print(
    "Antecedentes futuros:",
    "NO",
)

print(
    "Métricas 2026 calculadas:",
    "NO",
)

print("")
print(
    "OK: configuración congelada "
    "y predicciones 2026 generadas."
)
