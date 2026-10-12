from __future__ import annotations

from datetime import datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import src.app.modules.dashboard_core as core

from urllib.parse import unquote, urlparse
import pandas_market_calendars as mcal


# =============================================================================
# CONFIGURACIÓN
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
APP_DIR = Path(__file__).resolve().parent

LOGO_PATH = APP_DIR / "logo.png"

PRICES_FILE = (
    PROJECT_ROOT
    / "data/runtime/prices_t1.csv"
)

SEMANTIC_UNITS_FILE = (
    PROJECT_ROOT
    / "data/runtime/semantic_units_t1.csv.gz"
)

SEMANTIC_EPISODES_FILE = (
    PROJECT_ROOT
    / "data/runtime/semantic_episodes_t1.csv.gz"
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

COMPANY_NAMES = {
    "AAPL": "Apple",
    "MSFT": "Microsoft",
    "NVDA": "NVIDIA",
    "AMZN": "Amazon",
    "GOOGL": "Alphabet (Google)",
    "META": "Meta",
    "AVGO": "Broadcom",
    "TSLA": "Tesla",
    "AMD": "AMD",
    "NFLX": "Netflix",
}

PERIOD_SESSIONS = {
    "1 semana": 5,
    "1 mes": 21,
    "3 meses": 63,
    "1 año": 252,
}


# =============================================================================
# STREAMLIT
# =============================================================================

st.set_page_config(
    page_title="Pulso de Mercado IA",
    page_icon="📈",
    layout="wide",
)


# =============================================================================
# ESTILO
# =============================================================================

CSS = """
<style>

.block-container {
    padding-top: 3.4rem;
    padding-bottom: 2.3rem;
    max-width: 1480px;
}


/* ==========================================================================
   SIDEBAR
   ========================================================================== */

section[data-testid="stSidebar"] {
    min-width: 270px !important;
    max-width: 270px !important;
}

section[data-testid="stSidebar"] .block-container {
    padding-left: 0.8rem;
    padding-right: 0.8rem;
    padding-top: 1.0rem;
}


.sidebar-subtitle {
    text-align: center;
    opacity: .67;
    font-size: .84rem;
    margin-top: -.25rem;
    margin-bottom: .90rem;
}


/* ==========================================================================
   CABECERA PRINCIPAL
   ========================================================================== */

.app-title {
    font-size: 1.82rem;
    line-height: 1.15;
    font-weight: 760;
    margin: 0 0 .28rem 0;
}

.uni-title-alignment {
    width: 100%;
    display: block;
    text-align: right;
    color: rgba(250,250,250,0.62);
    font-size: 0.76rem;
    line-height: 1.30;
    margin-top: 0;
    margin-bottom: 1.20rem;
}

.app-subtitle {
    opacity: .72;
    font-size: .90rem;
    line-height: 1.40;
    margin-top: .22rem;
    margin-bottom: .85rem;
    max-width: 1000px;
}


/* ==========================================================================
   STATUS
   ========================================================================== */

.status-card {
    min-height: 58px;
    border-radius: 11px;
    padding: 0 1rem;

    display: flex;
    align-items: center;

    font-size: .94rem;
    font-weight: 620;
}

.status-fresh {
    color: #64e49a;
    border: 1px solid rgba(72,217,135,.24);
    background: rgba(40,143,88,.22);
}

.status-stale {
    color: #ff8080;
    border: 1px solid rgba(255,104,104,.28);
    background: rgba(166,55,55,.21);
}

.status-warning {
    color: #f0cd71;
    border: 1px solid rgba(240,205,113,.25);
    background: rgba(139,112,39,.18);
}

.status-detail {
    opacity: .61;
    font-size: .77rem;
    margin: .35rem 0 .70rem .05rem;
}


/* ==========================================================================
   BOTÓN PRINCIPAL
   ========================================================================== */

div.stButton > button {
    min-height: 58px;
    border-radius: 11px;
    font-weight: 680;
    font-size: .92rem;
}


/* ==========================================================================
   TARJETAS
   ========================================================================== */

.metric-card {
    border: 1px solid rgba(255,255,255,.10);
    border-radius: 13px;

    min-height: 105px;
    padding: .72rem .65rem;

    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;

    text-align: center;

    background:
        linear-gradient(
            145deg,
            rgba(255,255,255,.020),
            rgba(255,255,255,.007)
        );
}

.metric-title {
    opacity: .72;
    font-size: .79rem;
    line-height: 1.20;
    margin-bottom: .40rem;
}

.metric-value {
    font-size: 1.80rem;
    font-weight: 720;
    line-height: 1.02;
    white-space: nowrap;
}

.metric-sub {
    opacity: .58;
    font-size: .72rem;
    margin-top: .38rem;
}

.signal-up {
    color: #48d987;
}

.signal-down {
    color: #ff6868;
}


/* ==========================================================================
   CONTENIDO
   ========================================================================== */

.selection-note {
    opacity: .68;
    font-size: .81rem;
    margin-top: -.20rem;
    margin-bottom: .55rem;
}

.explanation-box {
    border-left: 3px solid rgba(72,217,135,.70);
    padding: .65rem .80rem;
    background: rgba(72,217,135,.030);
    border-radius: 0 8px 8px 0;
    margin: .55rem 0 .75rem 0;
    font-size: .88rem;
}

.evidence-up-title {
    color: #48d987;
    font-size: .94rem;
    font-weight: 660;
}

.evidence-down-title {
    color: #ff6868;
    font-size: .94rem;
    font-weight: 660;
}

</style>
"""

st.markdown(
    CSS,
    unsafe_allow_html=True,
)


# =============================================================================
# HELPERS
# =============================================================================

def company_label(
    ticker: str,
) -> str:

    return (
        f"{COMPANY_NAMES.get(ticker, ticker)} "
        f"({ticker})"
    )


def parse_dates(
    series: pd.Series,
) -> pd.Series:

    return pd.to_datetime(
        series.astype("string").str.strip(),
        format="mixed",
        errors="coerce",
    ).dt.normalize()


def format_date_es(
    value,
) -> str:

    if pd.isna(value):
        return "Sin dato"

    value = pd.Timestamp(value)

    months = {
        1: "ene",
        2: "feb",
        3: "mar",
        4: "abr",
        5: "may",
        6: "jun",
        7: "jul",
        8: "ago",
        9: "sep",
        10: "oct",
        11: "nov",
        12: "dic",
    }

    return (
        f"{value.day:02d} "
        f"{months[value.month]} "
        f"{value.year}"
    )


def direction_label(
    value,
) -> str | None:

    if pd.isna(value):
        return None

    if isinstance(
        value,
        (
            int,
            float,
            np.integer,
            np.floating,
        ),
    ):

        if int(value) == 1:
            return "SUBE"

        if int(value) == 0:
            return "BAJA"

    text = str(value).upper().strip()

    if text in {
        "1",
        "UP",
        "SUBE",
    }:
        return "SUBE"

    if text in {
        "0",
        "DOWN",
        "BAJA",
    }:
        return "BAJA"

    if "SUBE" in text:
        return "SUBE"

    if "BAJA" in text:
        return "BAJA"

    return None


def signal_text(
    value,
) -> str:

    value = direction_label(value)

    if value == "SUBE":
        return "▲ SUBE"

    if value == "BAJA":
        return "▼ BAJA"

    return "—"


# SEMANTIC DISPLAY — SIN AJUSTE
def semantic_signal_text(
    value,
) -> str:

    label = direction_label(
        value
    )

    if label is None:
        return "Sin ajuste"

    return signal_text(
        label
    )


def evidence_level(
    value,
) -> str:

    mapping = {
        "high": "Alta",
        "medium": "Media",
        "low": "Baja",
        "very_low": "Limitada",
    }

    if pd.isna(value):
        return "Sin evidencia"

    return mapping.get(
        str(value).lower().strip(),
        str(value),
    )

def readable_title_for_display(
    title,
    url,
) -> str:
    """
    Genera únicamente una etiqueta legible para visualizar
    una fuente de evidencia.

    No modifica ninguna variable utilizada por el modelo.

    Política:
    1. Si existe un título claramente legible y no parece derivado
       de una URL, se conserva.
    2. Cuando el título disponible es una representación normalizada
       de una URL, se obtiene una etiqueta legible desde la URL real.
    3. Se selecciona el segmento semánticamente más informativo
       de la ruta, no simplemente el último segmento.
    4. Se eliminan dominios, carpetas genéricas, extensiones,
       identificadores y fechas técnicas.
    5. La URL original sigue utilizándose como destino del enlace.
    6. No utiliza description y no genera resúmenes.
    """

    import re
    from urllib.parse import (
        urlparse,
        unquote_plus,
    )


    raw_title = (
        ""
        if pd.isna(title)
        else str(title).strip()
    )

    raw_url = (
        ""
        if pd.isna(url)
        else str(url).strip()
    )


    # =====================================================================
    # HELPERS
    # =====================================================================

    generic_segments = {
        "article",
        "articles",
        "articleshow",
        "story",
        "stories",
        "news",
        "latest",
        "blog",
        "blogs",
        "markets",
        "market",
        "stocks",
        "stock",
        "technology",
        "tech",
        "tech news",
        "business",
        "finance",
        "investing",
        "opinion",
        "media",
        "pressreleases",
        "press releases",
        "earnings",
        "equities",
        "index",
        "default",
    }


    def normalize_candidate(
        value: str,
    ) -> str:

        value = unquote_plus(
            str(value)
        )

        value = re.sub(
            r"\.(?:cms|html?|php|aspx?|jsp|ece|htm)$",
            "",
            value,
            flags=re.IGNORECASE,
        )

        value = (
            value
            .replace("-", " ")
            .replace("_", " ")
            .replace("/", " ")
        )

        value = re.sub(
            r"\s+",
            " ",
            value,
        ).strip()


        # -------------------------------------------------------------
        # Eliminar identificadores numéricos largos al principio/final.
        # -------------------------------------------------------------

        value = re.sub(
            r"^\d{6,}\s+",
            "",
            value,
        )

        value = re.sub(
            r"\s+\d{6,}$",
            "",
            value,
        )


        # -------------------------------------------------------------
        # Eliminar fecha YYYY MM DD cuando aparece al principio/final.
        # -------------------------------------------------------------

        value = re.sub(
            r"^(?:19|20)\d{2}\s+"
            r"(?:0?[1-9]|1[0-2])\s+"
            r"(?:0?[1-9]|[12]\d|3[01])\s+",
            "",
            value,
        )

        value = re.sub(
            r"\s+(?:19|20)\d{2}\s+"
            r"(?:0?[1-9]|1[0-2])\s+"
            r"(?:0?[1-9]|[12]\d|3[01])$",
            "",
            value,
        )


        # -------------------------------------------------------------
        # Residuos técnicos finales.
        # -------------------------------------------------------------

        value = re.sub(
            r"\s+articleshow$",
            "",
            value,
            flags=re.IGNORECASE,
        )

        value = re.sub(
            r"\s+cms$",
            "",
            value,
            flags=re.IGNORECASE,
        )

        value = re.sub(
            r"\s+",
            " ",
            value,
        ).strip()

        return value


    def valid_candidate(
        value: str,
    ) -> bool:

        if not value:

            return False

        lower = value.lower()

        if lower in generic_segments:

            return False

        words = [
            token
            for token in value.split()
            if re.search(
                r"[A-Za-zÀ-ÿ]",
                token,
            )
        ]

        if len(
            words
        ) < 3:

            return False

        if len(
            value
        ) < 12:

            return False

        return True


    def looks_like_normalized_url(
        value: str,
        source_url: str,
    ) -> bool:

        if not value:

            return True

        lower = value.lower()

        if (
            lower.startswith("http://")
            or lower.startswith("https://")
            or lower.startswith("www.")
            or lower.startswith("www ")
        ):

            return True


        # -------------------------------------------------------------
        # Comprobar si el título comienza con el hostname convertido
        # a palabras.
        #
        # Ejemplo:
        #   timesofindia indiatimes com technology...
        #   www insidermonkey com blog...
        # -------------------------------------------------------------

        if source_url:

            try:

                parse_url = source_url

                if "://" not in parse_url:

                    parse_url = (
                        "https://"
                        + parse_url
                    )

                hostname = (
                    urlparse(
                        parse_url
                    )
                    .netloc
                    .lower()
                    .replace(
                        "www.",
                        "",
                    )
                )

                hostname_tokens = re.sub(
                    r"[^a-z0-9]+",
                    " ",
                    hostname,
                ).strip()

                title_prefix = re.sub(
                    r"[^a-z0-9]+",
                    " ",
                    lower,
                ).strip()

                if (
                    hostname_tokens
                    and title_prefix.startswith(
                        hostname_tokens
                    )
                ):

                    return True


                domain_main = (
                    hostname
                    .split(".")[0]
                )

                if (
                    domain_main
                    and lower.startswith(
                        domain_main
                    )
                ):

                    return True

            except Exception:

                pass


        # Nombres de archivo / IDs.
        if re.fullmatch(
            r"[A-Za-z0-9._-]+\."
            r"(?:cms|html?|php|aspx?|jsp|ece)",
            value,
            flags=re.IGNORECASE,
        ):

            return True

        if re.fullmatch(
            r"\d+",
            value,
        ):

            return True

        return False


    def readable_from_url(
        source_url: str,
    ) -> str:

        if not source_url:

            return ""

        try:

            parse_url = source_url

            if "://" not in parse_url:

                parse_url = (
                    "https://"
                    + parse_url
                )

            parsed = urlparse(
                parse_url
            )

            path_parts = [
                part
                for part in parsed.path.split("/")
                if part.strip()
            ]

            candidates = []


            # ---------------------------------------------------------
            # Evaluar TODOS los segmentos de la URL.
            #
            # Esto es fundamental para URLs como Times of India:
            #
            # .../
            # startup-that-investors.../
            # articleshow/
            # 133372777.cms
            #
            # El segmento más informativo no es el último.
            # ---------------------------------------------------------

            for position, part in enumerate(
                path_parts
            ):

                candidate = normalize_candidate(
                    part
                )

                if not valid_candidate(
                    candidate
                ):

                    continue


                words = [
                    token
                    for token in candidate.split()
                    if re.search(
                        r"[A-Za-zÀ-ÿ]",
                        token,
                    )
                ]


                # -----------------------------------------------------
                # Score:
                # prioriza frases largas con muchas palabras reales.
                # La posición final sirve únicamente como desempate.
                # -----------------------------------------------------

                score = (
                    len(words) * 10
                    + min(
                        len(candidate),
                        200,
                    )
                    + (
                        position
                        / max(
                            1,
                            len(path_parts),
                        )
                    )
                )

                candidates.append(
                    (
                        score,
                        candidate,
                    )
                )


            if not candidates:

                return ""


            candidates.sort(
                key=lambda item: item[0],
                reverse=True,
            )

            best = candidates[0][1]


            # ---------------------------------------------------------
            # Capitalización visual conservadora.
            # No alteramos el contenido semántico.
            # ---------------------------------------------------------

            return (
                best[:1].upper()
                + best[1:]
            )


        except Exception:

            return ""


    # =====================================================================
    # 1. CONSERVAR UN TÍTULO REAL SI YA ES LEGIBLE
    # =====================================================================

    cleaned_title = normalize_candidate(
        raw_title
    )

    if (
        valid_candidate(
            cleaned_title
        )
        and
        not looks_like_normalized_url(
            raw_title,
            raw_url,
        )
    ):

        return (
            cleaned_title[:1].upper()
            + cleaned_title[1:]
        )


    # =====================================================================
    # 2. TÍTULO NORMALIZADO / URL-LIKE:
    #    obtener una etiqueta legible desde la URL.
    # =====================================================================

    readable_url_title = readable_from_url(
        raw_url
    )

    if readable_url_title:

        return readable_url_title


    # =====================================================================
    # 3. FALLBACK AL TEXTO NORMALIZADO
    # =====================================================================

    if valid_candidate(
        cleaned_title
    ):

        return (
            cleaned_title[:1].upper()
            + cleaned_title[1:]
        )


    # =====================================================================
    # 4. ÚLTIMO FALLBACK
    # =====================================================================

    return "Consultar fuente original"



def metric_card(
    title: str,
    value: str,
    subtext: str = "",
    css_class: str = "",
) -> None:

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">{title}</div>
            <div class="metric-value {css_class}">{value}</div>
            <div class="metric-sub">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def signal_style(
    value,
) -> str:

    text = str(value).upper()

    if "SUBE" in text:

        return (
            "color:#48d987;"
            "font-weight:700;"
        )

    if "BAJA" in text:

        return (
            "color:#ff6868;"
            "font-weight:700;"
        )

    return ""


def selection_message(
    selected_tickers: list[str],
) -> str:

    count = len(
        selected_tickers
    )

    if count == len(
        TICKERS
    ):

        return (
            "Mostrando las 10 acciones "
            "del universo analizado."
        )

    if count == 1:

        return (
            "Mostrando: "
            + company_label(
                selected_tickers[
                    0
                ]
            )
        )

    names = [
        COMPANY_NAMES.get(
            ticker,
            ticker,
        )
        for ticker in selected_tickers
    ]

    if count <= 4:

        detail = ", ".join(
            names
        )

        return (
            f"Mostrando {count} de 10 acciones: "
            f"{detail}."
        )

    return (
        f"Mostrando {count} de 10 acciones."
    )


# =============================================================================
# FRESCURA DEL MERCADO
# =============================================================================

def previous_weekday(
    value,
):

    value = value - timedelta(
        days=1
    )

    while value.weekday() >= 5:

        value = value - timedelta(
            days=1
        )

    return value



def _nasdaq_market_status(
    now_ny=None,
) -> dict:
    """
    Estado horario de NASDAQ para la capa operacional.

    Utiliza el calendario real de sesiones y conserva
    el margen operacional de 15 minutos posterior al
    cierre oficial.

    Esta función afecta exclusivamente a la interfaz
    operacional. No modifica metodología científica,
    predicciones ni resultados históricos.
    """

    if now_ny is None:

        now_ny = datetime.now(
            ZoneInfo(
                "America/New_York"
            )
        )


    if now_ny.tzinfo is None:

        now_ny = now_ny.replace(
            tzinfo=ZoneInfo(
                "America/New_York"
            )
        )


    current_date = pd.Timestamp(
        now_ny.date()
    ).normalize()


    calendar = mcal.get_calendar(
        "NASDAQ"
    )


    schedule = calendar.schedule(
        start_date=(
            current_date
            - pd.Timedelta(
                days=15
            )
        ).date(),

        end_date=
            current_date.date(),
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


    eligible_dates = []

    current_session_in_progress = False


    for session_date, row in schedule.iterrows():

        market_open = pd.Timestamp(
            row[
                "market_open"
            ]
        )

        market_close_operational = (
            pd.Timestamp(
                row[
                    "market_close"
                ]
            )
            + pd.Timedelta(
                minutes=15
            )
        )


        normalized_date = pd.Timestamp(
            session_date
        ).normalize()


        if now_utc >= market_close_operational:

            eligible_dates.append(
                normalized_date
            )


        if (
            normalized_date
            == current_date
            and
            market_open
            <= now_utc
            < market_close_operational
        ):

            current_session_in_progress = True


    if not eligible_dates:

        raise RuntimeError(
            "No existe una sesión NASDAQ "
            "recientemente cerrada."
        )


    return {
        "last_closed":
            max(
                eligible_dates
            ),

        "session_in_progress":
            current_session_in_progress,
    }



def expected_last_closed_market_date() -> pd.Timestamp:

    status = (
        _nasdaq_market_status()
    )

    return pd.Timestamp(
        status[
            "last_closed"
        ]
    ).normalize()



# =============================================================================
# DATOS
# =============================================================================

@st.cache_data(
    show_spinner=False
)
def load_signals() -> pd.DataFrame:

    frame = core.load_signals().copy()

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
        "reference_date"
    ] = parse_dates(
        frame[
            "reference_date"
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

    frame = (
        core.load_evidence()
        .copy()
    )

    if frame.empty:

        return frame

    # -----------------------------------------------------------------
    # NORMALIZACIÓN DEL ARTEFACTO DE EVIDENCIA
    # -----------------------------------------------------------------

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
        "reference_date"
    ] = parse_dates(
        frame[
            "reference_date"
        ]
    )

    for column in [
        "episode_direction_score",
        "episode_evidence_strength",
    ]:

        frame[
            column
        ] = pd.to_numeric(
            frame[
                column
            ],
            errors="coerce",
        )

    # -----------------------------------------------------------------
    # FALLBACK INICIAL
    #
    # Nunca sustituimos representative_title porque forma parte
    # de la trazabilidad del cálculo. Creamos columnas SOLO de display.
    # -----------------------------------------------------------------

    frame[
        "display_title"
    ] = frame[
        "representative_title"
    ]

    frame[
        "display_source"
    ] = ""

    frame[
        "display_url"
    ] = ""

    # -----------------------------------------------------------------
    # ENRIQUECIMIENTO VISUAL:
    #
    # evidence.episode_id
    #       ↓
    # semantic_episodes.representative_unit_id
    #       ↓
    # semantic_units.representative_title / representative_url
    #
    # NO modifica el estado ni el modelo.
    # -----------------------------------------------------------------

    if (
        "episode_id"
        not in frame.columns
        or not SEMANTIC_EPISODES_FILE.exists()
        or not SEMANTIC_UNITS_FILE.exists()
    ):

        return frame

    # -----------------------------------------------------------------
    # EPISODIOS
    # -----------------------------------------------------------------

    episode_header = pd.read_csv(
        SEMANTIC_EPISODES_FILE,
        nrows=0,
    ).columns.tolist()

    required_episode_columns = {
        "ticker",
        "episode_id",
        "representative_unit_id",
    }

    if not required_episode_columns.issubset(
        episode_header
    ):

        return frame

    episodes = pd.read_csv(
        SEMANTIC_EPISODES_FILE,
        usecols=[
            "ticker",
            "episode_id",
            "representative_unit_id",
        ],
        low_memory=False,
    )

    episodes[
        "ticker"
    ] = (
        episodes[
            "ticker"
        ]
        .astype(str)
        .str.upper()
        .str.strip()
    )

    episodes[
        "episode_id"
    ] = (
        episodes[
            "episode_id"
        ]
        .astype(str)
        .str.strip()
    )

    episodes[
        "representative_unit_id"
    ] = (
        episodes[
            "representative_unit_id"
        ]
        .astype(str)
        .str.strip()
    )

    episodes = (
        episodes
        .drop_duplicates(
            [
                "ticker",
                "episode_id",
            ]
        )
        .rename(
            columns={
                "representative_unit_id":
                    "display_unit_id",
            }
        )
    )

    # -----------------------------------------------------------------
    # UNIDADES SEMÁNTICAS
    # -----------------------------------------------------------------

    unit_header = pd.read_csv(
        SEMANTIC_UNITS_FILE,
        nrows=0,
    ).columns.tolist()

    wanted_unit_columns = [
        "news_unit_id_t1",
        "ticker",
        "representative_title",
        "representative_url",
        "representative_source",
    ]

    unit_columns = [
        column
        for column in wanted_unit_columns
        if column in unit_header
    ]

    required_units = {
        "news_unit_id_t1",
        "ticker",
        "representative_title",
    }

    if not required_units.issubset(
        unit_columns
    ):

        return frame

    units = pd.read_csv(
        SEMANTIC_UNITS_FILE,
        usecols=unit_columns,
        low_memory=False,
    )

    units[
        "ticker"
    ] = (
        units[
            "ticker"
        ]
        .astype(str)
        .str.upper()
        .str.strip()
    )

    units[
        "news_unit_id_t1"
    ] = (
        units[
            "news_unit_id_t1"
        ]
        .astype(str)
        .str.strip()
    )

    units = units.rename(
        columns={
            "news_unit_id_t1":
                "display_unit_id",

            "representative_title":
                "source_display_title",

            "representative_url":
                "source_display_url",

            "representative_source":
                "source_display_source",
        }
    )

    units = units.drop_duplicates(
        [
            "ticker",
            "display_unit_id",
        ]
    )

    # -----------------------------------------------------------------
    # JOIN EVIDENCIA → EPISODIO
    # -----------------------------------------------------------------

    frame[
        "episode_id"
    ] = (
        frame[
            "episode_id"
        ]
        .astype(str)
        .str.strip()
    )

    frame = frame.merge(
        episodes,
        on=[
            "ticker",
            "episode_id",
        ],
        how="left",
        validate="many_to_one",
    )

    # -----------------------------------------------------------------
    # JOIN EPISODIO → UNIDAD FUENTE
    # -----------------------------------------------------------------

    frame = frame.merge(
        units,
        on=[
            "ticker",
            "display_unit_id",
        ],
        how="left",
        validate="many_to_one",
    )

    # -----------------------------------------------------------------
    # CAMPOS PARA LA UI
    # -----------------------------------------------------------------

    source_title = frame.get(
        "source_display_title",
        pd.Series(
            pd.NA,
            index=frame.index,
        ),
    )

    source_url = frame.get(
        "source_display_url",
        pd.Series(
            pd.NA,
            index=frame.index,
        ),
    )

    source_name = frame.get(
        "source_display_source",
        pd.Series(
            pd.NA,
            index=frame.index,
        ),
    )

    display_titles = []

    for index in frame.index:

        candidate_title = source_title.loc[
            index
        ]

        candidate_url = source_url.loc[
            index
        ]

        if (
            pd.isna(
                candidate_title
            )
            or not str(
                candidate_title
            ).strip()
        ):

            candidate_title = frame.loc[
                index,
                "representative_title",
            ]

        display_titles.append(
            readable_title_for_display(
                candidate_title,
                candidate_url,
            )
        )

    frame[
        "display_title"
    ] = display_titles

    frame[
        "display_url"
    ] = (
        source_url
        .astype("string")
        .fillna("")
        .str.strip()
    )

    frame[
        "display_source"
    ] = (
        source_name
        .astype("string")
        .fillna("")
        .str.strip()
        .str.replace(
            r"^(gdelt|newsapi):",
            "",
            regex=True,
        )
    )

    return frame


@st.cache_data(
    show_spinner=False
)
def load_history() -> pd.DataFrame:

    history = (
        core.load_comparison_history()
        .copy()
    )

    history[
        "ticker"
    ] = (
        history[
            "ticker"
        ]
        .astype(str)
        .str.upper()
        .str.strip()
    )

    history[
        "reference_date"
    ] = parse_dates(
        history[
            "reference_date"
        ]
    )

    history[
        "baseline_label"
    ] = history[
        "baseline_prediction"
    ].map(
        direction_label
    )

    history[
        "hybrid_label"
    ] = history[
        "hybrid_prediction"
    ].map(
        direction_label
    )

    history[
        "actual_label"
    ] = history[
        "actual_direction"
    ].map(
        direction_label
    )

    return history


# =============================================================================
# PRECIOS OHLC
# =============================================================================

@st.cache_data(
    show_spinner=False
)
def load_prices_ohlc() -> pd.DataFrame:

    if not PRICES_FILE.exists():

        return pd.DataFrame()

    frame = pd.read_csv(
        PRICES_FILE,
        low_memory=False,
    )

    lower_to_real = {
        str(column).lower():
            column
        for column in frame.columns
    }

    def find_column(
        candidates,
    ):

        for candidate in candidates:

            if candidate.lower() in lower_to_real:

                return lower_to_real[
                    candidate.lower()
                ]

        return None

    ticker_column = find_column(
        ["ticker"]
    )

    date_column = find_column(
        ["date"]
    )

    open_column = find_column(
        ["open"]
    )

    high_column = find_column(
        ["high"]
    )

    low_column = find_column(
        ["low"]
    )

    close_column = find_column(
        [
            "close",
            "adjusted_close",
            "adj_close",
        ]
    )

    if (
        ticker_column is None
        or date_column is None
        or close_column is None
    ):

        raise RuntimeError(
            "prices_t1.csv no contiene "
            "ticker/date/close."
        )

    result = pd.DataFrame(
        {
            "ticker":
                frame[
                    ticker_column
                ]
                .astype(str)
                .str.upper()
                .str.strip(),

            "date":
                parse_dates(
                    frame[
                        date_column
                    ]
                ),

            "close":
                pd.to_numeric(
                    frame[
                        close_column
                    ],
                    errors="coerce",
                ),
        }
    )

    if (
        open_column is not None
        and high_column is not None
        and low_column is not None
    ):

        result[
            "open"
        ] = pd.to_numeric(
            frame[
                open_column
            ],
            errors="coerce",
        )

        result[
            "high"
        ] = pd.to_numeric(
            frame[
                high_column
            ],
            errors="coerce",
        )

        result[
            "low"
        ] = pd.to_numeric(
            frame[
                low_column
            ],
            errors="coerce",
        )

    else:

        result[
            "open"
        ] = np.nan

        result[
            "high"
        ] = np.nan

        result[
            "low"
        ] = np.nan

    return (
        result
        .drop_duplicates(
            [
                "ticker",
                "date",
            ]
        )
        .sort_values(
            [
                "ticker",
                "date",
            ]
        )
        .reset_index(
            drop=True
        )
    )


# =============================================================================
# STATUS
# =============================================================================


def load_status() -> dict:

    # Esta función NO se cachea porque la condición de sesión
    # abierta/cerrada depende también del reloj actual de Nueva York.

    signals = load_signals()

    try:

        status = core.data_status(
            signals
        )

    except Exception:

        latest = (
            signals[
                "reference_date"
            ].max()
        )

        status = {
            "market":
                latest,

            "baseline":
                latest,

            "semantic":
                latest,

            "prediction":
                latest,

            "aligned":
                True,
        }


    def normalized_status_date(
        key: str,
    ) -> pd.Timestamp:

        value = pd.to_datetime(
            status.get(
                key
            ),
            errors="coerce",
        )

        if pd.isna(
            value
        ):

            return pd.NaT

        return pd.Timestamp(
            value
        ).normalize()


    market_date = normalized_status_date(
        "market"
    )

    baseline_date = normalized_status_date(
        "baseline"
    )

    semantic_date = normalized_status_date(
        "semantic"
    )

    prediction_date = normalized_status_date(
        "prediction"
    )


    # ------------------------------------------------------------------------
    # ÚLTIMA SESIÓN CERRADA DEL MERCADO.
    #
    # La última sesión completamente cerrada constituye también la fecha
    # operacional esperada para las predicciones T+1.
    #
    # Ejemplo:
    #
    #   Market max     = 21-ago
    #   Baseline       = 20-ago
    #   Semantic       = 20-ago
    #   Hybrid         = 20-ago
    #
    # En ese caso el sistema está atrasado: después del cierre del 21-ago
    # debe existir una predicción con fecha de referencia 21-ago para la
    # siguiente sesión bursátil.
    #
    # La función expected_last_closed_market_date() ya evita exigir la
    # sesión actual mientras todavía se encuentra abierta.
    # ------------------------------------------------------------------------

    expected_market_date = (
        expected_last_closed_market_date()
        .normalize()
    )


    # ------------------------------------------------------------------------
    # TARGET OPERACIONAL ESPERADO.
    #
    # Baseline, semantic y prediction deben alcanzar la última sesión
    # bursátil completamente cerrada.
    # ------------------------------------------------------------------------

    expected_operational_date = (
        expected_market_date
    )


    # ------------------------------------------------------------------------
    # SESIÓN ACTUAL DE NUEVA YORK.
    # ------------------------------------------------------------------------

    now_ny = datetime.now(
        ZoneInfo(
            "America/New_York"
        )
    )

    current_session_date = pd.Timestamp(
        now_ny.date()
    ).normalize()


    market_session_in_progress = bool(
        _nasdaq_market_status(
            now_ny
        )[
            "session_in_progress"
        ]
    )


    raw_aligned = bool(
        status.get(
            "aligned",
            False,
        )
    )


    required_components = [
        baseline_date,
        semantic_date,
        prediction_date,
    ]


    components_available = all(
        pd.notna(
            value
        )
        for value
        in required_components
    )


    components_same_date = bool(
        components_available
        and len(
            {
                value
                for value
                in required_components
            }
        )
        == 1
    )


    # ------------------------------------------------------------------------
    # COHERENCIA OPERACIONAL.
    #
    # Para considerar el sistema actualizado:
    #
    # 1. baseline, semantic y prediction deben existir;
    # 2. los tres deben estar en la misma fecha;
    # 3. esa fecha debe coincidir con el target operacional del baseline;
    # 4. el mercado financiero debe cubrir al menos esa fecha.
    #
    # El mercado puede estar una sesión por delante sin provocar
    # artificialmente "Actualización pendiente".
    # ------------------------------------------------------------------------

    operationally_aligned = bool(
        components_same_date
        and pd.notna(
            expected_operational_date
        )
        and pd.notna(
            market_date
        )
        and prediction_date
        == expected_operational_date
        and semantic_date
        == expected_operational_date
        and market_date
        >= expected_operational_date
    )


    # ------------------------------------------------------------------------
    # ESTADO ATRASADO.
    #
    # Aquí "stale" significa que los componentes internos no están
    # alineados con la fecha operacional disponible.
    # ------------------------------------------------------------------------

    stale = bool(
        components_available
        and (
            semantic_date
            < expected_operational_date
            or
            prediction_date
            < expected_operational_date
        )
    )


    status[
        "raw_aligned"
    ] = raw_aligned

    status[
        "expected_market_date"
    ] = expected_market_date

    status[
        "expected_operational_date"
    ] = expected_operational_date

    status[
        "current_session_date"
    ] = current_session_date

    status[
        "closed_session_aligned"
    ] = operationally_aligned

    status[
        "market_session_in_progress"
    ] = market_session_in_progress

    status[
        "market_closed"
    ] = (
        not market_session_in_progress
    )

    status[
        "stale"
    ] = stale

    status[
        "fresh"
    ] = operationally_aligned

    status[
        "needs_update"
    ] = (
        not operationally_aligned
    )

    # Para la interfaz, aligned significa coherencia con
    # el target operacional seguro, no igualdad con
    # la última observación financiera disponible.
    status[
        "aligned"
    ] = operationally_aligned


    return status



def select_period_dates(
    ticker_history: pd.DataFrame,
    period: str,
) -> list[pd.Timestamp]:

    dates = (
        ticker_history[
            "reference_date"
        ]
        .dropna()
        .drop_duplicates()
        .sort_values()
    )

    if period == "Todo":

        return dates.tolist()

    return (
        dates
        .tail(
            PERIOD_SESSIONS[
                period
            ]
        )
        .tolist()
    )


# =============================================================================
# SIDEBAR
# =============================================================================

def render_sidebar() -> list[str]:

    # -----------------------------------------------------------------
    # LOGO PRINCIPAL
    #
    # Sin columnas intermedias: el logo utiliza directamente
    # todo el ancho disponible del sidebar.
    # -----------------------------------------------------------------

    if LOGO_PATH.exists():

        st.sidebar.image(
            str(
                LOGO_PATH
            ),
            width="stretch",
        )

    else:

        st.sidebar.markdown(
            "## 📈"
        )

    st.sidebar.markdown(
        '<div class="sidebar-subtitle">'
        'Predicción del próximo cierre'
        '</div>',
        unsafe_allow_html=True,
    )

    # -----------------------------------------------------------------
    # FILTRO
    # -----------------------------------------------------------------

    all_actions = st.sidebar.checkbox(
        "Todas las acciones",
        value=True,
        key="all_actions_checkbox_final",
    )

    if all_actions:

        selected = TICKERS.copy()

        st.sidebar.caption(
            "10 acciones seleccionadas"
        )

    else:

        selected = st.sidebar.multiselect(
            "Acciones a mostrar",
            options=TICKERS,
            default=[
                "AAPL",
            ],
            format_func=company_label,
            placeholder=(
                "Selecciona una o varias acciones"
            ),
            key="selected_actions_multiselect_final",
        )




    return selected



# =============================================================================
# SELECTOR DE JORNADA — INFORMACIÓN DIARIA
# =============================================================================


# =============================================================================
# DAILY HISTORICAL SNAPSHOT — UNIFIED HISTORY
# =============================================================================

@st.cache_data(
    show_spinner=False
)
def load_daily_information_history() -> pd.DataFrame:
    """
    Construye la vista diaria navegable utilizando la serie histórica
    unificada y validada.

    Fases:
      - Investigación histórica K20
      - Continuidad K20
      - Seguimiento operacional

    No recalcula predicciones y no modifica ningún artefacto.
    """

    history = (
        core.load_comparison_history()
        .copy()
    )

    required = {
        "ticker",
        "reference_date",
        "baseline_prediction",
        "hybrid_prediction",
        "actual_direction",
        "hybrid_configuration",
        "history_phase",
    }

    missing = (
        required
        - set(
            history.columns
        )
    )

    if missing:

        raise RuntimeError(
            "Histórico unificado incompleto. "
            f"Faltan columnas: {sorted(missing)}"
        )


    # ------------------------------------------------------------------------
    # NORMALIZACIÓN
    # ------------------------------------------------------------------------

    history[
        "ticker"
    ] = (
        history[
            "ticker"
        ]
        .astype(str)
        .str.upper()
        .str.strip()
    )

    history[
        "reference_date"
    ] = pd.to_datetime(
        history[
            "reference_date"
        ],
        format="mixed",
        errors="raise",
    ).dt.normalize()


    result = pd.DataFrame(
        {
            "ticker":
                history[
                    "ticker"
                ],

            "reference_date":
                history[
                    "reference_date"
                ],

            "baseline_predicted_direction":
                pd.to_numeric(
                    history[
                        "baseline_prediction"
                    ],
                    errors="coerce",
                ),

            "final_predicted_direction":
                pd.to_numeric(
                    history[
                        "hybrid_prediction"
                    ],
                    errors="coerce",
                ),

            "actual_direction":
                pd.to_numeric(
                    history[
                        "actual_direction"
                    ],
                    errors="coerce",
                ),

            "config_id":
                history[
                    "hybrid_configuration"
                ].astype(
                    "string"
                ),

            "history_phase":
                history[
                    "history_phase"
                ].astype(
                    "string"
                ),
        }
    )


    # ------------------------------------------------------------------------
    # SEÑAL SEMÁNTICA HISTÓRICA
    #
    # Para investigación K20 utilizamos k20_semantic_prediction
    # cuando está disponible en el histórico unificado.
    #
    # En continuidad K20, si el overlay modificó el baseline,
    # conocemos de forma segura la dirección efectiva del ajuste.
    # Si no lo modificó, NO inferimos una señal que no esté guardada.
    # ------------------------------------------------------------------------

    result[
        "semantic_prediction"
    ] = np.nan

    if (
        "k20_semantic_prediction"
        in history.columns
    ):

        k20_semantic = pd.to_numeric(
            history[
                "k20_semantic_prediction"
            ],
            errors="coerce",
        )

        # La misma columna contiene la señal K20 real
        # tanto para la investigación histórica como para
        # las 21 jornadas de continuidad reconstruidas as-of.
        k20_historical_mask = (
            result[
                "history_phase"
            ]
            .isin(
                [
                    "Investigación histórica",
                    "Continuidad K20",
                ]
            )
        )

        result.loc[
            k20_historical_mask,
            "semantic_prediction",
        ] = (
            k20_semantic.loc[
                k20_historical_mask
            ]
        )


    # Continuidad K20:
    # NO inferimos ya la existencia de señal a partir de
    # baseline != final.
    #
    # La señal semántica real procede directamente del
    # bridge enriquecido y fue propagada por el core.


    # ------------------------------------------------------------------------
    # EVIDENCIA / STATUS
    # ------------------------------------------------------------------------

    # Confidence histórica ya validada por el core.
    # No recalculamos ni inferimos niveles.
    if (
        "historical_confidence"
        in history.columns
    ):

        result[
            "selected_confidence"
        ] = (
            history[
                "historical_confidence"
            ]
            .astype("string")
            .str.strip()
            .str.lower()
        )

    else:

        result[
            "selected_confidence"
        ] = pd.Series(
            pd.NA,
            index=result.index,
            dtype="string",
        )

    resolved = (
        result[
            "actual_direction"
        ]
        .isin(
            [
                0,
                1,
            ]
        )
    )

    result[
        "outcome_status"
    ] = np.where(
        resolved,
        "RESOLVED",
        "PENDING_T1",
    )


    # ------------------------------------------------------------------------
    # OVERLAY OPERACIONAL
    #
    # Para las jornadas desde 10-ago-2026 utilizamos el fichero
    # operacional, porque contiene mayor detalle:
    # semantic_prediction, confidence, outcome_status, etc.
    # ------------------------------------------------------------------------

    operational = (
        load_signals()
        .copy()
    )

    if not operational.empty:

        operational[
            "ticker"
        ] = (
            operational[
                "ticker"
            ]
            .astype(str)
            .str.upper()
            .str.strip()
        )

        operational[
            "reference_date"
        ] = pd.to_datetime(
            operational[
                "reference_date"
            ],
            format="mixed",
            errors="raise",
        ).dt.normalize()


        keys = [
            "ticker",
            "reference_date",
        ]


        if operational.duplicated(
            keys
        ).any():

            raise RuntimeError(
                "Predicciones operacionales "
                "duplicadas ticker-fecha."
            )


        result_indexed = (
            result
            .set_index(
                keys
            )
        )

        operational_indexed = (
            operational
            .set_index(
                keys
            )
        )

        common = (
            result_indexed.index
            .intersection(
                operational_indexed.index
            )
        )


        overlay_columns = [
            "baseline_predicted_direction",
            "final_predicted_direction",
            "semantic_prediction",
            "selected_confidence",
            "outcome_status",
            "actual_direction",
            "config_id",
        ]


        for column in overlay_columns:

            if (
                column
                not in operational_indexed.columns
            ):

                continue

            result_indexed.loc[
                common,
                column,
            ] = (
                operational_indexed.loc[
                    common,
                    column,
                ]
                .to_numpy()
            )


        result = (
            result_indexed
            .reset_index()
        )


    # ------------------------------------------------------------------------
    # COBERTURA
    #
    # El calendario solo debe utilizar jornadas que tengan el universo
    # completo de 10 empresas.
    # ------------------------------------------------------------------------

    coverage = (
        result.groupby(
            "reference_date"
        )[
            "ticker"
        ]
        .nunique()
    )

    valid_dates = (
        coverage.loc[
            coverage.eq(
                len(
                    TICKERS
                )
            )
        ]
        .index
    )

    result = result.loc[
        result[
            "reference_date"
        ].isin(
            valid_dates
        )
    ].copy()


    if result.empty:

        raise RuntimeError(
            "No existen jornadas históricas "
            "completas para Información diaria."
        )


    if result.duplicated(
        [
            "ticker",
            "reference_date",
        ]
    ).any():

        raise RuntimeError(
            "La vista diaria histórica contiene "
            "duplicados ticker-fecha."
        )


    # ------------------------------------------------------------------------
    # CONTRATO DE CONTINUIDAD
    # ------------------------------------------------------------------------

    if (
        result[
            "baseline_predicted_direction"
        ]
        .isna()
        .any()
    ):

        raise RuntimeError(
            "Existen jornadas históricas "
            "sin predicción baseline."
        )


    if (
        result[
            "final_predicted_direction"
        ]
        .isna()
        .any()
    ):

        raise RuntimeError(
            "Existen jornadas históricas "
            "sin predicción final."
        )


    return (
        result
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




def render_daily_date_selector() -> pd.Timestamp:

    # ------------------------------------------------------------------------
    # FUENTE DE VERDAD:
    # histórico unificado de predicciones, NO únicamente signals operacional.
    # ------------------------------------------------------------------------

    history = (
        load_daily_information_history()
    )

    dates = (
        history[
            "reference_date"
        ]
        .dropna()
        .drop_duplicates()
        .sort_values()
        .tolist()
    )

    dates = [
        pd.Timestamp(
            value
        ).normalize()
        for value in dates
    ]

    if not dates:

        raise RuntimeError(
            "No existen jornadas históricas "
            "disponibles para consultar."
        )


    earliest = min(
        dates
    )

    latest = max(
        dates
    )

    available = set(
        dates
    )


    # ========================================================================
    # ESTADO PERSISTENTE
    # ========================================================================

    previous_latest = (
        st.session_state.get(
            "_daily_previous_latest"
        )
    )

    widget_value = (
        st.session_state.get(
            "daily_analysis_date"
        )
    )

    persisted_value = (
        st.session_state.get(
            "_daily_selected_date"
        )
    )


    # ------------------------------------------------------------------------
    # Una actualización explícita puede solicitar que el calendario salte
    # UNA SOLA VEZ a la última predicción disponible.
    #
    # pop() consume la bandera. Los reruns/refrescos posteriores vuelven
    # a respetar la fecha seleccionada manualmente por el usuario.
    # ------------------------------------------------------------------------

    force_latest_after_update = bool(
        st.session_state.pop(
            "_daily_force_latest_after_update",
            False,
        )
    )


    # ------------------------------------------------------------------------
    # Selección inicial
    # ------------------------------------------------------------------------

    if force_latest_after_update:

        candidate = latest

    elif widget_value is not None:

        candidate = (
            pd.Timestamp(
                widget_value
            ).normalize()
        )

    elif persisted_value is not None:

        candidate = (
            pd.Timestamp(
                persisted_value
            ).normalize()
        )

    else:

        candidate = latest


    # ------------------------------------------------------------------------
    # Si el usuario estaba viendo la última jornada y llega una nueva,
    # avanzamos automáticamente.
    # ------------------------------------------------------------------------

    if previous_latest is not None:

        previous_latest_date = (
            pd.Timestamp(
                previous_latest
            ).normalize()
        )

        if (
            candidate
            == previous_latest_date
            and latest
            != previous_latest_date
        ):

            candidate = latest


    # ------------------------------------------------------------------------
    # Protección ante valores antiguos de session_state.
    # ------------------------------------------------------------------------

    if candidate < earliest:

        candidate = earliest

    elif candidate > latest:

        candidate = latest


    # ------------------------------------------------------------------------
    # Sincronización de estados.
    # ------------------------------------------------------------------------

    st.session_state[
        "_daily_selected_date"
    ] = candidate.date()


    current_widget_value = (
        st.session_state.get(
            "daily_analysis_date"
        )
    )


    if (
        current_widget_value is None
        or
        pd.Timestamp(
            current_widget_value
        ).normalize()
        != candidate
    ):

        st.session_state[
            "daily_analysis_date"
        ] = candidate.date()


    st.session_state[
        "_daily_previous_latest"
    ] = latest.date()


    # ========================================================================
    # CALENDARIO
    # ========================================================================

    st.sidebar.markdown(
        "### Fecha de análisis"
    )


    # IMPORTANTE:
    # No usamos value= junto con key= porque el valor inicial ya vive
    # en st.session_state["daily_analysis_date"].
    #
    # Así conservamos el comportamiento histórico sin recuperar
    # el warning anterior de Streamlit.

    chosen = st.sidebar.date_input(
        "Jornada",
        min_value=earliest.date(),
        max_value=latest.date(),
        key="daily_analysis_date",
        format="DD/MM/YYYY",
        label_visibility="collapsed",
        help=(
            "Consulta cualquier jornada con "
            "predicciones disponibles desde "
            f"{earliest.strftime('%d/%m/%Y')}."
        ),
    )


    requested = (
        pd.Timestamp(
            chosen
        ).normalize()
    )


    st.session_state[
        "_daily_selected_date"
    ] = requested.date()


    # ========================================================================
    # DÍA BURSÁTIL EFECTIVO
    #
    # Se puede navegar por cualquier fecha dentro del rango.
    # Si se selecciona sábado, domingo, festivo o una fecha sin predicción,
    # mostramos la jornada con predicción inmediatamente anterior.
    # ========================================================================

    if requested in available:

        effective = requested

    else:

        previous_dates = [
            value
            for value in dates
            if value <= requested
        ]

        if previous_dates:

            effective = max(
                previous_dates
            )

        else:

            effective = earliest


        st.sidebar.caption(
            "No existe una jornada bursátil "
            "con predicción guardada para esa fecha. "
            "Se muestra "
            f"{format_date_es(effective)}."
        )


    # ========================================================================
    # INFORMACIÓN DE NAVEGACIÓN
    # ========================================================================

    if effective == latest:

        st.sidebar.caption(
            "Mostrando la última jornada disponible."
        )

    else:

        st.sidebar.caption(
            "Jornada seleccionada: "
            f"{format_date_es(effective)}."
        )




    return effective






# =============================================================================
# ACTUALIZACIÓN
# =============================================================================



# =============================================================================
# CACHE Y PROGRESO PERSISTENTE DEL PIPELINE
# =============================================================================

def _operational_manifest_version() -> int:

    from pathlib import Path

    root = (
        Path(__file__)
        .resolve()
        .parents[2]
    )

    manifest = (
        root
        / "manifests/runtime"
        / "daily_pipeline_manifest_t1.json"
    )

    if not manifest.exists():

        return 0

    try:

        return int(
            manifest.stat().st_mtime_ns
        )

    except Exception:

        return 0


def synchronize_operational_cache() -> None:

    version = (
        _operational_manifest_version()
    )

    key = (
        "_operational_manifest_cache_version"
    )

    previous = (
        st.session_state.get(
            key
        )
    )

    if previous != version:

        st.cache_data.clear()

        st.session_state[
            key
        ] = version


def _runtime_elapsed_seconds(
    value,
):

    from datetime import (
        datetime,
        timezone,
    )

    if not value:

        return None

    try:

        start = datetime.fromisoformat(
            str(
                value
            ).replace(
                "Z",
                "+00:00",
            )
        )

        if start.tzinfo is None:

            start = start.replace(
                tzinfo=timezone.utc
            )

        now = datetime.now(
            timezone.utc
        )

        return max(
            0.0,
            (
                now
                - start
            ).total_seconds(),
        )

    except Exception:

        return None


def _duration_text(
    seconds,
) -> str:

    if seconds is None:

        return "—"

    try:

        total = max(
            0,
            int(
                round(
                    float(
                        seconds
                    )
                )
            ),
        )

    except Exception:

        return "—"

    hours, remainder = divmod(
        total,
        3600,
    )

    minutes, seconds = divmod(
        remainder,
        60,
    )

    if hours:

        return (
            f"{hours:02d}:"
            f"{minutes:02d}:"
            f"{seconds:02d}"
        )

    return (
        f"{minutes:02d}:"
        f"{seconds:02d}"
    )



def _next_nasdaq_session_date(
    reference_date,
):
    """
    Siguiente sesión NASDAQ posterior a la
    fecha de referencia t.
    """

    value = pd.to_datetime(
        reference_date,
        errors="coerce",
    )

    if pd.isna(
        value
    ):

        return pd.NaT


    reference = pd.Timestamp(
        value
    ).normalize()


    calendar = mcal.get_calendar(
        "NASDAQ"
    )


    schedule = calendar.schedule(
        start_date=(
            reference
            + pd.Timedelta(
                days=1
            )
        ).date(),

        end_date=(
            reference
            + pd.Timedelta(
                days=14
            )
        ).date(),
    )


    if schedule.empty:

        return pd.NaT


    return pd.Timestamp(
        schedule.index[
            0
        ]
    ).normalize()


def _friendly_run_status(
    value,
) -> str:

    if value is None:

        return ""


    status = str(
        value
    ).strip().upper()


    labels = {
        "VALIDATED_UPDATE":
            "Actualización completada",

        "NO_UPDATE_NEEDED":
            "Sin cambios necesarios",

        "VALIDATED_SEMANTIC_OPERATIONAL_PROMOTION":
            "Señales semánticas actualizadas",

        "VALIDATED_CHAMPION_CHALLENGER":
            "Revisión completada",

        "VALIDATED_OPERATIONAL_PREDICTION":
            "Predicción actualizada",

        "VALIDATED_BASELINE_ASOF_NO_WRITE":
            "Verificación completada",

        "VALIDATED_SEMANTIC_IDENTITY_RESOLUTION":
            "Verificación semántica completada",

        "CANDIDATE_VALIDATED":
            "Validación completada",
    }


    if status in labels:

        return labels[
            status
        ]


    if status.startswith(
        "VALIDATED_"
    ):

        return "Validación completada"


    return "Completado"


def _runtime_seconds_between(
    start_value,
    end_value,
) -> float:

    start = pd.to_datetime(
        start_value,
        errors="coerce",
        utc=True,
    )

    end = pd.to_datetime(
        end_value,
        errors="coerce",
        utc=True,
    )


    if (
        pd.isna(
            start
        )
        or
        pd.isna(
            end
        )
    ):

        return 0.0


    return max(
        0.0,
        float(
            (
                end
                - start
            ).total_seconds()
        ),
    )



def _gdelt_completed_stage_detail(
    completed_at_utc=None,
) -> str:
    """
    Devuelve un resumen amigable de la última actualización
    GDELT correspondiente a la etapa completada.

    Ejemplo:
        155 noticias incorporadas · 12–13 sep

    Si no puede asociarse de forma segura el manifest a la
    ejecución mostrada, devuelve cadena vacía y la UI utiliza
    el texto genérico existente.
    """

    try:
        import json
        from pathlib import Path

        root = (
            Path(__file__)
            .resolve()
            .parents[2]
        )

        manifest_dir = (
            root
            / "manifests/runtime"
            / "gdelt_daily_updates"
        )

        manifests = sorted(
            manifest_dir.glob(
                "gdelt_daily_update_*.json"
            ),
            key=lambda path:
                path.stat().st_mtime,
        )

        if not manifests:
            return ""

        manifest_path = manifests[-1]

        manifest = json.loads(
            manifest_path.read_text(
                encoding="utf-8"
            )
        )

        # -------------------------------------------------------------
        # Evitar mostrar información de un manifest histórico que no
        # corresponda a la etapa que el usuario acaba de ejecutar.
        # -------------------------------------------------------------

        if completed_at_utc:

            manifest_created = (
                manifest.get(
                    "created_utc"
                )
            )

            if manifest_created:

                try:
                    stage_end = pd.Timestamp(
                        completed_at_utc
                    )

                    manifest_time = pd.Timestamp(
                        manifest_created
                    )

                    difference_seconds = abs(
                        (
                            stage_end
                            - manifest_time
                        ).total_seconds()
                    )

                    # Normalmente son solo unos segundos.
                    # 30 minutos da margen suficiente sin aceptar
                    # manifests claramente pertenecientes a otro run.
                    if difference_seconds > 1800:
                        return ""

                except Exception:
                    return ""

        status = str(
            manifest.get(
                "status",
                "",
            )
        ).strip().upper()

        if status != "VALIDATED_UPDATE":
            return ""

        delta = manifest.get(
            "delta",
            {},
        )

        try:
            new_news = int(
                delta.get(
                    "new_unique_news_id",
                    0,
                )
                or 0
            )
        except Exception:
            new_news = 0

        raw_dates = (
            manifest.get(
                "processed_dates",
                [],
            )
            or []
        )

        dates = []

        for value in raw_dates:

            try:
                date_value = (
                    pd.Timestamp(
                        value
                    )
                    .normalize()
                )

            except Exception:
                continue

            if date_value not in dates:
                dates.append(
                    date_value
                )

        dates = sorted(
            dates
        )

        months = {
            1: "ene",
            2: "feb",
            3: "mar",
            4: "abr",
            5: "may",
            6: "jun",
            7: "jul",
            8: "ago",
            9: "sep",
            10: "oct",
            11: "nov",
            12: "dic",
        }

        date_text = ""

        if len(dates) == 1:

            value = dates[0]

            date_text = (
                f"{value.day} "
                f"{months[value.month]}"
            )

        elif len(dates) >= 2:

            first = dates[0]
            last = dates[-1]

            same_month = (
                first.month
                == last.month
                and
                first.year
                == last.year
            )

            # Solo usamos rango si realmente son días consecutivos.
            consecutive = all(
                (
                    dates[index]
                    - dates[index - 1]
                ).days == 1
                for index in range(
                    1,
                    len(dates),
                )
            )

            if (
                same_month
                and consecutive
            ):

                date_text = (
                    f"{first.day}"
                    "–"
                    f"{last.day} "
                    f"{months[first.month]}"
                )

            else:

                formatted_dates = [
                    (
                        f"{value.day} "
                        f"{months[value.month]}"
                    )
                    for value in dates
                ]

                date_text = ", ".join(
                    formatted_dates
                )

        if new_news > 0:

            noun = (
                "noticia incorporada"
                if new_news == 1
                else "noticias incorporadas"
            )

            message = (
                f"{new_news:,} "
                f"{noun}"
            ).replace(
                ",",
                ".",
            )

        else:

            message = (
                "Sin noticias nuevas"
            )

        if date_text:

            message += (
                f" · {date_text}"
            )

        return message

    except Exception:
        # La información enriquecida es exclusivamente visual.
        # Nunca debe impedir que funcione el dashboard.
        return ""


def _render_completed_stages(
    completed,
) -> None:

    if not isinstance(
        completed,
        list,
    ):

        return


    for item in completed:

        if not isinstance(
            item,
            dict,
        ):

            continue


        name = str(
            item.get(
                "name",
                "Etapa",
            )
        )


        duration = (
            _duration_text(
                item.get(
                    "duration_seconds"
                )
            )
        )


        failed = bool(
            item.get(
                "failed",
                False,
            )
        )


        friendly_status = (
            _friendly_run_status(
                item.get(
                    "run_status"
                )
            )
        )

        # Para GDELT mostramos qué cambió realmente,
        # no solo el estado técnico VALIDATED_UPDATE.
        if (
            "GDELT"
            in name.upper()
            and
            str(
                item.get(
                    "run_status",
                    ""
                )
            ).strip().upper()
            == "VALIDATED_UPDATE"
        ):

            gdelt_detail = (
                _gdelt_completed_stage_detail(
                    item.get(
                        "completed_at_utc"
                    )
                )
            )

            if gdelt_detail:
                friendly_status = (
                    gdelt_detail
                )


        suffix = (
            f" · {friendly_status}"
            if friendly_status
            else ""
        )


        symbol = (
            "✗"
            if failed
            else "✓"
        )


        st.markdown(
            f"{symbol} {name} · "
            f"`{duration}`"
            f"{suffix}"
        )





def _runtime_progress_date_label(
    value,
) -> str:

    if not value:

        return ""

    try:

        date = pd.to_datetime(
            value,
            errors="raise",
        )

        months = {
            1: "ene",
            2: "feb",
            3: "mar",
            4: "abr",
            5: "may",
            6: "jun",
            7: "jul",
            8: "ago",
            9: "sep",
            10: "oct",
            11: "nov",
            12: "dic",
        }

        return (
            f"{date.day:02d} "
            f"{months[date.month]} "
            f"{date.year}"
        )

    except Exception:

        return str(
            value
        )


def _runtime_activity_label(
    stage_name,
) -> str:

    stage = str(
        stage_name
        or ""
    ).upper()

    if stage.startswith(
        "1."
    ):

        return "Datos financieros"

    if stage.startswith(
        "2."
    ):

        return "Noticias GDELT"

    if stage.startswith(
        "3."
    ):

        return "NewsAPI complementario"

    if stage.startswith(
        "4."
    ):

        return "Baseline"

    if stage.startswith(
        '5A.'
    ):

        return "Promoción semántica"

    if stage.startswith(
        '5B.'
    ):

        return "Champion–challenger"

    if stage.startswith(
        '5C.'
    ):

        return "Predicción híbrida"

    if stage.startswith(
        "7."
    ):

        return "Champion–challenger"

    if stage.startswith(
        '6A.'
    ):

        return "Validación baseline"

    if stage.startswith(
        '6B.'
    ):

        return "Validación semántica"

    if stage.startswith(
        '6C.'
    ):

        return "Validación híbrida"

    return (
        str(
            stage_name
            or "Preparando actualización"
        )
    )


def _runtime_progress_percentage(
    runtime: dict,
) -> int:
    """
    Porcentaje únicamente visual para reconstruir
    la barra después de F5.

    No controla el pipeline ni ninguna decisión
    operacional.
    """

    stage = str(
        runtime.get(
            "current_stage"
        )
        or ""
    ).upper()


    # Etapas previas al ciclo por jornada.

    if stage.startswith(
        "1."
    ):

        return 5

    if stage.startswith(
        "2."
    ):

        return 15

    if stage.startswith(
        "3."
    ):

        return 22

    if stage.startswith(
        "4."
    ):

        return 30


    # Ciclo cronológico.

    try:

        current_index = int(
            runtime.get(
                "current_index"
            )
        )

        total_dates = int(
            runtime.get(
                "total_dates"
            )
        )

    except Exception:

        current_index = None
        total_dates = None


    if (
        current_index
        and total_dates
        and total_dates > 0
    ):

        if stage.startswith(
            '5A.'
        ):

            fraction = 0.15

        elif stage.startswith(
            '5B.'
        ):

            fraction = 0.70

        elif stage.startswith(
            '5C.'
        ):

            fraction = 0.95

        else:

            fraction = 0.0


        overall = (
            (
                current_index
                - 1
                + fraction
            )
            / total_dates
        )

        value = (
            30
            + round(
                58
                * overall
            )
        )

        return max(
            30,
            min(
                88,
                int(
                    value
                ),
            ),
        )


    # Etapas finales.

    if stage.startswith(
        "7."
    ):

        return 91

    if stage.startswith(
        '6A.'
    ):

        return 94

    if stage.startswith(
        '6B.'
    ):

        return 97

    if stage.startswith(
        '6C.'
    ):

        return 99


    return 2



def _runtime_accumulated_activity_times(
    runtime: dict,
) -> dict:

    totals = {}


    completed = runtime.get(
        "completed_stages",
        []
    )


    if not isinstance(
        completed,
        list,
    ):

        completed = []


    # ------------------------------------------------------------------
    # Preparación: desde el inicio del runtime
    # hasta el inicio de la primera etapa.
    # ------------------------------------------------------------------

    first_stage_started = None


    for item in completed:

        if not isinstance(
            item,
            dict,
        ):

            continue


        value = item.get(
            "started_at_utc"
        )


        if value:

            first_stage_started = value
            break


    if (
        first_stage_started is None
        and runtime.get(
            "current_stage_started_at_utc"
        )
    ):

        first_stage_started = runtime.get(
            "current_stage_started_at_utc"
        )


    preparation = (
        _runtime_seconds_between(
            runtime.get(
                "started_at_utc"
            ),
            first_stage_started,
        )
    )


    if preparation > 0:

        totals[
            "Preparación"
        ] = preparation


    # ------------------------------------------------------------------
    # Etapas terminadas.
    # ------------------------------------------------------------------

    for item in completed:

        if not isinstance(
            item,
            dict,
        ):

            continue


        label = (
            _runtime_activity_label(
                item.get(
                    "name"
                )
            )
        )


        try:

            duration = float(
                item.get(
                    "duration_seconds",
                    0.0,
                )
                or 0.0
            )

        except Exception:

            duration = 0.0


        totals[
            label
        ] = (
            totals.get(
                label,
                0.0,
            )
            + duration
        )


    # ------------------------------------------------------------------
    # Actividad que sigue en ejecución.
    # ------------------------------------------------------------------

    state = str(
        runtime.get(
            "effective_status"
        )
        or runtime.get(
            "status"
        )
        or ""
    ).upper()


    current_stage = runtime.get(
        "current_stage"
    )


    if (
        state == "RUNNING"
        and current_stage
    ):

        current_label = (
            _runtime_activity_label(
                current_stage
            )
        )


        current_elapsed = (
            _runtime_elapsed_seconds(
                runtime.get(
                    "current_stage_started_at_utc"
                )
            )
        )


        totals[
            current_label
        ] = (
            totals.get(
                current_label,
                0.0,
            )
            + current_elapsed
        )


    return totals




def _runtime_format_elapsed_hms(
    seconds,
) -> str:
    """
    Formato HH:MM:SS para el panel persistente.

    Replica el formato visual del panel original
    sin depender de helpers locales de run_update().
    """

    try:

        total_seconds = max(
            0,
            int(
                float(
                    seconds
                    or 0.0
                )
            ),
        )

    except Exception:

        total_seconds = 0


    hours = (
        total_seconds
        // 3600
    )

    minutes = (
        (
            total_seconds
            % 3600
        )
        // 60
    )

    remaining_seconds = (
        total_seconds
        % 60
    )


    return (
        f"{hours:02d}:"
        f"{minutes:02d}:"
        f"{remaining_seconds:02d}"
    )



def _runtime_stage_message(
    stage: str,
) -> str:
    """
    Descripción amigable de la etapa persistida.

    Se utiliza al reconstruir el progreso después de F5,
    cuando el callback visual original ya no está disponible.
    """

    text = str(
        stage
        or ""
    ).strip()

    upper = text.upper()

    rules = [
        (
            '1. ACTUALIZACIÓN FINANCIERA · YAHOO FINANCE',
            "Actualizando y validando los datos financieros.",
        ),
        (
            '2. ACTUALIZACIÓN DE NOTICIAS · GDELT',
            "Consultando y consolidando las noticias GDELT.",
        ),
        (
            '3. NOTICIAS COMPLEMENTARIAS · NEWSAPI',
            "Revisando las fuentes complementarias de noticias.",
        ),
        (
            "4. ACTUALIZACIÓN BASELINE",
            "Actualizando la predicción del baseline financiero.",
        ),
        (
            '5A. PROMOCIÓN SEMÁNTICA',
            "Construyendo y promoviendo el estado semántico de la jornada.",
        ),
        (
            '5B. CHAMPION',
            "Evaluando la configuración champion–challenger vigente.",
        ),
        (
            '5C. PREDICCIÓN HÍBRIDA',
            "Generando la predicción híbrida de la jornada.",
        ),
        (
            "7. CHAMPION",
            "Verificando el estado final champion–challenger.",
        ),
        (
            '6A. VALIDACIÓN BASELINE',
            "Verificando la integridad temporal del baseline.",
        ),
        (
            '6B. VALIDACIÓN SEMÁNTICA',
            "Verificando la alineación del estado semántico.",
        ),
        (
            '6C. VALIDACIÓN HYBRID',
            "Comprobando que no existan gaps en la predicción híbrida.",
        ),
    ]

    for prefix, message in rules:

        if upper.startswith(
            prefix
        ):
            return message

    if text:

        return (
            "Procesando la etapa operacional actual."
        )

    return (
        "Preparando la actualización."
    )


def _render_persistent_progress_original_style(
    runtime: dict,
) -> None:
    """
    Reconstruye después de F5 el mismo tipo de
    panel utilizado por run_update():

    - barra de progreso;
    - estado/actividad;
    - Jornada X de Y;
    - Tiempo total;
    - Actividad actual;
    - tiempos acumulados por actividad.
    """

    stage = str(
        runtime.get(
            "current_stage"
        )
        or "Preparando actualización"
    )

    activity = (
        _runtime_activity_label(
            stage
        )
    )

    percentage = (
        _runtime_progress_percentage(
            runtime
        )
    )


    # ------------------------------------------------------------------
    # BARRA DE PROGRESO — MISMO CONCEPTO DEL PANEL ORIGINAL
    # ------------------------------------------------------------------

    st.progress(
        int(
            percentage
        ),
        text=activity,
    )


    # ------------------------------------------------------------------
    # JORNADA / ESTADO
    # ------------------------------------------------------------------

    current_date = (
        runtime.get(
            "current_reference_date"
        )
    )

    current_index = (
        runtime.get(
            "current_index"
        )
    )

    total_dates = (
        runtime.get(
            "total_dates"
        )
    )


    heading = (
        "**Actualización operacional**"
    )


    try:

        current_index_int = int(
            current_index
        )

        total_dates_int = int(
            total_dates
        )

    except Exception:

        current_index_int = None
        total_dates_int = None


    if (
        current_index_int
        and total_dates_int
        and current_date
    ):

        heading = (
            "**Actualización operacional · "
            f"Jornada {current_index_int} "
            f"de {total_dates_int} · "
            f"{_runtime_progress_date_label(current_date)}"
            "**"
        )

    elif (
        total_dates_int
        and total_dates_int > 0
    ):

        heading = (
            "**Actualización operacional · "
            f"{total_dates_int} jornada"
            f"{'s' if total_dates_int != 1 else ''} "
            "por procesar**"
        )


    persistent_message = (
        _runtime_stage_message(
            stage
        )
    )

    st.markdown(
        (
            f"{heading}  \n"
            f"**{activity}** · "
            f"{persistent_message}"
        )
    )


    # ------------------------------------------------------------------
    # CRONÓMETROS — MISMO DISEÑO DEL PANEL ORIGINAL
    # ------------------------------------------------------------------

    total_elapsed = (
        _runtime_elapsed_seconds(
            runtime.get(
                "started_at_utc"
            )
        )
    )

    activity_elapsed = (
        _runtime_elapsed_seconds(
            runtime.get(
                "current_stage_started_at_utc"
            )
        )
    )


    timer_total_col, timer_activity_col = (
        st.columns(
            2
        )
    )


    with timer_total_col:

        st.metric(
            "Tiempo transcurrido",
            _runtime_format_elapsed_hms(
                total_elapsed
            ),
        )


    with timer_activity_col:

        st.metric(
            "Actividad actual",
            _runtime_format_elapsed_hms(
                activity_elapsed
            ),
        )


    # ------------------------------------------------------------------
    # TIEMPO ACUMULADO POR ACTIVIDAD
    # ------------------------------------------------------------------

    timings = (
        _runtime_accumulated_activity_times(
            runtime
        )
    )


    if timings:

        timing_parts = []

        for label, elapsed in timings.items():

            timing_parts.append(
                (
                    f"**{label}:** "
                    f"`{_runtime_format_elapsed_hms(elapsed)}`"
                )
            )


        st.markdown(
            (
                "**Tiempo transcurrido por actividad**  \n"
                + " · ".join(
                    timing_parts
                )
            )
        )


    # ------------------------------------------------------------------
    # INFORMACIÓN PERSISTENTE ADICIONAL
    # ------------------------------------------------------------------

    st.caption(
        "Proceso activo"
    )






def _dashboard_ui_state_path():

    from pathlib import Path

    return (
        Path(
            core.STATE_DIR
        )
        / "dashboard_ui_state.json"
    )


def _runtime_result_run_id(
    runtime: dict,
) -> str:

    state = str(
        runtime.get(
            "effective_status"
        )
        or
        runtime.get(
            "status"
        )
        or ""
    ).upper()

    if state != "COMPLETED":

        return ""

    started = str(
        runtime.get(
            "started_at_utc"
        )
        or ""
    )

    completed = str(
        runtime.get(
            "completed_at_utc"
        )
        or ""
    )

    if not completed:

        return ""

    return (
        started
        + "|"
        + completed
    )


def _load_dismissed_update_run_id() -> str:

    import json

    path = (
        _dashboard_ui_state_path()
    )

    if not path.is_file():

        return ""

    try:

        payload = json.loads(
            path.read_text(
                encoding="utf-8"
            )
        )

    except Exception:

        return ""

    if not isinstance(
        payload,
        dict,
    ):

        return ""

    return str(
        payload.get(
            "dismissed_update_run_id"
        )
        or ""
    )


def _dismiss_update_run_id(
    run_id: str,
) -> None:

    import json

    value = str(
        run_id
        or ""
    )

    if not value:

        return

    path = (
        _dashboard_ui_state_path()
    )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_name(
        path.name
        + ".tmp"
    )

    payload = {
        "schema_version": 1,
        "dismissed_update_run_id":
            value,
    }

    temporary.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    temporary.replace(
        path
    )


def _format_runtime_completed_local(
    value,
) -> str:

    from datetime import datetime, timezone
    from zoneinfo import ZoneInfo

    raw = str(
        value
        or ""
    ).strip()

    if not raw:

        return "fecha no disponible"

    try:

        timestamp = datetime.fromisoformat(
            raw.replace(
                "Z",
                "+00:00",
            )
        )

        if timestamp.tzinfo is None:

            timestamp = timestamp.replace(
                tzinfo=timezone.utc
            )

        local = timestamp.astimezone(
            ZoneInfo(
                "America/Mexico_City"
            )
        )

    except Exception:

        return raw

    months = {
        1: "ene",
        2: "feb",
        3: "mar",
        4: "abr",
        5: "may",
        6: "jun",
        7: "jul",
        8: "ago",
        9: "sep",
        10: "oct",
        11: "nov",
        12: "dic",
    }

    return (
        f"{local.day} "
        f"{months[local.month]} "
        f"{local.year} · "
        f"{local:%H:%M} h"
    )


@st.fragment(
    run_every="1s"
)
def render_runtime_progress() -> None:

    reader = getattr(
        core,
        "get_runtime_status",
        None,
    )

    if not callable(
        reader
    ):

        return


    runtime = (
        reader()
    )

    state = str(
        runtime.get(
            "effective_status",
            "IDLE",
        )
    ).upper()
    # _suppress_previous_runtime_result_v1
    # Durante el breve intervalo entre solicitar una nueva ejecución
    # y recibir RUNNING del runtime, no debe mostrarse el resultado
    # terminal perteneciente a la ejecución anterior.
    update_cycle_active = bool(
        st.session_state.get(
            "_update_requested",
            False,
        )
        or
        st.session_state.get(
            "_update_running",
            False,
        )
    )

    if (
        update_cycle_active
        and
        state != "RUNNING"
    ):
        # _runtime_transition_clear_v1
        # El nuevo ciclo ya fue solicitado pero el runtime todavía
        # conserva brevemente el estado terminal anterior.
        #
        # Emitimos un elemento real de altura cero para que Streamlit
        # sustituya inmediatamente el contenido visual anterior del
        # fragmento en vez de dejarlo marcado como stale/oscurecido.
        st.markdown(
            (
                '<div '
                'data-runtime-transition-clear="1" '
                'style="height:0; margin:0; padding:0;">'
                '</div>'
            ),
            unsafe_allow_html=True,
        )

        return


    previous_state = (
        st.session_state.get(
            "_runtime_previous_state"
        )
    )


    # =====================================================================
    # RUNNING
    #
    # Registrar que ESTA sesión de Streamlit ha
    # observado la ejecución en curso. Esto permite
    # distinguir una ejecución actual de un runtime
    # histórico encontrado al abrir la aplicación.
    # =====================================================================

    if state == "RUNNING":

        st.session_state[
            "_runtime_previous_state"
        ] = "RUNNING"

        st.session_state[
            "_runtime_seen_running_this_session"
        ] = True

        _render_persistent_progress_original_style(
            runtime
        )

        return


    # =====================================================================
    # TRANSICIÓN A ESTADO FINAL
    # =====================================================================

    if (
        previous_state
        == "RUNNING"
        and state
        in {
            "COMPLETED",
            "FAILED",
            "INTERRUPTED",
        }
    ):

        st.session_state[
            "_runtime_previous_state"
        ] = state

        st.cache_data.clear()

        st.rerun()

        return


    st.session_state[
        "_runtime_previous_state"
    ] = state


    # =====================================================================
    # ÚLTIMA EJECUCIÓN COMPLETADA
    #
    # Los tiempos se muestran únicamente si esta
    # sesión:
    #
    # 1) observó el runtime en RUNNING, por ejemplo
    #    después de F5 durante una actualización; o
    #
    # 2) acaba de completar una actualización mediante
    #    run_update(), que registra _last_update_summary.
    #
    # Abrir la app con un runtime histórico COMPLETED
    # ya no muestra este bloque.
    # =====================================================================

    if state == "COMPLETED":

        runtime_completed = str(
            runtime.get(
                "completed_at_utc"
            )
            or ""
        )

        runtime_run_id = (
            _runtime_result_run_id(
                runtime
            )
        )

        dismissed_run_id = (
            _load_dismissed_update_run_id()
        )

        show_completed_result = bool(
            runtime_completed
            and
            runtime_run_id
            != dismissed_run_id
        )

        if show_completed_result:

            completed_at_label = (
                _format_runtime_completed_local(
                    runtime_completed
                )
            )

            duration = (
                _duration_text(
                    runtime.get(
                        "duration_seconds"
                    )
                )
            )

            completed = runtime.get(
                "completed_stages",
                [],
            )

            with st.container(
                border=True,
            ):

                status_column, close_column = (
                    st.columns(
                        [
                            11,
                            1,
                        ],
                        vertical_alignment="center",
                    )
                )

                with status_column:

                    st.markdown(
                        "✅ **Proceso completado correctamente.**"
                    )

                with close_column:

                    st.button(
                        "✕",
                        key="dismiss_completed_update_result",
                        help=(
                            "Ocultar el resultado "
                            "de esta actualización."
                        ),
                        type="secondary",
                        width="stretch",
                        on_click=_dismiss_update_run_id,
                        args=(
                            runtime_run_id,
                        ),
                    )

                with st.expander(
                    (
                        "⏱ Detalle de esta actualización "
                        f"({completed_at_label})"
                    ),
                    expanded=False,
                ):

                    st.caption(
                        "Tiempo transcurrido total: "
                        f"{duration}"
                    )

                    if (
                        isinstance(
                            completed,
                            list,
                        )
                        and
                        completed
                    ):

                        _render_completed_stages(
                            completed
                        )

                    else:

                        st.caption(
                            "La ejecución terminó "
                            "sin etapas detalladas."
                        )





    # =====================================================================
    # FAILED
    # =====================================================================

    elif state == "FAILED":

        st.error(
            "La última actualización terminó "
            "con un error."
        )

        error = runtime.get(
            "last_error"
        )

        if error:

            with st.expander(
                "Ver detalle del error"
            ):

                st.code(
                    str(
                        error
                    )[-5000:]
                )


        completed = runtime.get(
            "completed_stages",
            []
        )

        if completed:

            with st.expander(
                "Etapas ejecutadas antes "
                "del error"
            ):

                _render_completed_stages(
                    completed
                )


    # =====================================================================
    # INTERRUPTED
    # =====================================================================

    elif state == "INTERRUPTED":

        st.warning(
            "⚠️ La última actualización quedó "
            "interrumpida. El proceso registrado "
            "ya no está activo."
        )

        completed = runtime.get(
            "completed_stages",
            []
        )

        if completed:

            with st.expander(
                "Etapas completadas antes "
                "de la interrupción"
            ):

                _render_completed_stages(
                    completed
                )






def run_update() -> None:



    runtime_reader = getattr(
        core,
        "get_runtime_status",
        None,
    )

    if callable(
        runtime_reader
    ):

        runtime_now = (
            runtime_reader()
        )

        if (
            str(
                runtime_now.get(
                    "effective_status",
                    ""
                )
            ).upper()
            == "RUNNING"
        ):

            st.info(
                "Ya existe una actualización "
                "operacional en curso."
            )

            return
    runner = getattr(
        core,
        "run_refresh_pipeline",
        None,
    )


    def format_elapsed(
        seconds,
    ) -> str:

        try:

            seconds = max(
                0,
                int(
                    round(
                        float(
                            seconds
                        )
                    )
                ),
            )

        except Exception:

            seconds = 0

        hours, remainder = divmod(
            seconds,
            3600,
        )

        minutes, secs = divmod(
            remainder,
            60,
        )

        return (
            f"{hours:02d}:"
            f"{minutes:02d}:"
            f"{secs:02d}"
        )


    def save_summary(
        result: dict,
    ) -> None:

        st.session_state[
            "_last_update_summary"
        ] = {
            "total_seconds":
                float(
                    result.get(
                        "total_seconds",
                        0.0,
                    )
                    or 0.0
                ),

            "activities":
                dict(
                    result.get(
                        "activity_timings",
                        {},
                    )
                    or {}
                ),

            "dates":
                list(
                    result.get(
                        "processed_dates",
                        [],
                    )
                    or []
                ),
        }


    if not callable(
        runner
    ):

        st.session_state[
            "update_message"
        ] = (
            "El proceso de actualización "
            "no está disponible."
        )

        st.session_state[
            "_last_update_error_detail"
        ] = (
            "core.run_refresh_pipeline "
            "no está disponible."
        )

        st.rerun()

        return


    # =====================================================================
    # ELEMENTOS VISUALES
    # =====================================================================

    progress_bar = st.progress(
        2,
        text="Preparando la actualización...",
    )

    status_placeholder = (
        st.empty()
    )

    timer_total_col, timer_activity_col = (
        st.columns(
            2
        )
    )

    with timer_total_col:

        total_timer = st.empty()

    with timer_activity_col:

        activity_timer = st.empty()

    activity_times_placeholder = (
        st.empty()
    )


    total_timer.metric(
        "Tiempo transcurrido",
        "00:00:00",
    )

    activity_timer.metric(
        "Actividad actual",
        "00:00:00",
    )


    def update_progress(
        percentage: int,
        message: str,
    ) -> None:

        progress_bar.progress(
            int(
                percentage
            ),
            text=message,
        )


    def update_status(
        status: dict,
    ) -> None:

        current_date = (
            status.get(
                "current_date"
            )
        )

        current_index = (
            status.get(
                "current_index"
            )
        )

        total_dates = (
            status.get(
                "total_dates"
            )
        )

        activity = (
            status.get(
                "activity",
                "Preparación",
            )
        )

        message = (
            status.get(
                "message",
                "",
            )
        )


        date_label = ""

        if current_date:

            try:

                date_label = (
                    pd.Timestamp(
                        current_date
                    )
                    .strftime(
                        "%d/%m/%Y"
                    )
                )

            except Exception:

                date_label = str(
                    current_date
                )


        if (
            current_index
            and
            total_dates
            and
            date_label
        ):

            heading = (
                f"**Jornada "
                f"{current_index} de "
                f"{total_dates} · "
                f"{date_label}**"
            )

        elif date_label:

            heading = (
                f"**Jornada "
                f"{date_label}**"
            )

        else:

            heading = (
                "**Actualización operacional**"
            )


        status_placeholder.markdown(
            (
                f"{heading}  \n"
                f"**{activity}** · "
                f"{message}"
            )
        )


        total_timer.metric(
            "Tiempo transcurrido",
            format_elapsed(
                status.get(
                    "total_elapsed",
                    0.0,
                )
            ),
        )

        activity_timer.metric(
            "Actividad actual",
            format_elapsed(
                status.get(
                    "activity_elapsed",
                    0.0,
                )
            ),
        )


        timings = dict(
            status.get(
                "activity_timings",
                {},
            )
            or {}
        )


        if timings:

            timing_parts = []

            for (
                label,
                elapsed,
            ) in timings.items():

                timing_parts.append(
                    (
                        f"**{label}:** "
                        f"`{format_elapsed(elapsed)}`"
                    )
                )

            activity_times_placeholder.markdown(
                (
                    "**Tiempo transcurrido por actividad**  \n"
                    + " · ".join(
                        timing_parts
                    )
                )
            )


    # =====================================================================
    # EJECUCIÓN
    # =====================================================================

    result = runner(
        progress_callback=
            update_progress,

        status_callback=
            update_status,
    )


    stdout = str(
        result.get(
            "stdout",
            "",
        )
    )

    stderr = str(
        result.get(
            "stderr",
            "",
        )
    )


    save_summary(
        result
    )


    # =====================================================================
    # ERROR
    # =====================================================================

    if not result.get(
        "ok",
        False,
    ):

        progress_bar.progress(
            100,
            text=(
                "La comprobación no pudo "
                "completarse."
            ),
        )

        st.session_state[
            "update_message"
        ] = (
            "No se pudo completar "
            "la comprobación de datos."
        )

        st.session_state[
            "_last_update_error_detail"
        ] = (
            (
                stdout[
                    -10000:
                ]
                if stdout
                else ""
            )
            + (
                "\n\n"
                + stderr[
                    -10000:
                ]
                if stderr
                else ""
            )
        ).strip()

        st.rerun()

        return


    st.session_state.pop(
        "_last_update_error_detail",
        None,
    )


    # =====================================================================
    # CASO 1: NO HABÍA ACTUALIZACIÓN PENDIENTE
    # =====================================================================

    if (
        "RUN_STATUS: NO_UPDATE_NEEDED"
        in stdout
    ):

        progress_bar.progress(
            100,
            text=(
                "Comprobación completada."
            ),
        )

        st.cache_data.clear()

        st.session_state[
            "_daily_force_latest_after_update"
        ] = True

        st.session_state[
            "update_message"
        ] = (
            "Comprobación completada. "
            "Los datos ya estaban actualizados."
        )


        st.rerun()

        return


    # =====================================================================
    # CASO 2: ACTUALIZACIÓN OPERACIONAL VALIDADA
    # =====================================================================

    if (
        "RUN_STATUS: VALIDATED_OPERATIONAL_UPDATE"
        in stdout
    ):

        progress_bar.progress(
            100,
            text=(
                "Actualización completada."
            ),
        )

        st.cache_data.clear()

        st.session_state[
            "_daily_force_latest_after_update"
        ] = True

        st.session_state[
            "update_message"
        ] = (
            "Actualización completada correctamente."
        )


        st.rerun()

        return


    # =====================================================================
    # CASO 3: TERMINÓ SIN ERROR PERO EL ESTADO FINAL NO FUE IDENTIFICADO
    # =====================================================================

    progress_bar.progress(
        100,
        text="Proceso completado.",
    )

    st.cache_data.clear()

    st.session_state[
        "_daily_force_latest_after_update"
    ] = True

    st.session_state[
        "update_message"
    ] = (
        "El proceso terminó correctamente, "
        "pero no se pudo identificar "
        "el estado final."
    )

    st.session_state[
        "_last_update_warning_detail"
    ] = stdout[
        -10000:
    ]

    st.rerun()



def render_header(
    selected_date: pd.Timestamp | None = None,
) -> None:

    spacer, academic = st.columns(
        [
            3.2,
            2.8,
        ],
        vertical_alignment="center",
    )

    with academic:

        st.caption(
            "UPMH · Maestría en Inteligencia Artificial · "
            "Carlos Cosa del Valle"
        )

    st.markdown(
        '<div class="app-title">'
        'Predicción bursátil con inteligencia artificial'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="app-subtitle">'
        'Una lectura sencilla del próximo cierre: '
        'qué indica el mercado, qué aporta la información reciente '
        'y cuál es la decisión resultante.'
        '</div>',
        unsafe_allow_html=True,
    )

    status = load_status()

    left, right = st.columns(
        [
            4.6,
            1.4,
        ],
        vertical_alignment="top",
    )

    with left:

        if status[
            "fresh"
        ]:

            css_class = "status-fresh"

            session_date = status.get(
                "current_session_date",
                status.get(
                    "market"
                ),
            )

            session_label = (
                "en curso"
                if status.get(
                    "market_session_in_progress",
                    False,
                )
                else "cerrada"
            )

            status_text = (
                '<div style="'
                'display:grid;'
                'grid-template-columns:auto minmax(0,1fr);'
                'column-gap:.35em;'
                'align-items:start;'
                'width:100%;'
                '">'
                '<span>✓</span>'
                '<div style="min-width:0;">'
                '<div>'
                + (
                    (
                        'Sesión '
                        + format_date_es(
                            session_date
                        )
                        + ' en curso'
                    )
                    if status.get(
                        "market_session_in_progress",
                        False,
                    )
                    else 'Mercado cerrado'
                )
                + '</div>'
                '<div>'
                'Información disponible hasta '
                + format_date_es(
                    status.get(
                        "prediction"
                    )
                )
                + '</div>'
                '</div>'
                '</div>'
            )

        elif status[
            "stale"
        ]:

            css_class = "status-stale"

            session_date = status.get(
                "current_session_date",
                status.get(
                    "market"
                ),
            )

            session_label = (
                "en curso"
                if status.get(
                    "market_session_in_progress",
                    False,
                )
                else "cerrada"
            )

            status_text = (
                '<div style="'
                'display:grid;'
                'grid-template-columns:auto minmax(0,1fr);'
                'column-gap:.35em;'
                'align-items:start;'
                'width:100%;'
                '">'
                '<span>●</span>'
                '<div style="min-width:0;">'
                '<div>'
                'Actualización pendiente · '
                + (
                    (
                        'Sesión '
                        + format_date_es(
                            session_date
                        )
                        + ' en curso'
                    )
                    if status.get(
                        "market_session_in_progress",
                        False,
                    )
                    else 'Mercado cerrado'
                )
                + '</div>'
                '<div>'
                'Información disponible hasta '
                + format_date_es(
                    status.get(
                        "prediction"
                    )
                )
                + '</div>'
                '</div>'
                '</div>'
            )

        else:

            css_class = "status-warning"

            status_text = (
                "● Los componentes requieren sincronización"
            )

            if status.get(
                "market_session_in_progress",
                False,
            ):

                status_text += (
                    " · Sesión de mercado en curso"
                )

            else:

                status_text += (
                    " · Mercado cerrado"
                )

        st.markdown(
            (
                f'<div class="status-card {css_class}">'
                f'{status_text}'
                '</div>'
            ),
            unsafe_allow_html=True,
        )

    runtime_state = core.get_runtime_status()

    persistent_update_running = (
        str(
            runtime_state.get(
                "effective_status",
                "",
            )
        ).upper()
        == "RUNNING"
    )

    update_running = bool(
        st.session_state.get(
            "_update_running",
            False,
        )
        or persistent_update_running
    )

    render_runtime_progress()

    with right:

        clicked = st.button(
            (
                "↻ Actualizando datos..."
                if update_running
                else "↻ Actualizar datos"
            ),
            width="stretch",
            type=(
                "primary"
                if (
                    status[
                        "needs_update"
                    ]
                    and
                    not update_running
                )
                else "secondary"
            ),
            disabled=
                update_running,
        )

    # =====================================================================
    # INFORMACIÓN TEMPORAL PRINCIPAL
    #
    # El estado verde superior se conserva sin cambios.
    # Estas tarjetas sustituyen únicamente la antigua línea plana
    # Mercado / Noticias-contexto / Predicción.
    # =====================================================================

    # La tarjeta azul representa el horizonte t+1 de la jornada
    # que el usuario está consultando en Información diaria.
    #
    # Si no existe una jornada seleccionada (por ejemplo, en otra vista),
    # mantenemos como fallback la última jornada operacional disponible.
    prediction_reference_date = (
        pd.Timestamp(
            selected_date
        ).normalize()
        if selected_date is not None
        else status.get(
            "prediction"
        )
    )

    prediction_target_date = (
        _next_nasdaq_session_date(
            prediction_reference_date
        )
    )

    if pd.isna(
        prediction_target_date
    ):

        prediction_target_label = (
            "Sin dato"
        )

    else:

        prediction_target_date = pd.Timestamp(
            prediction_target_date
        )

        months_long = {
            1: "enero",
            2: "febrero",
            3: "marzo",
            4: "abril",
            5: "mayo",
            6: "junio",
            7: "julio",
            8: "agosto",
            9: "septiembre",
            10: "octubre",
            11: "noviembre",
            12: "diciembre",
        }

        prediction_target_label = (
            f"{prediction_target_date.day} de "
            f"{months_long[prediction_target_date.month]} de "
            f"{prediction_target_date.year}"
        )

    date_market, date_news, date_target = st.columns(
        [
            1.0,
            1.0,
            1.45,
        ]
    )

    with date_market:

        st.markdown(
            (
                '<div style="'
                'min-height:62px;'
                'border:1px solid rgba(255,255,255,.12);'
                'background:rgba(255,255,255,.025);'
                'border-radius:10px;'
                'padding:11px 15px;'
                'display:flex;'
                'align-items:center;'
                '">'
                '<div>'
                '<span style="opacity:.62;font-size:.78rem;">'
                'Mercado'
                '</span><br>'
                '<b style="font-size:.90rem;">'
                f'{format_date_es(prediction_reference_date)}'
                '</b>'
                '</div>'
                '</div>'
            ),
            unsafe_allow_html=True,
        )

    with date_news:

        st.markdown(
            (
                '<div style="'
                'min-height:62px;'
                'border:1px solid rgba(255,255,255,.12);'
                'background:rgba(255,255,255,.025);'
                'border-radius:10px;'
                'padding:11px 15px;'
                'display:flex;'
                'align-items:center;'
                '">'
                '<div>'
                '<span style="opacity:.62;font-size:.78rem;">'
                'Noticias/contexto'
                '</span><br>'
                '<b style="font-size:.90rem;">'
                f'{format_date_es(prediction_reference_date)}'
                '</b>'
                '</div>'
                '</div>'
            ),
            unsafe_allow_html=True,
        )

    with date_target:

        st.markdown(
            (
                '<div style="'
                'min-height:62px;'
                'border:1px solid rgba(86,145,255,.42);'
                'background:rgba(60,116,220,.14);'
                'border-radius:10px;'
                'padding:11px 15px;'
                'display:flex;'
                'align-items:center;'
                '">'
                '<b style="font-size:.90rem;'
                'color:#8fb8ff;">'
                'Predicción objetivo: '
                f'{prediction_target_label}'
                '</b>'
                '</div>'
            ),
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div style="height:6px;"></div>',
        unsafe_allow_html=True,
    )


    # =====================================================================
    # RESUMEN DE TIEMPOS DE LA ÚLTIMA EJECUCIÓN
    # =====================================================================

    # El resumen temporal duplicado fue retirado.
    # Los tiempos de la última ejecución se muestran únicamente
    # mediante el resumen persistente del runtime.



    last_error = (
        st.session_state.get(
            "_last_update_error_detail"
        )
    )

    if (
        last_error
        and
        not update_running
    ):

        st.error(
            "La última actualización terminó con un error."
        )

        with st.expander(
            "Ver detalle técnico"
        ):

            st.code(
                last_error
            )


    # =====================================================================
    # PRIMER CLIC:
    # marcar como ocupado y rerenderizar ANTES de iniciar el pipeline.
    # =====================================================================

    if (
        clicked
        and
        not update_running
    ):

        st.session_state.pop(
            "_last_update_error_detail",
            None,
        )

        st.session_state.pop(
            "_last_update_warning_detail",
            None,
        )

        st.session_state.pop(
            "update_message",
            None,
        )

        st.session_state.pop(
            "_last_update_summary",
            None,
        )

        runtime_before_update = (
            core.get_runtime_status()
        )

        previous_run_id = (
            _runtime_result_run_id(
                runtime_before_update
            )
        )

        if previous_run_id:

            _dismiss_update_run_id(
                previous_run_id
            )

        st.session_state[
            "_update_running"
        ] = True

        st.session_state[
            "_update_requested"
        ] = True

        st.rerun()


    # =====================================================================
    # SEGUNDO RENDER:
    # el botón ya está deshabilitado y ahora ejecutamos el pipeline.
    # =====================================================================

    if st.session_state.pop(
        "_update_requested",
        False,
    ):

        try:

            run_update()

        finally:

            st.session_state[
                "_update_running"
            ] = False



# =============================================================================
# INFORMACIÓN DEL DÍA
# =============================================================================


def render_information_day(
    selected_tickers: list[str],
    selected_date: pd.Timestamp | None = None,
) -> None:

    history = (
        load_daily_information_history()
    )


    latest_date = (
        history[
            "reference_date"
        ].max()
    )


    if selected_date is None:

        display_date = (
            latest_date
        )

    else:

        display_date = pd.Timestamp(
            selected_date
        ).normalize()


    available_dates = set(
        history[
            "reference_date"
        ]
        .dropna()
        .unique()
    )


    if display_date not in available_dates:

        valid_previous = (
            history.loc[
                history[
                    "reference_date"
                ].le(
                    display_date
                ),
                "reference_date",
            ]
            .dropna()
            .drop_duplicates()
        )

        if valid_previous.empty:

            display_date = (
                history[
                    "reference_date"
                ].min()
            )

        else:

            display_date = (
                valid_previous.max()
            )


    # ========================================================================
    # SNAPSHOT COMPLETO DE LA JORNADA
    # ========================================================================

    daily_all = history.loc[
        history[
            "reference_date"
        ].eq(
            display_date
        )
    ].copy()


    daily_selected = daily_all.loc[
        daily_all[
            "ticker"
        ].isin(
            selected_tickers
        )
    ].copy()


    if daily_all.empty:

        st.warning(
            "No existe información para "
            "la jornada seleccionada."
        )

        return


    if daily_selected.empty:

        st.warning(
            "Selecciona al menos una acción."
        )

        return


    # ========================================================================
    # FASE / CONFIGURACIÓN
    # ========================================================================

    phase_values = (
        daily_all[
            "history_phase"
        ]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    config_values = (
        daily_all[
            "config_id"
        ]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )


    phase_label = (
        phase_values[0]
        if len(
            phase_values
        ) == 1
        else "Histórico unificado"
    )


    config_label = (
        config_values[0]
        if len(
            config_values
        ) == 1
        else "Configuración histórica"
    )


    # ========================================================================
    # CUATRO TARJETAS — TODAS CORRESPONDEN A display_date
    # ========================================================================



    all_final_direction = (
        daily_all[
            "final_predicted_direction"
        ]
        .map(
            direction_label
        )
    )


    global_up = int(
        all_final_direction.eq(
            "SUBE"
        ).sum()
    )


    global_down = int(
        all_final_direction.eq(
            "BAJA"
        ).sum()
    )


    global_changed = int(
        (
            pd.to_numeric(
                daily_all[
                    "baseline_predicted_direction"
                ],
                errors="coerce",
            )
            !=
            pd.to_numeric(
                daily_all[
                    "final_predicted_direction"
                ],
                errors="coerce",
            )
        ).sum()
    )


    c1, c2, c3, c4 = st.columns(
        4
    )


    with c1:

        metric_card(
            "Universo analizado",
            str(
                len(
                    daily_all
                )
            ),
            subtext="acciones",
        )


    with c2:

        metric_card(
            "Se espera subida",
            str(
                global_up
            ),
            subtext="del universo",
            css_class="signal-up",
        )


    with c3:

        metric_card(
            "Se espera bajada",
            str(
                global_down
            ),
            subtext="del universo",
            css_class="signal-down",
        )


    with c4:

        metric_card(
            "Noticias cambian la señal",
            str(
                global_changed
            ),
            subtext="acciones",
        )


    # ========================================================================
    # TABLA
    # ========================================================================

    st.markdown(
        '<div style="height: 14px;"></div>',
        unsafe_allow_html=True,
    )

    with st.expander(
        "Resumen de señales para el próximo cierre",
        expanded=False,
    ):


        st.markdown(
            '<div class="selection-note">'
            '<b>Información disponible hasta el cierre del '
            + format_date_es(
                display_date
            )
            + '</b> · '
            + '<b>Jornada objetivo: '
            + format_date_es(
                _next_nasdaq_session_date(
                    display_date
                )
            )
            + '</b>'
            + '</div>',
            unsafe_allow_html=True,
        )


        rows = []


        for _, row in daily_selected.iterrows():

            baseline = direction_label(
                row.get(
                    "baseline_predicted_direction"
                )
            )


            semantic = direction_label(
                row.get(
                    "semantic_prediction"
                )
            )


            final = direction_label(
                row.get(
                    "final_predicted_direction"
                )
            )


            # --------------------------------------------------------------------
            # APORTE DE NOTICIAS
            #
            # Si tenemos la señal semántica explícita, la utilizamos.
            # Si no está guardada pero sabemos que el híbrido cambió el baseline,
            # ese cambio sí es evidencia suficiente del efecto.
            # Nunca inferimos una confirmación que no esté almacenada.
            # --------------------------------------------------------------------

            if semantic is not None:

                if baseline == semantic:

                    contribution = (
                        "Confirman la señal"
                    )

                else:

                    contribution = (
                        "Cambian la señal"
                    )


            elif (
                baseline is not None
                and final is not None
                and baseline != final
            ):

                contribution = (
                    "Cambian la señal"
                )


            else:

                contribution = (
                    "Sin señal adicional"
                )


            # --------------------------------------------------------------------
            # RESULTADO REAL
            # --------------------------------------------------------------------

            if (
                str(
                    row.get(
                        "outcome_status",
                        "",
                    )
                )
                == "RESOLVED"
            ):

                result = signal_text(
                    row.get(
                        "actual_direction"
                    )
                )

            else:

                result = "Pendiente de cierre"


            # --------------------------------------------------------------------
            # EVIDENCIA
            #
            # La confianza detallada existe en seguimiento operacional.
            # No etiquetamos como "Sin evidencia" una métrica histórica
            # que simplemente no está almacenada en el snapshot unificado.
            # --------------------------------------------------------------------

            confidence = row.get(
                "selected_confidence"
            )


            if semantic is None:

                # No hubo una señal semántica aplicable:
                # el modelo híbrido utilizó el baseline/fallback.
                evidence = (
                    "Sin evidencia"
                )

            elif pd.notna(
                confidence
            ):

                evidence = evidence_level(
                    confidence
                )

            else:

                # Sí existe una señal semántica histórica,
                # pero el artefacto de esa fase no conserva
                # explícitamente su nivel de confidence.
                evidence = (
                    "No registrada"
                )


            rows.append(
                {
                    "Empresa":
                        COMPANY_NAMES.get(
                            row[
                                "ticker"
                            ],
                            row[
                                "ticker"
                            ],
                        ),

                    "Código":
                        row[
                            "ticker"
                        ],

                    "Modelo financiero":
                        signal_text(
                            baseline
                        ),

                    "Modelo con noticias":
                        semantic_signal_text(
                            semantic
                        ),

                    "Decisión final":
                        signal_text(
                            final
                        ),

                    "Aporte de noticias":
                        contribution,

                    "Nivel de confianza":
                        evidence,

                    "Resultado":
                        result,
                }
            )


        display = (
            pd.DataFrame(
                rows
            )
            .astype(
                str
            )
        )
        
        
        # Combinar empresa y ticker para ahorrar una columna
        # sin perder información.
        display["Acción"] = (
            display["Empresa"]
            + " ("
            + display["Código"]
            + ")"
        )
        
        
        # Tabla compacta para evitar desplazamiento horizontal.
        display = (
            display[
                [
                    "Acción",
                    "Modelo financiero",
                    "Modelo con noticias",
                    "Decisión final",
                    "Aporte de noticias",
                    "Nivel de confianza",
                    "Resultado",
                ]
            ]
            .rename(
                columns={
                    "Modelo financiero":
                        "Financiero",
        
                    "Modelo con noticias":
                        "Con noticias",
        
                    "Decisión final":
                        "Final",
        
                    "Aporte de noticias":
                        "Aporte noticias",
        
                    "Nivel de confianza":
                        "Confianza",
                }
            )
        )
        
        
        styled = (
            display
            .style
            .map(
                signal_style,
                subset=[
                    "Financiero",
                    "Con noticias",
                    "Final",
                    "Resultado",
                ],
            )
            .set_properties(
                subset=[
                    "Final",
                ],
                **{
                    "font-weight":
                        "700",
                }
            )
        )
        
        


        st.dataframe(
            styled,
            hide_index=True,
            width="stretch",
        )
        
        
        st.caption(
            "▲ verde = expectativa de subida · "
            "▼ rojo = expectativa de bajada."
        )


        # Transparencia metodológica al navegar entre fases.
        if phase_label != "Seguimiento operacional":

            st.caption(
                "Las jornadas anteriores al seguimiento "
                "operacional muestran la configuración histórica "
                "validada correspondiente a ese periodo; "
                "no se recalculan con el Champion actual."
            )




# =============================================================================
# ¿POR QUÉ ESTA PREDICCIÓN?
# =============================================================================

def simple_explanation(
    row: pd.Series,
) -> str:

    baseline = direction_label(
        row.get(
            "baseline_predicted_direction"
        )
    )

    semantic = direction_label(
        row.get(
            "semantic_prediction"
        )
    )

    final = direction_label(
        row.get(
            "final_predicted_direction"
        )
    )

    if semantic is None:

        return (
            "No hubo una señal textual direccional "
            "suficiente y se mantuvo la estimación financiera."
        )

    if baseline == semantic:

        return (
            "La estimación financiera y la información reciente "
            "apuntan en la misma dirección."
        )

    if semantic == final:

        return (
            "La información reciente aporta una señal distinta "
            "y modifica la decisión resultante."
        )

    return (
        "La información reciente aporta contexto, "
        "pero no modifica la decisión final."
    )




@st.cache_data(
    show_spinner=False
)
def load_daily_detail_evidence() -> pd.DataFrame:
    """
    Evidencia explicativa histórica disponible para Detalle diario.

    Fuentes:
      - K20 científico alineado de 2026.
      - Bridge de continuidad K20.
      - Seguimiento operacional K05.

    Esta función solo lee artefactos existentes.
    No recalcula ni modifica predicciones.
    """

    from pathlib import Path as _Path

    root = (
        _Path(__file__)
        .resolve()
        .parents[2]
    )


    frames = []


    def normalize_frame(
        frame: pd.DataFrame,
        source_label: str,
        source_priority: int,
        default_config: str | None = None,
    ) -> pd.DataFrame:

        if frame is None or frame.empty:

            return pd.DataFrame()


        current = frame.copy()


        # ---------------------------------------------------------------------
        # TICKER
        # ---------------------------------------------------------------------

        if "ticker" not in current.columns:

            return pd.DataFrame()


        current[
            "ticker"
        ] = (
            current[
                "ticker"
            ]
            .astype(str)
            .str.upper()
            .str.strip()
        )


        # ---------------------------------------------------------------------
        # FECHA
        # ---------------------------------------------------------------------

        if (
            "reference_date"
            not in current.columns
        ):

            if "date" in current.columns:

                current = current.rename(
                    columns={
                        "date":
                            "reference_date"
                    }
                )

            else:

                return pd.DataFrame()


        current[
            "reference_date"
        ] = pd.to_datetime(
            current[
                "reference_date"
            ],
            format="mixed",
            errors="coerce",
        ).dt.normalize()


        current = current.loc[
            current[
                "reference_date"
            ].notna()
        ].copy()


        # ---------------------------------------------------------------------
        # CONTRATO MÍNIMO
        # ---------------------------------------------------------------------

        required = [
            "representative_title",
            "episode_direction_score",
            "episode_evidence_strength",
        ]


        for column in required:

            if column not in current.columns:

                current[
                    column
                ] = pd.NA


        if "episode_id" not in current.columns:

            current[
                "episode_id"
            ] = (
                current[
                    "ticker"
                ].astype(str)
                + "|"
                + current[
                    "reference_date"
                ].astype(str)
                + "|"
                + current.index.astype(str)
            )


        if "confidence" not in current.columns:

            current[
                "confidence"
            ] = pd.NA


        if "config_id" not in current.columns:

            current[
                "config_id"
            ] = default_config

        elif default_config is not None:

            current[
                "config_id"
            ] = (
                current[
                    "config_id"
                ]
                .fillna(
                    default_config
                )
            )


        current[
            "_evidence_source"
        ] = source_label

        current[
            "_source_priority"
        ] = source_priority


        return current


    # =========================================================================
    # 1. K20 CIENTÍFICO ALINEADO — 2026
    #
    # Es el artefacto científico, NO la sensibilidad K05.
    # =========================================================================

    scientific_file = (
        root
        / "artifacts/scientific/results"
        / "exhaustive_formula_search"
        / "exhaustive_20260728_053912"
        / "32_aligned_semantic_financial_similarity"
        / "03_audit"
        / "semantic_financial_episode_predictions_2026_t1.csv.gz"
    )


    if scientific_file.exists():

        scientific = pd.read_csv(
            scientific_file,
            low_memory=False,
        )

        scientific = normalize_frame(
            scientific,
            source_label=(
                "Investigación científica K20"
            ),
            source_priority=1,
            default_config="K20_A70",
        )

        if not scientific.empty:

            frames.append(
                scientific
            )


    # =========================================================================
    # 2. CONTINUIDAD K20
    #
    # Esta es precisamente la fuente que la auditoría encontró para
    # AAPL / 04-ago-2026.
    # =========================================================================

    bridge_file = (
        root
        / "data/runtime/history"
        / "k20_transition_bridge_episode_evidence_t1.csv.gz"
    )


    if bridge_file.exists():

        bridge = pd.read_csv(
            bridge_file,
            low_memory=False,
        )

        bridge = normalize_frame(
            bridge,
            source_label=(
                "Continuidad K20"
            ),
            source_priority=2,
            default_config="K20_A70",
        )

        if not bridge.empty:

            frames.append(
                bridge
            )


    # =========================================================================
    # 3. OPERACIONAL K05
    # =========================================================================

    operational = (
        load_evidence()
        .copy()
    )


    operational = normalize_frame(
        operational,
        source_label=(
            "Seguimiento operacional"
        ),
        source_priority=3,
        default_config="K05_A70",
    )


    if not operational.empty:

        frames.append(
            operational
        )


    # =========================================================================
    # CONSOLIDACIÓN
    # =========================================================================

    if not frames:

        return pd.DataFrame(
            columns=[
                "ticker",
                "reference_date",
                "config_id",
                "episode_id",
                "representative_title",
                "episode_direction_score",
                "episode_evidence_strength",
                "confidence",
                "_evidence_source",
                "_source_priority",
            ]
        )


    result = pd.concat(
        frames,
        ignore_index=True,
        sort=False,
    )


    # -------------------------------------------------------------------------
    # Prioridad de fuentes.
    #
    # Si un episodio aparece en más de un artefacto, conservamos la fuente
    # temporalmente más específica:
    # operacional > bridge > científico.
    # -------------------------------------------------------------------------

    result.sort_values(
        [
            "_source_priority",
            "ticker",
            "reference_date",
            "episode_id",
        ],
        ascending=[
            False,
            True,
            True,
            True,
        ],
        inplace=True,
    )


    result.drop_duplicates(
        subset=[
            "ticker",
            "reference_date",
            "episode_id",
        ],
        keep="first",
        inplace=True,
    )


    result.sort_values(
        [
            "reference_date",
            "ticker",
            "episode_evidence_strength",
        ],
        ascending=[
            True,
            True,
            False,
        ],
        inplace=True,
    )


    result.reset_index(
        drop=True,
        inplace=True,
    )


    return result


# =============================================================================
# EVIDENCE DISPLAY LOOKUP — URLs Y TÍTULOS ORIGINALES
# =============================================================================

def _evidence_text(
    value,
) -> str:
    """
    Convierte un valor escalar en texto para visualización.
    """

    if value is None:

        return ""

    try:

        if pd.isna(
            value
        ):

            return ""

    except (
        TypeError,
        ValueError,
    ):

        pass

    return str(
        value
    ).strip()


@st.cache_data(
    show_spinner=False
)
def load_episode_display_lookup() -> pd.DataFrame:
    """
    Reconstruye únicamente metadatos de visualización:

        episode_id
            ->
        representative_unit_id
            ->
        representative_title / representative_url

    No modifica predicciones, evidencia, confidence,
    configuración científica ni artefactos.
    """

    output_columns = [
        "ticker",
        "episode_id",
        "source_display_title",
        "source_display_url",
        "source_display_source",
    ]


    if (
        not SEMANTIC_EPISODES_FILE.exists()
        or
        not SEMANTIC_UNITS_FILE.exists()
    ):

        return pd.DataFrame(
            columns=output_columns
        )


    # -------------------------------------------------------------------------
    # EPISODIOS
    # -------------------------------------------------------------------------

    episode_header = pd.read_csv(
        SEMANTIC_EPISODES_FILE,
        nrows=0,
    ).columns.tolist()


    required_episode_columns = {
        "episode_id",
        "representative_unit_id",
    }


    if not required_episode_columns.issubset(
        episode_header
    ):

        return pd.DataFrame(
            columns=output_columns
        )


    episode_columns = [
        "episode_id",
        "representative_unit_id",
    ]


    if (
        "ticker"
        in episode_header
    ):

        episode_columns.append(
            "ticker"
        )


    episodes = pd.read_csv(
        SEMANTIC_EPISODES_FILE,
        usecols=episode_columns,
        low_memory=False,
    )


    episodes[
        "episode_id"
    ] = (
        episodes[
            "episode_id"
        ]
        .astype("string")
        .str.strip()
    )


    episodes[
        "representative_unit_id"
    ] = (
        episodes[
            "representative_unit_id"
        ]
        .astype("string")
        .str.strip()
    )


    if (
        "ticker"
        in episodes.columns
    ):

        episodes[
            "ticker"
        ] = (
            episodes[
                "ticker"
            ]
            .astype("string")
            .str.upper()
            .str.strip()
        )


    episodes = episodes.rename(
        columns={
            "representative_unit_id":
                "display_unit_id",
        }
    )


    episodes = episodes.dropna(
        subset=[
            "episode_id",
            "display_unit_id",
        ]
    )


    # -------------------------------------------------------------------------
    # UNIDADES SEMÁNTICAS
    # -------------------------------------------------------------------------

    unit_header = pd.read_csv(
        SEMANTIC_UNITS_FILE,
        nrows=0,
    ).columns.tolist()


    if (
        "news_unit_id_t1"
        not in unit_header
    ):

        return pd.DataFrame(
            columns=output_columns
        )


    wanted_unit_columns = [
        "news_unit_id_t1",
        "ticker",
        "representative_title",
        "representative_url",
        "representative_source",
    ]


    unit_columns = [
        column
        for column in wanted_unit_columns
        if column in unit_header
    ]


    units = pd.read_csv(
        SEMANTIC_UNITS_FILE,
        usecols=unit_columns,
        low_memory=False,
    )


    units[
        "news_unit_id_t1"
    ] = (
        units[
            "news_unit_id_t1"
        ]
        .astype("string")
        .str.strip()
    )


    if (
        "ticker"
        in units.columns
    ):

        units[
            "ticker"
        ] = (
            units[
                "ticker"
            ]
            .astype("string")
            .str.upper()
            .str.strip()
        )


    units = units.rename(
        columns={
            "news_unit_id_t1":
                "display_unit_id",

            "representative_title":
                "source_display_title",

            "representative_url":
                "source_display_url",

            "representative_source":
                "source_display_source",
        }
    )


    for column in [
        "source_display_title",
        "source_display_url",
        "source_display_source",
    ]:

        if (
            column
            not in units.columns
        ):

            units[
                column
            ] = pd.NA


    # -------------------------------------------------------------------------
    # JOIN
    # -------------------------------------------------------------------------

    if (
        "ticker"
        in episodes.columns
        and
        "ticker"
        in units.columns
    ):

        join_columns = [
            "ticker",
            "display_unit_id",
        ]

    else:

        join_columns = [
            "display_unit_id",
        ]


    lookup = episodes.merge(
        units,
        on=join_columns,
        how="left",
        validate="many_to_one",
        suffixes=(
            "",
            "_unit",
        ),
    )


    # Si ticker solo estaba en semantic_units, recuperarlo.
    if (
        "ticker"
        not in lookup.columns
        and
        "ticker_unit"
        in lookup.columns
    ):

        lookup = lookup.rename(
            columns={
                "ticker_unit":
                    "ticker",
            }
        )


    if (
        "ticker"
        in lookup.columns
    ):

        lookup[
            "ticker"
        ] = (
            lookup[
                "ticker"
            ]
            .astype("string")
            .str.upper()
            .str.strip()
        )


    keep_columns = [
        column
        for column in output_columns
        if column in lookup.columns
    ]


    lookup = lookup[
        keep_columns
    ].copy()


    duplicate_key = [
        "episode_id"
    ]


    if (
        "ticker"
        in lookup.columns
    ):

        duplicate_key = [
            "ticker",
            "episode_id",
        ]


    lookup = (
        lookup
        .drop_duplicates(
            subset=duplicate_key,
            keep="first",
        )
        .reset_index(
            drop=True
        )
    )


    return lookup



def render_evidence_item(
    item: pd.Series,
) -> None:
    """
    Muestra una evidencia con:

      1. título humano para visualización;
      2. enlace a la noticia original cuando existe;
      3. fallback conservador cuando falta metadata.

    No modifica ningún dato utilizado por el modelo.
    """

    # ========================================================================
    # VALORES DE LA EVIDENCIA
    # ========================================================================

    raw_title = (
        _evidence_text(
            item.get(
                "source_display_title"
            )
        )
    )


    if not raw_title:

        raw_title = (
            _evidence_text(
                item.get(
                    "representative_title"
                )
            )
        )


    display_url = (
        _evidence_text(
            item.get(
                "source_display_url"
            )
        )
    )


    if not display_url:

        display_url = (
            _evidence_text(
                item.get(
                    "representative_url"
                )
            )
        )


    episode_id = (
        _evidence_text(
            item.get(
                "episode_id"
            )
        )
    )


    ticker = (
        _evidence_text(
            item.get(
                "ticker"
            )
        )
        .upper()
    )


    # ========================================================================
    # ENRIQUECIMIENTO MEDIANTE EPISODE_ID
    #
    # Recuperamos el título y URL de la unidad semántica representativa.
    # ========================================================================

    if episode_id:

        lookup = (
            load_episode_display_lookup()
        )


        if not lookup.empty:

            candidates = lookup.loc[
                lookup[
                    "episode_id"
                ]
                .astype("string")
                .str.strip()
                .eq(
                    episode_id
                )
            ].copy()


            if (
                ticker
                and
                "ticker"
                in candidates.columns
            ):

                ticker_candidates = (
                    candidates.loc[
                        candidates[
                            "ticker"
                        ]
                        .astype("string")
                        .str.upper()
                        .str.strip()
                        .eq(
                            ticker
                        )
                    ]
                )


                if not ticker_candidates.empty:

                    candidates = (
                        ticker_candidates
                    )


            if not candidates.empty:

                metadata = (
                    candidates.iloc[
                        0
                    ]
                )


                source_title = (
                    _evidence_text(
                        metadata.get(
                            "source_display_title"
                        )
                    )
                )


                source_url = (
                    _evidence_text(
                        metadata.get(
                            "source_display_url"
                        )
                    )
                )


                # El título procedente directamente de semantic_units
                # tiene prioridad visual sobre el título normalizado
                # guardado en el artefacto de evidencia.
                if source_title:

                    raw_title = (
                        source_title
                    )


                if source_url:

                    display_url = (
                        source_url
                    )


    # ========================================================================
    # TRANSFORMACIÓN VISUAL ORIGINAL
    #
    # ESTA ES LA PIEZA QUE HABÍAMOS PERDIDO.
    #
    # readable_title_for_display():
    #
    # - conserva títulos ya legibles;
    # - detecta strings normalizados tipo URL/slug;
    # - utiliza representative_url para recuperar un slug humano;
    # - elimina extensiones y ruido técnico;
    # - NO altera representative_title en los datos.
    # ========================================================================

    display_title = (
        readable_title_for_display(
            raw_title,
            display_url,
        )
    )


    display_title = (
        _evidence_text(
            display_title
        )
    )


    # ========================================================================
    # SEGUNDO INTENTO PARA STRINGS MUY TÉCNICOS
    #
    # Algunos artefactos históricos contienen un título extremadamente
    # normalizado. Si sigue pareciendo un identificador/slug y tenemos URL,
    # pedimos al MISMO helper histórico que derive el texto desde la URL.
    # ========================================================================

    technical_title = False


    if display_title:

        normalized = (
            display_title
            .strip()
        )


        technical_title = (
            normalized.startswith(
                (
                    "UNIT_T1_",
                    "EPISODE_",
                )
            )
            or
            (
                "_" in normalized
                and " " not in normalized
            )
            or
            (
                "-" in normalized
                and " " not in normalized
                and len(
                    normalized
                ) > 20
            )
        )


    if (
        technical_title
        and display_url
    ):

        url_title = (
            readable_title_for_display(
                display_url,
                display_url,
            )
        )


        url_title = (
            _evidence_text(
                url_title
            )
        )


        if url_title:

            display_title = (
                url_title
            )


    # ========================================================================
    # FALLBACK
    # ========================================================================

    if not display_title:

        display_title = (
            raw_title
        )


    if not display_title:

        if episode_id:

            display_title = (
                "Evidencia "
                + episode_id
            )

        else:

            display_title = (
                "Evidencia sin título disponible"
            )


    # ========================================================================
    # RENDER
    # ========================================================================

    is_http_url = (
        bool(
            display_url
        )
        and display_url
        .lower()
        .startswith(
            (
                "https://",
                "http://",
            )
        )
    )


    if is_http_url:

        from html import escape


        safe_title = escape(
            display_title
        )


        safe_url = escape(
            display_url,
            quote=True,
        )


        st.markdown(
            (
                '<div style="margin:.12rem 0 .32rem 0;">'
                '• <a href="'
                + safe_url
                + '" '
                'target="_blank" '
                'rel="noopener noreferrer">'
                + safe_title
                + '</a>'
                '</div>'
            ),
            unsafe_allow_html=True,
        )


    else:

        st.markdown(
            "- "
            + display_title
        )



def _build_prediction_interpretation(
    record,
) -> str:
    """
    Construye exclusivamente una explicación visual
    de cómo se obtuvo la predicción final.

    No modifica predicciones, confianza, evidencia,
    configuración ni resultados.
    """

    def get_value(
        key: str,
    ):

        try:

            if hasattr(
                record,
                "get",
            ):

                return record.get(
                    key
                )

            return record[
                key
            ]

        except Exception:

            return None


    def direction_label(
        value,
    ):

        try:

            if pd.isna(
                value
            ):

                return None

        except Exception:

            pass


        if isinstance(
            value,
            str,
        ):

            normalized = (
                value
                .strip()
                .upper()
            )

            if normalized in {
                "1",
                "1.0",
                "UP",
                "SUBE",
                "ALCISTA",
            }:

                return "SUBE"

            if normalized in {
                "0",
                "0.0",
                "DOWN",
                "BAJA",
                "BAJISTA",
                "NO SUBE",
            }:

                return "BAJA"


        try:

            numeric = float(
                value
            )

            if numeric == 1:

                return "SUBE"

            if numeric == 0:

                return "BAJA"

        except Exception:

            pass


        return None


    def as_bool(
        value,
        default=False,
    ):

        if value is None:

            return default

        try:

            if pd.isna(
                value
            ):

                return default

        except Exception:

            pass


        if isinstance(
            value,
            str,
        ):

            normalized = (
                value
                .strip()
                .lower()
            )

            if normalized in {
                "true",
                "1",
                "yes",
                "si",
                "sí",
            }:

                return True

            if normalized in {
                "false",
                "0",
                "no",
            }:

                return False


        return bool(
            value
        )


    baseline = direction_label(
        get_value(
            "baseline_predicted_direction"
        )
    )

    semantic = direction_label(
        get_value(
            "semantic_prediction"
        )
    )

    final = direction_label(
        get_value(
            "final_predicted_direction"
        )
    )


    semantic_used_raw = get_value(
        "semantic_used"
    )

    semantic_used = as_bool(
        semantic_used_raw,
        default=(
            semantic is not None
        ),
    )


    # -----------------------------------------------------------------
    # Protección ante una fila incompleta.
    # -----------------------------------------------------------------

    if (
        baseline is None
        or final is None
    ):

        return (
            "La predicción final se construye a partir "
            "del modelo financiero y de la señal semántica "
            "disponible para esta jornada."
        )


    # -----------------------------------------------------------------
    # CASO 1:
    # no existe una señal semántica utilizable.
    # -----------------------------------------------------------------

    if (
        not semantic_used
        or semantic is None
    ):

        return (
            f"El modelo financiero anticipa "
            f"<strong>{baseline}</strong>. "
            "No se identificó una señal semántica "
            "utilizable para modificar esta predicción, "
            f"por lo que la predicción final se mantiene "
            f"en <strong>{final}</strong>."
        )


    # -----------------------------------------------------------------
    # CASO 2:
    # la señal semántica cambia la dirección del baseline.
    # -----------------------------------------------------------------

    if (
        baseline != final
        and semantic == final
    ):

        return (
            f"El modelo financiero anticipa "
            f"<strong>{baseline}</strong>. "
            f"La señal semántica favorece "
            f"<strong>{semantic}</strong> y modifica "
            f"la predicción final a "
            f"<strong>{final}</strong>."
        )


    # -----------------------------------------------------------------
    # CASO 3:
    # baseline y señal semántica coinciden.
    # -----------------------------------------------------------------

    if (
        baseline == semantic
        and final == baseline
    ):

        return (
            f"El modelo financiero anticipa "
            f"<strong>{baseline}</strong>. "
            f"La señal semántica también favorece "
            f"<strong>{semantic}</strong>, por lo que "
            f"la predicción final se mantiene en "
            f"<strong>{final}</strong>."
        )


    # -----------------------------------------------------------------
    # CASO 4:
    # existe señal semántica, pero no determina la salida final.
    # -----------------------------------------------------------------

    if final == baseline:

        return (
            f"El modelo financiero anticipa "
            f"<strong>{baseline}</strong>. "
            f"La señal semántica favorece "
            f"<strong>{semantic}</strong>, pero no modifica "
            "la salida del modelo híbrido; "
            f"la predicción final se mantiene en "
            f"<strong>{final}</strong>."
        )


    # -----------------------------------------------------------------
    # FALLBACK COHERENTE.
    # -----------------------------------------------------------------

    return (
        f"El modelo financiero anticipa "
        f"<strong>{baseline}</strong> y la señal semántica "
        f"favorece <strong>{semantic}</strong>. "
        f"La integración de ambas señales produce una "
        f"predicción final de <strong>{final}</strong>."
    )


def render_reason(
    selected_tickers: list[str],
    selected_date: pd.Timestamp | None = None,
) -> None:

    # ========================================================================
    # FUENTE DE VERDAD DE FECHA Y PREDICCIONES
    # ========================================================================

    history = (
        load_daily_information_history()
    )


    latest_date = (
        history[
            "reference_date"
        ].max()
    )


    if selected_date is None:

        display_date = latest_date

    else:

        display_date = (
            pd.Timestamp(
                selected_date
            )
            .normalize()
        )


    available_dates = set(
        history[
            "reference_date"
        ]
        .dropna()
        .unique()
    )


    # Defensa adicional.
    # Normalmente selected_date ya llega resuelta desde el calendario.
    # Si no fuera así, usamos la jornada histórica inmediatamente anterior.
    if display_date not in available_dates:

        valid_previous = (
            history.loc[
                history[
                    "reference_date"
                ].le(
                    display_date
                ),
                "reference_date",
            ]
            .dropna()
            .drop_duplicates()
        )

        if valid_previous.empty:

            display_date = (
                history[
                    "reference_date"
                ].min()
            )

        else:

            display_date = (
                valid_previous.max()
            )


    # ========================================================================
    # PREDICCIONES DE ESA JORNADA
    # ========================================================================

    daily = history.loc[
        history[
            "reference_date"
        ].eq(
            display_date
        )
        &
        history[
            "ticker"
        ].isin(
            selected_tickers
        )
    ].copy()


    if daily.empty:

        st.warning(
            "No existe información de predicción "
            "para la jornada seleccionada."
        )

        return


    # ========================================================================
    # EVIDENCIA
    #
    # La evidencia se consulta exclusivamente para display_date.
    # No adelantamos ni atrasamos la fecha para buscar evidencia.
    # ========================================================================

    evidence = (
        load_daily_detail_evidence()
        .copy()
    )


    if not evidence.empty:

        evidence[
            "reference_date"
        ] = pd.to_datetime(
            evidence[
                "reference_date"
            ],
            format="mixed",
            errors="coerce",
        ).dt.normalize()


        latest_evidence = evidence.loc[
            evidence[
                "reference_date"
            ].eq(
                display_date
            )
            &
            evidence[
                "ticker"
            ].isin(
                selected_tickers
            )
        ].copy()

    else:

        latest_evidence = (
            pd.DataFrame()
        )


    # ========================================================================
    # CONTEXTO HISTÓRICO
    # ========================================================================

    phase_values = (
        daily[
            "history_phase"
        ]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )


    config_values = (
        daily[
            "config_id"
        ]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )


    phase_label = (
        phase_values[0]
        if len(
            phase_values
        ) == 1
        else "Histórico unificado"
    )


    config_label = (
        config_values[0]
        if len(
            config_values
        ) == 1
        else "Configuración histórica"
    )


    # ========================================================================
    # CABECERA DE LA JORNADA
    # ========================================================================

    st.markdown(
        '<div class="selection-note">'
        '<b>Información disponible hasta el cierre del '
        + format_date_es(
            display_date
        )
        + '</b> · '
        + '<b>Jornada objetivo: '
        + format_date_es(
            _next_nasdaq_session_date(
                display_date
            )
        )
        + '</b> · '
        + 'Modelo con noticias: '
        + str(
            config_label
        )
        + ' · '
        + str(
            phase_label
        )
        + ' · '
        + selection_message(
            selected_tickers
        )
        + '</div>',
        unsafe_allow_html=True,
    )


    st.caption(
        "Abre una acción para ver el detalle "
        "de la predicción de esa jornada."
    )


    # ========================================================================
    # DETALLE POR EMPRESA
    # ========================================================================

    for ticker in selected_tickers:

        ticker_daily = daily.loc[
            daily[
                "ticker"
            ].eq(
                ticker
            )
        ]


        if ticker_daily.empty:

            continue


        row = ticker_daily.iloc[
            0
        ]


        baseline = direction_label(
            row.get(
                "baseline_predicted_direction"
            )
        )


        semantic = direction_label(
            row.get(
                "semantic_prediction"
            )
        )


        final = direction_label(
            row.get(
                "final_predicted_direction"
            )
        )


        with st.expander(
            (
                f"{company_label(ticker)} · "
                f"{signal_text(final)}"
            ),
            expanded=(
                len(
                    selected_tickers
                )
                == 1
            ),
        ):


            c1, c2, c3 = st.columns(
                3
            )


            with c1:

                metric_card(
                    "Modelo financiero",
                    signal_text(
                        baseline
                    ),
                )


            with c2:

                metric_card(
                    "Modelo con noticias",
                    semantic_signal_text(
                        semantic
                    ),
                )


            with c3:

                metric_card(
                    "Predicción final",
                    signal_text(
                        final
                    ),
                    css_class=(
                        "signal-up"
                        if final
                        == "SUBE"
                        else "signal-down"
                    ),
                )


            # ----------------------------------------------------------------
            # INTERPRETACIÓN
            # ----------------------------------------------------------------

            if semantic is not None:

                if baseline == semantic:

                    explanation = (
                        "La señal derivada de noticias "
                        "es coherente con la predicción "
                        "del modelo financiero."
                    )

                else:

                    explanation = (
                        "La información semántica disponible "
                        "modifica la dirección propuesta "
                        "por el modelo financiero."
                    )

            elif (
                baseline is not None
                and final is not None
                and baseline != final
            ):

                explanation = (
                    "La decisión final difiere de la señal "
                    "financiera, lo que indica que el componente "
                    "híbrido modificó la predicción."
                )

            else:

                explanation = (
                    "Para esta jornada histórica no está "
                    "almacenada una señal semántica individual "
                    "suficiente para desglosar el ajuste."
                )


            st.markdown(
                (
                    '<div class="explanation-box">'
                    '<strong>¿Cómo se obtuvo la predicción final?</strong><br>'
                    f'{_build_prediction_interpretation(row)}'
                    '</div>'
                ),
                unsafe_allow_html=True,
            )


            # ----------------------------------------------------------------
            # EVIDENCIA TEXTUAL EXACTAMENTE DE ESA FECHA
            # ----------------------------------------------------------------


            # ----------------------------------------------------------------
            # NIVEL DE CONFIANZA
            #
            # Es confianza predictiva del patrón, no disponibilidad de
            # titulares ni calidad de clasificación semántica.
            # ----------------------------------------------------------------

            confidence_raw = row.get(
                "selected_confidence"
            )


            if pd.notna(
                confidence_raw
            ):

                confidence_text = (
                    evidence_level(
                        confidence_raw
                    )
                )

            else:

                confidence_text = (
                    "No disponible"
                )


            st.caption(
                "Nivel de confianza del patrón: "
                f"**{confidence_text}**"
            )


            if latest_evidence.empty:

                st.caption(
                    "No existe evidencia textual detallada "
                    "almacenada para esta jornada. "
                    "La predicción histórica se conserva "
                    "sin recalcular."
                )

                continue


            ticker_evidence = (
                latest_evidence.loc[
                    latest_evidence[
                        "ticker"
                    ].eq(
                        ticker
                    )
                ]
                .copy()
            )


            if ticker_evidence.empty:

                st.caption(
                    "No existe evidencia textual detallada "
                    "almacenada para esta acción en esta jornada."
                )

                continue


            scores = pd.to_numeric(
                ticker_evidence[
                    "episode_direction_score"
                ],
                errors="coerce",
            )


            favorable_up = (
                ticker_evidence.loc[
                    scores > 0
                ]
                .sort_values(
                    "episode_evidence_strength",
                    ascending=False,
                )
                .drop_duplicates(
                    subset=[
                        "representative_title"
                    ]
                )
                .head(
                    7
                )
            )


            favorable_down = (
                ticker_evidence.loc[
                    scores < 0
                ]
                .sort_values(
                    "episode_evidence_strength",
                    ascending=False,
                )
                .drop_duplicates(
                    subset=[
                        "representative_title"
                    ]
                )
                .head(
                    7
                )
            )


            left, right = st.columns(
                2
            )


            with left:

                st.markdown(
                    '<div class="evidence-up-title">'
                    '▲ Evidencia favorable a subida'
                    '</div>',
                    unsafe_allow_html=True,
                )


                if favorable_up.empty:

                    st.caption(
                        "Sin evidencia en esta dirección."
                    )

                else:

                    for _, item in favorable_up.iterrows():

                        render_evidence_item(item)


            with right:

                st.markdown(
                    '<div class="evidence-down-title">'
                    '▼ Evidencia favorable a bajada'
                    '</div>',
                    unsafe_allow_html=True,
                )


                if favorable_down.empty:

                    st.caption(
                        "Sin evidencia en esta dirección."
                    )

                else:

                    for _, item in favorable_down.iterrows():

                        render_evidence_item(item)




# =============================================================================
# HISTÓRICO
# =============================================================================

def paired_metrics(
    frame: pd.DataFrame,
):

    paired = frame.loc[
        frame[
            "actual_label"
        ].isin(
            [
                "SUBE",
                "BAJA",
            ]
        )
        & frame[
            "baseline_label"
        ].isin(
            [
                "SUBE",
                "BAJA",
            ]
        )
        & frame[
            "hybrid_label"
        ].isin(
            [
                "SUBE",
                "BAJA",
            ]
        )
    ].copy()

    if paired.empty:

        return (
            0,
            None,
            None,
            None,
        )

    baseline_accuracy = float(
        paired[
            "baseline_label"
        ]
        .eq(
            paired[
                "actual_label"
            ]
        )
        .mean()
    )

    hybrid_accuracy = float(
        paired[
            "hybrid_label"
        ]
        .eq(
            paired[
                "actual_label"
            ]
        )
        .mean()
    )

    return (
        len(
            paired
        ),
        baseline_accuracy,
        hybrid_accuracy,
        hybrid_accuracy
        - baseline_accuracy,
    )


def add_direction_trace(
    figure,
    frame: pd.DataFrame,
    column: str,
    row_name: str,
    compact: bool,
) -> None:

    subset = frame.loc[
        frame[
            column
        ].isin(
            [
                "SUBE",
                "BAJA",
            ]
        )
    ].copy()

    for direction_value, color, symbol in [
        (
            "SUBE",
            "#48d987",
            "triangle-up",
        ),
        (
            "BAJA",
            "#ff6868",
            "triangle-down",
        ),
    ]:

        part = subset.loc[
            subset[
                column
            ].eq(
                direction_value
            )
        ]

        if part.empty:

            continue

        if compact:

            figure.add_trace(
                go.Scatter(
                    x=part[
                        "reference_date"
                    ],
                    y=[
                        row_name
                    ]
                    * len(
                        part
                    ),
                    mode="text",
                    text=[
                        "│"
                    ]
                    * len(
                        part
                    ),
                    textfont={
                        "size": 15,
                        "color": color,
                    },
                    hovertext=[
                        direction_value
                    ]
                    * len(
                        part
                    ),
                    hovertemplate=(
                        "%{x|%d %b %Y}"
                        "<br>"
                        + row_name
                        + ": %{hovertext}"
                        "<extra></extra>"
                    ),
                    showlegend=False,
                ),
                row=2,
                col=1,
            )

        else:

            figure.add_trace(
                go.Scatter(
                    x=part[
                        "reference_date"
                    ],
                    y=[
                        row_name
                    ]
                    * len(
                        part
                    ),
                    mode="markers",
                    marker={
                        "symbol": symbol,
                        "size": 9,
                        "color": color,
                    },
                    hovertext=[
                        direction_value
                    ]
                    * len(
                        part
                    ),
                    hovertemplate=(
                        "%{x|%d %b %Y}"
                        "<br>"
                        + row_name
                        + ": %{hovertext}"
                        "<extra></extra>"
                    ),
                    showlegend=False,
                ),
                row=2,
                col=1,
            )


def build_history_chart(
    prediction_frame: pd.DataFrame,
    price_frame: pd.DataFrame,
    period: str,
):

    figure = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=.10,
        row_heights=[
            .68,
            .32,
        ],
        subplot_titles=[
            "Evolución del precio",
            "Predicciones frente al resultado real",
        ],
    )

    # -----------------------------------------------------------------
    # PRECIO / VELAS
    # -----------------------------------------------------------------

    has_ohlc = (
        not price_frame.empty
        and
        price_frame[
            [
                "open",
                "high",
                "low",
                "close",
            ]
        ]
        .notna()
        .all(
            axis=1
        )
        .any()
    )

    if has_ohlc:

        candles = price_frame.dropna(
            subset=[
                "open",
                "high",
                "low",
                "close",
            ]
        )

        figure.add_trace(
            go.Candlestick(
                x=candles[
                    "date"
                ],
                open=candles[
                    "open"
                ],
                high=candles[
                    "high"
                ],
                low=candles[
                    "low"
                ],
                close=candles[
                    "close"
                ],
                increasing={
                    "line": {
                        "color": "#48d987",
                    },
                    "fillcolor": "#48d987",
                },
                decreasing={
                    "line": {
                        "color": "#ff6868",
                    },
                    "fillcolor": "#ff6868",
                },
                showlegend=False,
            ),
            row=1,
            col=1,
        )

    else:

        close = price_frame.dropna(
            subset=[
                "close",
            ]
        )

        if not close.empty:

            figure.add_trace(
                go.Scatter(
                    x=close[
                        "date"
                    ],
                    y=close[
                        "close"
                    ],
                    mode="lines",
                    line={
                        "width": 2,
                        "color": "#75bdf2",
                    },
                    showlegend=False,
                    hovertemplate=(
                        "%{x|%d %b %Y}"
                        "<br>Cierre: %{y:.2f}"
                        "<extra></extra>"
                    ),
                ),
                row=1,
                col=1,
            )

    # -----------------------------------------------------------------
    # PREDICCIONES
    # -----------------------------------------------------------------

    compact = period in {
        "3 meses",
        "1 año",
        "Todo",
    }

    add_direction_trace(
        figure,
        prediction_frame,
        "baseline_label",
        "Modelo financiero",
        compact,
    )

    add_direction_trace(
        figure,
        prediction_frame,
        "hybrid_label",
        "Modelo con noticias",
        compact,
    )

    add_direction_trace(
        figure,
        prediction_frame,
        "actual_label",
        "Resultado real",
        compact,
    )

    figure.update_yaxes(
        title_text="Precio",
        tickfont={
            "size": 10,
        },
        row=1,
        col=1,
    )

    figure.update_yaxes(
        title_text="",
        categoryorder="array",
        categoryarray=[
            "Resultado real",
            "Modelo con noticias",
            "Modelo financiero",
        ],
        tickfont={
            "size": 10,
        },
        row=2,
        col=1,
    )

    figure.update_xaxes(
        rangeslider_visible=False,
        row=1,
        col=1,
    )

    figure.update_xaxes(
        title_text="Fecha",
        tickfont={
            "size": 9,
        },
        row=2,
        col=1,
    )

    figure.update_layout(
        height=555,
        template="plotly_dark",
        margin={
            "l": 15,
            "r": 10,
            "t": 48,
            "b": 18,
        },
        font={
            "size": 10,
        },
        showlegend=False,
        hovermode="x",
    )

    return figure


def render_history(
    selected_tickers: list[str],
) -> None:

    history = load_history()
    prices = load_prices_ohlc()

    st.markdown(
        '<div class="selection-note">'
        + selection_message(
            selected_tickers
        )
        + '</div>',
        unsafe_allow_html=True,
    )

    period = st.radio(
        "Periodo",
        options=[
            "1 semana",
            "1 mes",
            "3 meses",
            "1 año",
            "Todo",
        ],
        index=1,
        horizontal=True,
        key="history_period_final_v2",
    )

    for ticker in selected_tickers:

        ticker_history = history.loc[
            history[
                "ticker"
            ].eq(
                ticker
            )
        ].copy()

        if ticker_history.empty:

            continue

        selected_dates = select_period_dates(
            ticker_history,
            period,
        )

        ticker_history = ticker_history.loc[
            ticker_history[
                "reference_date"
            ].isin(
                selected_dates
            )
        ].copy()

        ticker_prices = prices.loc[
            prices[
                "ticker"
            ].eq(
                ticker
            )
            & prices[
                "date"
            ].isin(
                selected_dates
            )
        ].copy()

        (
            comparable_n,
            baseline_acc,
            hybrid_acc,
            delta,
        ) = paired_metrics(
            ticker_history
        )

        with st.expander(
            company_label(
                ticker
            ),
            expanded=(
                len(
                    selected_tickers
                )
                == 1
            ),
        ):

            st.caption(
                f"{format_date_es(ticker_history['reference_date'].min())}"
                " — "
                f"{format_date_es(ticker_history['reference_date'].max())}"
            )

            c1, c2, c3, c4 = st.columns(
                4
            )

            with c1:

                metric_card(
                    "Jornadas comparables",
                    str(
                        comparable_n
                    ),
                )

            with c2:

                metric_card(
                    "Acierto financiero",
                    (
                        "—"
                        if baseline_acc is None
                        else
                        f"{baseline_acc:.1%}"
                    ),
                )

            with c3:

                metric_card(
                    "Acierto con noticias",
                    (
                        "—"
                        if hybrid_acc is None
                        else
                        f"{hybrid_acc:.1%}"
                    ),
                )

            with c4:

                if delta is None:

                    delta_text = "—"
                    css_class = ""

                else:

                    delta_text = (
                        f"{delta * 100:+.1f} pp"
                    )

                    css_class = (
                        "signal-up"
                        if delta > 0
                        else
                        (
                            "signal-down"
                            if delta < 0
                            else ""
                        )
                    )

                metric_card(
                    "Diferencia",
                    delta_text,
                    css_class=css_class,
                )

            figure = build_history_chart(
                ticker_history,
                ticker_prices,
                period,
            )

            st.plotly_chart(
                figure,
                width="stretch",
                config={
                    "displaylogo": False,
                    "responsive": True,
                    "modeBarButtonsToRemove": [
                        "lasso2d",
                        "select2d",
                    ],
                },
            )

            if period in {
                "1 semana",
                "1 mes",
            }:

                st.caption(
                    "▲ verde = subida · ▼ rojo = bajada."
                )

            else:

                st.caption(
                    "En periodos largos cada barra vertical "
                    "representa una jornada: "
                    "verde = subida · rojo = bajada."
                )


# =============================================================================
# INFORMACIÓN ADICIONAL
# =============================================================================

def render_additional_information() -> None:
    """
    Guía de uso e interpretación de la aplicación.

    Esta sección es exclusivamente informativa.
    No recalcula ni modifica predicciones, métricas,
    evidencia, configuraciones o artefactos.
    """

    # =========================================================================
    # CABECERA
    # =========================================================================

    st.markdown(
        "## Guía de uso e interpretación"
    )

    st.markdown(
        """
Esta sección explica cómo se genera y cómo debe interpretarse la
información presentada en la aplicación. Su objetivo es facilitar
la lectura de las predicciones sin convertirlas en recomendaciones
automáticas de inversión.
        """
    )


    # =========================================================================
    # 1. CÓMO FUNCIONA
    # =========================================================================

    st.markdown(
        "### 1. ¿Cómo funciona la aplicación?"
    )

    st.markdown(
        """
La aplicación genera una predicción diaria para cada empresa sobre la
**dirección esperada del cierre de la siguiente jornada bursátil (t+1)**
respecto al cierre de la jornada actual.

El proceso combina dos fuentes de información:

- **Información financiera:** precios y variables históricas de mercado.
- **Información textual:** señales derivadas de noticias recientes y de
  antecedentes históricos semánticamente comparables.

El modelo financiero genera primero una predicción base. Cuando existe
información semántica temporalmente válida y suficiente, esta señal se
evalúa junto con la predicción financiera y puede mantener o modificar
la dirección final presentada por el sistema.
        """
    )


    # =========================================================================
    # 2. PREDICCIÓN DIARIA
    # =========================================================================

    st.markdown(
        "### 2. ¿Cómo interpretar una predicción diaria?"
    )

    st.markdown(
        """
**Modelo financiero**  
Muestra la dirección estimada utilizando exclusivamente información
financiera histórica.

**Modelo con noticias**  
Muestra la dirección favorecida por la señal semántica obtenida a partir
de noticias recientes y antecedentes históricos comparables, cuando
existe evidencia suficiente.

**Predicción final**  
Representa la dirección resultante después de integrar la predicción
financiera y la señal semántica disponible.

**Nivel de confianza del patrón**  
Indica la fortaleza y consistencia de la evidencia histórica asociada
al patrón semántico utilizado. No representa una probabilidad garantizada
de que la predicción vaya a cumplirse.

**Evidencia favorable a subida / bajada**  
Muestra fuentes relacionadas con los antecedentes que contribuyen a la
señal semántica. Los enlaces permiten consultar la fuente utilizada para
facilitar la trazabilidad e interpretación del resultado.
        """
    )

    st.info(
        "▲ SUBE significa que el sistema estima que el cierre de t+1 "
        "será superior al cierre de t. "
        "▼ BAJA significa que estima que será inferior."
    )

    st.warning(
        "SUBE y BAJA son predicciones de dirección bursátil. "
        "No equivalen automáticamente a recomendaciones de COMPRAR "
        "o VENDER una acción."
    )


    # =========================================================================
    # 3. HISTÓRICO
    # =========================================================================

    st.markdown(
        "### 3. ¿Cómo interpretar el histórico?"
    )

    st.markdown(
        """
El histórico permite revisar cómo se comportaron las predicciones durante
el intervalo seleccionado y compararlas con el resultado posteriormente
observado.

**Jornadas comparables**  
Es el número de jornadas del periodo seleccionado para las que existen
tanto las predicciones necesarias como el resultado real conocido.

**Acierto financiero**  
Porcentaje de jornadas correctamente predichas por el modelo financiero
durante el periodo seleccionado.

**Acierto con noticias**  
Porcentaje de jornadas correctamente predichas por el modelo que incorpora
la información textual durante el mismo periodo.

**Diferencia**  
Muestra, en **puntos porcentuales (pp)**, cuánto aumenta o disminuye el
porcentaje de acierto del modelo con noticias respecto al modelo financiero.

Por ejemplo, si el modelo financiero obtiene un 44,4 % de acierto y el
modelo con noticias un 54,0 %, la diferencia es de aproximadamente
**+9,6 puntos porcentuales**.
        """
    )


    # =========================================================================
    # 4. IMPORTANTE: VENTANA SELECCIONADA
    # =========================================================================

    st.markdown(
        "### 4. El periodo seleccionado cambia los porcentajes"
    )

    st.markdown(
        """
Los porcentajes mostrados en el histórico se calculan **exclusivamente
sobre las jornadas comparables incluidas en el periodo seleccionado**.

Por esta razón, el resultado puede cambiar considerablemente al modificar
la ventana temporal.

Un porcentaje elevado en una ventana corta no representa necesariamente
el desempeño general del modelo. Siempre debe interpretarse conjuntamente
con el número de jornadas comparables.
        """
    )

    st.info(
        "Ejemplo: si un intervalo contiene 5 jornadas comparables y "
        "el modelo con noticias acierta las 5, la aplicación mostrará "
        "un acierto del 100 %. Esto significa únicamente que acertó "
        "5 de 5 jornadas en ese intervalo; no que el modelo tenga una "
        "precisión general del 100 %."
    )

    st.markdown(
        """
En periodos más largos, el número de observaciones aumenta y la métrica
ofrece una visión más estable del comportamiento histórico. Aun así,
el desempeño puede variar entre empresas y entre diferentes momentos
del mercado.
        """
    )


    # =========================================================================
    # 5. QUÉ MUESTRA EL GRÁFICO
    # =========================================================================

    st.markdown(
        "### 5. ¿Cómo leer el gráfico histórico?"
    )

    st.markdown(
        """
La parte superior muestra la **evolución del precio de la acción** durante
el periodo seleccionado.

La parte inferior compara, jornada por jornada:

- la dirección prevista por el **modelo financiero**;
- la dirección prevista por el **modelo con noticias**;
- y el **resultado real** posteriormente observado.

El color verde representa una subida y el rojo una bajada. Esta
representación permite identificar visualmente tanto los aciertos como
los errores de cada modelo.
        """
    )


    # =========================================================================
    # 6. ALCANCE
    # =========================================================================

    st.markdown(
        "### 6. Alcance y limitaciones"
    )

    st.markdown(
        """
La aplicación debe interpretarse como una herramienta de
**apoyo al análisis bursátil**, no como un sistema automático de
recomendación o ejecución de operaciones.

Debe considerarse que:

- el desempeño predictivo puede variar entre empresas y periodos;
- una similitud entre noticias actuales y antecedentes históricos no
  implica una relación causal;
- un nivel de confianza alto no garantiza que una predicción sea correcta;
- los resultados de una ventana temporal seleccionada son descriptivos
  de esa ventana;
- el comportamiento histórico no garantiza resultados futuros;
- la decisión final de comprar, mantener o vender una acción permanece
  bajo criterio y responsabilidad del usuario.
        """
    )


    # =========================================================================
    # 7. EVALUACIÓN CIENTÍFICA VS. CONSULTA DE LA APP
    # =========================================================================

    st.markdown(
        "### 7. Histórico de la aplicación y evaluación científica"
    )

    st.markdown(
        """
La consulta histórica de esta aplicación permite explorar diferentes
empresas y periodos, pero **no debe utilizarse para seleccionar a posteriori
la ventana con mejor desempeño y presentarla como resultado general del
modelo**.

La evaluación científica de la investigación se realiza bajo un diseño
previamente definido, manteniendo comparables las empresas, fechas,
observaciones y condiciones temporales entre el modelo financiero y
el modelo híbrido.

Por ello, los porcentajes que aparecen al seleccionar intervalos concretos
en la aplicación complementan la interpretación y el análisis de estabilidad,
pero no sustituyen los resultados de la evaluación experimental de la tesis.
        """
    )


    # =========================================================================
    # 8. PRINCIPIOS TEMPORALES
    # =========================================================================

    with st.expander(
        "Principios metodológicos y temporales"
    ):

        st.markdown(
            """
- Horizonte de predicción: **t+1**.
- Unidad de análisis: **empresa-fecha**.
- Solo se utiliza información disponible hasta el corte temporal de t.
- No se utilizan datos futuros para generar una predicción.
- Los antecedentes históricos utilizados deben tener su resultado conocido
  antes de poder emplearse como evidencia.
- Las predicciones históricas ya emitidas no se reescriben retrospectivamente.
- El modelo financiero sirve como referencia para evaluar el aporte adicional
  de la información textual.
            """
        )


    # =========================================================================
    # 9. GLOSARIO
    # =========================================================================

    with st.expander(
        "Glosario rápido"
    ):

        st.markdown(
            """
**t**  
Jornada bursátil actual utilizada como punto de referencia.

**t+1**  
Siguiente jornada bursátil.

**Baseline / modelo financiero**  
Modelo que utiliza exclusivamente variables financieras históricas.

**Señal semántica**  
Información derivada de relaciones entre noticias recientes y antecedentes
históricos comparables.

**Modelo híbrido**  
Sistema que combina la referencia financiera con la información semántica.

**Accuracy / acierto**  
Proporción de predicciones correctas respecto al total de observaciones
evaluadas.

**Punto porcentual (pp)**  
Unidad utilizada para expresar la diferencia directa entre dos porcentajes.
Por ejemplo, pasar de 45 % a 50 % equivale a una mejora de 5 pp.

**Outcome**  
Resultado real observado una vez que la jornada t+1 ya ha finalizado.
            """
        )




# =============================================================================
# MAIN
# =============================================================================


def main() -> None:



    synchronize_operational_cache()
    TAB_DAY = (
        "📌 Información diaria"
    )

    TAB_REASON = (
        "🔎 Detalle diario"
    )

    TAB_HISTORY = (
        "📈 Histórico"
    )

    TAB_MORE = (
        "🔬 Información adicional"
    )

    tab_labels = [
        TAB_DAY,
        TAB_REASON,
        TAB_HISTORY,
        TAB_MORE,
    ]

    if (
        "main_dashboard_tab"
        not in st.session_state
    ):

        st.session_state[
            "main_dashboard_tab"
        ] = TAB_DAY

    # Migra automáticamente una sesión del navegador que todavía
    # conserve el nombre anterior del segundo tab.
    if (
        st.session_state.get(
            "main_dashboard_tab"
        )
        == "💡 ¿Por qué esta predicción?"
    ):

        st.session_state[
            "main_dashboard_tab"
        ] = TAB_REASON

    if (
        st.session_state.get(
            "main_dashboard_tab"
        )
        not in tab_labels
    ):

        st.session_state[
            "main_dashboard_tab"
        ] = TAB_DAY

    active_tab = st.session_state.get(
        "main_dashboard_tab",
        TAB_DAY,
    )

    selected_tickers = render_sidebar()

    selected_date = None

    if active_tab in {
        TAB_DAY,
        TAB_REASON,
    }:

        st.sidebar.markdown(
            "---"
        )

        selected_date = (
            render_daily_date_selector()
        )

    if not selected_tickers:

        st.warning(
            "Selecciona al menos una acción."
        )

        st.stop()

    render_header(
        selected_date
    )

    (
        tab_day,
        tab_reason,
        tab_history,
        tab_more,
    ) = st.tabs(
        tab_labels,
        key="main_dashboard_tab",
        on_change="rerun",
    )

    if tab_day.open:

        with tab_day:

            render_information_day(
                selected_tickers,
                selected_date,
            )

    if tab_reason.open:

        with tab_reason:

            render_reason(
                selected_tickers,
                selected_date,
            )

    if tab_history.open:

        with tab_history:

            render_history(
                selected_tickers
            )

    if tab_more.open:

        with tab_more:

            render_additional_information()



if __name__ == "__main__":
    main()
