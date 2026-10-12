# Hybrid Stock Direction Prediction with Semantic News Signals

## Español

### Descripción

Repositorio asociado a una tesis de Maestría en Inteligencia Artificial sobre predicción bursátil diaria.

La investigación evalúa si patrones semánticos recurrentes identificados en noticias recientes aportan información predictiva adicional frente a un modelo financiero base congelado.

La variable objetivo es la **dirección del cierre de la siguiente jornada, t+1, respecto al cierre de t**, utilizando como unidad de análisis la combinación empresa-fecha.

### Comparación principal

- **Modelo financiero base:** utiliza variables financieras históricas.
- **Modelo híbrido:** utiliza la misma referencia financiera e incorpora señales derivadas de noticias y eventos mediante procesamiento de lenguaje natural.

Ambos modelos se comparan bajo las mismas empresas, fechas y observaciones.

### Universo de estudio

El universo está formado por diez empresas del NASDAQ-100:

`AAPL`, `MSFT`, `NVDA`, `AMZN`, `GOOGL`, `META`, `AVGO`, `TSLA`, `AMD` y `NFLX`.

### Principios metodológicos

La investigación mantiene los siguientes controles:

- frecuencia diaria;
- evaluación cronológica mediante walk-forward;
- uso exclusivo de información disponible hasta el corte diario de t;
- prevención explícita de data leakage;
- baseline financiero congelado durante la comparación científica final;
- comparación sobre observaciones empresa-fecha equivalentes;
- métricas principales: accuracy, precision, recall, F1 y balanced accuracy;
- separación entre la evidencia científica congelada y la evolución operacional prospectiva.

La configuración científica principal es **K20_A70**, seleccionada utilizando información previa al periodo confirmatorio de 2026.

También se incluye una ablación complementaria solicitada durante la revisión académica, **K20_A100**, diseñada posteriormente para analizar de forma exploratoria la contribución de la similitud semántica. Esta ablación no sustituye ni modifica la configuración científica principal.

### Estructura del repositorio

```text
src/
  app/          Aplicación Streamlit
  common/       Utilidades compartidas
  pipeline/     Pipeline operacional prospectivo
  scientific/   Análisis científicos y complementarios

config/         Configuración del proyecto
provenance/     Información de trazabilidad y reproducibilidad

PRODUCTION_RUNTIME_MANIFEST.json
SCIENTIFIC_REPRODUCIBILITY_MANIFEST.json
.env.example
```

Los datos de investigación, modelos, embeddings, estado operacional, artefactos generados, reportes de ejecución, backups y otros archivos grandes o mutables no se versionan en Git.

### Separación científica y operacional

La capa científica contiene los procedimientos utilizados para producir y evaluar los resultados de la tesis. La evidencia científica utilizada en la comparación final se mantiene congelada.

La capa operacional permite incorporar nueva información de forma prospectiva mediante actualización incremental, reentrenamiento periódico y adaptación controlada, sin modificar retrospectivamente las predicciones científicas previamente emitidas.

### Aplicación

La aplicación Streamlit permite visualizar:

- predicción financiera;
- señal semántica cuando existe evidencia disponible;
- dirección híbrida resultante;
- evidencia histórica relacionada;
- indicador interpretativo de confianza;
- resultado observado cuando la jornada objetivo ya ha sido resuelta.

El indicador de confianza **no representa una probabilidad calibrada de acierto** ni la probabilidad de que una acción suba o baje. Es una medida interpretativa de la consistencia de la evidencia histórica disponible.

### Reproducibilidad

El repositorio incluye manifiestos de reproducibilidad científica y de ejecución operacional que documentan el estado validado del código y la separación entre ambos componentes.

Los activos científicos pesados se conservan fuera de Git debido a su tamaño, mutabilidad o función dentro del pipeline.

### Limitaciones

Los resultados de la investigación muestran una mejora descriptiva del enfoque híbrido frente al baseline financiero seleccionado durante el periodo evaluado.

Sin embargo, los resultados no permiten afirmar superioridad estadísticamente concluyente, causalidad, rentabilidad de inversión ni una mejora validada en la toma de decisiones de usuarios.

### Contexto académico

**Tesis de Maestría en Inteligencia Artificial — México, 2026**

Autor: **Carlos Cosa del Valle**

---

## English

### Description

Repository associated with a Master's thesis in Artificial Intelligence focused on daily stock-market direction prediction.

The research evaluates whether recurrent semantic patterns identified in recent news provide additional predictive information beyond a frozen financial baseline.

The prediction target is the **direction of the next trading session's close, t+1, relative to the close at t**, using company-date as the unit of analysis.

### Primary comparison

- **Financial baseline:** historical financial variables.
- **Hybrid model:** the same financial reference combined with signals derived from recent news and events through natural language processing.

Both models are evaluated on the same companies, dates, and observations.

### Study universe

The study universe consists of ten NASDAQ-100 companies:

`AAPL`, `MSFT`, `NVDA`, `AMZN`, `GOOGL`, `META`, `AVGO`, `TSLA`, `AMD`, and `NFLX`.

### Methodological principles

The research maintains the following controls:

- daily frequency;
- chronological walk-forward evaluation;
- use only of information available by the daily cutoff at t;
- explicit prevention of data leakage;
- frozen financial baseline during the final scientific comparison;
- equivalent company-date observations across models;
- primary metrics: accuracy, precision, recall, F1, and balanced accuracy;
- separation between frozen scientific evidence and prospective operational evolution.

The primary scientific configuration is **K20_A70**, selected using information available before the 2026 confirmatory period.

A complementary reviewer-requested ablation, **K20_A100**, is also included. It was designed subsequently as an exploratory analysis of the contribution of semantic similarity and does not replace or modify the primary scientific configuration.

### Repository structure

```text
src/
  app/          Streamlit application
  common/       Shared utilities
  pipeline/     Prospective operational pipeline
  scientific/   Scientific and complementary analyses

config/         Project configuration
provenance/     Reproducibility and provenance information

PRODUCTION_RUNTIME_MANIFEST.json
SCIENTIFIC_REPRODUCIBILITY_MANIFEST.json
.env.example
```

Research datasets, model binaries, embeddings, operational state, generated artifacts, execution reports, backups, and other large or mutable files are intentionally not versioned in Git.

### Scientific and operational separation

The scientific layer contains the procedures used to produce and evaluate the thesis results. The scientific evidence used in the final comparison remains frozen.

The operational layer incorporates new information prospectively through incremental updating, periodic retraining, and controlled adaptation without retrospectively changing previously issued scientific predictions.

### Application

The Streamlit application presents:

- financial prediction;
- semantic signal when supporting evidence is available;
- resulting hybrid direction;
- related historical evidence;
- interpretive confidence indicator;
- observed outcome once the target session has been resolved.

The confidence indicator **is not a calibrated probability of correctness** and is not the probability that a stock will rise or fall. It is an interpretive measure of consistency in the available historical evidence.

### Reproducibility

The repository includes scientific reproducibility and operational runtime manifests documenting the validated code state and the separation between both components.

Large scientific assets are maintained outside Git because of their size, mutability, or role within the pipeline.

### Limitations

The research results show a descriptive improvement of the hybrid approach over the selected financial baseline during the evaluated period.

However, the results do not establish statistically conclusive superiority, causality, investment profitability, or validated improvement in user decision-making.

### Academic context

**Master's Thesis in Artificial Intelligence — Mexico, 2026**

Author: **Carlos Cosa del Valle**
