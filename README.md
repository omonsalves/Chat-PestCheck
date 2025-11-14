# PestCheck AI

PestCheck AI es un asistente inteligente para la identificación y manejo de plagas en cultivos de tomate, utilizando procesamiento de lenguaje natural (NLP) y análisis de sentimientos.

## Características

- Diagnóstico de plagas comunes: Mosca blanca, Caracha, Minador y Tizón tardío.
- Respuestas personalizadas y conversacionales.
- Recomendaciones de control químico y orgánico.
- Prevención de plagas y seguimiento de síntomas.
- Modelo de lenguaje para respuestas avanzadas usando DialoGPT-small.

## Requisitos

- Python >= 3.10
- Streamlit
- spaCy y modelo `es_core_news_sm`
- TextBlob
- Transformers (Hugging Face)
- PyTorch

## Instalación

1. Clonar el repositorio:

```bash
git clone https://github.com/usuario/Chat-PestCheck.git
cd Chat-PestCheck
```

2. Crear y activar entorno virtual (opcional pero recomendado):

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate
```

3. Instalar dependencias:

```bash
pip install -r requirements.txt
```

4. Descargar el modelo de spaCy:

```bash
python -m spacy download es_core_news_sm
```

## Uso

Ejecutar la app de Streamlit:

```bash
streamlit run chatPestCheck.py
```
