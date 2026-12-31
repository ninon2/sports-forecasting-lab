# syntax=docker/dockerfile:1
# Image du tableau de bord et des tâches. Aucune clé ni donnée dans l'image :
#   - données : volumes /app/data et /app/reports
#   - clés    : dossier monté en lecture seule dans $SPORTS_AI_LAB_SECRETS

# python:3.12-slim, figée par empreinte (Dependabot propose les mises à jour)
ARG PYTHON_IMAGE=python:3.12-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76

FROM ${PYTHON_IMAGE} AS build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
COPY requirements.txt /tmp/requirements.txt
RUN python -m venv /opt/venv \
 && /opt/venv/bin/pip install -r /tmp/requirements.txt

FROM ${PYTHON_IMAGE}
# poppler-utils fournit pdftotext (lecture des règlements des jeux à gratter) ; libgomp1 est requis par LightGBM.
RUN apt-get update \
 && apt-get install -y --no-install-recommends poppler-utils libgomp1 \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --create-home --uid 10001 --shell /usr/sbin/nologin app
COPY --from=build /opt/venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SPORTS_AI_LAB_SECRETS=/run/secrets/sports-ai-lab
WORKDIR /app
# Code en lecture seule pour l'utilisateur de l'application ; seuls data/ et reports/ sont modifiables.
COPY . .
RUN mkdir -p data reports && chown app:app data reports
USER app
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4)"]
CMD ["streamlit", "run", "dashboard/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
