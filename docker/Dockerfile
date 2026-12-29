# backend AlpineRoute -- env conda-forge fige par conda-lock.yml, copie dans une debian nue

FROM mambaorg/micromamba:2-debian12-slim@sha256:bd7f1077166c1c71e9375a0e54835f151d5f216b96301b75f888c53c46d8e78b AS env
USER root
COPY conda-lock.yml /tmp/conda-lock.yml
RUN micromamba create -y -p /opt/env --category main -f /tmp/conda-lock.yml \
    && find /opt/env -name '*.a' -delete \
    && rm -rf /opt/env/include /opt/env/conda-meta/*.pyc

FROM debian:12-slim@sha256:8fc23199a66929a35c183c2592c022cd5a99f07fd512fc0e1b9cee4b7329fe2c

COPY --from=env /opt/env /opt/env

# ce que "activate" poserait
ENV PATH=/opt/env/bin:$PATH \
    GDAL_DATA=/opt/env/share/gdal \
    PROJ_DATA=/opt/env/share/proj \
    SSL_CERT_FILE=/opt/env/ssl/cacert.pem \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    NUMBA_CPU_NAME=generic

COPY backend/ /app/backend/

# compte sans droits ; /app/data et /app/cache sont montes par compose
RUN useradd --uid 1000 --create-home app \
    && mkdir -p /app/data /app/cache && chown -R app:app /app/data /app/cache /app/backend
USER app

# base SQLite et traces GPX
VOLUME /app/data

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health', timeout=4)" || exit 1

WORKDIR /app/backend

# moteur compile ici, sinon le premier calcul attend ; generic : l'image tourne sur un autre processeur
RUN python -c "import numpy as np; from alpineroute.routing.engine import warm_up; \
from alpineroute.dem.edition import _block_mean, compute_roughness; \
from alpineroute.cost.steep import high_bars, above_bar; \
warm_up(); a = np.ones((20, 20), np.float32); high_bars(a, a > 0, 1.0); above_bar(a, a, a > 0, 1.0, 50); compute_roughness(a, 1.0); _block_mean(a, 5)"

CMD ["uvicorn", "alpineroute.api.main:app", \
     "--host", "0.0.0.0", "--port", "8000", \
     "--log-level", "info"]
