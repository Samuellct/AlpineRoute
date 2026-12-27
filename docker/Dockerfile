# backend AlpineRoute -- python:3.11-slim + pip wheels

FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    NUMBA_CPU_NAME=generic

RUN apt-get update && apt-get install -y --no-install-recommends \
    libexpat1 libsqlite3-0 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/ ./backend/

# volume pour le cache DEM + base SQLite
VOLUME /app/data

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

WORKDIR /app/backend

# moteur compile ici, sinon le premier calcul attend ; generic : l'image tourne sur un autre processeur
RUN python -c "import numpy as np; from alpineroute.routing.engine import warm_up; \
from alpineroute.dem.edition import _block_mean, compute_roughness; \
warm_up(); a = np.ones((20, 20), np.float32); compute_roughness(a, 1.0); _block_mean(a, 5)"

CMD ["uvicorn", "alpineroute.api.main:app", \
     "--host", "0.0.0.0", "--port", "8000", \
     "--log-level", "info"]
