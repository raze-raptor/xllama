# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
FROM python:3.12-slim
RUN useradd --system --uid 10001 gw
WORKDIR /app
COPY gateway.py ./
COPY static ./static
USER gw
EXPOSE 8088
HEALTHCHECK --interval=30s --timeout=5s CMD python3 -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8088/healthz',timeout=4)"
CMD ["python3", "-u", "gateway.py"]
