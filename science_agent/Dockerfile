FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1

WORKDIR /app
COPY science_agent/requirements.txt /tmp/science-requirements.txt
RUN pip install --no-cache-dir -r /tmp/science-requirements.txt

COPY app/science_agent /app/app/science_agent
COPY science_agent/design_references.json /app/science_agent/
COPY prompts/science_answer.prompt prompts/science_extract.prompt /app/prompts/
COPY science_agent/docker-entrypoint.sh /app/science_agent/docker-entrypoint.sh

EXPOSE 8010
ENTRYPOINT ["sh", "/app/science_agent/docker-entrypoint.sh"]

FROM runtime AS bge
COPY science_agent/requirements-bge.txt /tmp/science-bge-requirements.txt
RUN pip install --no-cache-dir torch==2.14.0+cpu --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r /tmp/science-bge-requirements.txt \
    && pip check
COPY app/lm/model_init_lock.py /app/app/lm/model_init_lock.py
