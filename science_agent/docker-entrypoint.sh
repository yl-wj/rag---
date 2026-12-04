#!/bin/sh
set -eu

if [ "${SCIENCE_DOCKER_SKIP_IMPORT:-0}" != "1" ]; then
    if [ -n "${SCIENCE_MARS_MM_DIR:-}" ] && [ -f "$SCIENCE_MARS_MM_DIR/corpus/mars_data_v1.8/record_inventory.jsonl" ]; then
        python -m app.science_agent ingest-mars-mm --dataset-dir "$SCIENCE_MARS_MM_DIR"
    else
        echo "Skip auto-import: SCIENCE_MARS_MM_DIR is not mounted or missing record_inventory.jsonl."
    fi
fi

python -m app.science_agent reindex --if-needed
exec python -m app.science_agent serve --host 0.0.0.0 --port 8010
