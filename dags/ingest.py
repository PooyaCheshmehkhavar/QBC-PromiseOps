"""Ingestion DAG: fetch the feed from the company gateway and run the idempotent CLI.

Daily schedule; each run ingests every entry published by its ``as_of``
(the ``as_of`` param, default the data interval end). ``promiseops ingest-feed``
replays already-committed batches as no-ops, so the full re-ingest is safe and
keeps every run self-contained.

# ponytail: full re-ingest + full re-download each run; switch to incremental
# state when the dataset or the gateway makes it worth the complexity.
"""

from __future__ import annotations

import json
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

import promiseops_gateway as gateway
from airflow.exceptions import AirflowException, AirflowFailException
from airflow.sdk import Asset, Param, dag, task

# The training DAGs are scheduled on this asset: ingestion success triggers training.
INGESTED_ASSET = Asset("promiseops://feed/ingested")


@dag(
    dag_id="promiseops_ingest_feed",
    schedule="@daily",
    start_date=datetime(2026, 11, 18, tzinfo=UTC),
    catchup=False,
    max_active_runs=1,
    params={
        "as_of": Param(
            None,
            type=["null", "string"],
            format="date-time",
            description="replay cutoff; default: the run's data interval end",
        )
    },
    tags=["promiseops", "ingestion"],
)
def ingest_feed():
    @task(retries=2, retry_delay=timedelta(minutes=2))
    def download_feed(**context):
        as_of = context["params"].get("as_of") or context["data_interval_end"].isoformat()
        dest = Path(tempfile.mkdtemp(prefix="promiseops-feed-"))
        gateway.fetch_feed(as_of, dest)
        return {"as_of": as_of, "dir": str(dest)}

    @task(retries=0, outlets=[INGESTED_ASSET])
    def ingest(ref: dict):
        result = gateway.run_cli(["ingest-feed", ref["dir"], "--as-of", ref["as_of"]])
        if result.returncode == 3:
            # Exit 3 = a batch was rejected (corrupted data): retrying cannot help.
            raise AirflowFailException("ingest-feed rejected a batch; payload quarantined in the database")
        if result.returncode != 0:
            raise AirflowException(f"ingest-feed failed (exit {result.returncode}): {result.stderr[-1000:]}")
        receipts = [json.loads(line) for line in result.stdout.splitlines() if line]
        return {"as_of": ref["as_of"], "receipts": receipts}

    ingest(download_feed())


ingest_feed_dag = ingest_feed()
