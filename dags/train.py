"""Training DAGs: submit the queued worker Job via the company gateway.

One factory, two DAGs (same gateway contract, different mode):

    promiseops_training        triggered by the ingestion asset; mode=train
    promiseops_monitor_train   weekly; mode=monitor-train (report first, fit only if recommended)

No fit call happens in the scheduler: the DAG resolves cutoffs, records the
dataset identity as lineage, and POSTs /training with a request_id hashed from
the DagRun identity (retries reuse it; a new run gets a new one — CONTRACTS.md).
The 202 response means submitted, not completed: observe the Job in your own
jobs namespace.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import promiseops_gateway as gateway
from airflow.sdk import Param, dag, task
from ingest import INGESTED_ASSET

# Reference cutoffs from docs/CONTRACTS.md ("Prediction and labels"); the team
# chooses and records its own splits, so every value is overridable per run.
DEFAULTS = {
    "train_end": "2017-10-31T23:59:59Z",
    "validation_end": "2017-12-31T23:59:59Z",
    "as_of": "2018-01-01T00:00:00Z",
}


def _build_training_dag(*, dag_id: str, schedule, mode: str, description: str):
    @dag(
        dag_id=dag_id,
        schedule=schedule,
        start_date=datetime(2026, 11, 18, tzinfo=UTC),
        catchup=False,
        max_active_runs=1,
        params={
            "as_of": Param(DEFAULTS["as_of"], type="string", format="date-time"),
            "train_end": Param(DEFAULTS["train_end"], type="string", format="date-time"),
            "validation_end": Param(DEFAULTS["validation_end"], type="string", format="date-time"),
            "image": Param(
                None,
                type=["null", "string"],
                description="worker image ref; default: Variable promiseops_worker_image",
            ),
            "source_commit": Param(
                None,
                type=["null", "string"],
                description="40-hex commit of the image; default: Variable promiseops_worker_commit",
            ),
        },
        tags=["promiseops", "training"],
        description=description,
    )
    def pipeline():
        @task
        def resolve_cutoffs(**context):
            params = context["params"]
            cutoffs = {name: params[name] for name in ("train_end", "validation_end", "as_of")}
            gateway.validate_cutoffs(**cutoffs)
            identity = gateway.run_cli(["dataset-identity", "--as-of", cutoffs["as_of"]])
            if identity.returncode != 0:
                raise RuntimeError(f"dataset-identity failed: {identity.stderr[-500:]}")
            lineage = json.loads(identity.stdout)
            print(json.dumps({"event": "training_lineage", "mode": mode, **cutoffs,
                              "dataset_identity": lineage["dataset_identity"]}, sort_keys=True))
            return cutoffs | {"dataset_identity": lineage["dataset_identity"]}

        @task(retries=2, retry_delay=timedelta(minutes=5))
        def submit_job(cutoffs: dict, **context):
            dag_run = context["dag_run"]
            params = context["params"]
            payload = {
                "image": params["image"] or gateway.variable(gateway.VARIABLE_WORKER_IMAGE),
                "source_commit": params["source_commit"] or gateway.variable(gateway.VARIABLE_WORKER_COMMIT),
                "train_end": cutoffs["train_end"],
                "validation_end": cutoffs["validation_end"],
                "as_of": cutoffs["as_of"],
                "mode": mode,
                "request_id": gateway.request_id_for(dag_run.dag_id, dag_run.run_id),
            }
            job = gateway.submit_training(payload)
            print(json.dumps({"event": "training_submitted", "mode": mode, **payload, "job": job},
                             sort_keys=True))
            return {"request_id": payload["request_id"], "mode": mode, "as_of": cutoffs["as_of"], "job": job}

        submit_job(resolve_cutoffs())

    return pipeline()


training_dag = _build_training_dag(
    dag_id="promiseops_training",
    schedule=[INGESTED_ASSET],
    mode="train",
    description="Queued candidate training after ingestion (gateway POST /training, mode=train)",
)
monitor_train_dag = _build_training_dag(
    dag_id="promiseops_monitor_train",
    schedule="@weekly",
    mode="monitor-train",
    description="Maturity-aware monitoring/retraining (gateway POST /training, mode=monitor-train)",
)
