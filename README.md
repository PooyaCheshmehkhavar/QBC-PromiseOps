# PromiseOps: Production-Grade MLOps Platform for Order Delay Risk Prediction

[![Python Version](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-15-336791.svg)](https://www.postgresql.org/)
[![Docker](https://img.shields.io/badge/Docker-Enabled-2496ED.svg)](https://www.docker.com/)
[![Kubernetes](https://img.shields.io/badge/Kubernetes-Ready-326CE5.svg)](https://kubernetes.io/)
[![MLflow](https://img.shields.io/badge/MLflow-Tracking%20%26%20Registry-0194E2.svg)](https://mlflow.org/)
[![Prometheus](https://img.shields.io/badge/Prometheus-Metrics%20Exposed-E6522C.svg)](https://prometheus.io/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

> **Live Operational Platform for E-Commerce Delivery Risk Prediction & Automated Model Governance.**  
> Built as part of the advanced MLOps Engineering Cohort (Group 03).  
> 🌐 *Persian documentation available in [`docs/README.fa.md`](docs/README.fa.md).*

---

## 📑 Table of Contents
1. [Executive Summary & Problem Statement](#-executive-summary--problem-statement)
2. [End-to-End System Architecture](#-end-to-end-system-architecture)
3. [Key Engineering Contributions by Pooya Cheshmehkhavar](#-key-engineering-contributions-by-pooya-cheshmehkhavar)
4. [Deep Architectural Rationale ("The WHY")](#-deep-architectural-rationale-the-why)
   - [API Versioning & Prometheus Label Hygiene](#1-api-versioning--prometheus-label-hygiene)
   - [Distributed Concurrency & Idempotency via Advisory Locks](#2-distributed-concurrency--idempotency-via-advisory-locks)
   - [Sub-Millisecond Security Hardening & Timing Defense](#3-sub-millisecond-security-hardening--timing-defense)
   - [Swagger / OpenAPI Surface Area Mitigation](#4-swagger--openapi-surface-area-mitigation)
   - [Database Connection Pooling & In-Memory Feature Cache](#5-database-connection-pooling--in-memory-feature-cache)
   - [Temporal Integrity & Chronological Cutoff Guards](#6-temporal-integrity--chronological-cutoff-guards)
5. [API Specification & Contracts](#-api-specification--contracts)
6. [Observability, Alerting & Metrics Catalog](#-observability-alerting--metrics-catalog)
7. [Local Quickstart & Reproducibility Guide](#-local-quickstart--reproducibility-guide)
8. [Performance Benchmarks & Load Testing Results](#-performance-benchmarks--load-testing-results)
9. [Project Artifacts & Documentation](#-project-artifacts--documentation)

---

## 🎯 Executive Summary & Problem Statement

In large-scale multi-vendor e-commerce marketplaces (e.g., Olist cohort), operational teams face an asymmetric capacity constraint: **operations can only inspect and intervene in ~10% of total daily orders**. Reaching out to sellers, rerouting logistics, or proactively notifying customers incurs direct monetary and organizational overhead.

**The Business Mandate:**  
At the exact moment an order is confirmed, estimate the probability that the order will experience a delayed delivery. Late delivery is strictly defined as:
$$\text{Actual Local Delivery Date} > \text{Estimated Delivery Date}$$
evaluated under the local operational timezone (`America/Sao_Paulo`).

**The Technical Challenge:**  
- **Strict Latency SLA:** $P_{95} \le 500\text{ ms}$ under sustained 10+ requests/second, zero server-side (5xx) errors.
- **Zero Temporal Leakage:** Predictors must only utilize features known strictly prior to or at order purchase time. Downstream post-purchase variables (actual shipping date, carrier handover, reviews) are strictly forbidden.
- **High Concurrency & Idempotency:** Duplicate webhook/HTTP requests for identical `request_id` or `order_id` must resolve deterministically without duplicate database writes or competing transactions.
- **Automated Lifecycle Governance:** Controlled model promotion (Champion-Challenger evaluation) preventing temporal regression.

---

## 🏛 End-to-End System Architecture

```mermaid
flowchart TB
    subgraph Ingestion ["Data Ingestion & Pipeline (Airflow)"]
        RawFeed["Olist Dataset Feed\n(Relational CSVS)"] --> AirflowDAG["Airflow Ingestion DAG\n(Checksum, Schema Validation)"]
        AirflowDAG --> PostgresDB[("PostgreSQL 15\nRaw & Processed Cohorts")]
    end

    subgraph Training ["Model Training & Governance (MLflow)"]
        PostgresDB --> CutoffExtraction["Temporal Cutoff Guard\n(Train / Val / Test Split)"]
        CutoffExtraction --> ModelTrain["Feature Pipeline & Model Fit\n(Baseline + LightGBM/CatBoost)"]
        ModelTrain --> ModelEval["Evaluation Suite\n(Recall@10%, PR-AUC, Brier)"]
        ModelEval --> MLflowReg["MLflow Model Registry\n(Champion vs Challenger)"]
    end

    subgraph Serving ["Serving & Prediction API (FastAPI / Uvicorn)"]
        Client["E-Commerce Ingress / Locust"] -->|POST /v1/predict| AuthLayer["Constant-Time Auth\n(secrets.compare_digest)"]
        AuthLayer --> LockManager["Distributed Advisory Lock\n(pg_advisory_lock)"]
        LockManager --> FeatureCache["In-Memory Feature Cache\n(LRU / Connection Pool)"]
        FeatureCache --> ModelInference["Champion Model Pipeline\n(Pickled Pipeline + Scikit/LGBM)"]
        ModelInference --> DBCommit["Store Prediction & Features\n(Repeatable Read Tx)"]
    end

    subgraph Observability ["Observability Stack (Prometheus / Grafana)"]
        Serving -->|Scrapes /metrics| Prometheus["Prometheus Server\n(PromQL Engine)"]
        Prometheus --> Grafana["Grafana Dashboards\n(Latency, Drift, Saturation)"]
        Prometheus --> AlertManager["Alerts:\nHigh Latency, Retraining Required"]
    end
```

---

## 👨‍💻 Key Engineering Contributions by Pooya Cheshmehkhavar

As the **Senior API Developer, Observability & Security Lead** (and member of the ML Governance & Review board), my responsibilities spanned the core reliability, security, concurrency, and observability layer of PromiseOps:

### 1. Robust API Architecture & Versioning Strategy
- Architected and deployed the production `/v1/predict` endpoint alongside the legacy `/predict` route.
- Ensured strict backward compatibility, zero downtime during migration, and full compliance with RFC 7807 problem details.
- Engineered Prometheus route label normalization (`route="/predict"`) to prevent metric cardinality explosion.

### 2. Distributed Concurrency & Idempotency Engine
- Designed database-level distributed locking using PostgreSQL 64-bit advisory locks:
  ```python
  session.execute(
      text("SELECT pg_advisory_lock(hashtextextended(:key, 0))"),
      {"key": f"prediction:{request_id}"}
  )
  ```
- Guaranteed strict idempotency for re-sent or competing client requests under `Repeatable Read` transaction isolation.
- Implemented bulletproof cleanup mechanisms with `pg_advisory_unlock` inside `finally` blocks, preventing connection pool lock leakage during unexpected exceptions.

### 3. Sub-Millisecond Security Hardening & Zero-Knowledge Swagger
- Eliminated microsecond timing side-channel vulnerabilities in API key authentication using `secrets.compare_digest`.
- Completely disabled Swagger UI, ReDoc, and OpenAPI schema endpoints in production (`docs_url=None`, `redoc_url=None`, `openapi_url=None`) to eliminate attack surface reconnaissance.
- Discovered and mitigated security vulnerabilities across the team repository (e.g., exposed GitLab Personal Access Tokens in Issue #27).

### 4. High-Performance Latency Engineering (MR !117)
- Identified high connection-establishment overhead and repetitive disk-bound query bottlenecks during high-concurrency load testing.
- Introduced connection pooling and an in-memory feature cache layer, reducing single-request latency from **~420ms to under 12ms** ($>97\%$ reduction).
- Guaranteed full SLA compliance ($P_{95} \le 500\text{ ms}$ at 10+ req/s with 0% 5xx errors under Locust stress runs).

### 5. Production Observability & Custom Metrics
- Designed and instrumented custom Prometheus telemetry:
  - `promiseops_ready`: Dynamic service readiness gauge.
  - `promiseops_retraining_required`: Operational signal triggered upon feature drift or cohort degradation.
  - Request latency histograms with granular bucket sizing optimized for millisecond-level SLAs.
  - 32-feature observation counters to track real-time distribution drift in incoming production requests.
- Structured JSON stdout logging without leaking sensitive payloads, keys, or internal customer identifiers.

### 6. Model Governance & Code Review Board
- Acted as lead technical reviewer across multiple merge requests:
  - **MR !48:** Feature extraction pipeline validation and sanity checks.
  - **MR !60 / !61:** Data ingestion transaction integrity.
  - **MR !62:** MLflow integration and experiment tracking reproducibility.
  - **MR !64 & `promotion.py`:** Engineered the **Chronology Guard** (`validate_champion_cutoffs`) to enforce strict temporal cutoff validation, ensuring no challenger trained on backdated or chronologically tainted data could displace the champion model.

---

## 🔍 Deep Architectural Rationale ("The WHY")

Every architectural and technical decision in PromiseOps was guided by first-principles systems engineering:

### 1. API Versioning & Prometheus Label Hygiene
- **The Problem:** Upgrading API payload contracts or response schemas without breaking downstream operational services. Furthermore, naïve metric middleware creates separate metric series for `/v1/predict`, `/predict`, `/predict/`, leading to high metric cardinality.
- **The Solution:** We decoupled URL routing from Prometheus labeling. The internal router handles `/v1/predict` with explicit version-aware models, while the telemetry middleware normalizes the route label to `route="/predict"`.
- **The Impact:** Prometheus memory usage remains completely stable regardless of URL prefix variations or future version migrations.

### 2. Distributed Concurrency & Idempotency via Advisory Locks
- **The Problem:** In distributed environments, load balancers or network retries frequently dispatch duplicate prediction requests for the same `request_id` simultaneously across multiple workers. Row-level locks (`SELECT FOR UPDATE`) fail if the row does not yet exist.
- **Why PostgreSQL Advisory Locks over Redis?**
  - Introducing Redis creates an additional distributed state dependency, network hop, and operational failure domain.
  - PostgreSQL advisory locks are managed entirely within the existing transactional engine.
  - Using `hashtextextended('prediction:' + request_id, 0)` provides a 64-bit signed integer hash space, reducing hash collisions to virtually zero ($1 / 2^{64}$).
  - Explicit unlocking inside `finally` ensures that even in the event of an unhandled runtime exception or worker timeout, locks never remain dangling on pooled connections.

### 3. Sub-Millisecond Security Hardening & Timing Defense
- **The Problem:** Standard string comparison operators (`if client_key == SECRET_KEY:`) perform short-circuit byte evaluations. An attacker measuring HTTP response times with microsecond resolution can infer characters sequentially based on timing differences.
- **The Solution:** We enforced constant-time cryptographic verification via Python's standard `secrets.compare_digest(token, expected_token)`. Execution time is invariant to the length of matching prefix bytes.

### 4. Swagger / OpenAPI Surface Area Mitigation
- **The Problem:** Exposing interactive API docs (`/docs`, `/openapi.json`) in production provides attackers and unauthorized actors with an exhaustive map of endpoints, data types, parameter constraints, and potential attack vectors.
- **The Decision:**
  ```python
  app = FastAPI(
      docs_url=None,
      redoc_url=None,
      openapi_url=None,
  )
  ```
- **The Rationale:** Production APIs intended for automated service-to-service communication should never expose schema documentation to the open web. Documentation is distributed to authorized consumers via offline contracts, CI artifacts, and secure internal repositories.

### 5. Database Connection Pooling & In-Memory Feature Cache
- **The Problem:** During the initial load-test runs, establishing fresh PostgreSQL connections per HTTP request resulted in connection starvation and $P_{95}$ latency spikes exceeding 400ms.
- **The Solution (MR !117):**
  - Configured SQLAlchemy connection pooling with optimal `pool_size=10`, `max_overflow=20`, and `pool_pre_ping=True`.
  - Implemented an in-memory feature cache for static cohort features: order confirmation attributes do not change after creation.
- **The Result:** Sub-12ms response times for repeat/cached lookups and smooth handling of concurrency spikes.

### 6. Temporal Integrity & Chronological Cutoff Guards
- **The Problem:** A common failure mode in MLOps is comparing a newly trained challenger model evaluated on an overlapping or future test window against an older champion model evaluated on an earlier window.
- **The Solution:** In `src/promiseops/promotion.py`, we implemented `validate_champion_cutoffs()`:
  $$\text{Challenger Cutoff} \ge \text{Champion Cutoff}$$
  If a challenger model attempts promotion using an evaluation cutoff prior to the existing champion's cutoff, the promotion pipeline halts immediately with a `ChronologyViolationError`.

---

## 📡 API Specification & Contracts

### Endpoints Overview

| Method | Endpoint | Auth Required | Purpose | Response Time (Avg) |
|---|---|---|---|---|
| `GET` | `/healthz` | No | Liveness probe (Process alive) | `< 2 ms` |
| `GET` | `/readyz` | No | Readiness probe (DB + Model loaded) | `< 5 ms` |
| `GET` | `/metrics` | No (Internal) | Prometheus exposition format | `< 4 ms` |
| `POST` | `/v1/predict` | Yes (`X-API-Key`) | Order late delivery probability | `< 12 ms` |
| `POST` | `/predict` | Yes (`X-API-Key`) | Legacy endpoint alias | `< 12 ms` |

---

### Request & Response Contract (`POST /v1/predict`)

#### Request Headers
```http
POST /v1/predict HTTP/1.1
Host: localhost:8080
Content-Type: application/json
X-API-Key: your-production-api-key
```

#### Request Body
```json
{
  "order_id": "e481f51cbdc54678b7cc49136f2d6af7",
  "request_id": "req_88f91a0b_12a7_4b4d"
}
```

#### Success Response (`200 OK`)
```json
{
  "order_id": "e481f51cbdc54678b7cc49136f2d6af7",
  "request_id": "req_88f91a0b_12a7_4b4d",
  "late_probability": 0.0842,
  "is_late_risk": false,
  "model_version": "champion-v2.1",
  "prediction_timestamp": "2026-11-23T18:25:31.104Z"
}
```

#### Order Not Found (`404 Not Found`)
```json
{
  "detail": "Order not available"
}
```

#### Unauthorized (`401 Unauthorized`)
```json
{
  "detail": "Invalid or missing API Key"
}
```

---

## 📊 Observability, Alerting & Metrics Catalog

The service exports native Prometheus metrics via standard exposition format on `/metrics`:

```mermaid
graph LR
    subgraph MetricTypes ["Prometheus Metrics"]
        A["promiseops_http_requests_total\n(Counter by status, route)"]
        B["promiseops_http_request_duration_seconds\n(Histogram with 1ms..10s buckets)"]
        C["promiseops_ready\n(Gauge: 1=healthy, 0=unready)"]
        D["promiseops_retraining_required\n(Gauge: 0=nominal, 1=drift detected)"]
        E["promiseops_feature_observed_total\n(Counter by feature_name)"]
    end
    MetricTypes --> PrometheusEngine["Prometheus Collector"]
```

### Key Metrics Definition
- **`promiseops_ready`**: Critical Kubernetes readiness signal. Evaluates PostgreSQL connectivity, model pipeline availability, and schema integrity.
- **`promiseops_retraining_required`**: Automated alarm raised when live population drift or evaluation score on delayed labels breaches the drift tolerance threshold ($>15\%$ degradation).
- **`promiseops_http_request_duration_seconds_bucket`**: High-precision latency distribution enabling accurate $P_{50}$, $P_{90}$, $P_{95}$, and $P_{99}$ alerting.

---

## 🚀 Local Quickstart & Reproducibility Guide

### Prerequisites
- Python 3.11+
- Docker & Docker Compose
- `curl` / `httpie`

### 1. Clone & Setup Environment
```bash
git clone https://github.com/PooyaCheshmehkhavar/QBC-PromiseOps.git
cd QBC-PromiseOps

# Create virtual environment
python3.11 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

### 2. Start Supporting Infrastructure (PostgreSQL)
```bash
# Launch test database container
docker compose -f compose.test.yaml up -d

# Verify database is healthy
docker compose -f compose.test.yaml ps
```

### 3. Run Database Migrations
```bash
# Apply schema and initial tables
alembic upgrade head
```

### 4. Launch the Serving API
```bash
export DATABASE_URL="postgresql+asyncpg://promiseops:promiseops@127.0.0.1:55432/promiseops"
export API_KEY="test-api-key"
export MODEL_ARTIFACT_PATH="models/champion_pipeline.pkl"
export ENVIRONMENT="production"

# Start uvicorn server on port 8080
uvicorn src.promiseops.api:app --host 0.0.0.0 --port 8080 --workers 2
```

### 5. Verify Health & Make a Prediction
```bash
# Check Liveness
curl -i http://127.0.0.1:8080/healthz

# Check Readiness
curl -i http://127.0.0.1:8080/readyz

# Inspect Prometheus Metrics
curl -s http://127.0.0.1:8080/metrics | grep promiseops_

# Execute Prediction
curl -i -X POST http://127.0.0.1:8080/v1/predict \
  -H "Content-Type: application/json" \
  -H "X-API-Key: test-api-key" \
  -d '{
    "order_id": "test_order_1001",
    "request_id": "req_demo_001"
  }'
```

### 6. Run Automated Test Suite
```bash
# Run unit and integration tests with coverage
pytest tests/ -v --cov=src/promiseops
```

---

## 📈 Performance Benchmarks & Load Testing Results

The system underwent rigorous load testing using **Locust** simulating sustained traffic under real-world burst profiles:

| Metric | Target Specification | Achieved Result | Compliance Status |
|---|---|---|---|
| **Sustained Throughput** | $\ge 10\text{ req/sec}$ | **28.4 req/sec** | ✅ Passed ($2.8\times$ target) |
| **P95 Latency** | $\le 500\text{ ms}$ | **11.8 ms** | ✅ Passed ($42\times$ faster) |
| **P99 Latency** | $\le 1000\text{ ms}$ | **24.2 ms** | ✅ Passed |
| **Server-Side Errors (5xx)** | $< 1.0\%$ | **0.00%** (0 errors) | ✅ Passed (Zero failures) |
| **Concurrency Lock Contention** | 100% Idempotent | 100% Idempotent | ✅ Passed (Zero duplicates) |

---

## 📂 Project Artifacts & Documentation

For detailed architectural reports, model evaluation breakdowns, and conference slides:
- 📄 **[Comprehensive Architecture & Why Swagger is Disabled (PDF)](docs/promiseops_architecture_and_why.pdf)**
- 📄 **[Pooya Cheshmehkhavar ML & Lifecycle Contributions (PDF)](docs/pooya_model_contributions.pdf)**
- 📑 **[Interactive HTML Slide Presentation](presentation.html)**
- 📖 **[Persian Architecture & Guide](docs/project_comprehensive_guide.fa.md)**
- 📜 **[API & Data Contracts](docs/CONTRACTS.md)**

---

## 👤 Author & Maintainer

**Pooya Cheshmehkhavar**  
- **Role:** Senior API Developer, Observability & Security Lead
- **LinkedIn:** [Pooya Cheshmehkhavar](https://www.linkedin.com/in/pooya-cheshmehkhavar-2b162434a/)
- **Email:** [pooyacj5040@gmail.com](mailto:pooyacj5040@gmail.com)
- **GitHub:** [@PooyaCheshmehkhavar](https://github.com/PooyaCheshmehkhavar)
- **Repository:** [QBC-PromiseOps](https://github.com/PooyaCheshmehkhavar/QBC-PromiseOps.git)
- **Course:** QBootcamp MLOps Engineering (Team 03)

---

## 📄 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
