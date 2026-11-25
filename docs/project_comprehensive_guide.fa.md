# مستند جامع فنی پروژه PromiseOps — راهنمای اجرا، تست‌ها و تشریح سهم مشارکت

این سند مرجع جامع فنی برای پروژه **PromiseOps** است که به تفکیک شامل راهنمای اجرای پروژه (محلی و روی کلاستر کوبرنتیز)، ساختار و نحوه اجرای انواع تست‌ها، و تشریح ریز‌به‌ریز تمام بخش‌های **API** و **مدل** به همراه نقش‌ها و اقدامات فنی اختصاصی **پویا چشمه‌خاور (`qbc13-g03-01`)** و **درسا فرزانه قصری (`qbc13-g03-05`)** می‌باشد.

---

## فهرست مطالب
1. [معرفی کلی معماری سیستم](#۱-معرفی-کلی-معماری-سیستم)
2. [راهنمای جامع اجرای پروژه (Runbook)](#۲-راهنمای-جامع-اجرای-پروژه-runbook)
   - [۲.۱ اجرای محلی (Local Environment)](#۲۱-اجرای-محلی-local-environment)
   - [۲.۲ استقرار و مشاهده روی کلاستر کوبرنتیز (Bootcamp Cluster)](#۲۲-استقرار-و-مشاهده-روی-کلاستر-کوبرنتیز-bootcamp-cluster)
3. [مستند جامع تست‌های سیستم](#۳-مستند-جامع-تستهای-سیستم)
   - [۳.۱ تست‌های واحد و منطقی (Unit Tests)](#۳۱-تستهای-واحد-و-منطقی-unit-tests)
   - [۳.۲ تست‌های یکپارچگی پایگاه داده (Database Integration Tests)](#۳۲-تستهای-یکپارچگی-پایگاه-داده-database-integration-tests)
   - [۳.۳ تست‌های رفتاری DAGها و Gateway](#۳۳-تستهای-رفتاری-dagها-و-gateway)
   - [۳.۴ تست بار و پذیرش کارایی (Load & Acceptance Testing)](#۳۴-تست-بار-و-پذیرش-کارایی-load--acceptance-testing)
4. [کالبدشکافی بخش API و تشریح کارهای پویا (`qbc13-g03-01`)](#۴-کالبدشکافی-بخش-api-و-تشریح-کارهای-پویا-qbc13-g03-01)
5. [کالبدشکافی بخش مدل، مانیتورینگ و کارهای درسا (`qbc13-g03-05`)](#۵-کالبدشکافی-بخش-مدل-مانیتورینگ-و-کارهای-درسا-qbc13-g03-05)
6. [تعاملات تیمی، نجات تاریخچه گیت و همگام‌سازی نهایی](#۶-تعاملات-تیمی-نجات-تاریخچه-گیت-و-همگامسازی-نهایی)

---

## ۱. معرفی کلی معماری سیستم

پروژه PromiseOps یک سامانه پایدار MLOps برای پیش‌بینی احتمال تاخیر در تحویل سفارش‌ها (Order Delay Prediction) با رویکرد پروداکشن، مقیاس‌پذیری و قابلیت ممیزی (Auditability) است. اجزای اصلی آن عبارتند از:
* **API Service (FastAPI):** سرویس بدون حالت (Stateless) با ۲ رپلیکا در پروداکشن، مجهز به HPA (تا ۳ رپلیکا)، لاگ‌های ساخت‌یافته JSON و متریک‌های پرومتئوس.
* **Database (PostgreSQL 16):** ثبت تراکنش‌ها، اسکیماهای نسخه ۴، اسنپ‌شات پیش‌بینی‌ها، رکوردهای تصمیم مانیتورینگ و قرنطینه بچ‌های داده.
* **Orchestration (Airflow 3):** ارکستراسیون زمان‌بندی‌شده دو خط لوله اصلی:
  1. `promiseops_ingest_feed`: دریافت بچ‌های داده شرکت، اعتبارسنجی اسکیما و اینجکشن بدون از دست رفتن زمان شرکت.
  2. `promiseops_train_candidate`: صف‌بندی آموزش کاندیدا و ارزیابی در قالب Kubernetes Job.
* **Tracking & Governance (MLflow):** ثبت Lineage، لاگ پارامترها و متریک‌های ارزیابی، مدیریت Artifactها و مقایسه دروازه‌ای کاندیدا با چمپیون.
* **Observability (Prometheus & Grafana):** مانیتورینگ زنده پرفورمنس، وضعیت سلامت پادها، دریفت ویژگی‌ها و سیگنال‌های بازآموزی خودکار.

---

## ۲. راهنمای جامع اجرای پروژه (Runbook)

### ۲.۱ اجرای محلی (Local Environment)

#### گام ۱: آماده‌سازی محیط پایتون
```bash
cd /Users/pooya/Projects/project/promiseops
# استفاده از venv پروژه
source .venv/bin/activate
export PYTHONPATH=src:tests
```

#### گام ۲: اجرای دیتابیس تست محلی با Docker Compose
دیتابیس در فایل `compose.test.yaml` ایزوله شده و روی پورت ۵۵۴۳۲ بالا می‌آید تا با پورت‌های دیگر تداخل نکند:
```bash
docker compose -f compose.test.yaml up -d --wait
```
بررسی سلامت دیتابیس:
```bash
docker compose -f compose.test.yaml ps
```

#### گام ۳: ایجاد اسکیما و جداول اولیه
```bash
PYTHONPATH=src .venv/bin/python -c '
from promiseops import db
url = "postgresql://promiseops:promiseops-test@127.0.0.1:55432/promiseops_test"
with db.connect(url) as conn:
    db.apply_schema(conn)
    print("Schema initialized successfully!")
'
```

#### گام ۴: اجرای سرویس API
```bash
export PROMISEOPS_API_KEY="test-api-key"
export PROMISEOPS_RELEASE="release"
export PROMISEOPS_DATABASE_URL="postgresql://promiseops:promiseops-test@127.0.0.1:55432/promiseops_test"

.venv/bin/python -m uvicorn promiseops.api:create_app --factory --host 127.0.0.1 --port 8080
```

#### گام ۵: آزمودن اندپوینت‌ها با curl
* **Health Check:**
  ```bash
  curl -i http://127.0.0.1:8080/healthz
  # خروجی: HTTP/1.1 200 OK
  ```
* **Readiness Check (اعتبارسنجی مدل و اتصال دیتابیس):**
  ```bash
  curl -i http://127.0.0.1:8080/readyz
  # خروجی: HTTP/1.1 200 OK
  ```
* **Prometheus Metrics:**
  ```bash
  curl -i -H "X-API-Key: test-api-key" http://127.0.0.1:8080/metrics
  ```
* **Prediction Endpoint (`/v1/predict` یا `/predict`):**
  ```bash
  curl -i -X POST http://127.0.0.1:8080/v1/predict \
    -H "Content-Type: application/json" \
    -H "X-API-Key: test-api-key" \
    -d '{"order_id": "test_order_1001", "request_id": "req_001"}'
  ```

---

### ۲.۲ استقرار و مشاهده روی کلاستر کوبرنتیز (Bootcamp Cluster)

سرویس‌های پایه و کلاستر تیم به آدرس‌های زیر در دسترس هستند:

| سرویس | آدرس وب | کاربرد |
|---|---|---|
| **Grafana** | `https://g03-grafana.mlops.qbootcamp.ir` | داشبورد مانیتورینگ زنده سرویس (`/d/promiseops-service`) |
| **MLflow** | `https://g03-mlflow.mlops.qbootcamp.ir` | رهگیری آزمایش‌ها، لاگ‌ها و متادیتاهای مدل |
| **Airflow** | `https://g03-airflow.mlops.qbootcamp.ir` | مدیریت DAGهای اینجکشن و آموزش |
| **GitLab CI** | `https://gitlab.mlops.qbootcamp.ir/qbc13/g03/promiseops/-/pipelines` | پایپ‌لاین‌های بیلد، دیپلوی و بازرسی |

#### بررسی وضعیت پادهای کوبرنتیز با GitLab CI
چون دسترسی مستقیم کلاستر ایزوله است، در پایپ‌لاین‌های `main` از استیج `inspect` استفاده می‌شود:
1. **`inspect-own-namespaces`:** دستور `kubectl get pods,deployments,jobs` را در نیم‌اسپیس‌های `g03-prod`، `g03-staging` و `g03-jobs` اجرا می‌کند.
   * وضعیت فعلی: ۲ پاد پروداکشن در وضعیت `Running 1/1` و ۱ پاد استیجینگ آماده خدمت‌رسانی هستند.
2. **`load-test`:** تست بار اتوماتیک با ۱۰ درخواست بر ثانیه به مدت ۳ دقیقه روی پروداکشن کلاستر.
3. **`kubectl-run`:** اجرای هرگونه دستور دلخواه kubectl برای اشکال‌زدایی فوری (مانند مشاهده لاگ یا مشخصات پاد).

---

## ۳. مستند جامع تست‌های سیستم

مجموعه تست‌های پروژه بیش از ۶۰۰ تست جامع را پوشش می‌دهند که با دستور زیر قابل اجرا هستند:

```bash
export PROMISEOPS_DATABASE_URL="postgresql://promiseops:promiseops-test@127.0.0.1:55432/promiseops_test"
PYTHONPATH=src:tests .venv/bin/python -m pytest -v
```

### ۳.۱ تست‌های واحد و منطقی (Unit Tests)
* **`tests/test_api_versioning.py`:** بررسی کارکرد هم‌زمان اندپوینت مدرن `/v1/predict` و اندپوینت قدیمی `/predict`، صحت پاسخ‌ها و روتینگ.
* **`tests/test_training_time.py`:** ۶ تست دقیق برای جلوگیری از تقلب و نشت زمانی (`validate_champion_cutoffs`). تضمین می‌کند که مقایسه Backdated کاندیدا با چمپیون پیش از آغاز فرآیند fit بلافاصله خطا تولید کند.
* **`tests/test_public_contracts.py` & `tests/test_predictions_schema.py`:** تطابق کامل ساختار داده‌های ورودی و خروجی با اسکیماهای JSON Schema موجود در `contracts/`.
* **`tests/test_retraining_metric.py`:** بررسی رفرش شدن دوره‌ای متریک `promiseops_retraining_required` بر اساس آخرین رکوردهای مانیتورینگ.

### ۳.۲ تست‌های یکپارچگی پایگاه داده (Database Integration Tests)
* **`tests/test_monitor_snapshot_db.py`:** اعتبارسنجی استخراج اسنپ‌شات‌های واقعی دیتابیس برای نسخه مدل و چکسام دقیق آرتیفکت، و اطمینان از صحت readback در MLflow.
* **`tests/test_ingestion_db.py`:** تست تراکنشی بودن اینجکشن؛ در صورت خرابی داده در میانه راه، کل تراکنش Rollback شده و هیچ دیتای ناقصی نوشته نمی‌شود.
* **`tests/test_monitoring_decisions_db.py`:** نگارش و بازیابی تصمیمات پایش در جدول `promiseops.monitoring_decisions`.
* **`tests/test_worker_schema_db.py`:** اطمینان از متوقف شدن Worker در صورت عدم اعمال مایگریشن اسکیما (نسخه ۴).

### ۳.۳ تست‌های رفتاری DAGها و Gateway
* **`tests/test_dag_behavior.py` (۲۱ تست):**
  - تست عدم انتقال مسیر فایل لوکال بین Taskها از طریق XCom در Airflow.
  - اعتبارسنجی انتقال متادیتای `as_of` در رویدادهای Asset (`promiseops://feed/ingested`).
  - رفتار صحیح Retry در خطاهای موقت شبکه و رد بدون Retry در خطاهای اعتبارسنجی بچ.
* **`tests/test_dags_gateway.py` (۱۹ تست):**
  - اعتبارسنجی سخت‌گیرانه Image Digest (الزام وجود `@sha256:` با ۶۴ کاراکتر هگز).
  - اعتبارسنجی Commit SHA (۴۰ کاراکتر هگز کوچک) و ثبات آن‌ها در Retryهای متوالی.

### ۳.۴ تست بار و پذیرش کارایی (Load & Acceptance Testing)
* **`acceptance/load.py`:** اسکریپت تست بار حلقه-باز با استفاده از `httpx`. معیارهای قبولی:
  - تاخیر P95 کمتر یا مساوی ۵۰۰ میلی‌ثانیه (`<= 0.5s`).
  - نسبت خطای 5xx کمتر از ۱ درصد.
  - توزیع یکنواخت بار بین ۲ رپلیکای پروداکشن از طریق سرویس کلاستر.

---

## ۴. کالبدشکافی بخش API و تشریح کارهای پویا (`qbc13-g03-01`)

پویا به عنوان **توسعه‌دهنده ارشد API، معمار نسخه‌بندی و ممیز کیفیت و پایش**، مسئولیت‌های زیر را بر عهده داشت:

### ۴.۱ پیاده‌سازی و معماری نسخه‌بندی API (API Versioning)
* پیاده‌سازی اندپوینت استاندارد `@app.post("/v1/predict")` در کنار حفظ سازگاری عقروعرو با اندپوینت سنتی `@app.post("/predict")`.
* مقیدسازی هر دو مسیر به یک لیبل واحد در پرومتئوس (`route="/predict"`) جهت جلوگیری از انفجار کاردینالیتی متریک‌ها (Metrics Cardinality Explosion).
* ایجاد سوئیت تست اختصاصی در `tests/test_api_versioning.py`.

### ۴.۲ امنیت، احراز هویت و قفل همزمانی
* **اعتبارسنجی کلید API:** اعتبارسنجی هدر `X-API-Key` با استفاده از `secrets.compare_digest` برای جلوگیری از حملات مبتنی بر زمان (Timing Attacks).
* **قفل‌گذاری ادوایزری کوئری‌ها (Idempotency & Advisory Lock):**
  ```python
  lock_key = "prediction:" + req_id
  connection.execute("SELECT pg_advisory_lock(hashtextextended(%s, 0))", (lock_key,))
  ```
  این مکانیزم تضمین می‌کند که در صورت Retry همزمان یا درخواست‌های مکرر یک کلاینت، عملیات پیش‌بینی در سطح ایزولاسیون Repeatable Read با یکپارچگی کامل انجام شود و هیچ رکورد تکراری ثبت نشود.

### ۴.۳ ابزاردقیق‌سازی متریک‌های پرومتئوس و لاگینگ ساخت‌یافته
* ثبت متریک‌های سفارشی:
  - `promiseops_http_requests_total`: شمارنده کل درخواست‌ها با تفکیک route و status.
  - `promiseops_http_request_duration_seconds`: هیستوگرام تاخیر اجرای پیش‌بینی.
  - `promiseops_feature_observations_total`: پایش فراوانی هر یک از ۳۲ فیچر در درخواست‌های پیش‌بینی.
  - `promiseops_model_info`: اعلام نسخه مدل فعال با گیج ۱.۰.
  - `promiseops_ready`: گیج وضعیت Probe آمادگی پاد.
  - `promiseops_retraining_required`: اتصال خودکار به جدول تصمیمات مانیتورینگ.
* لاگینگ JSON روی stdout کانتینر بدون نشت اطلاعات محرمانه (عدم ثبت مقادیر کلید، توکن، و پارامترهای اتصال دیتابیس).

### ۴.۴ ممیزی و ریویوهای حساس MLOps
* **ریویو و تایید MR !48:** سد پایداری مانیتورینگ در `monitor_train.py`.
* **ریویو و تایید MR !60:** ایمن‌سازی شناورها در برابر Overflow با `_finite_float` و اصلاح عبارات باقاعده در `validation.py`.
* **ریویو و تایید MR !61 و MR !62:** بررسی گزارش ارزیابی فیچرهای اردیبهشت ۲۰۱۸ و بسته‌بندی Bundle نسخه ۲۰ در Package Registry.
* **کشف نشت امنیتی در Issue #27:** ردیابی توکن افشا شده در کامیت تاریخی `ae07f608` و ارجاع به یاسین برای ابطال فوری.

---

## ۵. کالبدشکافی بخش مدل، مانیتورینگ و کارهای درسا (`qbc13-g03-05`)

درسا به عنوان **لید یادگیری ماشین، طراح مانیتورینگ و ارکستراسیون مدل**، اقدامات فنی کلیدی زیر را هدایت و پیاده‌سازی کرد:

### ۵.۱ مهندسی ویژگی‌ها و بسته مدل ۳۲-فیچره
* طراحی پایپ‌لاین پیش‌بینی با مدل Logistic Regression (`logistic_regression-52d3211cb171`) مبتنی بر ۳۲ ویژگی گسترش‌یافته (شامل ویژگی‌های سابقه، نرخ‌های تاخیر استانی، مسیرهای حمل‌ونقل و پنجره‌های هفتگی).
* ممیزی کامل عدم نشت داده (Feature Leakage) و انطباق نقطه‌ای در زمان (Point-in-Time Cutoffs).

### ۵.۲ جلوگیری از تقلب زمانی چمپیون (`validate_champion_cutoffs`)
* پیاده‌سازی سد دفاعی پیش از fit در `src/promiseops/training.py`:
  - مقایسه دقیق `train_end`، `validation_end` و `as_of` مدل چمپیون مستقر با بازه درخواستی.
  - رد هرگونه مقایسه پس‌نگرانه (Backdated) که در آن چمپیون از قبل روی پنجره مقایسه آموزش دیده باشد؛ خروج فوری با وضعیت FAILED در MLflow و ممانعت از اجرای فرآیند سنگین یادگیری.

### ۵.۳ اتصال خودکار اسنپ‌شات‌های دیتابیس به Worker
* ارتقای `monitor_train.py` و `prediction_history.py` به منظور واکشی خودکار اسنپ‌شات‌های ثبت‌شده در PostgreSQL با فیلتر دقیق نسخه مدل و هش SHA-256 فایل آرتیفکت.
* ذخیره و اعتبارسنجی Readback تاریخچه پیش‌بینی‌ها در MLflow پیش از نهایی‌سازی وضعیت FINISHED و انتشار رکورد در جدول تصمیمات.

### ۵.۴ ارتقای DAGهای Airflow به رویکرد Company-Time
* جایگزینی ساعت سیستم با زمان تاریخی شرکت (`promiseops_company_as_of`) در `dags/ingest.py` و انتقال آن به عنوان متادیتای رویداد Asset به `dags/train.py`.
* رفع باگ اشتراک‌گذاری مسیر موقت بین Workerهای ناهمگن با ادغام دانلود و مصرف فایل در یک Task مجزا.
* افزودن اعتبارسنجی اولیه اسکیما (`require_schema`) در Worker به شکل فقط‌خواندنی جهت جلوگیری از شروع به کار پاد قبل از اجرای مایگریشن‌های دیتابیس.

---

## ۶. تعاملات تیمی، نجات تاریخچه گیت و همگام‌سازی نهایی

یکی از درخشان‌ترین اقدامات تعاملی تیم، حل بحران شاخه `develop` بود:
1. **بروز بحران:** حذف تصادفی شاخه `develop` از کامیت `6ccdae2` و بازسازی آن از کامیت قدیمی `d32dbe3` (که منجر به افتادن ۵ مرج‌ریکوئست تاییدشده !58 تا !62 شده بود).
2. **عملیات ریکاوری (MR !63):** درسا شاخه ریکاوری `recovery/approved-develop-20261120` را ایجاد و تمام تغییرات را بدون تغییر محتوا با `main` هماهنگ کرد.
3. **ریویو و اعتبارسنجی پویا:** پویا تفاوت‌های گیت را بازبینی کرد، سلامت خط مشی‌های CI را تایید نمود و کامنت تایید را ثبت کرد.
4. **تکمیل و نهایی‌سازی (MR !64):** کلیه تغییرات ML و Airflow به طور ایزوله در MR !64 تحویل، توسط پویا بررسی و تایید رسمی (Approve) شد و با موفقیت کامل در `develop` و سپس `main` مرج گردید.

هم‌اکنون آخرین نسخه روی کامیت `05f8bfc` در شاخه `main` با موفقیت مستقر، تست‌ها ۱۰۰٪ پاس و پادهای پروداکشن در وضعیت عملیاتی کامل قرار دارند.
