import asyncio
import fcntl
import json
import logging
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Optional

import colorlog
import psutil
import requests
import sentry_sdk
import torch
import uvicorn
from doclayout_yolo import YOLOv10
from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from logtail import LogtailHandler
from prometheus_client import REGISTRY, Gauge, generate_latest
from sentry_sdk.integrations.asgi import SentryAsgiMiddleware
from sqlalchemy import Column, String, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.ext.declarative import declarative_base
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

load_dotenv()

# Background executor for async HTTP work (logs, metrics)
BACKGROUND_EXECUTOR = ThreadPoolExecutor(max_workers=4)
DB_AVAILABLE = True

# Request ID context management
request_context = ContextVar("request_context", default={})
_helper_logger = logging.getLogger(__name__)


# Request ID Middleware
class RequestIDMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        request_id = str(uuid.uuid4())
        token = request_context.set({"request_id": request_id})

        response = await call_next(request)

        response.headers["X-Request-ID"] = request_id
        request_context.reset(token)
        return response


# Request ID Filter for logging
class RequestIdFilter(logging.Filter):
    def filter(self, record):
        record.request_id = request_context.get().get("request_id", "N/A")
        return True


# Configure logging

# Load Better Stack configuration
BETTER_STACK_SOURCE_TOKEN = os.getenv("BETTER_STACK_SOURCE_TOKEN")
BETTER_STACK_LOGS_HOST = os.getenv("BETTER_STACK_LOGS_HOST")

# Limit excessively large query/query params in logs
try:
    LOG_QUERY_VALUE_LIMIT = int(os.getenv("LOG_QUERY_VALUE_LIMIT", "200"))
except ValueError:
    LOG_QUERY_VALUE_LIMIT = 200
_omit_keys_raw = os.getenv(
    "LOG_QUERY_OMIT_KEYS",
    "utm_source,utm_medium,utm_campaign,utm_term,utm_content,utm_id,fbclid,gclid",
)
LOG_QUERY_OMIT_KEYS = {
    key.strip().lower() for key in _omit_keys_raw.split(",") if key.strip()
}


# JSON Formatter for Better Stack and file logging
def _summarize_query_value(value: str, limit: int) -> str:
    if value is None:
        return ""
    if len(value) <= limit:
        return value
    head = max(10, limit // 2)
    tail = max(5, limit - head)
    return f"{value[:head]}...{value[-tail:]}(len={len(value)})"


class JsonFormatter(logging.Formatter):
    def format(self, record):
        log_object = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "message": record.getMessage(),
            "request_id": getattr(record, "request_id", "N/A"),
        }
        if record.exc_info:
            log_object["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_object, ensure_ascii=False)


class MaxLevelFilter(logging.Filter):
    def __init__(self, max_level: int):
        super().__init__()
        self.max_level = max_level

    def filter(self, record: logging.LogRecord) -> bool:
        return record.levelno <= self.max_level


def _truncate_message(message: str, limit: int) -> str:
    if not message:
        return ""
    if len(message) <= limit:
        return message
    return f"{message[:limit]}...(len={len(message)})"


def _post_betterstack_log(host: str, token: str, payload: dict):
    try:
        url = host.rstrip("/") + "/"
        requests.post(
            url,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {token}",
            },
            json=payload,
            timeout=5,
        )
    except Exception as e:
        _helper_logger.debug(f"Failed to send slim log: {e}")


class BetterStackInfoHandler(logging.Handler):
    def __init__(
        self,
        host: str,
        token: str,
        app_name: Optional[str] = None,
        source_id: Optional[str] = None,
        max_message_length: int = 512,
    ):
        super().__init__(level=logging.INFO)
        self.host = host.rstrip("/")
        self.token = token
        self.app_name = app_name
        self.source_id = source_id
        self.max_message_length = max_message_length

    def emit(self, record: logging.LogRecord):
        if record.levelno > logging.INFO:
            return
        if not self.host or not self.token:
            return
        try:
            message = self.format(record)
            payload = {
                "dt": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
                "level": record.levelname.lower(),
                "message": _truncate_message(message, self.max_message_length),
                "request_id": getattr(record, "request_id", "N/A"),
            }
            if self.app_name:
                payload["_app"] = self.app_name
            if self.source_id:
                payload["_source_id"] = self.source_id
            BACKGROUND_EXECUTOR.submit(
                _post_betterstack_log,
                self.host,
                self.token,
                payload,
            )
        except Exception as exc:
            if logging.raiseExceptions:
                raise exc


# Initialize logger with env-driven level (default INFO to keep production logs concise)
LOG_LEVEL_NAME = os.getenv("LOG_LEVEL", "INFO").upper()
LOG_LEVEL_VALUE = getattr(logging, LOG_LEVEL_NAME, None)
if not isinstance(LOG_LEVEL_VALUE, int):
    LOG_LEVEL_VALUE = logging.INFO
    _log_level_warning = (
        f"Invalid LOG_LEVEL '{LOG_LEVEL_NAME}' provided. Falling back to INFO."
    )
else:
    _log_level_warning = None

# Reconfigure root logger explicitly so uvicorn's default handlers/levels
# don't override LOG_LEVEL or cause duplicate emission.
logger = logging.getLogger()
logger.handlers.clear()
logger.setLevel(LOG_LEVEL_VALUE)

# Enrich all records with request_id.
logger = logging.getLogger()
logger.addFilter(RequestIdFilter())

# Handler 1: Console (colorlog for readability)
console_formatter = colorlog.ColoredFormatter(
    "%(asctime)s %(log_color)s%(levelname)-8s%(reset)s %(message)s [req_id:%(request_id)s]",
    datefmt="%Y-%m-%d %H:%M:%S",
)
stream_handler = colorlog.StreamHandler()
stream_handler.setFormatter(console_formatter)
logger.addHandler(stream_handler)

# Handler 2: Better Stack (real-time log streaming)
BETTER_STACK_APP_NAME = os.getenv("BETTER_STACK_APP_NAME", "log_ml_server")
BETTER_STACK_SOURCE_ID = os.getenv("BETTER_STACK_SOURCE_ID")

if BETTER_STACK_SOURCE_TOKEN and BETTER_STACK_LOGS_HOST:
    slim_handler = BetterStackInfoHandler(
        host=BETTER_STACK_LOGS_HOST,
        token=BETTER_STACK_SOURCE_TOKEN,
        app_name=BETTER_STACK_APP_NAME,
        source_id=BETTER_STACK_SOURCE_ID,
    )
    slim_handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(slim_handler)

    logtail_handler = LogtailHandler(
        source_token=BETTER_STACK_SOURCE_TOKEN,
        host=BETTER_STACK_LOGS_HOST
    )
    logtail_handler.setLevel(logging.WARNING)
    logger.addHandler(logtail_handler)
    logger.info("Better Stack logging system activated (slim info logs, full warning+)")
else:
    logger.warning(
        "BETTER_STACK_SOURCE_TOKEN or BETTER_STACK_LOGS_HOST not set, Better Stack logging disabled"
    )

# Handler 3: File (JSON format for structured logging)
file_handler = logging.FileHandler("app.log", mode="a", encoding="utf-8")
file_handler.setFormatter(JsonFormatter())
logger.addHandler(file_handler)

if _log_level_warning:
    logger.warning(_log_level_warning)


def _post_metric(url: str, token: str, name: str, value: float):
    try:
        requests.post(
            url,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {token}",
            },
            json={
                "dt": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC"),
                "name": name,
                "gauge": {"value": value},
            },
            timeout=5,
            verify=True,
        )
    except Exception as e:
        logger.debug(f"Failed to send metric: {e}")


def send_metric_to_betterstack(name: str, value: float):
    """Send metrics to Better Stack without blocking request handling."""
    url = os.getenv("BETTER_STACK_METRICS_URL")
    token = os.getenv("BETTER_STACK_METRICS_TOKEN")

    if not url or not token:
        return

    try:
        BACKGROUND_EXECUTOR.submit(_post_metric, url, token, name, value)
    except Exception as e:
        logger.debug(f"Failed to schedule metric send: {e}")


# Temporary file directory
TEMP_DIR = os.path.join(os.path.dirname(__file__), "temp")
os.makedirs(TEMP_DIR, exist_ok=True)


# Custom Logging Middleware
class LoggingMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        start_time = time.time()
        if logger.isEnabledFor(logging.DEBUG):
            query_params = dict(request.query_params)
            logger.debug(
                "File upload: before url=%s page_index=%s",
                query_params.get("url"),
                query_params.get("page_index"),
            )
        try:
            response = await call_next(request)
        except Exception as e:
            response = JSONResponse(
                status_code=500, content={"detail": "Internal Server Error"}
            )
            raise e  # Re-raise the exception after creating the response

        process_time = (time.time() - start_time) * 1000  # In milliseconds

        # Get the required details
        method = request.method
        url = request.url.path
        query_params = dict(request.query_params)
        if query_params:
            safe_pairs = []
            for key, value in query_params.items():
                if key.lower() in LOG_QUERY_OMIT_KEYS:
                    continue
                safe_value = _summarize_query_value(value, LOG_QUERY_VALUE_LIMIT)
                safe_pairs.append(f"{key}={safe_value}")
            url += "?" + "&".join(safe_pairs)
        status_code = response.status_code
        ip = request.headers.get(
            "x-forwarded-for", request.client.host if request.client else "unknown"
        )
        content_length = response.headers.get("content-length", "-")
        response_time = f"{process_time:.2f}"

        log_message = " ".join(
            [
                method,
                url,
                str(status_code),
                ip,
                content_length,
                "-",
                response_time,
                "ms",
            ]
        )

        logger.info(log_message)
        if process_time > 1000:
            logger.warning(f"Slow request: {log_message}")

        # Send metrics to Better Stack
        send_metric_to_betterstack("ml_server_response_time_ms", process_time)

        return response


sentry_sdk.init(
    dsn=os.getenv("SENTRY_DSN"),
    traces_sample_rate=1.0,
    environment="production",
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global DB_AVAILABLE, models, devices
    try:
        try:
            await init_db()
            DB_AVAILABLE = True
        except Exception as e:
            DB_AVAILABLE = False
            logger.error(f"Database initialization failed; cache disabled: {e}")
            sentry_sdk.capture_exception(e)
        if torch.cuda.is_available():
            visible_gpus = torch.cuda.device_count()
            logger.info(f"Found {visible_gpus} visible GPUs (per-process).")
            device = torch.device("cuda:0")
            model = YOLOv10("doclayout_yolo_docstructbench_imgsz1024.pt").to(device)
            models = [model]
            devices = [device]
            logger.info("Loaded model on cuda:0 (per-process visible device)")
        else:
            device = torch.device("cpu")
            model = YOLOv10("doclayout_yolo_docstructbench_imgsz1024.pt").to(device)
            models = [model]
            devices = [device]
            logger.info("Loaded model on CPU")
    except Exception as e:
        logger.error(f"Error loading models: {e}")
        sentry_sdk.capture_exception(e)
        raise RuntimeError("Failed to load the YOLO models.")

    yield

    logger.info("Server is shutting down.")
    sentry_sdk.capture_message("ML Server has stopped.")


origins = ["http://localhost:3001", "https://www.themoonlight.io"]

app = FastAPI(lifespan=lifespan)

# === Prometheus Metrics Definition ===
PROCESS_CPU = Gauge('moonlight_process_cpu_percent', 'CPU usage percent')
PROCESS_MEMORY = Gauge('moonlight_process_memory_mb', 'Memory usage in MB')
PROCESS_THREADS = Gauge('moonlight_process_threads', 'Number of threads')


app.add_middleware(RequestIDMiddleware)
app.add_middleware(SentryAsgiMiddleware)
app.add_middleware(LoggingMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_origin_regex="http://192.168.\\d{1,3}.\\d{1,3}:3001",
    allow_methods=["*"],
    allow_headers=["*"],
)


# SQLAlchemy setup
DATABASE_URL = os.getenv("DATABASE_URL") or ""


def _to_async_database_url(url: str) -> str:
    """Ensure the SQLAlchemy URL uses asyncpg for postgres endpoints."""
    if url.startswith("postgresql+asyncpg://"):
        return url
    if url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql://", 1)
    if url.startswith("postgresql://"):
        return url.replace("postgresql://", "postgresql+asyncpg://", 1)
    return url


ASYNC_DATABASE_URL = _to_async_database_url(DATABASE_URL)
DB_POOL_SIZE = int(os.getenv("DB_POOL_SIZE", "10"))
DB_MAX_OVERFLOW = int(os.getenv("DB_MAX_OVERFLOW", "10"))
DB_INIT_LOCK_PATH = os.getenv("DB_INIT_LOCK_PATH", "/tmp/moonlight-ml-init-db.lock")
try:
    engine = create_async_engine(
        ASYNC_DATABASE_URL,
        pool_size=DB_POOL_SIZE,
        max_overflow=DB_MAX_OVERFLOW,
    )
    SessionLocal = async_sessionmaker(
        bind=engine,
        expire_on_commit=False,
        class_=AsyncSession,
    )
    Base = declarative_base()
    logger.info(
        "Database pool configured: pool_size=%s max_overflow=%s",
        DB_POOL_SIZE,
        DB_MAX_OVERFLOW,
    )
except Exception as e:
    logger.error(f"Error setting up database: {e}")
    raise RuntimeError("Failed to set up the database.")


class Cache(Base):
    __tablename__ = "cache"
    key = Column(String, primary_key=True, index=True)
    box_cls = Column(String)
    box_xywhn = Column(String)


async def init_db():
    lock_file = None
    try:
        lock_file = open(DB_INIT_LOCK_PATH, "w")
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        logger.info("Acquired DB init lock: %s", DB_INIT_LOCK_PATH)
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
    except Exception as e:
        logger.error(f"Error creating tables: {e}")
        sentry_sdk.capture_exception(e)
        raise RuntimeError("Failed to create database tables.")
    finally:
        if lock_file is not None:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
            lock_file.close()


# Dependency to get DB session
@asynccontextmanager
async def get_db():
    async with SessionLocal() as session:
        yield session

gpu_lock = asyncio.Lock()


async def get_available_gpu() -> int:
    await gpu_lock.acquire()
    return 0


async def release_gpu(gpu_id: int) -> None:
    gpu_lock.release()


async def persist_cache_entry(cache_key: str, box_cls: list, box_xywhn: list):
    if not DB_AVAILABLE:
        return
    start_time = time.time()
    try:
        async with get_db() as db:
            cache_entry = Cache(
                key=cache_key,
                box_cls=json.dumps(box_cls),
                box_xywhn=json.dumps(box_xywhn),
            )
            db.add(cache_entry)
            await db.commit()
            duration_ms = (time.time() - start_time) * 1000
            logger.debug(
                "Background cache write complete: key=%s duration=%.2f ms",
                cache_key,
                duration_ms,
            )
    except IntegrityError:
        logger.warning(
            f"Race condition: Cache entry for {cache_key} was just created by another worker."
        )
    except Exception as e:
        logger.error(f"Error writing to cache: {e}")
        sentry_sdk.capture_exception(e)


async def delete_temp_file_after_delay(path: str, start_time: float, delay: int = 10):
    try:
        await asyncio.sleep(delay)
        exists_before_delete = await asyncio.to_thread(os.path.exists, path)
        logger.debug("Delete task triggered: path=%s exists_before_delete=%s", path, exists_before_delete)
        if exists_before_delete:
            await asyncio.to_thread(os.remove, path)
            logger.debug(
                "Time check - Deleting file (after %ss delay): %.2f seconds",
                delay,
                time.time() - start_time,
            )
        else:
            logger.debug("Skip delete: file already missing for %s", path)
    except Exception as e:
        logger.error(f"Error deleting temporary file: {e}")
        sentry_sdk.capture_exception(e)


MAX_URL_LENGTH = 255


@app.post("/detect")
async def detect(
    request: Request,
    url: str,
    page_index: int,
    file: UploadFile,
    background_tasks: BackgroundTasks,
):
    logger.debug("File upload: after url=%s page_index=%s size=%s", url, page_index, file.size)
    temp_file_id = uuid.uuid4()
    if file.filename:
        file_extension = os.path.splitext(file.filename)[1]
    else:
        file_extension = ""
    file_location = os.path.join(TEMP_DIR, f"temp_{temp_file_id}{file_extension}")
    idx = None  # GPU 인덱스 초기화
    start_time = time.time()  # 시작 시간 초기화
    file_cleanup_scheduled = False

    try:
        logger.debug(
            "Received request: url=%s page_index=%s filename=%s",
            url,
            page_index,
            file.filename,
        )

        cache_key = f"{url[:MAX_URL_LENGTH]}_{page_index}"
        if DB_AVAILABLE:
            cache_check_start = time.time()
            try:
                async with get_db() as db:
                    result = await db.execute(select(Cache).where(Cache.key == cache_key))
                    cache_entry = result.scalar_one_or_none()
                    if cache_entry:
                        box_cls = json.loads(str(cache_entry.box_cls))
                        box_xywhn = json.loads(str(cache_entry.box_xywhn))
                        logger.debug("Cache hit for key: %s", cache_key)
                        send_metric_to_betterstack("ml_server_cache_hit", 1)
                        return [
                            {"box_cls": cls, "box_xywhn": xywhn}
                            for cls, xywhn in zip(box_cls, box_xywhn)
                        ]

                    logger.debug("Cache miss for key: %s", cache_key)
                    send_metric_to_betterstack("ml_server_cache_miss", 1)

                cache_check_duration = (time.time() - cache_check_start) * 1000
                logger.debug("Time check - Check Cache: %.2f seconds", cache_check_duration / 1000)
            except Exception as e:
                logger.error(f"Cache lookup failed; bypassing cache: {e}")
                sentry_sdk.capture_exception(e)

        # 파일을 동기적으로 완전히 쓰고 flush하지만, 이벤트 루프 블로킹을 피하기 위해 asyncio.to_thread로 별도 스레드에서 처리함
        file_write_start = time.time()
        file_in_bytes = await file.read()

        def _write_file(path: str, payload: bytes):
            # 디스크 I/O는 별도 스레드에서 처리해 이벤트 루프 블로킹을 피한다
            with open(path, "wb") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())

        await asyncio.to_thread(_write_file, file_location, file_in_bytes)

        # 파일이 실제로 존재하고 읽을 수 있는지 확인
        if not os.path.exists(file_location):
            logger.error(f"File save failed: path={file_location}, url={url}, page={page_index}")
            sentry_sdk.capture_message(f"File save failed: {file_location}", level="error")
            raise HTTPException(status_code=500, detail="파일 처리에 실패했습니다.")

        file_size = os.path.getsize(file_location)
        if file_size == 0:
            logger.error(f"Empty file uploaded: filename={file.filename}, url={url}, page={page_index}")
            sentry_sdk.capture_message(f"Empty file uploaded: {file.filename}", level="warning")
            raise HTTPException(status_code=400, detail="파일 처리에 실패했습니다.")

        logger.debug("File saved and verified: %s size=%s bytes", file_location, file_size)

        file_write_duration = (time.time() - file_write_start) * 1000
        logger.debug("Time check - Writing file: %.2f seconds", file_write_duration / 1000)
        send_metric_to_betterstack("ml_stage_file_write_ms", file_write_duration)

        idx = await get_available_gpu()
        assigned_model = models[idx]
        assigned_device = devices[idx]
        logger.debug("Assigned to device: %s", assigned_device)

        logger.debug("Time check - Assign model: %.2f seconds", time.time() - start_time)

        file_exists_for_predict = os.path.exists(file_location)
        logger.debug(
            "Pre-predict file check: path=%s exists=%s size=%s",
            file_location,
            file_exists_for_predict,
            os.path.getsize(file_location) if file_exists_for_predict else "N/A",
        )

        def _run_prediction(model, path, target_device):
            # GPU 추론은 별도 스레드에서 실행해 이벤트 루프 블로킹을 피한다
            return model.predict(
                path,
                imgsz=1024,
                conf=0.2,
                device=target_device,
            )

        prediction_start = time.time()
        try:
            det_res = await asyncio.to_thread(
                _run_prediction,
                assigned_model,
                file_location,
                assigned_device,
            )
        except FileNotFoundError as e:
            temp_dir_listing = []
            try:
                temp_dir_listing = sorted(os.listdir(TEMP_DIR))[:10]
            except Exception as list_err:
                logger.error(f"Failed to list temp dir for diagnostics: {list_err}")

            logger.error(
                "Prediction failed: file not found",
                extra={
                    "path": file_location,
                    "exists_now": os.path.exists(file_location),
                    "temp_dir_sample": temp_dir_listing,
                },
            )
            raise e

        prediction_duration = (time.time() - prediction_start) * 1000
        logger.debug(
            "Time check - Prediction time: %.2f seconds", prediction_duration / 1000
        )
        send_metric_to_betterstack("ml_stage_prediction_ms", prediction_duration)
        boxes_cls = det_res[0].boxes.cls.cpu().numpy()
        boxes_xywhn = det_res[0].boxes.xywhn.cpu().numpy()
        logger.debug("Detected %s boxes", len(boxes_cls))

        boxes_cls_list = boxes_cls.tolist()
        boxes_xywhn_list = boxes_xywhn.tolist()

        background_tasks.add_task(
            persist_cache_entry,
            cache_key,
            boxes_cls_list,
            boxes_xywhn_list,
        )
        logger.debug("Time check - Scheduled cache write: %.2f seconds", time.time() - start_time)

        background_tasks.add_task(
            delete_temp_file_after_delay,
            file_location,
            start_time,
        )
        file_cleanup_scheduled = True

        return [
            {"box_cls": cls, "box_xywhn": xywhn}
            for cls, xywhn in zip(boxes_cls_list, boxes_xywhn_list)
        ]

    except HTTPException:
        raise  # Re-raise HTTPException as is
    except Exception as e:
        logger.error(
            f"Error processing request: {e}",
            exc_info=True,  # 스택 트레이스 포함
            extra={
                "url": url,
                "page_index": page_index,
                "filename": file.filename,
                "file_size": file.size,
            }
        )
        sentry_sdk.capture_exception(e)
        raise HTTPException(status_code=500, detail="파일 처리에 실패했습니다.")
    finally:
        # GPU 락 해제 보장
        if idx is not None:
            try:
                logger.debug("Releasing GPU: %s", idx)
                await release_gpu(idx)
            except Exception as e:
                logger.error(f"Error releasing GPU: {e}")
                sentry_sdk.capture_exception(e)

        if os.path.exists(file_location) and not file_cleanup_scheduled:
            asyncio.create_task(
                delete_temp_file_after_delay(file_location, start_time)
            )



# === Prometheus Metrics Endpoint ===
@app.get("/metrics")
async def metrics():
    """Prometheus 형식의 메트릭 반환 (Better Stack Scrape 용)"""
    try:
        proc = psutil.Process(os.getpid())
        with proc.oneshot():
            PROCESS_CPU.set(proc.cpu_percent(interval=0.1))
            PROCESS_MEMORY.set(proc.memory_info().rss / 1024 / 1024)
            PROCESS_THREADS.set(proc.num_threads())
    except Exception as e:
        logger.error(f"Error collecting metrics: {e}")

    return Response(generate_latest(REGISTRY), media_type="text/plain")

@app.get("/")
async def root():
    return {"message": "Moonlight ML prediction server is running"}


if __name__ == "__main__":
    try:
        uvicorn.run("main:app", host="0.0.0.0", port=4004, reload=True)
    except Exception as e:
        logger.error(f"Error starting server: {e}")
        sentry_sdk.capture_exception(e)
        raise
