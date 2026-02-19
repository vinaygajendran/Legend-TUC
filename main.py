import csv
import datetime as dt
import json
import logging
import os
import re
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from groq import Groq
from pydantic import BaseModel, Field


load_dotenv()


def _env_int(name: str, default: int) -> int:
    val = os.getenv(name)
    if val is None or val == "":
        return default
    try:
        return int(val)
    except ValueError as e:
        raise RuntimeError(f"Invalid int for {name}: {val!r}") from e


def _env_str(name: str, default: str) -> str:
    val = os.getenv(name)
    return default if val is None or val == "" else val


def setup_logging() -> None:
    level_name = _env_str("LEGEND_LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)

    # Optional: nicer console logs if Rich is installed
    handler: logging.Handler
    try:
        from rich.logging import RichHandler  # type: ignore

        handler = RichHandler(rich_tracebacks=True, show_time=True, show_level=True, show_path=False)
        formatter = logging.Formatter("%(message)s")
    except Exception:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

    handler.setFormatter(formatter)
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)


logger = logging.getLogger("legend-tuc")


class CsvUsageLogger:
    """
    Simple append-only CSV logger (thread-safe, single-process).
    Useful as a "poor man's DB" for later ingestion into a real database.
    """

    fieldnames = [
        "ts_iso",
        "event",
        "request_id",
        "client_id",
        "model_id",
        "path",
        "status_code",
        "latency_ms",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "error_code",
        "error_message",
        "remote_ip",
    ]

    def __init__(self, path: Path):
        self._path = path
        self._lock = threading.Lock()
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_header()

    def _ensure_header(self) -> None:
        with self._lock:
            if self._path.exists() and self._path.stat().st_size > 0:
                return
            with self._path.open("a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=self.fieldnames)
                w.writeheader()

    def write(self, row: dict[str, Any]) -> None:
        with self._lock:
            # Ensure header if file was deleted/rotated while running
            if not self._path.exists() or self._path.stat().st_size == 0:
                with self._path.open("a", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=self.fieldnames)
                    w.writeheader()

            clean = {k: row.get(k, "") for k in self.fieldnames}
            with self._path.open("a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=self.fieldnames)
                w.writerow(clean)


def _csv_log(app: FastAPI, row: dict[str, Any]) -> None:
    csv_logger: CsvUsageLogger | None = getattr(app.state, "csv_logger", None)
    if csv_logger is None:
        return
    try:
        csv_logger.write(row)
    except Exception as e:
        logger.warning("Failed to write CSV usage log: %s", e)


def print_startup_banner(model_name: str) -> None:
    banner = f"""
============================================================
  LEGEND-TUC ONLINE
  Connected to groq
  Model - {model_name}
  Ready to accept requests.
============================================================
""".strip(
        "\n"
    )
    logger.info("\n%s", banner)


class TokenUsageStore:
    """
    In-memory usage store (per process).
    Model-aware quotas (per process), keyed by (client_id, model_id).
    - RPM: requests/minute (sliding window over last 60s)
    - RPD: requests/day (resets daily)
    - TPM: tokens/minute (sliding window over last 60s)
    - TPD: tokens/day (resets daily)
    """

    def __init__(self):
        self._lock = threading.Lock()
        # (client, model) -> list[timestamp]
        self._req_ts: dict[tuple[str, str], list[float]] = {}
        # (client, model) -> (YYYY-MM-DD, count)
        self._req_day: dict[tuple[str, str], tuple[str, int]] = {}
        # (client, model) -> list[(timestamp, tokens)]
        self._tok_ts: dict[tuple[str, str], list[tuple[float, int]]] = {}
        # (client, model) -> (YYYY-MM-DD, tokens)
        self._tok_day: dict[tuple[str, str], tuple[str, int]] = {}

    @staticmethod
    def _cutoff(now: float) -> float:
        return now - 60.0

    def check_and_add_request(self, client_id: str, model_id: str, now: float, today: str, limits: "ModelLimits | None") -> None:
        rpm = limits.rpm if limits else None
        rpd = limits.rpd if limits else None
        key = (client_id, model_id)

        with self._lock:
            # Always record the request (for monitoring), enforce only if limits are configured.
            ts = self._req_ts.setdefault(key, [])
            cutoff = self._cutoff(now)
            while ts and ts[0] < cutoff:
                ts.pop(0)
            if rpm is not None and rpm > 0 and len(ts) >= rpm:
                raise HTTPException(status_code=429, detail=f"Rate limit exceeded for model {model_id} (RPM).")
            ts.append(now)

            cur_day, cur_count = self._req_day.get(key, (today, 0))
            if cur_day != today:
                cur_day, cur_count = today, 0
            if rpd is not None and rpd > 0 and (cur_count + 1) > rpd:
                raise HTTPException(status_code=429, detail=f"Request budget exceeded for model {model_id} (RPD).")
            self._req_day[key] = (cur_day, cur_count + 1)

    def add_tokens(self, client_id: str, model_id: str, now: float, today: str, tokens: int, limits: "ModelLimits | None") -> None:
        tpm = limits.tpm if limits else None
        tpd = limits.tpd if limits else None
        key = (client_id, model_id)
        tokens = max(int(tokens or 0), 0)

        with self._lock:
            # Always record tokens (for monitoring), enforce only if limits are configured.
            ts = self._tok_ts.setdefault(key, [])
            cutoff = self._cutoff(now)
            while ts and ts[0][0] < cutoff:
                ts.pop(0)
            if tokens > 0:
                ts.append((now, tokens))

            cur_day, cur_tokens = self._tok_day.get(key, (today, 0))
            if cur_day != today:
                cur_day, cur_tokens = today, 0
            new_total = cur_tokens + tokens
            self._tok_day[key] = (cur_day, new_total)

            # Enforce AFTER recording so memory/CSV reflect what Groq actually consumed.
            # This matters when Groq returns usage that puts us over budget.
            if tokens > 0 and tpm is not None and tpm > 0:
                used = sum(t[1] for t in ts)
                if used > tpm:
                    raise HTTPException(status_code=429, detail=f"Token rate limit exceeded for model {model_id} (TPM).")
            if tpd is not None and tpd > 0 and new_total > tpd:
                raise HTTPException(status_code=429, detail=f"Token budget exceeded for model {model_id} (TPD).")

    def snapshot(self, client_id: str, model_id: str, now: float, today: str, limits: "ModelLimits | None") -> dict[str, Any]:
        key = (client_id, model_id)
        rpm = limits.rpm if limits else None
        rpd = limits.rpd if limits else None
        tpm = limits.tpm if limits else None
        tpd = limits.tpd if limits else None

        with self._lock:
            # rpm used
            req_ts = self._req_ts.get(key, [])
            cutoff = self._cutoff(now)
            rpm_used = len([t for t in req_ts if t >= cutoff])

            # rpd used
            day_req, rpd_used = self._req_day.get(key, (today, 0))
            if day_req != today:
                rpd_used = 0

            # tpm used
            tok_ts = self._tok_ts.get(key, [])
            tpm_used = sum(tok for (t, tok) in tok_ts if t >= cutoff)

            # tpd used
            day_tok, tpd_used = self._tok_day.get(key, (today, 0))
            if day_tok != today:
                tpd_used = 0

        return {
            "model_id": model_id,
            "limits": {"rpm": rpm, "rpd": rpd, "tpm": tpm, "tpd": tpd},
            "used": {"rpm_used_last_60s": rpm_used, "rpd_used_today": rpd_used, "tpm_used_last_60s": tpm_used, "tpd_used_today": tpd_used},
        }

    def snapshot_all_models(self, client_id: str, now: float, today: str, limits_by_model: dict[str, "ModelLimits"]) -> dict[str, Any]:
        with self._lock:
            models = {model for (c, model) in self._req_ts.keys() if c == client_id} | {model for (c, model) in self._tok_day.keys() if c == client_id}
        out: dict[str, Any] = {}
        for model_id in sorted(models):
            out[model_id] = self.snapshot(
                client_id=client_id,
                model_id=model_id,
                now=now,
                today=today,
                limits=limits_by_model.get(model_id),
            )
        return out

    # --- Startup replay helpers (CSV -> memory) ---
    def replay_request(self, client_id: str, model_id: str, ts_epoch: float, day: str) -> None:
        key = (client_id, model_id)
        with self._lock:
            self._req_ts.setdefault(key, []).append(ts_epoch)
            cur_day, cur_count = self._req_day.get(key, (day, 0))
            if cur_day != day:
                cur_day, cur_count = day, 0
            self._req_day[key] = (cur_day, cur_count + 1)

    def replay_tokens(self, client_id: str, model_id: str, ts_epoch: float, day: str, tokens: int) -> None:
        key = (client_id, model_id)
        tokens = max(int(tokens or 0), 0)
        with self._lock:
            if tokens > 0:
                self._tok_ts.setdefault(key, []).append((ts_epoch, tokens))
            cur_day, cur_tokens = self._tok_day.get(key, (day, 0))
            if cur_day != day:
                cur_day, cur_tokens = day, 0
            self._tok_day[key] = (cur_day, cur_tokens + tokens)

    def prune_windows(self, now: float) -> None:
        cutoff = self._cutoff(now)
        with self._lock:
            for key, ts in list(self._req_ts.items()):
                kept = [t for t in ts if t >= cutoff]
                if kept:
                    self._req_ts[key] = kept
                else:
                    self._req_ts.pop(key, None)
            for key, ts in list(self._tok_ts.items()):
                kept2 = [(t, tok) for (t, tok) in ts if t >= cutoff]
                if kept2:
                    self._tok_ts[key] = kept2
                else:
                    self._tok_ts.pop(key, None)


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"] = Field(...)
    content: str = Field(..., min_length=1)


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(..., min_length=1)
    temperature: float | None = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=512, ge=1, le=8192)
    model: str | None = None


class ChatResponse(BaseModel):
    request_id: str
    client_id: str
    model: str
    message: str
    usage: dict[str, int] | None = None
    limits: dict[str, Any]


def get_client_id(x_client_id: str | None) -> str:
    if x_client_id and x_client_id.strip():
        return x_client_id.strip()[:128]
    return "anonymous"


def _extract_groq_error(e: Exception) -> tuple[int, str, str | None]:
    """
    Best-effort mapping of Groq SDK errors to HTTP status + useful message.
    Returns: (status_code, message, error_code)
    """
    status_code = int(getattr(e, "status_code", 502) or 502)
    error_code: str | None = None
    message = "Upstream Groq error."

    body = getattr(e, "body", None)
    if isinstance(body, dict):
        err = body.get("error") or {}
        if isinstance(err, dict):
            message = str(err.get("message") or message)
            error_code = err.get("code") if isinstance(err.get("code"), str) else None

    # Fallback: parse SDK string like `Error code: 400 - {...}`
    if message == "Upstream Groq error.":
        s = str(e)
        m = re.search(r"'message':\s*'([^']+)'", s)
        if m:
            message = m.group(1)
        m2 = re.search(r"'code':\s*'([^']+)'", s)
        if m2:
            error_code = m2.group(1)

    # Groq uses 4xx for request issues; surface them directly
    if 400 <= status_code < 500:
        return status_code, message, error_code

    return 502, message, error_code


class ModelLimits(BaseModel):
    rpm: int | None = Field(default=None, ge=1)
    rpd: int | None = Field(default=None, ge=1)
    tpm: int | None = Field(default=None, ge=1)
    tpd: int | None = Field(default=None, ge=1)


def load_model_limits() -> dict[str, ModelLimits]:
    """
    Loads per-model limits from a JSON file.
    File format:
      { "models": { "<model_id>": {"rpm": 30, "rpd": 14400, "tpm": 6000, "tpd": 500000 } } }
    """
    default_path = Path(__file__).with_name("model_limits.json")
    configured = os.getenv("LEGEND_MODEL_LIMITS_FILE", "")
    path = Path(configured) if configured else default_path
    if not path.is_absolute():
        path = (Path(__file__).parent / path).resolve()

    if not path.exists():
        logger.warning("Model limits file not found: %s (no per-model quotas will be enforced)", path)
        return {}

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        models = raw.get("models", {}) if isinstance(raw, dict) else {}
        out: dict[str, ModelLimits] = {}
        if isinstance(models, dict):
            for model_id, cfg in models.items():
                if isinstance(model_id, str) and isinstance(cfg, dict):
                    out[model_id] = ModelLimits(**cfg)
        logger.info("Loaded model limits for %s model(s) from %s", len(out), path)
        return out
    except Exception as e:
        logger.warning("Failed to load model limits from %s: %s", path, e)
        return {}


def _tail_lines(path: Path, max_lines: int) -> list[str]:
    """
    Read up to last max_lines from a potentially large text file efficiently.
    """
    if max_lines <= 0:
        return []
    try:
        size = path.stat().st_size
    except FileNotFoundError:
        return []

    # Small file: read all
    if size < 2_000_000:  # ~2MB
        return path.read_text(encoding="utf-8", errors="replace").splitlines()

    block_size = 64 * 1024
    data = b""
    lines: list[bytes] = []
    with path.open("rb") as f:
        f.seek(0, os.SEEK_END)
        pos = f.tell()
        while pos > 0 and len(lines) <= (max_lines + 5):
            read_size = min(block_size, pos)
            pos -= read_size
            f.seek(pos)
            chunk = f.read(read_size)
            data = chunk + data
            lines = data.splitlines()
    return [b.decode("utf-8", errors="replace") for b in lines[-max_lines:]]


def replay_usage_from_csv(app: FastAPI, usage_log_path: Path) -> None:
    """
    Reconstruct in-memory counters from the CSV usage log so restarts don't reset usage.

    - Requests: replay `chat_success`, `chat_error`, `chat_blocked_tokens`
      (those are all "attempted /chat calls" in our current flow)
    - Tokens: replay `chat_success` and `chat_blocked_tokens` (uses `total_tokens`)
    - RPM/TPM windows: only last 60s are kept
    - RPD/TPD: only today's local date is accumulated
    """
    if not usage_log_path.exists():
        return

    usage: TokenUsageStore = app.state.usage
    now = time.time()
    cutoff = now - 60.0
    today = dt.date.today().isoformat()

    max_lines = _env_int("LEGEND_USAGE_LOG_REPLAY_MAX_LINES", 10)
    lines = _tail_lines(usage_log_path, max_lines=max_lines)
    if not lines:
        return

    reader = csv.DictReader(lines)
    replayed_reqs = 0
    replayed_tokens = 0

    for row in reader:
        try:
            event = (row.get("event") or "").strip()
            if event not in {"chat_success", "chat_error", "chat_blocked_tokens"}:
                continue

            ts_iso = (row.get("ts_iso") or "").strip()
            if not ts_iso:
                continue

            # Logged as naive UTC ISO; treat as UTC then convert to local.
            ts_dt = dt.datetime.fromisoformat(ts_iso).replace(tzinfo=dt.timezone.utc).astimezone()
            ts_epoch = ts_dt.timestamp()
            day_local = ts_dt.date().isoformat()

            client_id = (row.get("client_id") or "anonymous").strip() or "anonymous"
            model_id = (row.get("model_id") or "").strip()
            if not model_id:
                continue

            in_window = ts_epoch >= cutoff
            in_today = day_local == today

            if not in_window and not in_today:
                continue

            if in_window:
                usage.replay_request(client_id=client_id, model_id=model_id, ts_epoch=ts_epoch, day=today)
                replayed_reqs += 1
            if in_today and not in_window:
                # daily-only request
                usage.replay_request(client_id=client_id, model_id=model_id, ts_epoch=cutoff, day=today)
                replayed_reqs += 1

            if event in {"chat_success", "chat_blocked_tokens"} and in_today:
                total_tokens = int(row.get("total_tokens") or 0)
                if total_tokens > 0:
                    usage.replay_tokens(
                        client_id=client_id,
                        model_id=model_id,
                        ts_epoch=(ts_epoch if in_window else cutoff),
                        day=today,
                        tokens=total_tokens,
                    )
                    replayed_tokens += total_tokens
        except Exception:
            continue

    usage.prune_windows(now=now)
    logger.info("CSV replay: %s request(s), %s token(s) loaded into memory", replayed_reqs, replayed_tokens)


def _pick_llama_8b_model(model_ids: list[str]) -> str | None:
    """
    Pick a reasonable Llama 8B model id from Groq's available models.
    Preference list is intentionally small; fallback is any llama+8b.
    """
    prefs = [
        "llama-3.1-8b-instant",
        "llama-3.1-8b",
        "llama3.1-8b-instant",
        "llama3.1-8b",
    ]
    lower_map = {mid.lower(): mid for mid in model_ids}
    for p in prefs:
        if p.lower() in lower_map:
            return lower_map[p.lower()]
    for mid in model_ids:
        l = mid.lower()
        if "llama" in l and "8b" in l:
            return mid
    return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()

    groq_api_key = os.getenv("GROQ_API_KEY", "")
    if not groq_api_key:
        logger.warning("GROQ_API_KEY is not set. /chat will fail until you set it.")

    app.state.groq_model = _env_str("GROQ_MODEL", "llama3-8b-8192")
    app.state.groq_model_name = _env_str("GROQ_MODEL_NAME", "LLama 8B")
    app.state.groq = Groq(api_key=groq_api_key) if groq_api_key else None
    app.state.available_models = []
    app.state.model_limits = load_model_limits()
    app.state.csv_logger = None

    usage_log_file = os.getenv("LEGEND_USAGE_LOG_FILE", "legend_usage.csv").strip()
    if usage_log_file:
        p = Path(usage_log_file)
        if not p.is_absolute():
            p = (Path(__file__).parent / p).resolve()
        app.state.csv_logger = CsvUsageLogger(p)
        logger.info("CSV usage log enabled: %s", p)

    app.state.usage = TokenUsageStore()
    if app.state.csv_logger is not None:
        try:
            replay_usage_from_csv(app, app.state.csv_logger._path)
        except Exception as e:
            logger.warning("CSV replay failed: %s", e)

    # Best-effort connectivity check + model discovery (won't block startup if it fails)
    if app.state.groq is not None:
        try:
            models_obj = app.state.groq.models.list()
            model_ids: list[str] = []
            for m in getattr(models_obj, "data", []) or []:
                mid = getattr(m, "id", None)
                if isinstance(mid, str):
                    model_ids.append(mid)
            app.state.available_models = model_ids
            logger.info("Groq connection check: OK")

            # If configured model is not in the live list, auto-pick a Llama 8B model.
            if model_ids and app.state.groq_model not in model_ids:
                picked = _pick_llama_8b_model(model_ids) or model_ids[0]
                logger.warning(
                    "Configured GROQ_MODEL=%s not available. Auto-selecting %s. "
                    "Call GET /models to see available model ids.",
                    app.state.groq_model,
                    picked,
                )
                app.state.groq_model = picked
        except Exception as e:
            logger.warning("Groq connection check failed: %s", e)

    logger.debug("Groq model id: %s", app.state.groq_model)
    print_startup_banner(app.state.groq_model_name)
    yield


app = FastAPI(
    title="Legend-TUC",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def legend_tuc_governor(request: Request, call_next):
    request_id = str(uuid.uuid4())
    client_id = get_client_id(request.headers.get("x-client-id"))

    request.state.request_id = request_id
    request.state.client_id = client_id

    start = time.time()
    try:
        response = await call_next(request)
    except Exception as e:
        logger.exception("unhandled error request_id=%s client_id=%s path=%s err=%s", request_id, client_id, request.url.path, e)
        raise
    finally:
        dur_ms = int((time.time() - start) * 1000)
        logger.info(
            "request_id=%s client_id=%s %s %s -> %s (%sms)",
            request_id,
            client_id,
            request.method,
            request.url.path,
            getattr(response, "status_code", "??"),
            dur_ms,
        )

    response.headers["x-request-id"] = request_id
    response.headers["x-client-id"] = client_id
    return response


@app.get("/health")
async def health():
    return {"status": "ok", "service": "legend-tuc"}


@app.get("/limits")
async def limits(
    x_client_id: str | None = Header(default=None),
    model: str | None = Query(default=None, description="Model id to view limits for; if omitted, returns all used models for this client."),
):
    client_id = get_client_id(x_client_id)
    usage: TokenUsageStore = app.state.usage
    now = time.time()
    today = dt.date.today().isoformat()
    limits_by_model: dict[str, ModelLimits] = app.state.model_limits
    if model:
        snap = usage.snapshot(client_id=client_id, model_id=model, now=now, today=today, limits=limits_by_model.get(model))
        return {"client_id": client_id, "model": model, "limits": snap}
    return {"client_id": client_id, "models": usage.snapshot_all_models(client_id=client_id, now=now, today=today, limits_by_model=limits_by_model)}


@app.get("/models")
async def models():
    """
    Returns Groq model ids discovered at startup.
    (If empty, ensure GROQ_API_KEY is set and restart the server.)
    """
    return {"models": getattr(app.state, "available_models", [])}


@app.get("/model-limits")
async def model_limits():
    """
    Returns the loaded per-model quota config (RPM/RPD/TPM/TPD).
    """
    limits_by_model: dict[str, ModelLimits] = app.state.model_limits
    return {"models": {mid: lim.model_dump() for mid, lim in limits_by_model.items()}}


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest, request: Request, x_client_id: str | None = Header(default=None)):
    client_id = get_client_id(x_client_id) or getattr(request.state, "client_id", "anonymous")
    request_id = getattr(request.state, "request_id", str(uuid.uuid4()))

    groq: Groq | None = request.app.state.groq
    model = req.model or request.app.state.groq_model
    if groq is None:
        raise HTTPException(status_code=500, detail="Groq client not initialized. Set GROQ_API_KEY.")

    # Convert pydantic objects to dicts for the Groq client
    messages = [{"role": m.role, "content": m.content} for m in req.messages]

    # Enforce per-model request limits BEFORE calling Groq
    usage: TokenUsageStore = request.app.state.usage
    limits_by_model: dict[str, ModelLimits] = request.app.state.model_limits
    chat_start = time.time()
    now = chat_start
    today = dt.date.today().isoformat()
    remote_ip = getattr(getattr(request, "client", None), "host", "") or ""
    try:
        usage.check_and_add_request(client_id=client_id, model_id=model, now=now, today=today, limits=limits_by_model.get(model))
    except HTTPException as e:
        _csv_log(
            request.app,
            {
                "ts_iso": dt.datetime.utcnow().isoformat(),
                "event": "chat_blocked",
                "request_id": request_id,
                "client_id": client_id,
                "model_id": model,
                "path": "/chat",
                "status_code": e.status_code,
                "latency_ms": int((time.time() - chat_start) * 1000),
                "error_message": str(e.detail),
                "remote_ip": remote_ip,
            },
        )
        raise

    try:
        completion = groq.chat.completions.create(
            model=model,
            messages=messages,
            temperature=req.temperature,
            max_tokens=req.max_tokens,
        )
    except Exception as e:
        status_code, msg, code = _extract_groq_error(e)
        logger.warning(
            "groq call failed request_id=%s client_id=%s model=%s status=%s code=%s msg=%s",
            request_id,
            client_id,
            model,
            status_code,
            code,
            msg,
        )
        # If the model is decommissioned or invalid, surface a clear 400 with guidance.
        if code in {"model_decommissioned", "invalid_model"}:
            _csv_log(
                request.app,
                {
                    "ts_iso": dt.datetime.utcnow().isoformat(),
                    "event": "chat_error",
                    "request_id": request_id,
                    "client_id": client_id,
                    "model_id": model,
                    "path": "/chat",
                    "status_code": 400,
                    "latency_ms": int((time.time() - chat_start) * 1000),
                    "error_code": code or "",
                    "error_message": msg,
                    "remote_ip": remote_ip,
                },
            )
            raise HTTPException(
                status_code=400,
                detail=f"{msg} (Tip: call GET /models and set GROQ_MODEL or send req.model)",
            )
        _csv_log(
            request.app,
            {
                "ts_iso": dt.datetime.utcnow().isoformat(),
                "event": "chat_error",
                "request_id": request_id,
                "client_id": client_id,
                "model_id": model,
                "path": "/chat",
                "status_code": status_code,
                "latency_ms": int((time.time() - chat_start) * 1000),
                "error_code": code or "",
                "error_message": msg,
                "remote_ip": remote_ip,
            },
        )
        raise HTTPException(status_code=status_code, detail=msg)

    content = completion.choices[0].message.content if completion.choices else ""
    usage_obj = getattr(completion, "usage", None)
    usage_dict: dict[str, int] | None = None
    total_tokens = 0
    if usage_obj is not None:
        usage_dict = {
            "prompt_tokens": int(getattr(usage_obj, "prompt_tokens", 0) or 0),
            "completion_tokens": int(getattr(usage_obj, "completion_tokens", 0) or 0),
            "total_tokens": int(getattr(usage_obj, "total_tokens", 0) or 0),
        }
        total_tokens = usage_dict["total_tokens"]

    # Token quota enforcement after we know true usage from Groq
    try:
        usage.add_tokens(
            client_id=client_id,
            model_id=model,
            now=time.time(),
            today=dt.date.today().isoformat(),
            tokens=total_tokens,
            limits=limits_by_model.get(model),
        )
    except HTTPException as e:
        _csv_log(
            request.app,
            {
                "ts_iso": dt.datetime.utcnow().isoformat(),
                "event": "chat_blocked_tokens",
                "request_id": request_id,
                "client_id": client_id,
                "model_id": model,
                "path": "/chat",
                "status_code": e.status_code,
                "latency_ms": int((time.time() - chat_start) * 1000),
                "prompt_tokens": usage_dict.get("prompt_tokens") if usage_dict else "",
                "completion_tokens": usage_dict.get("completion_tokens") if usage_dict else "",
                "total_tokens": usage_dict.get("total_tokens") if usage_dict else "",
                "error_message": str(e.detail),
                "remote_ip": remote_ip,
            },
        )
        logger.info(
            "blocked tokens request_id=%s client_id=%s model=%s tokens=%s reason=%s",
            request_id,
            client_id,
            model,
            total_tokens,
            e.detail,
        )
        raise

    logger.info(
        "groq usage request_id=%s client_id=%s model=%s tokens=%s",
        request_id,
        client_id,
        model,
        total_tokens,
    )

    snap = usage.snapshot(client_id=client_id, model_id=model, now=time.time(), today=dt.date.today().isoformat(), limits=limits_by_model.get(model))
    _csv_log(
        request.app,
        {
            "ts_iso": dt.datetime.utcnow().isoformat(),
            "event": "chat_success",
            "request_id": request_id,
            "client_id": client_id,
            "model_id": model,
            "path": "/chat",
            "status_code": 200,
            "latency_ms": int((time.time() - chat_start) * 1000),
            "prompt_tokens": usage_dict.get("prompt_tokens") if usage_dict else "",
            "completion_tokens": usage_dict.get("completion_tokens") if usage_dict else "",
            "total_tokens": usage_dict.get("total_tokens") if usage_dict else "",
            "remote_ip": remote_ip,
        },
    )
    return ChatResponse(
        request_id=request_id,
        client_id=client_id,
        model=model,
        message=content,
        usage=usage_dict,
        limits=snap,
    )

