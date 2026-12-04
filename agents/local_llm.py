"""Local model (default: Apple MLX via ``mlx_lm.server``; alternative: Ollama).

One LocalModel implementation (:class:`LocalLLM`) with pluggable transports:

* :class:`MLXTransport`    – httpx client for the OpenAI-compatible ``mlx_lm.server`` API. The server has NO
  constrained decoding, so the JSON schema is put (compactly) in the system prompt and the reply is parsed
  leniently (``<think>`` blocks and code fences stripped, first JSON object extracted).
* :class:`OllamaTransport` – ``ollama.AsyncClient`` with ``format=<json schema>`` (constrained decoding).

Common behaviour (both backends)
* Every reply is validated with pydantic, then re-checked against the request (ids, options...).
  Invalid JSON gets at most ONE repair retry.
* Model fallback: when a model is missing / fails to load, the next configured model is tried and remembered.
* Circuit breaker: after ``failure_threshold`` consecutive failures ``available()`` is False for ``cooldown_s``;
  the next call after the cooldown is a trial call (it re-ensures the MLX server, so a crashed server restarts).
* Input truncated to ``max_input_chars``; website text is wrapped in nonce-delimited :class:`core.safety.Untrusted`
  blocks and the system prompt carries its rule.
* Every call is recorded with ``db.record_usage``.

:class:`MLXServerManager` starts ``mlx_lm.server`` on demand (``local_llm.mlx.manage_server``), waits for
``GET /health`` and logs to ``logs/mlx_server.log``. Use :func:`build_local_model` to construct the model.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Protocol

import httpx
from pydantic import BaseModel, Field, ValidationError

from core.config import Settings
from core.credentials import SECRET_ENV_PATTERN
from core.interfaces import AgentAction, JobContext, LocalClassification, QuestionIn
from core.safety import CONTROL_CHARS, Untrusted, clean_text, find_injection, neutralize
from services.database import Database

log = logging.getLogger(__name__)

CHOICE_KINDS = {"select", "combobox", "radio", "checkbox_group"}
REMOVED = "[removed: suspected instruction]"


# --------------------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------------------
class LocalModelError(RuntimeError):
    """The local model failed (unreachable, invalid output after repair, ...)."""


class LocalModelUnavailable(LocalModelError):
    """Disabled, circuit breaker open, or server could not be started."""


class ModelNotFound(LocalModelError):
    """The requested model is not pulled / could not be loaded: try the next fallback model."""


# --------------------------------------------------------------------------------------
# Output schemas
# --------------------------------------------------------------------------------------
class _QItem(BaseModel):
    id: str
    category: Literal["routine", "complex", "personal", "legal", "skip"]
    answer: str | None = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class _QOut(BaseModel):
    items: list[_QItem]


class _RoleOut(BaseModel):
    relevant: bool
    role_type: Literal["swe", "pm"] | None = None


class _ActionOut(BaseModel):
    action: Literal["click", "fill", "select", "check", "upload_resume", "scroll", "wait", "done", "need_human"]
    ref: str = Field(default="", pattern=r"^(e\d{1,6})?$")
    value: str = Field(default="", max_length=200)
    reason: str = Field(default="", max_length=300)


def json_schema(model: type[BaseModel]) -> dict[str, Any]:
    return model.model_json_schema()


def compact_schema(model: type[BaseModel]) -> str:
    """Schema text for prompts (MLX has no constrained decoding)."""
    return json.dumps(model.model_json_schema(), separators=(",", ":"))


# --------------------------------------------------------------------------------------
# Untrusted text helpers
# --------------------------------------------------------------------------------------
def wrap_raw(u: Untrusted, text: str) -> str:
    """Wrap already-sanitized text in the nonce delimiters (no reflowing, so structure is kept)."""
    return f"{u.open}\n{text.replace(f'untrusted_{u.nonce}', 'untrusted')}\n{u.close}"



def sanitize_snapshot(snapshot: str, max_chars: int = 9000) -> str:
    """Line-wise neutralization of an accessibility snapshot.

    Indentation and ``[ref=eN]`` handles are kept; any line containing instruction-like text has its
    human-readable text replaced by a marker. Idempotent.
    """
    out: list[str] = []
    total = 0
    for line in (snapshot or "").splitlines():
        line = CONTROL_CHARS.sub("", line)[:500]
        if find_injection(line):
            refs = " ".join(re.findall(r"\[ref=e\d+\]", line))
            indent = re.match(r"^\s*", line).group(0)  # type: ignore[union-attr]
            role = re.match(r"^\s*-\s+([\w/-]+)", line)
            line = f"{indent}- {role.group(1) if role else 'text'} {refs}".rstrip() + f": {REMOVED}"
        total += len(line) + 1
        if total > max_chars:
            out.append("…[truncated]")
            break
        out.append(line)
    return "\n".join(out)


def extract_json(text: str) -> Any:
    """First top-level JSON object in a reply (strips <think> blocks and code fences)."""
    t = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    t = re.sub(r"^.*?</think>", "", t, flags=re.S) if "</think>" in t else t
    t = re.sub(r"```(?:json)?", "", t)
    dec = json.JSONDecoder()
    for i, ch in enumerate(t):
        if ch == "{":
            try:
                obj, _ = dec.raw_decode(t[i:])
                return obj
            except json.JSONDecodeError:
                continue
    raise ValueError("no JSON object in reply")


# --------------------------------------------------------------------------------------
# Transports
# --------------------------------------------------------------------------------------
@dataclass
class ChatResult:
    content: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    duration_ms: int | None = None


class Transport(Protocol):
    name: str
    constrained: bool  # True: honours a JSON schema natively

    @property
    def models(self) -> list[str]: ...

    async def ensure_ready(self) -> None: ...

    async def chat(self, model: str, messages: list[dict[str, str]], schema: dict[str, Any]) -> ChatResult: ...

    async def health(self) -> dict[str, Any]: ...

    async def close(self) -> None: ...


class OllamaTransport:
    name = "ollama"
    constrained = True

    def __init__(self, settings: Settings, client: Any | None = None):
        self.s = settings.local_llm
        self._client = client

    @property
    def models(self) -> list[str]:
        return [self.s.model, *[m for m in self.s.fallback_models if m != self.s.model]]

    @property
    def client(self) -> Any:
        if self._client is None:
            import ollama

            self._client = ollama.AsyncClient(host=self.s.host, timeout=self.s.timeout_s)
        return self._client

    async def ensure_ready(self) -> None:
        return None

    async def chat(self, model: str, messages: list[dict[str, str]], schema: dict[str, Any]) -> ChatResult:
        import ollama

        try:
            r = await self.client.chat(
                model=model, messages=messages, format=schema, think=self.s.think, keep_alive=self.s.keep_alive,
                options={"num_ctx": self.s.num_ctx, "num_predict": self.s.num_predict, "temperature": self.s.temperature},
            )
        except ollama.ResponseError as e:
            if getattr(e, "status_code", None) == 404:
                raise ModelNotFound(f"{model}: {e}") from e
            raise LocalModelError(f"ollama error: {e}") from e
        except (ollama.RequestError, httpx.HTTPError, ConnectionError, OSError, asyncio.TimeoutError) as e:
            raise LocalModelError(f"ollama unreachable: {type(e).__name__}: {e}") from e
        total = getattr(r, "total_duration", None)
        return ChatResult(content=r.message.content or "", prompt_tokens=getattr(r, "prompt_eval_count", None),
                          completion_tokens=getattr(r, "eval_count", None),
                          duration_ms=int(total / 1e6) if total else None)

    async def health(self) -> dict[str, Any]:
        out: dict[str, Any] = {"backend": "ollama", "host": self.s.host, "reachable": False,
                               "models": {m: False for m in self.models}}
        try:
            resp = await self.client.list()
        except Exception as e:
            out["error"] = f"{type(e).__name__}: {e}"
            return out
        names = {getattr(m, "model", None) or getattr(m, "name", "") for m in resp.models}
        out["reachable"] = True
        out["models"] = {m: (m in names or f"{m}:latest" in names) for m in self.models}
        out["model"] = next((m for m, ok in out["models"].items() if ok), None)
        return out

    async def close(self) -> None:
        return None


def mlx_model_cached(model: str) -> bool:
    """True when every weight shard of a Hugging Face MLX model is already in the local cache
    (or `model` is a local directory). Never downloads anything."""
    if Path(model).expanduser().is_dir():
        return True
    try:
        from huggingface_hub import try_to_load_from_cache
    except Exception:  # pragma: no cover
        return False

    def _cached(filename: str) -> str | None:
        p = try_to_load_from_cache(model, filename)
        return p if isinstance(p, str) and Path(p).exists() and Path(p).stat().st_size > 0 else None

    if not _cached("config.json"):
        return False
    index = _cached("model.safetensors.index.json")
    if index:
        try:
            shards = set(json.loads(Path(index).read_text()).get("weight_map", {}).values())
        except (OSError, ValueError):
            return False
        return bool(shards) and all(_cached(f) for f in shards)
    return bool(_cached("model.safetensors"))


class MLXServerManager:
    """Starts/stops ``mlx_lm.server``. Reuses any healthy server already listening on host:port."""

    def __init__(self, settings: Settings, *, command: list[str] | None = None, log_path: Path | None = None,
                 http: httpx.AsyncClient | None = None):
        self.settings = settings
        self.m = settings.local_llm.mlx
        self._command = command
        self.log_path = log_path or settings.logs_path / "mlx_server.log"
        self._http = http
        self.proc: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()
        self._log_fh: Any = None
        self.served_model: str = self.m.model

    def pick_cached_model(self) -> str:
        """First of model + fallback_models whose weights are fully downloaded."""
        for candidate in [self.m.model, *self.m.fallback_models]:
            if mlx_model_cached(candidate):
                return candidate
        raise LocalModelUnavailable(
            f"MLX model weights not downloaded ({self.m.model}). Download once with: "
            f"uv run python -c \"from huggingface_hub import snapshot_download; snapshot_download('{self.m.model}')\" "
            f"(needs ~6 GB free disk; check with `df -h`)")

    def command(self) -> list[str]:
        if self._command is not None:
            return list(self._command)
        m, s = self.m, self.settings.local_llm
        cmd = [sys.executable, "-m", "mlx_lm", "server", "--model", self.served_model, "--host", m.host, "--port", str(m.port),
               "--max-tokens", str(s.num_predict), "--temp", str(s.temperature),
               "--chat-template-args", json.dumps({"enable_thinking": bool(s.think)}),
               "--log-level", "WARNING"]
        if m.prompt_cache_bytes:
            cmd += ["--prompt-cache-bytes", m.prompt_cache_bytes]
        if m.kv_bits:
            cmd += ["--kv-bits", str(m.kv_bits)]
        return cmd + list(m.extra_args)

    async def healthy(self) -> bool:
        client = self._http or httpx.AsyncClient(timeout=3.0)
        try:
            r = await client.get(f"{self.m.base_url}/health", timeout=3.0)
            return r.status_code == 200
        except (httpx.HTTPError, OSError):
            return False
        finally:
            if self._http is None:
                await client.aclose()

    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.returncode is None

    async def ensure_running(self) -> None:
        async with self._lock:
            if await self.healthy():
                return
            if not self.m.manage_server:
                raise LocalModelUnavailable(f"MLX server not reachable at {self.m.base_url} (manage_server is off)")
            if not self.running:
                if self._command is None:
                    # never let the server download weights inside a request (slow, can fill the disk)
                    self.served_model = await asyncio.to_thread(self.pick_cached_model)
                    if self.served_model != self.m.model:
                        log.warning("primary MLX model not downloaded; serving fallback %s", self.served_model)
                await self._start()
            deadline = time.monotonic() + self.m.startup_timeout_s
            while time.monotonic() < deadline:
                if await self.healthy():
                    log.info("mlx server ready at %s", self.m.base_url)
                    return
                if not self.running:
                    raise LocalModelUnavailable(f"mlx_lm.server exited with code {self.proc.returncode if self.proc else '?'}; "
                                                f"see {self.log_path}")
                await asyncio.sleep(0.5)
            await self._stop_unlocked()
            raise LocalModelUnavailable(f"mlx_lm.server not healthy after {self.m.startup_timeout_s:.0f}s")

    async def _start(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        if self._log_fh is None or self._log_fh.closed:
            self._log_fh = open(self.log_path, "ab")  # noqa: SIM115
        # no credentials in the server's environment (HF_* settings such as HF_HOME are kept)
        env = {k: v for k, v in os.environ.items() if not SECRET_ENV_PATTERN.search(k)}
        log.info("starting mlx_lm.server (%s)", self.served_model)
        self.proc = await asyncio.create_subprocess_exec(
            *self.command(), stdin=asyncio.subprocess.DEVNULL, stdout=self._log_fh, stderr=self._log_fh,
            env=env, start_new_session=True,
        )

    async def stop(self) -> None:
        async with self._lock:
            await self._stop_unlocked()

    async def _stop_unlocked(self) -> None:
        if self.running:
            assert self.proc is not None
            self.proc.terminate()
            try:
                await asyncio.wait_for(self.proc.wait(), 10)
            except asyncio.TimeoutError:
                self.proc.kill()
                await self.proc.wait()
        self.proc = None
        if self._log_fh is not None:
            self._log_fh.close()
            self._log_fh = None


class MLXTransport:
    name = "mlx"
    constrained = False  # mlx_lm.server has no grammar / json_schema support

    def __init__(self, settings: Settings, *, http: httpx.AsyncClient | None = None,
                 server: MLXServerManager | None = None):
        self.s = settings.local_llm
        self.m = settings.local_llm.mlx
        self._http = http
        self.server = server

    @property
    def models(self) -> list[str]:
        if self.server is not None and self.server.running and self.server._command is None:
            # a managed server serves exactly one cached model; asking for another would make it download
            return [self.server.served_model]
        return [self.m.model, *[x for x in self.m.fallback_models if x != self.m.model]]

    @property
    def http(self) -> httpx.AsyncClient:
        if self._http is None:
            self._http = httpx.AsyncClient(timeout=self.s.timeout_s)
        return self._http

    async def ensure_ready(self) -> None:
        if self.server is not None:
            await self.server.ensure_running()

    async def chat(self, model: str, messages: list[dict[str, str]], schema: dict[str, Any]) -> ChatResult:
        body = {"model": model, "messages": messages, "max_tokens": self.s.num_predict,
                "temperature": self.s.temperature, "chat_template_kwargs": {"enable_thinking": bool(self.s.think)},
                "stream": False}
        t0 = time.monotonic()
        try:
            r = await self.http.post(f"{self.m.base_url}/v1/chat/completions", json=body, timeout=self.s.timeout_s)
        except (httpx.HTTPError, OSError) as e:
            raise LocalModelError(f"mlx server unreachable: {type(e).__name__}: {e}") from e
        if r.status_code == 404:  # mlx_lm.server answers 404 when the requested model cannot be loaded
            raise ModelNotFound(f"{model}: {r.text[:200]}")
        if r.status_code != 200:
            raise LocalModelError(f"mlx server HTTP {r.status_code}: {r.text[:200]}")
        try:
            data = r.json()
            content = data["choices"][0]["message"]["content"] or ""
        except (ValueError, KeyError, IndexError, TypeError) as e:
            raise LocalModelError(f"unexpected mlx response: {e}") from e
        usage = data.get("usage") or {}
        return ChatResult(content=content, prompt_tokens=usage.get("prompt_tokens"),
                          completion_tokens=usage.get("completion_tokens"),
                          duration_ms=int((time.monotonic() - t0) * 1000))

    async def health(self) -> dict[str, Any]:
        out: dict[str, Any] = {"backend": "mlx", "host": self.m.base_url, "reachable": False, "model": self.m.model,
                               "models": {x: False for x in self.models}, "managed": self.m.manage_server}
        try:
            r = await self.http.get(f"{self.m.base_url}/health", timeout=3.0)
            out["reachable"] = r.status_code == 200
            r = await self.http.get(f"{self.m.base_url}/v1/models", timeout=5.0)
            ids = {d.get("id") for d in (r.json().get("data") or [])} if r.status_code == 200 else set()
            out["models"] = {x: x in ids for x in self.models}
        except Exception as e:
            out["error"] = f"{type(e).__name__}: {e}"
        return out

    async def close(self) -> None:
        if self._http is not None:
            await self._http.aclose()
            self._http = None
        if self.server is not None:
            await self.server.stop()


# --------------------------------------------------------------------------------------
# The LocalModel implementation
# --------------------------------------------------------------------------------------
class LocalLLM:
    """core.interfaces.LocalModel over a transport (MLX or Ollama)."""

    def __init__(self, settings: Settings, db: Database, transport: Transport, *,
                 clock: Callable[[], float] = time.monotonic):
        self.settings = settings
        self.s = settings.local_llm
        self.db = db
        self.transport = transport
        self._clock = clock
        self._failures = 0
        self._open_until = 0.0
        self._model_index = 0
        self._missing: set[str] = set()

    # ---------------------------------------------------------------- state
    @property
    def backend(self) -> str:
        return self.transport.name

    @property
    def active_model(self) -> str:
        models = self.transport.models
        return models[min(self._model_index, len(models) - 1)]

    def available(self) -> bool:
        return bool(self.s.enabled) and self._clock() >= self._open_until

    def _fail(self) -> None:
        self._failures += 1
        if self._failures >= self.s.failure_threshold:
            self._open_until = self._clock() + self.s.cooldown_s
            log.warning("local model circuit breaker open for %ss", self.s.cooldown_s)

    def _ok(self) -> None:
        self._failures = 0
        self._open_until = 0.0

    async def health(self) -> dict[str, Any]:
        h = await self.transport.health()
        h.update(enabled=self.s.enabled, circuit_open=not self.available(), active_model=self.active_model)
        return h

    async def start(self) -> bool:
        """Ensure the backend is ready (starts the managed mlx_lm.server). Non-fatal: False on failure."""
        if not self.s.enabled:
            return False
        try:
            await self.transport.ensure_ready()
            return True
        except Exception as e:
            log.warning("local model backend %s not ready: %s", self.backend, e)
            self._fail()
            return False

    async def stop(self) -> None:
        await self.transport.close()

    close = stop

    # ---------------------------------------------------------------- core call
    def _truncate(self, text: str) -> str:
        n = self.s.max_input_chars
        return text if len(text) <= n else text[:n] + "\n…[truncated]"

    def _record(self, model: str, purpose: str, job_id: int | None, prompt_chars: int, r: ChatResult | None,
                started: float, ok: bool, error: str | None = None) -> None:
        try:
            self.db.record_usage(
                provider=self.backend, model=model, purpose=purpose, job_id=job_id, prompt_chars=prompt_chars,
                output_chars=len(r.content) if r else 0,
                duration_ms=(r.duration_ms if r and r.duration_ms is not None else int((time.monotonic() - started) * 1000)),
                success=ok, prompt_tokens=r.prompt_tokens if r else None,
                completion_tokens=r.completion_tokens if r else None, error=error)
        except Exception as e:  # metrics must never break a call
            log.debug("record_usage failed: %s", e)

    async def _send(self, messages: list[dict[str, str]], schema: dict[str, Any], purpose: str,
                    job_id: int | None) -> tuple[str, ChatResult]:
        """One chat call with model fallback. Returns (model, result)."""
        models = self.transport.models
        prompt_chars = sum(len(m["content"]) for m in messages)
        last: Exception | None = None
        for i in range(self._model_index, len(models)):
            model = models[i]
            if model in self._missing:
                continue
            t0 = time.monotonic()
            try:
                r = await self.transport.chat(model, messages, schema)
            except ModelNotFound as e:
                self._record(model, purpose, job_id, prompt_chars, None, t0, False, str(e))
                log.warning("local model %s unavailable (%s); trying fallback", model, e)
                self._missing.add(model)
                last = e
                continue
            except LocalModelError as e:
                self._record(model, purpose, job_id, prompt_chars, None, t0, False, str(e))
                raise
            self._model_index = i
            return model, r
        raise LocalModelError(f"no configured local model is available ({last})")

    async def _call(self, purpose: str, system: str, user: str, out_model: type[BaseModel],
                    job_id: int | None) -> BaseModel:
        if not self.available():
            raise LocalModelUnavailable("local model disabled or circuit breaker open")
        schema = json_schema(out_model)
        if not self.transport.constrained:
            system += ("\nReply with ONLY one JSON object (no prose, no code fences) matching this JSON schema: "
                       + compact_schema(out_model))
        messages = [{"role": "system", "content": system}, {"role": "user", "content": self._truncate(user)}]
        try:
            await self.transport.ensure_ready()
            for attempt in range(2):  # one repair retry max
                t0 = time.monotonic()
                model, r = await self._send(messages, schema, purpose, job_id)
                try:
                    parsed = out_model.model_validate(extract_json(r.content))
                except (ValueError, ValidationError) as e:
                    err = str(e).splitlines()[0][:300]
                    self._record(model, purpose, job_id, sum(len(m["content"]) for m in messages), r, t0, False,
                                 f"invalid output: {err}")
                    if attempt == 0:
                        messages = messages + [
                            {"role": "assistant", "content": r.content[:2000]},
                            {"role": "user", "content": f"That reply was invalid ({err}). Reply again with ONLY the "
                                                        "corrected JSON object matching the schema."},
                        ]
                        continue
                    raise LocalModelError(f"invalid JSON from local model after repair: {err}") from e
                self._record(model, purpose, job_id, sum(len(m["content"]) for m in messages), r, t0, True)
                self._ok()
                return parsed
        except LocalModelUnavailable:
            self._fail()
            raise
        except LocalModelError:
            self._fail()
            raise
        raise LocalModelError("unreachable")  # pragma: no cover

    # ---------------------------------------------------------------- LocalModel API
    async def classify_questions(self, questions: list[QuestionIn], profile_facts: dict[str, Any], job: JobContext,
                                 *, job_id: int | None = None) -> list[LocalClassification]:
        if not questions:
            return []
        u = Untrusted()
        qs = []
        for q in questions:
            item: dict[str, Any] = {"id": q.get("id", ""), "label": neutralize(q.get("label", ""), 300)[0],
                                    "kind": q.get("kind", "text"), "required": bool(q.get("required"))}
            if q.get("options"):
                item["options"] = [neutralize(o, 120)[0] for o in q.get("options", [])][:40]
            if q.get("max_length"):
                item["max_length"] = q["max_length"]
            qs.append(item)
        system = (
            "You classify job-application form questions for an internship applicant. For each question return "
            "category: routine (answer is directly derivable from PROFILE FACTS), complex (needs written reasoning, "
            "e.g. 'why this company'), personal (a fact about the applicant not in the facts), legal (certification, "
            "signature, consent, background check) or skip (optional and irrelevant). "
            "Work authorization, visa sponsorship, EEO/demographics, salary and legal consent are NEVER routine. "
            "Give an answer ONLY for routine questions and only from the facts; never guess. For questions with "
            "options the answer must be one of the options copied verbatim. confidence is 0..1. Use the given ids. "
            + u.rule()
        )
        user = (
            f"PROFILE FACTS: {json.dumps(profile_facts, ensure_ascii=False, default=str, separators=(',', ':'))}\n"
            f"JOB: {clean_text(job.get('company', ''), 100)} / {clean_text(job.get('title', ''), 150)} "
            f"({job.get('role_type', '')})\n"
            f"QUESTIONS:\n{wrap_raw(u, json.dumps(qs, ensure_ascii=False, separators=(',', ':')))}"
        )
        out = await self._call("classify_questions", system, user, _QOut, job_id)
        by_id = {q.get("id"): q for q in questions}
        res: list[LocalClassification] = []
        seen: set[str] = set()
        for it in out.items:  # type: ignore[attr-defined]
            q = by_id.get(it.id)
            if q is None or it.id in seen:
                continue  # invented or duplicated id
            seen.add(it.id)
            answer = it.answer.strip() if it.answer and it.category == "routine" else None
            if answer and (q.get("kind") in CHOICE_KINDS or q.get("options")):
                opts = q.get("options") or []
                answer = answer if answer in opts else None  # verbatim only
            if answer and q.get("max_length") and len(answer) > int(q["max_length"]):
                answer = None
            res.append(LocalClassification(id=it.id, category=it.category, answer=answer, confidence=it.confidence))
        return res

    async def classify_role(self, title: str, description: str, *, job_id: int | None = None) -> dict[str, Any]:
        u = Untrusted()
        system = (
            "Decide if a job posting is an internship relevant to software engineering (swe) or product management "
            "(pm). relevant=false for non-internships, senior roles, or other fields; role_type is swe, pm or null. "
            + u.rule()
        )
        user = f"TITLE: {clean_text(title, 200)}\nDESCRIPTION:\n{u.wrap(description or '', 3000)}"
        out = await self._call("classify_role", system, user, _RoleOut, job_id)
        return {"relevant": out.relevant, "role_type": out.role_type if out.relevant else None}  # type: ignore[attr-defined]

    async def next_action(self, goal: str, snapshot: str, history: list[str], *, job_id: int | None = None) -> AgentAction:
        u = Untrusted()
        system = (
            "You navigate a job site toward the application form, one action per turn, using refs from the page "
            "snapshot. Actions: click(ref) | fill(ref) | select(ref) | check(ref) | upload_resume(ref) | scroll | "
            "wait | done (form reached) | need_human. For fill/select/check only choose the field; values are "
            "supplied by the system (value only for search boxes). Never submit an application, never click "
            "submit/send/finish buttons, never sign up or pay. If stuck, answer need_human. " + u.rule()
        )
        hist = "\n".join(f"- {clean_text(h, 200)}" for h in history[-8:]) or "- (none)"
        budget = max(1000, self.s.max_input_chars - 1500)
        user = (f"GOAL: {clean_text(goal, 400)}\nPREVIOUS ACTIONS:\n{hist}\nPAGE SNAPSHOT:\n"
                f"{wrap_raw(u, sanitize_snapshot(snapshot, budget))}")
        out = await self._call("next_action", system, user, _ActionOut, job_id)
        return AgentAction(action=out.action, ref=out.ref, value=out.value, reason=out.reason)  # type: ignore[attr-defined]


class OllamaModel(LocalLLM):
    """Backward-compatible constructor: LocalLLM over Ollama (``client`` = injectable ollama.AsyncClient)."""

    def __init__(self, settings: Settings, db: Database, client: Any | None = None, *,
                 clock: Callable[[], float] = time.monotonic):
        super().__init__(settings, db, OllamaTransport(settings, client), clock=clock)


def build_local_model(settings: Settings, db: Database) -> LocalLLM:
    """Pick the backend from settings.local_llm.backend (default: mlx)."""
    if settings.local_llm.backend == "ollama":
        return OllamaModel(settings, db)
    server = MLXServerManager(settings) if settings.local_llm.mlx.manage_server else None
    return LocalLLM(settings, db, MLXTransport(settings, server=server))


def openai_compatible_endpoint(settings: Settings) -> tuple[str, str, str]:
    """(model, base_url, api_key) for OpenAI-compatible clients such as browser-use's ChatOpenAI."""
    s = settings.local_llm
    if s.backend == "mlx":
        return s.mlx.model, f"{s.mlx.base_url}/v1", "mlx"
    return s.model, s.host.rstrip("/") + "/v1", "ollama"
