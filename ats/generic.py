"""Generic handler for unknown sites: deterministic first, constrained local-model navigation second.

Strategy
1. The base workflow (``ApplicationHandler``) handles plain forms: DOM field extraction, the answer router,
   SubmitGuard. Most company career pages with an inline form never reach the model.
2. Only when no application form is found (an "Apply" link must be followed, a multi-page flow has no
   recognizable Next button, ...) a small agent loop runs:

       aria snapshot (refs) -> sanitize + Untrusted wrap -> LocalModel.next_action -> validate -> act

   Validation (every action, before it touches the page):
   * the action is in an allowlist and its ref exists in the CURRENT snapshot (``[ref=eN]``);
   * clicks on anything named like a final submission (submit / send application / finish / confirm / pay ...)
     are refused: submission only ever happens through the base workflow's SubmitGuard path;
   * ``fill``/``select``/``check``: the model only picks WHICH field. The value comes from the deterministic
     router (profile, answer bank, your answers); model free text is accepted only for search boxes;
   * navigation must stay on the job's registrable domain or a known ATS domain;
   * at most ``generic_agent.max_steps`` model steps per run; the same action proposed 3 times, or repeated
     rejections, stop with NEEDS_HUMAN.

Optional browser-use backend (``generic_agent.backend = "browser_use"`` AND ``allow_browser_use_python = true``):
the navigation-to-form phase is delegated to :mod:`agents.browser_use_backend`. **browser-use 1.x executes
model-written Python in an unsandboxed worker subprocess**, so it is strictly opt-in, navigation-only, domain
restricted, and never asked to submit. With the default settings browser_use is never imported.
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections import Counter
from dataclasses import dataclass
from urllib.parse import urljoin

from agents.local_llm import sanitize_snapshot
from ats.base import AppContext, ApplicationHandler, HandlerResult, Outcome
from core.credentials import all_secret_values
from core.models import FieldKind
from core.safety import validate_generated_text
from core.urls import ATS_PATTERNS, host_of

log = logging.getLogger(__name__)

ALLOWED_ACTIONS = {"click", "fill", "select", "check", "upload_resume", "scroll", "wait", "done", "need_human"}
REF_ACTIONS = {"click", "fill", "select", "check", "upload_resume"}
FIELD_ROLES = {"textbox", "combobox", "checkbox", "radio", "searchbox", "spinbutton", "listbox", "switch"}
FORBIDDEN_CLICK = re.compile(
    r"\b(submit|send( my)? application|finish|complete( my)? application|confirm|place order|pay( now)?|purchase|"
    r"withdraw|delete|unsubscribe|sign ?up|create (an |your )?account|register)\b", re.I)
APPLY_NAME = re.compile(r"^\s*(apply( now| online| for this (job|position|role)| to this job)?|i'?m interested|"
                        r"start (your |my )?application)\s*$", re.I)
APPLY_BUTTON_RE = r"^\s*(apply( now| for this job| to this job)?|i'?m interested|start (your )?application)\s*$"
SNAP_LINE = re.compile(r'^(\s*)-\s+([\w-]+)(?:\s+"((?:[^"\\]|\\.)*)")?([^\n]*?)\[ref=(e\d+)\]([^\n]*)$')
URL_LINE = re.compile(r'^\s*-\s+/url:\s*"?([^"\s]+)"?')
TWO_PART_TLDS = {"co", "com", "ac", "org", "net", "gov", "edu", "ne", "or"}
ATS_DOMAINS = [n for n, _ in ATS_PATTERNS if n != "jobright"]
MAX_REJECTIONS = 4
REPEAT_LIMIT = 3


# --------------------------------------------------------------------------------------
# pure helpers (unit-testable)
# --------------------------------------------------------------------------------------
@dataclass
class SnapElement:
    ref: str
    role: str
    name: str
    text: str
    url: str | None = None

    @property
    def label(self) -> str:
        return (self.name or self.text).strip()


def parse_snapshot(snapshot: str) -> dict[str, SnapElement]:
    """ref -> element (role, accessible name, inline text, link url) from a Playwright 'ai' aria snapshot."""
    lines = (snapshot or "").splitlines()
    out: dict[str, SnapElement] = {}
    for i, line in enumerate(lines):
        m = SNAP_LINE.match(line)
        if not m:
            continue
        indent, role, name, _, ref, rest = m.groups()
        text = rest.split(":", 1)[1].strip() if ":" in rest else ""
        el = SnapElement(ref=ref, role=role, name=(name or "").replace('\\"', '"'), text=text.strip('"'))
        for nxt in lines[i + 1:i + 4]:
            if len(nxt) - len(nxt.lstrip()) <= len(indent):
                break
            um = URL_LINE.match(nxt)
            if um:
                el.url = um.group(1)
                break
        out[ref] = el
    return out


def registrable_domain(host: str) -> str:
    host = (host or "").lower().strip(".")
    if re.fullmatch(r"[\d.]+|\[?[0-9a-f:]+\]?", host) or "." not in host:
        return host  # IP address / localhost
    parts = host.split(".")
    if len(parts) >= 3 and len(parts[-1]) == 2 and parts[-2] in TWO_PART_TLDS:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def host_allowed(host: str, job_hosts: set[str]) -> bool:
    if not host:
        return False
    if registrable_domain(host) in {registrable_domain(h) for h in job_hosts if h}:
        return True
    return any(pat.search(host) for name, pat in ATS_PATTERNS if name in ATS_DOMAINS)


def forbidden_click(el: SnapElement, *, form_present: bool) -> str | None:
    """Reason a click must be refused, or None."""
    label = el.label
    if FORBIDDEN_CLICK.search(label):
        return f"'{label[:40]}' looks like a final submission/account action; submission only via the guarded workflow"
    if el.role == "button" and form_present and APPLY_NAME.match(label):
        return f"'{label[:40]}' may submit the filled form; submission only via the guarded workflow"
    return None


# --------------------------------------------------------------------------------------
# handler
# --------------------------------------------------------------------------------------
class GenericHandler(ApplicationHandler):
    name = "generic"

    def __init__(self, cdp_url: str | None = None):
        self.cdp_url = cdp_url  # needed only by the opt-in browser-use backend
        self._steps_used = 0

    # ------------------------------------------------------------------ hooks
    async def prepare(self, ctx: AppContext) -> HandlerResult | None:
        st = await ctx.page.state()
        if st.login:
            return await self.handle_login(ctx)
        if not await self._form_ready(ctx):
            if await ctx.page.click_text(APPLY_BUTTON_RE):
                await ctx.page.settle()
            if not await self._form_ready(ctx) and not (await ctx.page.state()).login:
                r = await self.navigate(ctx, self._goal_form(ctx))
                if r:
                    return r
        return await self.handle_login(ctx)

    async def next_page(self, ctx: AppContext) -> bool:
        if await super().next_page(ctx):
            return True
        if ctx.local is None or self._steps_used >= ctx.settings.generic_agent.max_steps:
            return False
        before = ctx.page.page.url
        r = await self.navigate(ctx, f"Advance to the next step of the job application for {ctx.job.title or 'the role'} "
                                     "(e.g. a Next or Continue control). Do not submit.", require_new=True)
        return r is None and (ctx.page.page.url != before or await self._form_ready(ctx))

    # ------------------------------------------------------------------ helpers
    def _goal_form(self, ctx: AppContext) -> str:
        return (f"Reach the online application form for '{ctx.job.title or 'the internship'}' at "
                f"{ctx.job.company or 'this company'}: follow Apply / Apply now links or buttons. Do not submit anything.")

    async def _form_ready(self, ctx: AppContext) -> bool:
        return await self._has_application_fields(ctx)

    def _job_hosts(self, ctx: AppContext) -> set[str]:
        return {host_of(u) for u in (ctx.job.url, ctx.job.apply_url, ctx.job.target_url) if u}

    # ------------------------------------------------------------------ agent loop
    async def navigate(self, ctx: AppContext, goal: str, *, require_new: bool = False) -> HandlerResult | None:
        """Constrained navigation. None = goal reached (form present); otherwise a result to stop with."""
        ga = ctx.settings.generic_agent
        if ga.backend == "browser_use" and ga.allow_browser_use_python and not require_new:
            r = await self._browser_use_navigate(ctx, goal)
            if r is None:
                return None
        if ctx.local is None or not ctx.local.available():
            return HandlerResult(Outcome.NEEDS_HUMAN, "no application form found and the local model is unavailable")
        history: list[str] = []
        seen: Counter[tuple[str, str, str]] = Counter()
        rejections = 0
        start_url = ctx.page.page.url
        while self._steps_used < ga.max_steps:
            self._steps_used += 1
            raw = await ctx.page.aria_snapshot(ga.max_snapshot_chars)
            snapshot = sanitize_snapshot(raw, ga.max_snapshot_chars)
            elements = parse_snapshot(snapshot)
            try:
                action = await ctx.local.next_action(goal, snapshot, history, job_id=ctx.job.id)
            except Exception as e:  # model failure must never kill the workflow
                ctx.log("agent", f"local model failed: {type(e).__name__}")
                return HandlerResult(Outcome.RETRY, f"local model failed during navigation: {type(e).__name__}")
            act = str(action.get("action", "")).strip()
            ref = str(action.get("ref", "") or "").strip()
            value = str(action.get("value", "") or "")[:200]
            key = (act, ref, value)
            seen[key] += 1
            if seen[key] >= REPEAT_LIMIT:
                ctx.log("agent", f"loop detected: {act} {ref}")
                return HandlerResult(Outcome.NEEDS_HUMAN, f"navigation loop detected ({act} {ref} proposed {REPEAT_LIMIT}x)")

            outcome, note = await self._execute(ctx, act, ref, value, elements, require_new=require_new, start_url=start_url)
            entry = f"{act} {ref}".strip() + (f" ('{elements[ref].label[:40]}')" if ref in elements else "") + f" -> {note}"
            history.append(entry)
            ctx.log("agent", entry)
            if outcome == "rejected":
                rejections += 1
                if rejections >= MAX_REJECTIONS:
                    return HandlerResult(Outcome.NEEDS_HUMAN, f"navigation agent kept proposing invalid actions: {note}")
                continue
            rejections = 0
            if outcome == "stop":
                return HandlerResult(Outcome.NEEDS_HUMAN, note)
            if await self._goal_reached(ctx, require_new, start_url):
                return None
            if outcome == "done":
                return HandlerResult(Outcome.NEEDS_HUMAN, "agent reported done but no application form was found")
        return HandlerResult(Outcome.NEEDS_HUMAN, f"no application form reached within {ga.max_steps} agent steps")

    async def _goal_reached(self, ctx: AppContext, require_new: bool, start_url: str) -> bool:
        if require_new:
            return ctx.page.page.url != start_url
        return await self._form_ready(ctx)

    async def _execute(self, ctx: AppContext, act: str, ref: str, value: str, elements: dict[str, SnapElement], *,
                       require_new: bool, start_url: str) -> tuple[str, str]:
        """-> (outcome, note). outcome: ok | rejected | done | stop."""
        page = ctx.page.page
        if act not in ALLOWED_ACTIONS:
            return "rejected", f"REJECTED: action '{act[:20]}' is not allowed"
        if act == "need_human":
            return "stop", "agent asked for a human"
        if act == "done":
            return "done", "agent reported done"
        if act == "scroll":
            await page.mouse.wheel(0, 800)
            await asyncio.sleep(0.3)
            return "ok", "scrolled"
        if act == "wait":
            await asyncio.sleep(1.0)
            await ctx.page.settle(3000)
            return "ok", "waited"
        if act in REF_ACTIONS and ref not in elements:
            return "rejected", f"REJECTED: ref '{ref[:12]}' is not in the current snapshot"
        el = elements[ref]
        loc = page.locator(f"aria-ref={ref}")
        try:
            if act == "click":
                return await self._click(ctx, el, loc)
            if act == "upload_resume":
                if not ctx.resume:
                    return "rejected", "REJECTED: no resume file available"
                if not await loc.evaluate("e => e.tagName === 'INPUT' && e.type === 'file'"):
                    return "rejected", "REJECTED: element is not a file input"
                await loc.set_input_files(str(ctx.resume))
                return "ok", "resume attached"
            return await self._fill(ctx, act, el, loc, value)
        except Exception as e:  # stale ref, hidden element, navigation race...
            from agents.browser import BrowserClosedError, NetworkDownError, classify_error

            kind = classify_error(e)
            if kind in (BrowserClosedError, NetworkDownError):
                raise kind(str(e)) from e
            return "rejected", f"failed: {type(e).__name__}"

    async def _click(self, ctx: AppContext, el: SnapElement, loc) -> tuple[str, str]:  # type: ignore[no-untyped-def]
        page = ctx.page.page
        why = forbidden_click(el, form_present=await self._form_ready(ctx))
        if why:
            return "rejected", "REFUSED: " + why
        hosts = self._job_hosts(ctx) | {host_of(page.url)}
        if el.url and not el.url.startswith(("#", "javascript:")):
            target = host_of(urljoin(page.url, el.url))
            if target and not host_allowed(target, hosts):
                return "rejected", f"REFUSED: link leaves the job site ({target})"
        before = page.url
        await loc.click(timeout=5000)
        await ctx.page.settle()
        if not host_allowed(host_of(page.url), self._job_hosts(ctx) | {host_of(before)}):
            off = host_of(page.url)
            try:
                await page.go_back(wait_until="domcontentloaded")
            except Exception:
                await ctx.page.goto(before)
            return "rejected", f"REFUSED: navigation left the job site ({off}); went back"
        return "ok", "clicked" + (" (page changed)" if page.url != before else "")

    async def _fill(self, ctx: AppContext, act: str, el: SnapElement, loc, value: str) -> tuple[str, str]:  # type: ignore[no-untyped-def]
        if el.role not in FIELD_ROLES:
            return "rejected", f"REJECTED: {el.role} is not a form field"
        if el.role == "searchbox":
            # the only place model text reaches the page: short, validated search terms
            v = value.strip()
            if not v or len(v) > 80 or validate_generated_text(v, max_len=80, secret_values=all_secret_values()):
                return "rejected", "REJECTED: invalid search text"
            await loc.fill(v)
            await loc.press("Enter")
            await ctx.page.settle()
            return "ok", "searched"
        fields = await ctx.page.extract_fields()  # tags elements with data-ia-ref
        tag = await loc.get_attribute("data-ia-ref")
        if not tag:
            return "rejected", "REJECTED: field not recognized by the form reader"
        group = re.sub(r"_\d+$", "", tag)
        f = next((x for x in fields if x.ref in (tag, group)), None)
        if f is None or f.kind in (FieldKind.PASSWORD,):
            return "rejected", "REJECTED: field not fillable"
        res = await ctx.router.resolve([f], ctx.job, resume=ctx.resume, cover_letter=ctx.cover_letter)
        a = res.answers.get(f.ref)
        if a is None:
            return "ok", "no trusted value for this field; left as is (the form step will ask you)"
        ok = await ctx.page.fill(f, a.value)
        return ("ok", f"filled from {a.source}") if ok else ("rejected", "fill failed")

    # ------------------------------------------------------------------ optional browser-use backend
    async def _browser_use_navigate(self, ctx: AppContext, goal: str) -> HandlerResult | None:
        """Opt-in only. browser-use runs model-written Python unsandboxed; see agents/browser_use_backend.py."""
        if not self.cdp_url:
            ctx.log("agent", "browser-use backend requested but no CDP url is available; using builtin agent")
            return HandlerResult(Outcome.FAILED, "no cdp url")
        from agents.browser_use_backend import navigate_to_form

        hosts = sorted({registrable_domain(h) for h in self._job_hosts(ctx) | {host_of(ctx.page.page.url)} if h})
        try:
            final_url = await navigate_to_form(ctx.settings, cdp_url=self.cdp_url, start_url=ctx.page.page.url,
                                               goal=goal, allowed_domains=hosts)
        except Exception as e:
            ctx.log("agent", f"browser-use failed: {type(e).__name__}")
            return HandlerResult(Outcome.FAILED, "browser-use failed")
        if final_url and host_allowed(host_of(final_url), set(hosts)) and final_url != ctx.page.page.url:
            await ctx.page.goto(final_url)
        if await self._form_ready(ctx):
            return None
        return HandlerResult(Outcome.FAILED, "browser-use did not reach a form")
