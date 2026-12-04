# Internship Agent

A local-first agent that finds software engineering and product management internships and fills in
their applications for you, on your Mac. It is built for an M1 Pro MacBook with 16 GB of memory.

- **Finds jobs** in Jobright's public GitHub internship lists, on the public job boards of companies you
  choose (Greenhouse, Lever, Ashby, SmartRecruiters), and from URLs you add yourself.
- **Fills in applications** in a persistent Playwright Chromium. It has dedicated handlers for Workday,
  Greenhouse, Lever, Ashby, iCIMS and SmartRecruiters, plus a constrained generic agent for other sites.
- **Answers questions cheaply.** It tries deterministic rules first, then your saved answers, then a
  local model (Apple MLX by default, Ollama as an alternative), then one batched cloud call for
  essay-style questions: Codex CLI or Claude Code, tried in your configured order with automatic
  fallback when one hits its usage limit. If none of those can answer, it asks **you** on Telegram.
- **Is safe by default.** `dry_run: true` fills every form but never clicks the final Submit button.
  In live mode, every application still waits for your approval (`approval.mode: manual`).
- **Keeps everything local.** All state is in SQLite (`data/applications.db`). Secrets are in `.env`
  (chmod 600) or the macOS Keychain. Your profile is in `preferences.txt`.

> Status: the ATS handlers use selectors based on each platform's known conventions. Before you go
> live, check every handler in dry-run on real postings (see [Limitations](#limitations)).

---

## Contents

1. [Architecture](#architecture)
2. [Folder layout](#folder-layout)
3. [Installation](#installation)
4. [Telegram bot setup](#telegram-bot-setup)
5. [Configuration files](#configuration-files)
6. [CLI reference](#cli-reference)
7. [Dry-run, live mode and approvals](#dry-run-live-mode-and-approvals)
8. [Security model](#security-model)
9. [Performance on 16 GB](#performance-on-16-gb)
10. [Rate limits and robots.txt](#rate-limits-and-robotstxt)
11. [Recovery behaviour](#recovery-behaviour)
12. [Metrics and the daily summary](#metrics-and-the-daily-summary)
13. [Troubleshooting](#troubleshooting)
14. [Limitations](#limitations)

---

## Architecture

### Pipeline

```
 Sources                                     Orchestrator (one browser workflow at a time)
 ───────                                     ───────────────────────────────────────────────
 Jobright GitHub READMEs ─┐                  claim next job (approved jobs first)
 Company watcher (ATS     ├─► jobs table ──► duplicate check ─► role targeting (swe/pm)
   public JSON APIs)      │   (SQLite,       ─► Jobright page → employer apply URL
 uv run main.py add/import┘    URL dedupe)   ─► robots.txt + per-domain rate limit
                                             ─► ATS handler (workday | greenhouse | lever | ashby |
                                                icims | smartrecruiters | generic)
                                                   │ for every form step:
                                                   ▼
            ┌───────────────────────── Answer router (cheapest trustworthy source wins) ───────────┐
            │ 1. answers you already gave for this application          (database)                 │
            │ 2. resume / cover-letter upload fields                    (deterministic)            │
            │ 3. profile facts via label rules                          (core/field_rules.py)      │
            │ 4. permanent answer bank                                  (data/answer_bank.json)    │
            │ 5. local model: classify fields + routine answers         (MLX or Ollama, validated) │
            │ 6. Codex / Claude Code: written answers, ONE batch per page (redacted, cached, capped)│
            │ 7. you, via Telegram / `uv run main.py questions`         (questions table)          │
            └────────────────────────────────────────────────────────────────────────────────────────┘
                                                   │
                                                   ▼
                         dry-run stop ─or─ approval request ─or─ guarded submit → confirmation check
```

The never-guess rule: work authorization, sponsorship, legal certifications, EEO, salary and prior
employment come only from your profile or from you. No model is ever asked about them.

### Workflow state machine (`jobs.status`)

```
                       ┌──────────────► duplicate   (same company + title already in flight/submitted)
                       ├──────────────► skipped     (not a target role, posting closed, or you skipped it)
                       ├──────────────► blocked     (robots.txt / access restriction)
                       │
  queued ──claim──► in_progress ──┬──► waiting_input     missing answers → Telegram question
    ▲                  │          ├──► waiting_human     login, MFA, CAPTCHA, legal certification
    │                  │          ├──► waiting_approval  form complete; you review the exact answers
    │                  │          │          │
    │  retry/backoff   │          │     approve ──► approved ──claim──► in_progress ──► submitted
    └──────────────────┤          │          └──► rejected
                       │          │
                       │          ├──► dry_run_complete  (dry-run: everything filled, Submit not clicked)
                       │          └──► failed            (after max_attempts_per_job transient failures,
                       │                                  or a permanent error)
                       └── answering questions / `retry` puts waiting_* jobs back in the queue
```

The submit run that follows an approval re-fills the form with the same answers. If the payload's
hash no longer matches the one you approved, the agent asks for approval again.

---

## Folder layout

```
main.py                      Typer CLI and orchestrator entry point
config.yaml                  settings (committed; no secrets)
preferences.txt              your profile, YAML syntax (git-ignored) ← copy preferences.example.txt
.env                         credentials, chmod 600 (git-ignored)    ← copy .env.example
resumes/
  swe.pdf                    resume for SWE roles (git-ignored)
  pm.pdf                     resume for PM roles (git-ignored)
  candidate_facts.json       skills, summaries, truthful background facts (git-ignored)
  candidate_facts.example.json
agents/
  browser.py                 persistent Chromium, form extraction, SubmitGuard
  codex.py                   Codex CLI writer (sandboxed, batched, cached, daily cap)
  claude_code.py             Claude Code CLI writer (no tools, restricted, same safeguards)
  cloud.py                   cloud writer order + fallback (cloud.order in config.yaml)
  router.py                  answer routing (rules → bank → local model → Codex → you)
  local_llm.py               local model client: MLX (mlx_lm.server) or Ollama
ats/
  base.py                    shared handler workflow (fill → dry-run stop / approval / submit)
  registry.py                picks the handler for a URL
  workday.py greenhouse.py lever.py ashby.py icims.py smartrecruiters.py
  generic.py                 constrained agent for unknown sites (optional browser-use backend)
services/
  telegram.py                bot: questions, approvals, alerts, remote control
  jobright.py                Jobright GitHub source, apply-link resolver, URL import
  watcher.py                 company job-board watcher
  database.py                SQLite (WAL) persistence
  answer_bank.py             data/answer_bank.json
  access.py                  per-domain rate limiter and robots.txt policy
  summary.py                 metrics and the daily summary
  setup_wizard.py            `uv run main.py setup`
  documents.py               cover-letter PDF rendering
  orchestrator.py            main loop
core/                        config, profile schema, credentials, field rules, safety, URLs, models
data/                        applications.db, answer_bank.json, artifacts/, browser-profile/ (git-ignored)
logs/                        screenshots/, application_logs/ (git-ignored)
tests/                       pytest suite with a local mock ATS server
```

---

## Installation

You need macOS on Apple Silicon (MLX), [Homebrew](https://brew.sh), and a ChatGPT or OpenAI account
for the Codex CLI (optional but recommended).

```bash
# 1. Tools
brew install uv

# 2. Python dependencies (this includes mlx-lm, Playwright and browser-use)
cd ~/Internship-Agent
uv sync

# 3. Browser
uv run playwright install chromium

# 4. Local model weights (optional prefetch, ~5.5 GB; otherwise they download on first start)
uv run mlx_lm.generate --model mlx-community/Qwen3.5-9B-4bit --prompt hi --max-tokens 5

# 5. Codex CLI (cloud writing for essay questions and cover letters)
brew install codex          # or: npm i -g @openai/codex
codex login

# 5b. Claude Code CLI (second cloud writer; optional, used when Codex is limited or as primary)
#     https://docs.claude.com/en/docs/claude-code  — then sign in once by running `claude`
#     Order is set in config.yaml: cloud.order: [codex, claude_code]

# 6. Interactive setup: profile, Telegram, checks
uv run main.py setup
```

You do **not** need Ollama with the default MLX backend. The agent starts and stops `mlx_lm.server`
itself (`local_llm.mlx.manage_server: true`) on `127.0.0.1:8080`, and the weights are cached in
`~/.cache/huggingface/hub`.

### Optional: Ollama backend instead of MLX

```bash
brew install ollama
brew services start ollama        # or: ollama serve
ollama pull qwen3.5:9b
```

Then set `local_llm.backend: ollama` in `config.yaml` (or `IA_LOCAL_BACKEND=ollama` in `.env`).
Ollama supports grammar-constrained JSON. `mlx_lm.server` does not, so with MLX the agent validates
every reply against a schema and retries once with a repair prompt if it fails.

### What `setup` does

`uv run main.py setup` (`services/setup_wizard.py`) is safe to run again. Your current values are
shown as defaults, and it asks before it overwrites anything.

1. **Checks prerequisites**: Python ≥ 3.12 and uv, and Playwright Chromium (it offers to run
   `uv run playwright install chromium`). It checks the local model backend: for MLX, that you have
   Apple Silicon (`arm64`), that `mlx-lm` imports, and that the model is in the Hugging Face cache (if
   not, it prints the prefetch command). For Ollama, that it is installed, running and has the model
   pulled. It does not run install commands for you; it prints the exact `brew install ollama` /
   `ollama pull …` commands. For the Codex CLI it checks `codex --help` and, if available,
   `codex login status`. It never makes a Codex model call.
2. **Writes `preferences.txt`** from your answers. Nothing is prefilled with made-up values. Press
   Enter to skip a field, which leaves it `null` (unknown, so you'll be asked on Telegram when a form
   needs it). Type `-` to clear a saved value. Yes/no questions accept `yes`, `no` or `skip`.
3. **Writes `.env`** with your Telegram bot token and user id, with chmod 600. Other lines in an
   existing `.env` are kept.
4. **Checks `resumes/swe.pdf`, `resumes/pm.pdf` and `resumes/candidate_facts.json`**. It offers to
   create an empty facts file for you to fill in.
5. **Creates `data/` and `logs/`** (chmod 700). It leaves `dry_run: true` alone. If it finds
   `dry_run: false`, it offers to switch it back.

Then:

```bash
uv run main.py doctor             # re-check configuration
uv run main.py telegram-test      # the bot should message you
uv run main.py login <url>        # sign in once (Workday tenant, iCIMS, ...) in the persistent browser
uv run main.py start              # dry-run
```

---

## Telegram bot setup

1. In Telegram, open **@BotFather**, send `/newbot` and choose a name and username. BotFather replies
   with a token like `123456789:AA...`.
2. Open **@userinfobot** and send it any message. It replies with your numeric user id.
3. Open your new bot and press **Start** so that it is allowed to message you.
4. Put both values in `.env` (`setup` does this for you):
   ```
   TELEGRAM_BOT_TOKEN=123456789:AA...
   TELEGRAM_AUTHORIZED_USER_ID=987654321
   ```
5. `uv run main.py telegram-test`

The bot ignores (and logs) updates from anyone except that one user id. Bot commands: `/status`,
`/queue`, `/pause`, `/resume`, `/skip <job>`, `/retry <job>`, `/answer <qid> <text>`,
`/approve <job>`, `/reject <job>`, `/help`. Questions and approval requests come with inline buttons.
When you answer a question, you choose whether to save the answer for this application only or
permanently in the answer bank.

---

## Configuration files

| File | Purpose | Committed |
|---|---|---|
| `config.yaml` | Every setting, with comments. Keys mirror `core/config.py`, and an unknown key fails the test suite. | yes |
| `preferences.txt` | Your profile (YAML). See `preferences.example.txt` for every field. | no |
| `resumes/candidate_facts.json` | `skills`, `swe_summary`, `pm_summary`, `background_facts`, `current_company`. Shared with Codex for writing tasks, so put only true facts here and no contact details. | no |
| `.env` | Credentials. See `.env.example`. | no |
| `data/answer_bank.json` | Permanent answers (human-editable). Manage with `uv run main.py answers`. | no |

In `preferences.txt`, `null` means unknown, and the agent asks instead of guessing. Work
authorization fields are never inferred by any model. EEO answers default to declining.

**Credentials** (`.env`, or the macOS Keychain under service `internship-agent` with the same key
names):

```
WORKDAY_EMAIL / WORKDAY_PASSWORD              shared by all *.myworkdayjobs.com tenants
ICIMS_EMAIL / ICIMS_PASSWORD
SITE_<DOMAIN>_USERNAME / SITE_<DOMAIN>_PASSWORD   e.g. SITE_CAREERS_EXAMPLE_COM_PASSWORD
```

`<DOMAIN>` is the host in upper case, with every non-alphanumeric character replaced by `_`. Parent
domains are also tried. Usually it is simpler to sign in once with `uv run main.py login <url>`,
because the persistent browser profile keeps the session.

**Environment overrides:** `IA_DRY_RUN`, `IA_LOCAL_BACKEND` (`mlx`|`ollama`), `IA_LOCAL_MODEL`
(applies to the active backend), `OLLAMA_HOST`, `TELEGRAM_AUTHORIZED_USER_ID`, `IA_SETTINGS`
(alternate config path).

---

## CLI reference

Run every command as `uv run main.py <command>`.

| Command | What it does |
|---|---|
| `setup` | Interactive first-run setup (above). |
| `start [--live] [--once] [--no-sources] [-v]` | Run the agent. Dry-run unless you pass `--live` and type `LIVE` to confirm. `--once` processes the runnable queue and exits. |
| `pause` / `resume` | Pause or resume processing. The daemon picks this up through the database. |
| `status` | Counts per status, pause state and today's progress. |
| `queue [--status S] [--limit N]` | List jobs. |
| `history <job_id>` | Event log for one job. |
| `add <url> [--company C] [--title T] [--role swe\|pm]` | Queue one application URL. |
| `import <file>` | Import URLs, one per line or as CSV `url,company,title`. |
| `questions` | Pending questions waiting for you. |
| `answer <qid> <text> [--always]` | Answer a question. `--always` also saves it in the answer bank. |
| `review <job_id>` | Show the exact answers awaiting approval. |
| `approve <job_id>` / `reject <job_id>` | Decide a pending approval. |
| `retry <job_id>` | Re-queue a job (for example after you finish MFA, or after a failure). |
| `skip <job_id>` | Mark a job skipped. |
| `answers list` / `answers delete <index>` | Inspect or delete answer-bank entries. |
| `summary [--date YYYY-MM-DD]` | Daily summary (default today). |
| `stats [--days N]` | Multi-day metrics (default 7). |
| `login <url>` | Open the persistent headed browser so you can sign in once. |
| `doctor` | Check files, resumes, credentials, Chromium, Codex and missing profile fields. |
| `telegram-test` | Send a test message. |
| `poll-sources` | Fetch Jobright lists and watched company boards once. |

---

## Dry-run, live mode and approvals

- **Dry-run** (`dry_run: true`, the default): the agent fills every step and stops before the final
  Submit, then marks the job `dry_run_complete`. Two layers enforce this: the handler stops, and
  `SubmitGuard` refuses the submit click whenever dry-run is on. The application log
  (`logs/application_logs/`) and screenshots (`logs/screenshots/`) show what would have been sent.
- **Live**: run `uv run main.py start --live` and type `LIVE`, or set `IA_DRY_RUN=false`, or set
  `dry_run: false`.
- **Approval modes** (`approval.mode`):
  - `manual` (default): every application waits in `waiting_approval` until you approve its exact
    answers.
  - `auto_simple`: auto-submit only when every answer came from your profile, the answer bank or
    rules (no model-written text). Anything else still waits for you.
  - `auto`: submit without review. It still never submits in dry-run.
- `targeting.max_applications_per_day` (default 25) caps submitted plus dry-run completions per day.

---

## Security model

Every website (job descriptions, form labels, page text) and every GitHub README is treated as
**untrusted input**.

- **Prompt-injection defences** (`core/safety.py`): website text is sanitized (control and
  zero-width characters removed), truncated, scanned for injection phrases, and wrapped in
  nonce-tagged delimiters. The prompt says that delimited text must never be obeyed.
- **No model gets a shell or tools.** Models return JSON, and the code validates it against a schema
  and an allowlist: refs that exist on the page, options that exist in the dropdown, length limits.
  The generic agent only has a fixed action set (click, fill, select, check, upload resume, scroll,
  wait, done, need_human) on the current site.
- **Codex isolation** (`agents/codex.py`): `codex exec` is started without a shell, with a read-only
  sandbox and an ephemeral session, in a fresh **empty temp directory**, so no repo or profile files
  are reachable. Every agentic feature is disabled (`codex.disabled_features`), the environment is
  scrubbed (no credentials inherited), and output is constrained by an output schema.
- **Claude Code isolation** (`agents/claude_code.py`): `claude -p` runs without a shell in an empty
  temp directory with `--tools ""` (no tools at all), `--restricted`, `--strict-mcp-config` (no MCP
  servers), `--setting-sources ""`, `--no-session-persistence`, `--permission-prompts none`,
  `--disable-slash-commands`, a short replacement system prompt, `--json-schema` structured output,
  and a per-call `--max-budget-usd` cap. Only the variables it needs to authenticate are passed
  through. It shares Codex's redaction, validation, caching, daily cap and no-retry-on-limit rules.
- **Fallback** (`agents/cloud.py`): providers in `cloud.order` are tried in turn. A provider that is
  disabled, over its daily cap or usage-limited is skipped until it resets. A failed call moves to the
  next provider; a model deciding a question needs you is respected and not retried elsewhere.
- **Redaction before Codex**: Codex gets only a minimal context (first name, school, degree, major,
  graduation date, skills, summary, facts). Email, phone, address, links, last name, EEO and
  work-authorization data are removed, along with any known secret. The prompt is refused if a secret
  is still present. Contact details are added to cover-letter PDFs locally.
- **Generated text is scanned** before it is typed into a website, to block secret or path
  exfiltration.
- **Secrets** live only in `.env` (chmod 600; the agent warns otherwise) or the macOS Keychain.
  Deterministic code types them only into the matching site. They are never logged, stored in the
  database, or put in any prompt.
- **Telegram** accepts updates only from `TELEGRAM_AUTHORIZED_USER_ID`.
- **browser-use is opt-in.** browser-use 1.x executes model-written Python that is **not sandboxed**,
  so `generic_agent.backend` defaults to `builtin` and `allow_browser_use_python` defaults to `false`.
- **Submission is guarded.** It needs dry-run off, plus an approval of exactly that payload (hash
  checked) or an approval mode that allows it.
- **CAPTCHAs and bot walls are never bypassed.** The job moves to `waiting_human` and you are
  notified.

---

## Performance on 16 GB

Approximate memory budget:

| Component | Memory |
|---|---|
| MLX `mlx-community/Qwen3.5-9B-4bit` (default) | ~5.5 GB + KV cache (capped by `prompt_cache_bytes: 1GB`, `kv_bits: 8`) |
| MLX `mlx-community/Qwen3-4B-4bit` (fallback) | ~2.5 GB + KV cache |
| Ollama `qwen3.5:9b` Q4 at `num_ctx 8192` (alternative) | ~6-7 GB |
| Chromium, one workflow, images/fonts/media blocked | ~1-1.5 GB |
| Python agent + SQLite | < 300 MB |

These choices keep it lean:

- **One browser workflow at a time** (`browser.max_concurrent_workflows: 1`).
- **Blocked resource types** (`image`, `media`, `font`), a **V8 heap cap** (`js_heap_mb: 512`), a
  renderer process limit, and disabled background features.
- **Chromium is restarted** every `restart_every_n_workflows` (12) to release leaked memory.
- **Bounded prompts**: `max_input_chars: 12000`, `num_predict: 1024`, and `num_ctx 8192` on Ollama.
  `think: false` avoids slow reasoning tokens.
- Ollama unloads the model after `keep_alive: 10m` of idle time. The MLX server is managed by the
  agent and stops with it.

If Activity Monitor shows yellow or red memory pressure, or swap grows, switch to the smaller model:
set `local_llm.mlx.model: mlx-community/Qwen3-4B-4bit` (or `IA_LOCAL_MODEL=…`), or on Ollama use
`qwen3:4b` and/or `num_ctx: 4096`. Closing other browsers and Electron apps also helps.

---

## Rate limits and robots.txt

- Requests to the same registrable domain are spaced at least `default_min_interval_s` (8 s) apart.
  Some domains have a longer gap: `jobright.ai` 15 s, `myworkdayjobs.com` 20 s.
- **Source crawling always honours robots.txt.** Application pages honour it while
  `respect_robots_for_applications: true` (the default). Disallowed jobs become `blocked`.
- Jobright jobs are discovered **only through Jobright's public GitHub lists**. Each `jobright.ai`
  job page is opened once to find the employer's apply link, and no submit controls are clicked on it.
- The company watcher uses public, unauthenticated job-board JSON APIs. Its polling intervals are set
  under `sources.*.poll_interval_minutes`.
- Codex is capped at `codex.daily_call_limit` (20) billable calls per day, and cached results are
  free. Usage-limit errors are never retried: Codex is disabled until the reset time it reports, and
  the router falls back to asking you.

---

## Recovery behaviour

- **Crash or Ctrl-C**: on the next start, jobs left `in_progress` go back to `queued` (or `approved`
  if they were in the post-approval submit run). A lock file prevents two daemons from running.
- **Browser closed or crashed**: the browser is restarted and the job is re-queued without using up an
  attempt.
- **Network down**: the job is re-queued without penalty, and processing pauses briefly.
- **Transient failures and timeouts** (a workflow is limited to 20 minutes): exponential backoff
  (5 min, doubling, capped at 6 h) up to `max_attempts_per_job` (3), then `failed`. `retry <job_id>`
  starts it again.
- **Local model failures**: the next fallback model is tried. After `failure_threshold` consecutive
  failures a circuit breaker opens for `cooldown_s`, and a managed MLX server is restarted on the next
  trial call. While the local model is unavailable, the router skips it and asks you.
- **Waiting jobs** (`waiting_input`, `waiting_approval`, `waiting_human`) are parked while other jobs
  continue. Questions and approvals not yet delivered to Telegram are sent when the bot is reachable again.
- The database uses SQLite WAL, so CLI commands work while the daemon is running.

---

## Metrics and the daily summary

`services/summary.py` computes everything from the database:

- jobs discovered, submitted, dry-run completed, failed, skipped, duplicates, posting closed,
  rejected/blocked; a live count of jobs waiting for input, approval or you;
- **completion rate** = (submitted + dry-run complete) / attempted. Runs that never reached a form
  (duplicate, skipped, blocked, closed, browser closed, network down) are not counted as attempts;
- **average and median minutes per application**, from `workflow_runs` that ended in submitted or
  dry-run;
- **local inference**: calls, tokens, total seconds and failures, summed over MLX and Ollama with a
  per-backend breakdown;
- **Codex**: billable calls compared with the daily limit, plus cache hits;
- **top failure reasons**, from `workflow_runs.detail` or `jobs.last_error`, with numbers and URLs
  normalized so that similar errors are grouped.

A day's outcome counts use the last status each job reached that day, so a job that failed and then
succeeded on retry counts once.

```bash
uv run main.py summary                 # today
uv run main.py summary --date 2026-11-20
uv run main.py stats --days 14
```

While `start` is running, the daily summary is sent to Telegram once per day, after 21:00.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `doctor` says Chromium is missing | `uv run playwright install chromium` |
| MLX server never becomes healthy | First start downloads ~5.5 GB; check `logs/mlx_server.log`. Prefetch with `uv run mlx_lm.generate --model mlx-community/Qwen3.5-9B-4bit --prompt hi --max-tokens 5`. Make sure port 8080 is free or change `local_llm.mlx.port`. |
| Port 8080 is used by something else | Set `local_llm.mlx.port` to another port. |
| Ollama backend: connection refused | `brew services start ollama`; check `OLLAMA_HOST`. |
| Ollama backend: model not found | `ollama pull qwen3.5:9b` (or whichever model is set) |
| The Mac gets slow or swaps | Switch to `mlx-community/Qwen3-4B-4bit`; keep `max_concurrent_workflows: 1`. |
| Codex "not logged in" / usage limit | `codex login`; check `codex login status`. Usage limits pause Codex until reset; Claude Code takes over if enabled, otherwise questions go to Telegram. |
| Claude Code usage limit / not signed in | Run `claude` once to sign in. Limits pause it until the reset time shown by the CLI (`uv run main.py status`). |
| No Telegram messages | Check `.env`, press Start in your bot chat, run `uv run main.py telegram-test`. |
| Bot ignores your commands | `TELEGRAM_AUTHORIZED_USER_ID` must be your numeric id from @userinfobot. |
| Job stuck in `waiting_human` | Finish the login, MFA or CAPTCHA in the open browser (or with `login <url>`), then `retry <job_id>`. |
| "login required" on Workday/iCIMS | `uv run main.py login <tenant url>` once, or add `WORKDAY_*` / `ICIMS_*` to `.env`. |
| Warning about `.env` permissions | `chmod 600 .env` |
| A field is filled wrongly | Fix it in `preferences.txt` or `data/answer_bank.json` (`answers list` / `answers delete`), then `retry`. |
| A config change does nothing | Check the key spelling; `uv run pytest tests/test_config_files.py` flags unknown keys in `config.yaml`. |

Logs: `logs/application_logs/` holds a per-application JSON record of every answer and where it came
from. `logs/screenshots/` holds a full-page screenshot of each completed form (taken before the dry-run stop or approval request). `uv run main.py history <job_id>`
shows the event log.

---

## Limitations

- **ATS selectors** are based on the known conventions of each platform, and websites change. Check
  every handler in dry-run on several real postings, and read the application logs and screenshots,
  before you switch to live mode.
- **CAPTCHAs, bot walls and MFA are never bypassed.** You finish them yourself in the headed browser.
- **Jobright** listings come only from its public GitHub lists. The jobright.ai site is not crawled
  for discovery.
- The **generic agent** for unknown sites is driven by the local model with a constrained action set.
  It is slower and less reliable than the dedicated handlers, and it hands off to you when unsure.
- `mlx_lm.server` has **no grammar-constrained decoding**. Replies are schema-validated and repaired
  once, and invalid output falls through to the next source (Codex, or you).
- Watcher support is limited to Greenhouse, Lever, Ashby and SmartRecruiters public boards.
- It runs on one machine for one person. The Mac must be awake for the agent to run (try
  `caffeinate -i uv run main.py start`).

## Tests

```bash
uv run pytest -q
```

The suite includes a local mock ATS server that records POSTs. This proves that dry-run never submits.
