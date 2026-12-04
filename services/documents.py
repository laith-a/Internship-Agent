"""Cover letter PDF rendering with a short-lived headless Chromium (page.pdf needs headless)."""

from __future__ import annotations

import html
import re
from pathlib import Path

from playwright.async_api import async_playwright

from core.config import Settings
from core.profile import Profile
from services.database import Job

TEMPLATE = """<!DOCTYPE html><html><head><meta charset="utf-8"><style>
body {{ font-family: Georgia, 'Times New Roman', serif; font-size: 11.5pt; line-height: 1.45; margin: 0; }}
.h {{ margin-bottom: 18pt; }} .h b {{ font-size: 14pt; }} p {{ margin: 0 0 10pt 0; }}
</style></head><body><div class="h"><b>{name}</b><br>{contact}</div>{body}</body></html>"""


def _slug(s: str | None) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", s or "company").strip("_")[:40]


async def write_cover_letter_pdf(text: str, profile: Profile, job: Job, settings: Settings) -> Path:
    """Contact details are added locally here; Codex never sees them."""
    p = profile.personal
    contact = " · ".join(html.escape(x) for x in (p.email, p.phone, p.linkedin) if x)
    body = "".join(f"<p>{html.escape(par.strip())}</p>" for par in text.split("\n\n") if par.strip())
    doc = TEMPLATE.format(name=html.escape(p.full_name or ""), contact=contact, body=body)
    out = settings.artifacts_path / f"cover_letter_{job.id}_{_slug(job.company)}.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True)
        try:
            page = await browser.new_page()
            await page.set_content(doc)
            await page.pdf(path=str(out), format="Letter", margin={"top": "0.9in", "bottom": "0.9in", "left": "1in", "right": "1in"})
        finally:
            await browser.close()
    out.chmod(0o600)
    return out
