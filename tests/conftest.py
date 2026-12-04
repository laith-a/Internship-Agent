from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("IA_DISABLE_KEYCHAIN", "1")
os.environ.setdefault("BROWSER_USE_SETUP_LOGGING", "false")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "false")

from core.config import Settings  # noqa: E402
from core.profile import Profile  # noqa: E402
from services.database import Database  # noqa: E402

FIXTURES = Path(__file__).parent / "mock_sites"


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    s = Settings(data_dir=str(tmp_path / "data"), logs_dir=str(tmp_path / "logs"), resumes_dir=str(tmp_path / "resumes"),
                 profile_path=str(tmp_path / "preferences.txt"))
    s.browser.profile_dir = str(tmp_path / "browser-profile")
    s.browser.headless = True
    s.browser.block_resource_types = []
    s.rate_limits.default_min_interval_s = 0
    s.rate_limits.per_domain_min_interval_s = {}
    s.rate_limits.respect_robots_for_applications = False
    s.telegram.enabled = False
    s.dry_run = True
    s.ensure_dirs()
    for name in ("swe.pdf", "pm.pdf"):
        (s.resumes_path / name).write_bytes(b"%PDF-1.4\n% test resume\n")
    return s


@pytest.fixture
def db(settings: Settings) -> Database:
    d = Database(settings.db_path)
    yield d
    d.close()


@pytest.fixture
def profile(settings: Settings) -> Profile:
    return Profile.model_validate(
        {
            "personal": {
                "first_name": "Alex",
                "last_name": "Rivera",
                "email": "alex.rivera@example.com",
                "phone": "555-201-3344",
                "location": {"city": "Austin", "state": "TX", "country": "United States", "postal_code": "78701"},
                "linkedin": "https://linkedin.com/in/alex-rivera-example",
                "github": "https://github.com/alexr-example",
            },
            "education": [{"school": "University of Texas at Austin", "degree": "Bachelor of Science",
                           "major": "Computer Science", "gpa": "3.8", "graduation_date": "2028-05"}],
            "work_authorization": {"authorized_to_work_us": True, "requires_sponsorship_now": False,
                                   "requires_sponsorship_future": False, "over_18": True},
            "preferences": {"willing_to_relocate": True, "earliest_start_date": "2027-05-20",
                            "previously_employed_by": ["Initech"]},
            "resumes": {"swe": str(settings.resumes_path / "swe.pdf"), "pm": str(settings.resumes_path / "pm.pdf")},
            "skills": ["Python", "TypeScript", "SQL"],
            "swe_summary": "CS student who builds backend services.",
            "pm_summary": "CS student who led a 4-person product team.",
            "background_facts": ["Built a course-scheduling web app used by 2,000 students."],
        }
    )


@pytest.fixture
def mock_server():
    from tests.mock_server import MockServer

    with MockServer() as srv:
        yield srv
