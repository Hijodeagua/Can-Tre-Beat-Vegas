"""What a run is, decided when it starts.

GitHub starts scheduled workflows late, by hours and by a different
amount each day (measured on this repo in December 2026: 5 to 13.5 hours
behind the cron time). So nothing here trusts which cron fired. A run
looks at the Eastern clock and at the slate's tip times when it starts,
and that decides:

* **its label** for a slate. `eve` (night before): the run started on an
  earlier Eastern date than the games. `pm` (afternoon): it started at
  or after noon Eastern on game day, or within four hours of the slate's
  first tip (an early-tip day's last run is an afternoon run whatever
  the clock says). `am` (morning): anything else on game day.
* **whether it also makes tomorrow's night-before picks**: a run that
  starts at or after 6 PM Eastern does.
* **how late it was**: the cron that fired it is handed in by the
  workflow, and the scheduled time is the latest moment at or before the
  start that matches that cron.
* **whether it sends the email** (`email_decision`).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd

ET = ZoneInfo("America/New_York")
EVE, AM, PM = "eve", "am", "pm"
LABEL = {EVE: "night before", AM: "morning", PM: "afternoon", "backfill": "backdated"}
NOON_HOUR = 12
NEAR_TIP = pd.Timedelta(hours=4)
EVE_FROM_HOUR = 18


@dataclass(frozen=True)
class Start:
    """When a run started, and what set it off."""
    utc: datetime
    event: str = ""                  # schedule, workflow_dispatch, push, or "" for a run by hand
    cron: str = ""                   # the cron expression that fired, for a scheduled run

    @property
    def et(self) -> pd.Timestamp:
        """Naive US Eastern, the clock every tip time in the pipeline is on."""
        return pd.Timestamp(self.utc.astimezone(ET).replace(tzinfo=None))

    @property
    def run_id(self) -> str:
        return self.utc.strftime("%Y%m%dT%H%M%SZ")

    @property
    def scheduled(self) -> datetime | None:
        return scheduled_for(self.cron, self.utc)

    @property
    def delay_minutes(self) -> float | None:
        s = self.scheduled
        return None if s is None else round((self.utc - s).total_seconds() / 60.0, 1)


def now(event: str = "", cron: str = "") -> Start:
    return Start(datetime.now(timezone.utc), event or "", cron or "")


def scheduled_for(cron: str, start_utc: datetime) -> datetime | None:
    """The latest moment at or before `start_utc` that matches a daily
    cron ("minute hour * * *", UTC). None for anything else: a run that
    was not scheduled has no scheduled time."""
    parts = (cron or "").split()
    if len(parts) != 5 or not (parts[0].isdigit() and parts[1].isdigit()):
        return None
    at = start_utc.replace(hour=int(parts[1]), minute=int(parts[0]), second=0, microsecond=0)
    return at if at <= start_utc else at - timedelta(days=1)


def label(start_et: pd.Timestamp, slate_date: str, first_tip: pd.Timestamp | None = None) -> str:
    """`eve`, `am` or `pm` for a run that started at `start_et` (naive
    Eastern) and is predicting the games of `slate_date`."""
    if start_et.normalize() < pd.Timestamp(slate_date):
        return EVE
    if start_et.hour >= NOON_HOUR:
        return PM
    if first_tip is not None and first_tip - start_et <= NEAR_TIP:
        return PM
    return AM


def makes_eve_picks(start_et: pd.Timestamp) -> bool:
    return start_et.hour >= EVE_FROM_HOUR


def tomorrow(day: str) -> str:
    return (pd.Timestamp(day) + pd.Timedelta(days=1)).date().isoformat()


def email_decision(run_label: str, start_et: pd.Timestamp, first_tip: pd.Timestamp | None, games: int,
                   already_sent: bool, held: bool) -> dict:
    """Whether this run sends the day's email, and which render goes out.

    * The first afternoon run that starts before the slate's first tip
      sends its own render.
    * If no afternoon run made it before the first tip, the first run
      after it sends the render the last run BEFORE the tip left on disk
      (`held`): late, but it is what stood when the games began.
    * One email a day: once the day's email is in the send ledger no
      later run sends again, whatever has changed since.

    Returns {"send", "source" ("this run" or "held"), "store", "reason"}.
    `store` says whether this run's render should replace the held one."""
    before_tip = first_tip is None or start_et < first_tip
    if games == 0:
        return {"send": False, "source": None, "store": False, "reason": "no games today"}
    if already_sent:
        return {"send": False, "source": None, "store": False, "reason": "already sent today"}
    if before_tip and run_label == PM:
        return {"send": True, "source": "this run", "store": True,
                "reason": "first afternoon run before the first tip"}
    if before_tip:
        return {"send": False, "source": None, "store": True,
                "reason": f"{LABEL.get(run_label, run_label)} run: held for an afternoon run"}
    if held:
        return {"send": True, "source": "held", "store": False,
                "reason": "no afternoon run made it before the first tip: sending the last render made before it"}
    return {"send": True, "source": "this run", "store": True,
            "reason": "no run made it before the first tip: sending now"}
