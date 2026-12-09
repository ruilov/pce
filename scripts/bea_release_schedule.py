#!/usr/bin/env python3
"""Generate exact release-date schedules or select a due release on a CI run."""

import argparse
import calendar
from datetime import date, datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
FEED = "https://www.bea.gov/news/schedule/ics/online-calendar-subscription.ics"
DATES = ROOT / "scripts/bea_release_dates.json"
WORKFLOW = ROOT / ".github/workflows/refresh-bea.yml"
AUDIT_CRON = "23 15 * * 1"
FIRST_DELAY = timedelta(minutes=15)
MONTH_NAMES = "|".join(calendar.month_name[1:])
PERIOD = re.compile(r"\d{4}-(?:0[1-9]|1[0-2])")


def parse_calendar(ical):
    unfolded = re.sub(r"\r?\n[ \t]", "", ical)
    events = {}
    for event in re.findall(r"BEGIN:VEVENT\r?\n(.*?)\r?\nEND:VEVENT", unfolded, re.S):
        fields = {key.split(";", 1)[0]: value for key, value in
                  (line.split(":", 1) for line in event.splitlines() if ":" in line)}
        title = fields.get("SUMMARY", "").replace(r"\,", ",")
        if not re.match(r"^Personal Income and Outlays\s*[,;]", title) or fields.get("STATUS") == "CANCELLED":
            continue
        if not fields.get("DTSTART", "").endswith("Z"):
            raise ValueError(f"BEA release is missing a UTC start time: {title}")
        start = datetime.strptime(fields["DTSTART"], "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
        # The final month/year handles a combined event such as October and November 2025.
        periods = re.findall(rf"\b({MONTH_NAMES})\s+(\d{{4}})\b", title)
        if not periods:
            raise ValueError(f"Cannot determine the BEA reporting month: {title}")
        month, year = periods[-1]
        period = f"{year}-{list(calendar.month_name).index(month):02d}"
        events[period] = max(start, events.get(period, start))
    if not events:
        raise ValueError("BEA calendar has no Personal Income and Outlays releases")
    return events


def load_calendar(path=None):
    if path:
        return parse_calendar(path.read_text(encoding="utf-8"))
    with urlopen(FEED, timeout=30) as response:
        return parse_calendar(response.read().decode("utf-8"))


def make_schedule(events, start_date):
    triggers = {}
    for period, start in sorted(events.items(), key=lambda item: item[1]):
        for scheduled in (start + FIRST_DELAY, start + FIRST_DELAY + timedelta(days=1)):
            if scheduled.date() < start_date:
                continue
            cron = f"{scheduled.minute} {scheduled.hour} {scheduled.day} {scheduled.month} *"
            triggers.setdefault(cron, []).append({"at": scheduled.isoformat(), "month": period})
    return triggers


def choose_target(trigger, events, triggers, now, override=""):
    if override:
        if trigger != "manual" or not PERIOD.fullmatch(override):
            raise ValueError("Manual month must have YYYY-MM format")
        return override
    if trigger not in {AUDIT_CRON, "manual"}:
        times = [datetime.fromisoformat(entry["at"]) for entry in triggers.get(trigger, [])]
        if not any(t <= now <= t + timedelta(hours=48) for t in times):
            return ""
    due = [(month, at + FIRST_DELAY) for month, at in events.items() if at + FIRST_DELAY <= now]
    if trigger != "manual":
        due = [(month, at) for month, at in due if now - at <= timedelta(days=8)]
    return max((month for month, _ in due), default="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calendar", type=Path, help="Use a saved official calendar for local verification")
    command = parser.add_subparsers(dest="command", required=True)
    generate = command.add_parser("generate")
    generate.add_argument("--from-date", type=date.fromisoformat, default=datetime.now(timezone.utc).date())
    select = command.add_parser("select")
    select.add_argument("--trigger", required=True)
    select.add_argument("--month", default="")
    args = parser.parse_args()
    if args.command == "generate":
        schedule = make_schedule(load_calendar(args.calendar), args.from_date)
        if not schedule:
            raise ValueError("No future BEA triggers to generate")
        workflow = WORKFLOW.read_text()
        replacement = "    # BEGIN BEA RELEASE DATES\n" + "".join(f"    - cron: '{cron}'\n" for cron in schedule)
        updated, count = re.subn(r"    # BEGIN BEA RELEASE DATES\n.*?(?=    # END BEA RELEASE DATES)",
                                 replacement, workflow, flags=re.S)
        if count != 1:
            raise ValueError("Expected one generated schedule block")
        WORKFLOW.write_text(updated)
        DATES.write_text(json.dumps(schedule, indent=2) + "\n")
        print(f"Generated {len(schedule)} BEA triggers")
        return

    now = datetime.now(timezone.utc)
    triggers = json.loads(DATES.read_text())
    events = {} if args.month else load_calendar(args.calendar)
    target = choose_target(args.trigger, events, triggers, now, args.month)
    future = {cron: entries for cron, entries in make_schedule(events, now.date()).items()}
    planned = {cron: [entry for entry in entries if datetime.fromisoformat(entry['at']).date() >= now.date()]
               for cron, entries in triggers.items()}
    audit = args.trigger == AUDIT_CRON and (future != {cron: entries for cron, entries in planned.items() if entries}
                                           or not future)
    if audit:
        print("::warning::BEA release dates changed or the calendar expired. Regenerate the release schedule.")
    print(f"Target reporting month: {target or 'none due'}")
    if output := os.environ.get("GITHUB_OUTPUT"):
        with Path(output).open("a") as f:
            f.write(f"month={target}\naudit_failed={str(audit).lower()}\n")


if __name__ == "__main__":
    main()
