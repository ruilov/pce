import contextlib
from datetime import date, datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import download
from bea_release_schedule import AUDIT_CRON, choose_target, make_schedule, parse_calendar
from verify_deploy import verify


class RefreshTests(unittest.TestCase):
    def test_calendar_handles_combined_months_and_daylight_saving(self):
        events = parse_calendar("""BEGIN:VEVENT
SUMMARY:Personal Income and Outlays\\, October and November 2025
DTSTART;VALUE=DATE-TIME:20260122T150000Z
END:VEVENT
BEGIN:VEVENT
SUMMARY:Personal Income and Outlays\\, January 2026
DTSTART:20260220T133000Z
END:VEVENT
BEGIN:VEVENT
SUMMARY:Personal Income and Outlays\\, February 2026
DTSTART:20260409T123000Z
END:VEVENT""")
        self.assertEqual(set(events), {"2025-11", "2026-01", "2026-02"})
        triggers = make_schedule(events, date(2026, 1, 1))
        self.assertEqual(triggers["15 15 22 1 *"][0]["month"], "2025-11")
        self.assertIn("45 12 10 4 *", triggers)

        now = datetime(2026, 4, 9, 13, tzinfo=timezone.utc)
        self.assertEqual(choose_target("45 12 9 4 *", events, triggers, now), "2026-02")
        self.assertEqual(choose_target(AUDIT_CRON, events, triggers, now), "2026-02")
        self.assertEqual(choose_target("45 12 9 4 *", events, triggers, now.replace(year=2027)), "")

    def test_downloader_honors_retry_after_without_logging_credentials(self):
        secret = "test-credential-never-log"
        throttle = Mock(status_code=429, headers={"Retry-After": "120"}, url=f"https://example.org/?UserID={secret}")
        denied = Mock(status_code=403, reason=secret, url=throttle.url)
        network_error = download.requests.ConnectionError(f"Request failed for {throttle.url}")
        captured = io.StringIO()
        with patch.object(download.requests, "get", side_effect=[throttle, network_error, denied]), \
             patch.object(download.time, "sleep") as sleep, contextlib.redirect_stdout(captured):
            with self.assertRaisesRegex(RuntimeError, "HTTP 403") as exc:
                download.request_json_with_backoff({"UserID": secret}, "test table")
        sleep.assert_any_call(120)
        self.assertNotIn(secret, captured.getvalue() + str(exc.exception))
        self.assertIsNone(exc.exception.__cause__)

    def test_api_error_payload_is_not_printed(self):
        payload = {"BEAAPI": {"Results": {"Error": {"APIErrorCode": 4, "APIErrorDescription": "do not log"}}}}
        with patch.object(download, "request_json_with_backoff", return_value=payload):
            with self.assertRaisesRegex(RuntimeError, r"^U20404: BEA API error 4$"):
                download.fetch_table("U20404", "test-credential")

    def test_deploy_verification_accepts_same_data_from_a_later_commit(self):
        body = b"SeriesCode,TimePeriod,DataValue\nDPCERG,2026M10,100\n"
        assets = {"data/test/price.csv": hashlib.sha256(body).hexdigest()}
        expected = {"latestMonth": "2026-10", "dataDigest": "test", "assets": assets, "sourceCommit": "first"}
        live = {**expected, "sourceCommit": "later"}
        with patch("verify_deploy.fetch", side_effect=[json.dumps(live).encode(), body]) as fetch, \
             contextlib.redirect_stdout(io.StringIO()):
            verify("https://pce.example", expected, wait_seconds=0)
        fetch.assert_called_with("https://pce.example/data/test/price.csv")


if __name__ == "__main__":
    unittest.main()
