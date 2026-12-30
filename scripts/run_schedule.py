"""
Starts the scheduled work on the deployed app (feature 6, Section D): wakes it, works out which jobs are
due, and asks for one unit of work after another until each job answers "finished". The app does the work
(services/scheduler_service.py); this script only asks and waits. Standard library only, so the GitHub
runner installs nothing.

  python scripts/run_schedule.py            what .github/workflows/scheduler.yml runs
  python scripts/run_schedule.py --dry-run  wakes the app, checks the token, prints the jobs, asks for none

Settings are environment variables, never arguments (a command line can end up in a log):
  SCHEDULER_TOKEN  the same value as on Render, 32 characters or more
  APP_URL          https://<your-app>.onrender.com
  DRY_RUN          true = the same as --dry-run
  STARTED_BY       backup = GitHub's own schedule. Without the two settings above, that run ends quietly,
                   so an app that never switched the scheduler on gets no daily failure email.

The repository is public, so its logs are too. This script prints job names, counts and status numbers it
knows, and nothing else the app sent: no error text, no unknown field, no address.

Running it twice is safe: the app marks each topic and message as done for the slot.
Exit code 0 = done, or stopped to protect a free limit. 1 = something needs a look (GitHub emails you).
"""
import http.client
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

MAX_REQUESTS = 40               # units asked for in one job; "waiting" answers don't count
DIGEST_REQUESTS = 100           # one message each, and the app sends 90 a day at most
MAX_SECONDS = 25 * 60           # the whole run, waking the app included
WAKE_SECONDS = 180              # Render's free plan needs about a minute to start a sleeping app
WAKE_TIMEOUT = 60
REQUEST_TIMEOUT = 180           # one unit: the app's own lock on a topic lasts as long
RETRY_WAITS = (10, 30, 60)      # after a network error or one of RETRY_STATUSES
RETRY_STATUSES = (502, 503, 504)
DEFAULT_WAIT, MIN_WAIT, MAX_WAIT = 30, 5, 180       # for "waiting", whatever number the app sends
MIN_TOKEN = 32                  # the app answers 404 for a shorter one
MAX_ANSWER = 64 * 1024

STATUSES = ("worked", "failed", "waiting", "finished", "stopped")
REASONS = ("gemini", "gnews", "neurons", "daily_limit")

STATUS_PATH = "/api/internal/scheduler/status"
NEXT_PATH = "/api/internal/scheduler/next"


# --- What is due ---

def slot_of(moment: datetime) -> str:
    """The same rule as schedule_store.slot_of, which can't be imported here (it needs the app's packages).
    test_feature6_d.py compares the two for every hour of two weeks."""
    moment = moment.astimezone(timezone.utc)
    return f"{moment:%Y-%m-%d}-{'pm' if moment.weekday() == 6 and moment.hour >= 13 else 'am'}"


def jobs_for(slot: str) -> list[str]:
    """The timetable (feature-6-plan.md §3). It depends on the slot, not on the hour, so a backup run that
    GitHub starts hours late still asks for that slot's jobs."""
    if slot.endswith("pm"):
        return ["catch_up", "recap", "digest"]              # Sunday evening
    if datetime.strptime(slot[:10], "%Y-%m-%d").weekday() == 0:
        return ["recap", "daily", "digest"]                 # Monday: first Sunday's recaps that failed
    return ["daily", "digest"]


# --- Failures ---

class RunError(Exception):
    """Ends the whole run: asking again, or for another job, would get the same answer. The message is
    printed in a public log, so it's always one of ours."""


class JobError(Exception):
    """This job can't go on. The next one is still tried."""


class OutOfTime(Exception):
    pass


FATAL = {
    401: "401: the app refused the token. SCHEDULER_TOKEN must be the same on GitHub and on Render.",
    404: "404: the scheduler is off, or this isn't the app. Check that SCHEDULER_TOKEN is set on Render "
         "(32 characters or more), and that APP_URL is the app's address.",
}


# --- Requests ---

class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """urllib would follow a redirect and send the token along, to whatever address it names."""
    def redirect_request(self, *args, **kwargs):
        return None


# No proxies either: the token goes to the app and nowhere else
_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect)


def http_request(url: str, token: str, body: dict | None, timeout: float) -> tuple[int | None, dict | None]:
    """(status, JSON object). A status of None is a network error; an object of None is an answer that isn't
    the app's JSON, such as the page Render shows while an app starts. Never raises for either."""
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json", "User-Agent": "news-scheduler/1.0"}
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    try:
        with _opener.open(urllib.request.Request(url, data=data, headers=headers), timeout=timeout) as answer:
            status, raw = answer.status, answer.read(MAX_ANSWER)
    except urllib.error.HTTPError as e:
        e.close()                               # its text isn't read, so it can't be printed
        return e.code, None
    except (OSError, http.client.HTTPException):        # DNS, refused, TLS, timeout, cut off halfway
        return None, None
    try:
        parsed = json.loads(raw)
    except ValueError:
        return status, None
    return status, parsed if isinstance(parsed, dict) else None


def named(status: int | None) -> str:
    return "no answer" if status is None else str(status)


# --- The run ---

class Run:
    """One run. The clock, the pauses and the request function can be replaced, so tests don't wait."""

    def __init__(self, base: str, token: str, slot: str, *, request=http_request, clock=time.monotonic,
                 sleep=time.sleep, say=print):
        self.base, self.token, self.slot = base, token, slot
        self.request, self.clock, self.sleep, self.say = request, clock, sleep, say
        self.deadline = clock() + MAX_SECONDS
        self.requests = self.total = 0          # in this job, in this run
        self.problems: list[str] = []

    def left(self) -> float:
        return self.deadline - self.clock()

    def pause(self, seconds: float):
        if seconds >= self.left():
            raise OutOfTime
        self.sleep(seconds)

    def ask(self, path: str, body: dict | None, timeout: float) -> tuple[int | None, dict | None]:
        left = self.left()
        if left < 1:
            raise OutOfTime
        status, answer = self.request(self.base + path, self.token, body, min(timeout, left))
        if status in FATAL:
            raise RunError(FATAL[status])
        if status is not None and 300 <= status < 400:
            raise RunError(f"{status}: APP_URL redirects. Use the final https:// address; the token isn't sent on.")
        return status, answer

    def wake(self):
        """Until the status route answers. It needs the token, so a wrong one shows here, before any work."""
        until = self.clock() + WAKE_SECONDS
        while True:
            status, answer = self.ask(STATUS_PATH, None, min(WAKE_TIMEOUT, max(1, until - self.clock())))
            if status == 200 and answer is not None:
                return
            if self.clock() + MIN_WAIT >= until:
                raise RunError(f"The app wasn't ready within {WAKE_SECONDS // 60} minutes "
                               f"(last answer: {named(status)}).")
            self.pause(MIN_WAIT)

    def unit(self, job: str) -> dict:
        """One answer from the app, retried after the failures that pass by themselves. A retry can't do a unit
        twice: the app locks the topic it works on and marks it done."""
        for wait in (*RETRY_WAITS, None):
            if self.requests >= (DIGEST_REQUESTS if job == "digest" else MAX_REQUESTS):
                raise OutOfTime
            self.requests += 1
            self.total += 1
            status, answer = self.ask(NEXT_PATH, {"job": job, "slot": self.slot}, REQUEST_TIMEOUT)
            if status == 200 and answer is not None:
                if answer.get("status") not in STATUSES:
                    raise JobError("an answer this script doesn't know")
                return answer
            # A 200 that isn't JSON comes from Render, not from the app: it's restarting
            if status not in (None, 200, *RETRY_STATUSES):
                raise JobError(f"status {status}")
            if wait is None:
                raise JobError(f"{named(status) if status != 200 else 'not the app'}, after {len(RETRY_WAITS)} retries")
            self.say(f"  {named(status)}: trying again in {wait} s")
            self.pause(wait)

    def job(self, job: str):
        """Asks until the job is finished, or a free limit stopped it."""
        worked = failed = self.requests = 0
        try:
            while True:
                answer = self.unit(job)
                state = answer["status"]
                if state == "waiting":
                    self.requests -= 1
                    self.total -= 1
                    self.pause(wait_of(answer))
                elif state == "worked":
                    worked += 1
                elif state == "failed":
                    failed += 1
                elif state == "stopped":
                    reason = answer.get("reason")
                    self.say(f"{job}: stopped to protect a free limit ({reason if reason in REASONS else 'other'})")
                    return
                else:
                    return
        except JobError as e:
            self.problems.append(f"{job}: {e}")
        finally:
            self.say(f"{job}: {worked} worked, {failed} failed")
            # One bad site or a busy minute happens on a normal day and the app tries again. Nothing but
            # failures means the job itself is broken (a key, the mail service).
            if failed and not worked:
                self.problems.append(f"{job}: all {failed} tries failed")

    def go(self, dry_run: bool = False) -> int:
        jobs = jobs_for(self.slot)
        self.say(f"Slot {self.slot}. Jobs: {', '.join(jobs)}")
        try:
            self.wake()
            self.say("The app is awake and accepts the token.")
            if dry_run:
                self.say("Dry run: no job was asked for.")
                return 0
            # Every job is asked for, also after one was stopped: a recap needs no news search, for example. The
            # app knows each job's limits and answers "stopped" at once
            for job in jobs:
                self.job(job)
        except OutOfTime:
            self.problems.append(f"Ended with work left, after {self.total} requests and "
                                 f"{(MAX_SECONDS - max(0, self.left())) / 60:.0f} minutes. The next run in this slot continues.")
        except RunError as e:
            self.problems.append(str(e))
        for problem in self.problems:
            complain(problem, self.say)
        return 1 if self.problems else 0


def wait_of(answer: dict) -> float:
    wait = answer.get("wait")
    if isinstance(wait, bool) or not isinstance(wait, (int, float)) or wait != wait:      # NaN is valid in json
        wait = DEFAULT_WAIT
    return min(MAX_WAIT, max(MIN_WAIT, wait))


# --- Start ---

def complain(text: str, say=print):
    """On GitHub, '::error::' puts the line on the run's own page."""
    say(("::error::" if os.environ.get("GITHUB_ACTIONS") == "true" else "FAILED: ") + text)


def settings(environ) -> tuple[str, str]:
    """(address, token), checked here: http.client puts a bad header's value in its error text."""
    token = (environ.get("SCHEDULER_TOKEN") or "").strip()
    base = (environ.get("APP_URL") or "").strip().rstrip("/")
    missing = [name for name, value in (("SCHEDULER_TOKEN", token), ("APP_URL", base)) if not value]
    if missing:
        raise RunError(f"Not set: {' and '.join(missing)}. Add them under Settings, Secrets and variables, Actions.")
    if len(token) < MIN_TOKEN or not all("!" <= c <= "~" for c in token):
        raise RunError(f"SCHEDULER_TOKEN must be {MIN_TOKEN} or more plain characters without spaces.")
    local = base.startswith(("http://127.0.0.1:", "http://localhost:"))
    if not (base.startswith("https://") or local) or not all("!" <= c <= "~" for c in base):
        raise RunError("APP_URL must be the app's address and start with https://")
    return base, token


def main() -> int:
    dry_run = "--dry-run" in sys.argv[1:] or (os.environ.get("DRY_RUN") or "").strip().lower() == "true"
    if set(sys.argv[1:]) - {"--dry-run"}:
        print(__doc__)
        return 1
    off = not any((os.environ.get(name) or "").strip() for name in ("SCHEDULER_TOKEN", "APP_URL"))
    if off and os.environ.get("STARTED_BY") == "backup":
        print("The scheduler isn't set up in this repository, so there is nothing to do.")
        return 0
    try:
        base, token = settings(os.environ)
        return Run(base, token, slot_of(datetime.now(timezone.utc))).go(dry_run)
    except RunError as e:
        complain(str(e))
    except Exception as e:                      # never a traceback: its text could hold an address or an answer
        complain(f"The script itself failed ({type(e).__name__}).")
    return 1


if __name__ == "__main__":
    sys.exit(main())
