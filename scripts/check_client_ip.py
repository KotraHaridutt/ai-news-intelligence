"""
Checks on a deployed app that the per-visitor limits count one visitor as one visitor, and can't be
dodged with a made-up X-Forwarded-For header (feature 3, Section L #87).

  python scripts/check_client_ip.py https://<your-app>.onrender.com

It sends 9 small POSTs to /api/feedback with an empty body, over one connection (each is refused 422
before anything is looked up: no Gemini, GNews, Clef or LangSmith call), every second one with another
made-up "X-Forwarded-For", and reads the RateLimit-Remaining header the limits middleware adds:
  SAFE       every request took one from the same bucket: 9, 8, 7, ...
  SPOOFABLE  each made-up entry got a bucket of its own: CLIENT_IP_HOPS is too high
  SCATTERED  the plain requests landed in several buckets: the entry the app reads is a proxy that
             changes from request to request, not the visitor: CLIENT_IP_HOPS is too low. (Found on
             Render on 2026-12-24 with 1: 13 requests in 10 seconds passed a limit of 10.)
It uses 9 of the feedback bucket's requests for this minute; nothing else is counted.
SAFETY_RATE_LIMIT must be monitor or enforce (off sends no RateLimit headers), and REDIS_URL set.
Exit code 0 = safe, 1 = not safe or no headers, 2 = couldn't reach the app.
"""
import random
import sys
import time

import httpx

REQUESTS = 9


def verdict(limit: int, plain: list[int], spoofed: list[int]) -> str:
    """safe, spoofable or scattered, from the requests left after each one. They alternate: plain, spoofed, plain..."""
    order = [left for pair in zip(plain, spoofed) for left in pair] + plain[len(spoofed):]
    falling = lambda counts: all(b < a for a, b in zip(counts, counts[1:]))
    if falling(order):
        return "safe"
    if falling(plain) and all(left == limit - 1 for left in spoofed):
        return "spoofable"
    return "scattered"


def remaining(client: httpx.Client, url: str, headers: dict | None = None) -> tuple[int | None, int | None, int | None]:
    r = client.post(url, json={}, headers=headers or {})
    get = lambda name: int(r.headers[name]) if name in r.headers else None
    return get("ratelimit-remaining"), get("ratelimit-limit"), get("ratelimit-reset")


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    base = sys.argv[1].rstrip("/")
    url = f"{base}/api/feedback"
    plain, spoofed = [], []
    try:
        with httpx.Client(timeout=30) as client:
            client.get(base)                                    # wakes a sleeping app; not counted
            wait = 60 - time.time() % 60
            if wait < 20:                                       # all 9 in one minute's window
                time.sleep(wait + 1)
            for i in range(REQUESTS):
                # TEST-NET-2: never a real visitor
                fake = {"X-Forwarded-For": f"198.51.100.{random.randint(1, 254)}"} if i % 2 else None
                left, limit, _ = remaining(client, url, fake)
                if left is None:
                    print("No RateLimit headers: SAFETY_RATE_LIMIT is off, or Redis isn't set up on this deploy.")
                    sys.exit(1)
                (spoofed if fake else plain).append(left)
    except httpx.HTTPError as e:
        print(f"Couldn't reach {url}: {type(e).__name__}: {e}")
        sys.exit(2)

    print(f"limit {limit}/minute; left after each request: plain {plain}, with a made-up X-Forwarded-For {spoofed}")
    result = verdict(limit, plain, spoofed)
    if result == "safe":
        print("SAFE: every request counted for the same visitor; the made-up X-Forwarded-For entries were ignored.")
        sys.exit(0)
    if result == "spoofable":
        print("SPOOFABLE: each made-up entry got its own bucket. The entry the app reads isn't one the proxies wrote.\n"
              "Lower CLIENT_IP_HOPS on Render by 1 (1 = the last X-Forwarded-For entry) and run this again.")
    else:
        print("SCATTERED: one visitor was counted as several, so the limits hardly limit. The entry the app reads is a\n"
              "proxy's address. Raise CLIENT_IP_HOPS on Render by 1 (2 = the entry before the last) and run this again.")
    sys.exit(1)


if __name__ == "__main__":
    main()
