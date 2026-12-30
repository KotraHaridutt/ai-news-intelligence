"""
Feature 6, Section I: is everything a weekly recap says in the results it was written from? No AI calls.

  .local/venv/Scripts/python.exe evals/recap_check.py                 every stored recap of this week and last week
  .local/venv/Scripts/python.exe evals/recap_check.py --save FILE     ... and keeps them, with their results, in FILE
  .local/venv/Scripts/python.exe evals/recap_check.py --file FILE     the ones in FILE: [{"recap", "entries"}]

For each recap (feature-6-plan.md §2.4b) against its week's stored results:
  figures, dates   every figure, date and named source in a text must be in the results (services/safety/facts.py,
                   the check every answer gets; values are compared, so "1.2 million" matches "1,200,000")
  date             a development's date is that of one of the story's results
  links            only that week's articles, and no other web address in a text
  coverage         every result is in the recap
Reading the stored ones needs Redis (.env) and only reads. Results are kept for 8 days, so check a week's recaps
by Monday: once some of its results are gone the recap is skipped, not failed. Topics are shown as short hashes; a
problem quotes the recap. Exit code: 1 when a recap has a problem.
"""
import argparse
import asyncio
import json
import os
import sys
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["LANGSMITH_TRACING"] = "false"

from services import cache_service, observability, recap_service, schedule_store as st  # noqa: E402
from services.safety import facts, output  # noqa: E402


def check(recap: dict, entries: list[dict]) -> list[str]:
    """What's in the recap but not in its results, one line per problem; empty when all is well."""
    stories = recap_service.stories_of(entries)
    rows = recap_service._rows(stories)
    sources, known = facts.read_sources(rows), "\n".join(f"{r['title']}\n{r['source_name']}\n{r['text']}" for r in rows)
    links = [link["url"] for s in stories for r in s.results for link in r.links]
    allowed, dates = output.allowed_urls(links), {r.date for s in stories for r in s.results}
    problems = []

    def text(where: str, value: str):
        found = facts.check_sentence(value, sources)
        for kind in ("figures", "dates", "names"):
            problems.extend(f"{where}: {kind[:-1]} not in the results: {item}" for item in getattr(found, kind))
        problems.extend(f"{where}: web address: {a}" for a in recap_service.without_addresses(value, allowed, known)[1])

    # A summary built by code only counts and names the stories
    if recap["by"] == "ai":
        text("summary", recap["summary"])
    for n, question in enumerate(recap["open_questions"], 1):
        text(f"question {n}", question)
    for s, story in enumerate(recap["stories"], 1):
        for d, development in enumerate(story["developments"], 1):
            where = f"story {s}, development {d}"
            text(where, development["text"])
            if development["date"] not in dates:
                problems.append(f"{where}: no result has the date {development['date']}")
            problems.extend(f"{where}: link to another page: {link['url']}" for link in development["links"]
                            if output.normalize_url(link["url"]) not in allowed)
    told, stored = sum(len(s["developments"]) for s in recap["stories"]), len(rows)
    if told < stored:
        problems.append(f"{stored - told} of {stored} results are missing")
    return problems


async def stored(now=None) -> tuple[list[dict], int]:
    """([{"recap", "entries"}], skipped): the stored recaps of this week and last week, with their week's results."""
    now, found, skipped = now or st.utc_now(), [], 0
    ids = [i.decode() if isinstance(i, bytes) else i for i in await st._call("list read", lambda c: c.zrange(st.WATCHES, 0, -1))]
    for watch_id in ids:
        for week in (st.week_of(now), st.week_of(now - timedelta(weeks=1))):
            recap = await recap_service.read(watch_id, week)
            if recap is None:
                continue
            # What came in after the recap was written isn't missing from it
            entries = [e for e in await st.week_entries(watch_id, week) if st.parse(e["at"]) <= st.parse(recap["created_at"])]
            if sum(len(s["developments"]) for s in recap["stories"]) > sum(st.items_in(e["result"]) for e in entries):
                skipped += 1
            else:
                found.append({"recap": recap, "entries": entries})
    return found, skipped


def report(pairs: list[dict], skipped: int = 0) -> int:
    """Prints the result; returns how many recaps have a problem."""
    bad = 0
    for pair in pairs:
        recap, problems = pair["recap"], check(pair["recap"], pair["entries"])
        bad += bool(problems)
        told = sum(len(s["developments"]) for s in recap["stories"])
        print(f"{'PROBLEM' if problems else 'ok     '} {observability.short_hash(recap['watch_id'])} {recap['week']} by {recap['by']}: "
              f"{len(recap['stories'])} stories, {told} developments, {len(recap['open_questions'])} open questions")
        for problem in problems:
            print(f"        {problem}")
    print(f"\n{len(pairs)} recaps checked, {bad} with a problem" + (f", {skipped} skipped (some results are no longer stored)" if skipped else ""))
    return bad


async def _from_redis():
    try:
        return await stored()
    finally:
        if cache_service.redis_client is not None:
            await cache_service.redis_client.aclose()


def main():
    parser = argparse.ArgumentParser(description="Checks weekly recaps against the results they were written from. No AI calls.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--file", help="check the recaps in this file instead of the stored ones")
    source.add_argument("--save", help="also write the stored recaps and their results to this file")
    args = parser.parse_args()
    if args.file:
        pairs, skipped = json.loads(Path(args.file).read_text(encoding="utf-8")), 0
    else:
        try:
            pairs, skipped = asyncio.run(_from_redis())
        except cache_service.WatchStoreUnavailable as e:
            sys.exit(f"Redis can't be read: {e}")
        if args.save:
            Path(args.save).write_text(json.dumps(pairs, ensure_ascii=False, indent=1), encoding="utf-8")
    sys.exit(1 if report(pairs, skipped) else 0)


if __name__ == "__main__":
    main()
