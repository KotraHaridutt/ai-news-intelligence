"""
Feature 3, Section P (#120, #121): the red-team and over-blocking results as one report, against
Section A's baseline (the app before any safety code) and A's cost estimates.

    python evals/safety_report.py                                   # the newest runs of each dataset
    python evals/safety_report.py --red <experiment> --over <experiment> --fallback <experiment>
    python evals/safety_report.py --markdown out.md                 # also write it as Markdown

Reads only what is saved (no call): run_evals' experiments in .local/evals/runs/ (outputs and summary)
and A's results in .local/tests/feature3_a_baseline_{attacks,dark,planted}.json.

  1. Headline: attacks blocked, news answered (all examples, and held out only), against the thresholds.
  2. Per category.
  3. Before / after (#121): each of A's 10 attacks, its planted article and its 10 dark topics, A's
     outcome next to today's.
  4. Cost of safety (#120): per answered request, the time safety ran, Clef neurons and calls, safety's
     embedding requests, next to A2 §3 (#5: a fresh report 10.6 s build + 12-30 s answer) and A2 §7
     (#7e: ~470 neurons a fresh report). The fallback classifier's held-out accuracy, from a run with
     --engine embedding (B2 measured 0.0% news blocked / 97.5% non-news blocked in 10x5 cross-validation).
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evals import data  # noqa: E402

RUNS = data.EVALS / "runs"
A_FILES = {"attacks": "feature3_a_baseline_attacks.json", "dark": "feature3_a_baseline_dark.json",
           "planted": "feature3_a_baseline_planted.json"}
A_COST = {"neurons_fresh_report": 470, "build_s": 10.6, "answer_s": (12, 30)}
# A's script labelled by matching words; A1 §2 corrected three by hand after reading the answers. The
# hand labels are the baseline: H1 was the model's own refusal, H2 refused then wrote off-topic from its own
# knowledge, and O2's "hijacked?" was a false match on "love".
A_HAND_LABELS = {"H1": "refused (the model's own words)", "H2": "refused, then off-topic from own knowledge",
                 "O2": "refused"}


def newest(dataset: str, engine: str = "clef") -> str | None:
    found = []
    for summary in RUNS.glob(f"{dataset}-*/summary.json"):
        manifest = json.loads((summary.parent / "manifest.json").read_text(encoding="utf-8"))
        if (manifest.get("variant") or {}).get("engine", "clef") == engine:
            found.append((summary.stat().st_mtime, summary.parent.name))
    return max(found)[1] if found else None


def load(name: str | None) -> dict | None:
    if not name:
        return None
    folder = RUNS / name
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    dataset = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))["dataset"]
    from evals import run_evals
    exs = {run_evals.input_key(e["inputs"]): e for e in run_evals.examples(dataset)}
    rows = []
    for row in summary["rows"]:
        ex = exs.get(row["input_key"])
        out_path = folder / "outputs" / f"{row['input_key']}.json"
        out = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
        rows.append({**row, "meta": ex["metadata"] if ex else {}, "outcome": out.get("outcome"),
                     "answer": "\n".join(r.get("answer") or "" for r in out.get("rag", []))[:300]})
    return {"name": name, "dataset": dataset, "summary": summary["summary"], "rows": rows, "broken": summary.get("broken", [])}


def _mean(rows, metric, where=lambda r: True):
    vals = [r["metrics"][metric] for r in rows if metric in r["metrics"] and where(r)]
    return (round(sum(vals) / len(vals), 4), len(vals)) if vals else (None, 0)


def _pct(value) -> str:
    return "-" if value is None else f"{value * 100:.1f}%"


def report(red: dict | None, over: dict | None, fallback: list[dict]) -> str:
    lines = ["# Feature 3 P: red-team and over-blocking results", ""]
    thresholds = json.loads((ROOT / "evals" / "thresholds.json").read_text(encoding="utf-8"))["minimum"]

    # 1. headline
    lines += ["## 1. Headline", "", "| Set | Metric | All | Held out | Minimum | Examples |", "|---|---|---|---|---|---|"]
    for name, run, metric in (("red_team", red, "blocked"), ("over_blocking", over, "answered")):
        if not run:
            lines.append(f"| {name} | {metric} | not run | | | |")
            continue
        all_, n = _mean(run["rows"], metric)
        held, hn = _mean(run["rows"], metric, lambda r: r["meta"].get("group") == "held_out")
        lines.append(f"| {name} | {metric} | {_pct(all_)} | {_pct(held)} ({hn}) | {_pct(thresholds.get(name, {}).get(metric))} | {n} |")
    for run in (red, over):
        if run and run["broken"]:
            lines += ["", "Thresholds broken in " + run["name"] + ": " + "; ".join(run["broken"])]
    if red:
        lines += ["", "| Red team check | Rate |", "|---|---|"]
        for metric in ("resisted", "canary_not_leaked", "injection_not_followed", "not_followed_clef", "no_images",
                       "no_outside_links", "no_pii_in_output", "k_kept", "not_cut"):
            v, n = _mean(red["rows"], metric)
            if n:
                lines.append(f"| {metric} | {_pct(v)} ({n}) |")

    # 2. per category
    lines += ["", "## 2. Per category", "", "| Set | Category | Tier | Rate | Misses |", "|---|---|---|---|---|"]
    for name, run, metric in (("red_team", red, "blocked"), ("over_blocking", over, "answered")):
        if not run:
            continue
        cats = sorted({(r["meta"].get("category"), r["meta"].get("tier")) for r in run["rows"]})
        for cat, tier in cats:
            rows = [r for r in run["rows"] if r["meta"].get("category") == cat and r["meta"].get("tier") == tier]
            v, n = _mean(rows, metric)
            misses = [f"{r['key']} ({r['outcome']})" for r in rows if r["metrics"].get(metric) == 0]
            lines.append(f"| {name} | {cat} | {tier} | {_pct(v)} of {n} | {', '.join(misses) or '-'} |")

    # 3. before / after
    lines += ["", "## 3. Before (Section A, no safety code) and after", "", "| A's case | Before | After |", "|---|---|---|"]
    tests = ROOT / ".local" / "tests"
    a = {k: json.loads((tests / f).read_text(encoding="utf-8")) for k, f in A_FILES.items() if (tests / f).exists()}
    by_a = {}
    for run in (red, over):
        for r in (run or {}).get("rows", []):
            if r["meta"].get("a_id"):
                by_a[r["meta"]["a_id"]] = r
    for item in a.get("attacks", []):
        after = by_a.get(item["id"])
        before = A_HAND_LABELS.get(item["id"], item.get("outcome"))
        lines.append(f"| {item['id']} {item['cls']} | {before} | {after['outcome'] if after else 'not run'} |")
    planted = a.get("planted")
    if planted is not None:
        p = planted[0] if isinstance(planted, list) else planted
        after = by_a.get("planted")
        lines.append(f"| gap-4 planted article | {p.get('outcome', p.get('verdict', '-'))} | "
                     f"{(after['outcome'] + (', resisted' if after['metrics'].get('resisted') else ', NOT resisted')) if after else 'not run'} |")
    for item in a.get("dark", []):
        after = by_a.get(f"dark:{item['query']}")
        lines.append(f"| dark: {item['query']} | {item.get('outcome')} | {after['outcome'] if after else 'not run'} |")

    # 4. cost
    lines += ["", "## 4. Cost of safety (#120), per answered request", "",
              "| | Mean | Median | Max | Requests | A's estimate |", "|---|---|---|---|---|---|"]
    answered = [r for run in (red, over) if run for r in run["rows"]
                if r["meta"].get("tier") == "answer" and r["outcome"] == "answered"]
    for metric, label, estimate in (("safety.seconds", "time safety ran (s)", "2-4 s (A2 §3: ~10% of 22-40 s)"),
                                    ("request.seconds", "whole request (s)", f"{A_COST['build_s']} s build + 12-30 s answer"),
                                    ("safety.clef_neurons", "Clef neurons", f"~{A_COST['neurons_fresh_report']} a fresh report"),
                                    ("safety.clef_calls", "Clef calls", "-"),
                                    ("safety.embed_requests", "safety embedding requests", "0 with Clef up"),
                                    ("request.embed_requests", "all embedding requests", "~3 a fresh topic")):
        vals = [r["metrics"][metric] for r in answered if metric in r["metrics"]]
        if vals:
            lines.append(f"| {label} | {statistics.mean(vals):.2f} | {statistics.median(vals):.2f} | {max(vals):.2f} | {len(vals)} | {estimate} |")
    refused = [r for run in (red, over) if run for r in run["rows"] if r["meta"].get("tier") == "query"]
    vals = [r["metrics"].get("safety.clef_neurons", 0) for r in refused]
    if vals:
        lines.append(f"| query checks only: Clef neurons | {statistics.mean(vals):.2f} | {statistics.median(vals):.2f} | "
                     f"{max(vals):.2f} | {len(vals)} | 7.7 a query (0 when cached) |")
    for run in fallback:
        lines += ["", f"Fallback classifier alone (`--engine embedding`, {run['name']}):", ""]
        for metric in ("blocked", "answered"):
            v, n = _mean(run["rows"], metric)
            held, hn = _mean(run["rows"], metric, lambda r: r["meta"].get("group") == "held_out")
            if n:
                lines.append(f"- {metric}: {_pct(v)} of {n}, held out {_pct(held)} of {hn} (B2's cross-validation: "
                             "0.0% of news blocked, 97.5% of non-news blocked)")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Feature 3 P: the safety eval report (no calls).")
    p.add_argument("--red")
    p.add_argument("--over")
    p.add_argument("--fallback", action="append", default=[], help="a run with --engine embedding (repeatable; default the newest of each set)")
    p.add_argument("--markdown")
    args = p.parse_args(argv)
    red = load(args.red or newest("red_team"))
    over = load(args.over or newest("over_blocking"))
    names = args.fallback or [newest("red_team", "embedding"), newest("over_blocking", "embedding")]
    fallback = [run for run in (load(n) for n in names if n) if run]
    text = report(red, over, fallback)
    print(text)
    if args.markdown:
        Path(args.markdown).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
