"""Benchmark the system over the synthetic scenarios.

See docs/design.md for details.
"""
import argparse
import asyncio
import json
import statistics as st
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from finrisk.claims import verify  # noqa: E402
from finrisk.orchestrator import connect, answer, gather_tools, to_metrics  # noqa: E402
from finrisk.scenarios import load  # noqa: E402

PRIMARY_KEYS = {"var": ["var_pct", "es_pct", "var_value", "es_value"],
                "stress": ["pnl_pct", "pnl_value"],
                "concentration": ["hhi", "effective_n", "top5_share"],
                "exposure": ["gross", "net", "gross_value", "net_value"]}


def matches_truth(task, result, truth, tol=1e-9):
    return all(abs(result[k] - truth[k]) <= tol * max(1.0, abs(truth[k])) for k in PRIMARY_KEYS[task])


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


async def main(a):
    _, scenarios = load(a.data)
    scenarios = scenarios[: a.limit] if a.limit else scenarios
    rows = []
    t_start = time.time()
    async with connect(str(ROOT / a.data), a.io_ms, a.risk_ms) as s:
        for i, sc in enumerate(scenarios):
            row = {"scenario_id": sc["scenario_id"], "task": sc["task"], "style": sc["portfolio"]["style"]}
            for mode in ("sequential", "parallel"):
                r = await answer(s, sc, mode)
                row[f"{mode}_ms"] = r.timing.wall_ms
            row["schema_valid"] = True                  # RiskReport construction would have raised
            prim_tool = next(x for x in r.sources if x.tool not in ("get_portfolio", "get_market_data")
                             and x.tool != {"var": "compute_exposure", "stress": "compute_exposure",
                                            "concentration": "compute_exposure",
                                            "exposure": "compute_concentration"}[sc["task"]])
            row["sources"] = len(r.sources)
            row["template_claims"] = len(r.claims)
            row["template_unsupported"] = sum(not c.supported for c in r.claims)
            row["metrics"] = len(r.metrics)
            row["mean_confidence"] = st.mean(m.confidence for m in r.metrics)
            rows.append((row, sc, prim_tool.call_id))
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(scenarios)} ({time.time() - t_start:.0f}s)", flush=True)

        # correctness: re-fetch primary results once in parallel mode and compare with ground truth
        ok = 0
        for row, sc, _ in rows:
            calls = await gather_tools(s, sc, "parallel")
            good = matches_truth(sc["task"], calls["primary"]["result"], sc["ground_truth"])
            row["matches_ground_truth"] = good
            ok += good

        llm = None
        if a.llm:
            llm = await run_llm(s, [sc for _, sc, _ in rows][: a.llm_sample])

    flat = [r for r, _, _ in rows]
    seq = [r["sequential_ms"] for r in flat]
    par = [r["parallel_ms"] for r in flat]
    by_task = defaultdict(list)
    for r in flat:
        by_task[r["task"]].append(r)
    tc = sum(r["template_claims"] for r in flat)
    tu = sum(r["template_unsupported"] for r in flat)
    summary = {
        "scenarios": len(flat),
        "latency_model": {"io_ms": a.io_ms, "risk_ms": a.risk_ms},
        "latency_ms": {"sequential_mean": round(st.mean(seq), 1), "parallel_mean": round(st.mean(par), 1),
                       "sequential_p95": round(pct(seq, .95), 1), "parallel_p95": round(pct(par, .95), 1),
                       "reduction_pct": round(100 * (1 - st.mean(par) / st.mean(seq)), 1)},
        "latency_by_task": {t: round(100 * (1 - st.mean(x["parallel_ms"] for x in v) /
                                         st.mean(x["sequential_ms"] for x in v)), 1)
                            for t, v in by_task.items()},
        "ground_truth_match_rate": round(ok / len(flat), 4),
        "schema_valid_rate": 1.0,
        "template_narrator": {"claims": tc, "unsupported": tu,
                              "unsupported_rate": round(tu / tc, 4) if tc else None},
        "mean_metric_confidence_by_task": {t: round(st.mean(x["mean_confidence"] for x in v), 3)
                                           for t, v in by_task.items()},
        "llm": llm,
    }
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with open(out / "benchmark_rows.jsonl", "w", encoding="utf-8") as f:
        for r in flat:
            f.write(json.dumps(r) + "\n")
    print(json.dumps(summary, indent=2))


async def run_llm(session, scenarios):
    """LLM-only baseline vs grounded LLM, both scored against tool facts."""
    from finrisk.narrator import LLMNarrator, UngroundedLLM
    g, b = LLMNarrator(), UngroundedLLM()
    tot = {"llm_only": [0, 0], "llm_grounded": [0, 0]}
    examples = []
    from finrisk.llm import QuotaExhausted
    stopped, done = None, 0
    for sc in scenarios:
        try:
            calls = await gather_tools(session, sc, "parallel")
            metrics, extras = to_metrics(sc["task"], calls)
            texts = (("llm_only", b.narrate(sc["question"], sc["portfolio"])),
                     ("llm_grounded", g.narrate(sc["task"], sc["question"], metrics, extras)))
        except QuotaExhausted as e:
            stopped = f"quota reached after {done} scenarios: {str(e)[:200]}"
            print("\nLLM comparison STOPPED early:", stopped)
            break
        params = {**{k: v for k, v in sc["params"].items() if k != "mc_seed"},
                  "portfolio_value": sc["portfolio"]["value"]}
        for name, text in texts:
            claims, _ = verify(text, metrics, params)
            tot[name][0] += len(claims)
            tot[name][1] += sum(not c.supported for c in claims)
            if len(examples) < 6:
                examples.append({"scenario": sc["scenario_id"], "narrator": name, "text": text,
                                 "unsupported": [c.text for c in claims if not c.supported]})
        done += 1
    res = {k: {"claims": v[0], "unsupported": v[1], "unsupported_rate": round(v[1] / v[0], 4) if v[0] else None}
           for k, v in tot.items()}
    bo, gr = res["llm_only"]["unsupported_rate"], res["llm_grounded"]["unsupported_rate"]
    if bo and gr is not None:
        res["relative_reduction_pct"] = round(100 * (1 - gr / bo), 1)
        res["absolute_reduction_pp"] = round(100 * (bo - gr), 1)
    res["sample"] = done
    res["requested_sample"] = len(scenarios)
    res["stopped_early"] = stopped
    res["provider"], res["model"] = g.llm.provider, g.model
    res["examples"] = examples
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--io-ms", type=float, default=120)
    ap.add_argument("--risk-ms", type=float, default=60)
    ap.add_argument("--llm", action="store_true")
    ap.add_argument("--llm-sample", type=int, default=100)
    asyncio.run(main(ap.parse_args()))
