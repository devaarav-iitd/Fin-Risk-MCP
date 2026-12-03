# Design notes

## `finrisk/claims.py`

Claim extraction and verification.

A *claim* is any number stated in the narrative (dollar amount, percentage or
plain number). A claim is *supported* if it matches a sourced metric (or a
parameter the user supplied) within rounding tolerance. The unsupported-claim
rate = unsupported / total claims; this is the metric used to compare an
LLM-only baseline with the grounded pipeline.

## `finrisk/market.py`

Synthetic market universe.

Generates daily asset returns from a multi-factor model with fat tails and
regime switching, so the risk engine has realistic-looking data without any
licensed market feed:

    r_{i,t} = sum_k beta_{i,k} * f_{k,t} + s_{sector(i),t} + eps_{i,t}

* Factors: MKT (equity market), RATES (duration; positive = bonds rally),
  CREDIT (spread tightening), OIL (energy).
* Sector factors add intra-sector correlation (drives concentration risk).
* Shocks are Student-t (df=4) -> fat tails, so historical VaR differs from
  parametric (normal) VaR the way it does in real data.
* A two-state Markov regime (calm / stressed) scales vol by 2.5x and raises
  correlation in stressed periods.

## `finrisk/mcp_server.py`

MCP server exposing market, portfolio and risk services as tools.

Run:  python -m finrisk.mcp_server            (stdio transport)

Each tool returns {"result": ..., "source": {...}} where `source` is the
provenance record the response layer attaches to every number it reports.

The market-data and portfolio services simulate downstream I/O latency
(FINRISK_LATENCY_MS, default 120 ms with jitter) to stand in for real
network/database calls; risk tools add a smaller service hop
(FINRISK_RISK_LATENCY_MS, default 60 ms). Set both to 0 to measure pure
compute.

## `finrisk/narrator.py`

Narrators turn sourced metrics into a written answer.

* TemplateNarrator  - deterministic, no LLM; always available.
* LLMNarrator       - the LLM writes the answer from the facts JSON only and
                      must cite a [call_id] after every number (grounded).
* UngroundedLLM     - baseline: the LLM answers from the question and holdings
                      alone, with no tool outputs (what an LLM-only system does).

The LLM narrators use OpenAI or Anthropic (finrisk/llm.py); the key goes in .env.
Model is set with FINRISK_MODEL (default gpt-6-luna).

## `finrisk/orchestrator.py`

MCP orchestration layer.

For each question the orchestrator builds a small call plan:

    get_portfolio  ----> get_market_data(tickers)        (depends on holdings)
    primary risk tool (VaR / stress / concentration / exposure)
    supporting risk tool (context for the narrative)

`sequential` awaits each call in turn. `parallel` runs the plan as a
dependency graph: everything that only needs `portfolio_id` starts at t=0;
get_market_data starts the moment holdings arrive. Wall time drops from the
sum of the call latencies to the longest dependency chain.

## `finrisk/scenarios.py`

Synthetic benchmark scenarios.

A *scenario* = (synthetic portfolio) x (task) x (parameters) + a natural
language question + deterministic ground truth from the reference engine.

How the 1,000+ scenarios are created
------------------------------------
1. Market: one seeded synthetic universe (market.py) - 64 assets, 8 sectors,
   3 years of daily fat-tailed, regime-switching returns.
2. Portfolio: sampled per scenario from one of five construction styles so
   the benchmark covers easy and hard cases:
     diversified   25-40 names, Dirichlet(alpha=5)     -> near-equal weights
     concentrated  5-12 names,  Dirichlet(alpha=0.3)   -> a few dominant names
     sector_tilt   60-85% in one sector                -> sector-limit breaches
     balanced      ~60% equities / ~40% bonds          -> rates/credit sensitivity
     long_short    130/30 book                         -> gross != net exposure
3. Task: round-robin over exposure, var, stress, concentration so each task
   gets ~25% of scenarios.
4. Parameters (randomised per task):
     var:           confidence {95%, 99%}, horizon {1, 10} days,
                    method {historical, parametric, monte_carlo},
                    window {full, recent_1y, stressed}
     stress:        a historical template (GFC, COVID, 2022 rates...), a
                    parallel rate shock of +100..+300bp, or a random
                    hypothetical factor shock drawn from a correlated
                    "crisis" distribution
     concentration: single-name limit {5%, 10%, 15%}, sector limit {25%, 30%, 40%}
     exposure:      portfolio value $1M-$500M
5. Ground truth: computed directly with engine.py (no LLM, no MCP), stored
   with the scenario. The system under test must reproduce it through the
   MCP tool path, and every number in its narrative is checked against it.

Everything is seeded: same --seed -> byte-identical scenario file.

## `finrisk/schema.py`

Schema-enforced, source-attributed response layer.

Every metric must point at a tool call that exists in `sources`; the model
validator rejects a report otherwise. Claims extracted from the narrative are
stored with whether they were matched to a sourced metric.

## `scripts/run_benchmark.py`

Benchmark the system over the synthetic scenarios.

    python scripts/run_benchmark.py                       # all scenarios, template narrator
    python scripts/run_benchmark.py --limit 200           # quicker
    python scripts/run_benchmark.py --llm --llm-sample 100   # + LLM-only vs grounded (needs a key in .env)

Measures
  1. Latency      sequential vs parallel orchestration over real MCP (stdio).
  2. Correctness  MCP tool outputs vs. engine ground truth stored in the scenario.
  3. Grounding    unsupported-claim rate of the narrative (template, and with
                  --llm: an LLM-only baseline vs the grounded LLM narrator).
  4. Schema       every report validates (every metric has a tool-call source).
