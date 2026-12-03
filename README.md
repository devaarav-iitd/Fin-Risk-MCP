# Financial Risk Intelligence System (MCP)

An LLM risk assistant where **every number comes from a deterministic risk
engine exposed over the Model Context Protocol**, every reported metric is
tied to the tool call that produced it, and the whole system is benchmarked
on 1,200 synthetic scenarios with known ground truth.

```
question ──► Orchestrator ──(MCP stdio, concurrent)──► MCP server
                │                                     ├─ get_portfolio        (portfolio service)
                │                                     ├─ get_market_data      (market-data service)
                │                                     ├─ compute_var          (risk: VaR / ES + confidence)
                │                                     ├─ run_stress_test      (risk: factor shocks)
                │                                     ├─ compute_concentration(risk: HHI, limits)
                │                                     └─ compute_exposure     (risk: gross/net/betas)
                ▼
        Metrics (value, unit, source_call_id, confidence)
                ▼
        Narrator (template | LLM grounded)      ──► Claim checker ──► RiskReport (pydantic-validated)
```

## Step by step

1. **Get the code and enter the folder**
   ```bash
   git clone https://github.com/devaarav-iitd/Fin-Risk-MCP.git
   cd Fin-Risk-MCP
   ```
2. **Create a virtual environment and install dependencies** (Python 3.10+)
   ```bash
   python -m venv .venv
   .venv\Scripts\activate          # Windows
   source .venv/bin/activate        # macOS / Linux
   pip install -r requirements.txt
   ```
3. **Run the tests**
   ```bash
   python -m pytest -q
   ```
4. **(Optional) Regenerate the scenarios.** `data/` already has them; this recreates them exactly.
   ```bash
   python scripts/generate_scenarios.py --n 1200 --seed 42
   ```
5. **Run the benchmark** (parallel vs sequential MCP calls, correctness, schema)
   ```bash
   python scripts/run_benchmark.py --limit 200     # quick, a few minutes
   python scripts/run_benchmark.py                 # all 1,200 scenarios, ~20 min
   ```
   Results: `results/benchmark_summary.json`.
6. **Add your API key** (only needed for the LLM runs)
   ```bash
   copy .env.example .env           # Windows
   cp .env.example .env             # macOS / Linux
   ```
   Open `.env` and set `OPENAI_API_KEY=sk-...`. `.env` is git-ignored; check
   `git status` before pushing to make sure it is not listed.
7. **Run the LLM-only vs grounded comparison**
   ```bash
   python scripts/run_benchmark.py --limit 200 --llm --llm-sample 100
   ```
   The `llm` block in `results/benchmark_summary.json` has the unsupported-claim
   rate for both narrators and the reduction. Default model `gpt-6-luna`;
   override with `FINRISK_MODEL` in `.env`.

## Layout

| file | what it does |
|---|---|
| `finrisk/market.py` | synthetic market: 64 assets, 8 sectors, 4 factors, Student-t shocks, calm/stress regimes |
| `finrisk/engine.py` | VaR/ES (historical, parametric, Monte Carlo), stress tests, concentration, exposure |
| `finrisk/scenarios.py` | the 1,200-scenario benchmark generator + ground truth |
| `finrisk/mcp_server.py` | MCP server: the services above as tools, each result wrapped with a provenance record |
| `finrisk/orchestrator.py` | MCP client; sequential vs dependency-aware parallel call plans |
| `finrisk/schema.py` | `RiskReport` schema; rejects any metric without a tool-call source |
| `finrisk/claims.py` | pulls every number out of the narrative and checks it against sourced metrics |
| `finrisk/narrator.py` | template narrator, grounded LLM narrator, LLM-only baseline |

## How the synthetic scenarios are made

1. **Market**: one seeded universe. Returns are
   `r = beta·factors + sector shock + idiosyncratic`. Shocks are Student-t
   (df=4) for fat tails. A Markov regime switch makes stressed days 2.5x more
   volatile and more correlated.
2. **Portfolios** use five construction styles so the benchmark covers easy
   and hard cases: diversified (Dirichlet α=5, 25–40 names), concentrated
   (α=0.3, 5–12 names), sector-tilt (60–85% in one sector), balanced
   (~60/40 equity/bonds) and long/short (130/30). Value ranges from $1M to $500M,
   sampled log-uniformly.
3. **Tasks** rotate through exposure, VaR, stress and concentration
   (300 each).
4. **Parameters** are drawn at random per scenario:
   - VaR: confidence 95/99%, horizon 1/10 days, method, and window (full / last year / stressed days only).
   - Stress: one of these three kinds:
     - A stylised historical template (GFC, COVID, 2022 rates, dot-com, taper).
     - A parallel rate shock from +100 to +300bp.
     - A random hypothetical crisis shock with correlated factors.
   - Concentration: single-name and sector limits.
5. **Ground truth** is computed directly by `engine.py`, with no LLM and no
   MCP. The system has to reproduce it through the MCP path, and the claim
   checker scores every number in the narrative against it.

The same seed always produces the same file.

## Metrics: what they mean and how they are measured

- **Latency reduction.** The benchmark measures sequential vs parallel
  orchestration over real MCP stdio. The services simulate downstream I/O
  (`--io-ms`, default 120 ms per data call; `--risk-ms`, default 60 ms per
  risk call). The percentage you get depends on those latencies, so quote
  it with the latency model it was measured under.
- **Unsupported claims.** A claim is any number in the answer. It counts as
  unsupported if it matches no sourced metric or user parameter within
  rounding tolerance. Run with `--llm` to compare an LLM-only baseline
  (question + holdings only) against the grounded narrator on the same
  scenarios. The template narrator is the sanity check and should score
  close to 0.
- **Confidence scores:**
  - VaR: agreement between the three VaR methods × tail-sample adequacy.
  - Stress: R² of the portfolio on the factor model.
  - Concentration and exposure: 1.0, since they are computed directly from holdings.

See `results/benchmark_summary.json` for the latest numbers.
