# Dev notes

- mcp 2.x renamed `FastMCP` to `MCPServer` and moved tool results to `structured_content`. Server and client now handle both versions.
- The claim checker counted numbers inside scenario names (`GFC_2008`, `PARALLEL_+200BP`) as claims. The template narrator showed 53 "unsupported" claims until I skipped digits that are part of an identifier. Now 0 / 5,786.
- Short exposure printed as `-0.0`; fixed with `abs()`.
- Latency numbers depend on the simulated service delays (`--io-ms 120`, `--risk-ms 60`). With both at 0 the parallel gain mostly disappears.
- TODO: run `--llm` with an API key to get the LLM-only vs grounded unsupported-claim rate.
