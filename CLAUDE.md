

## Auto-learned (2026-03-08)
- Write-time graph encoding via markdown conventions ({#anchor}, Related:, Code:) is the project's most distinctive differentiator vs other GraphRAG systems
- Dual pipeline A/B testing (structure-based B + LLM-based A) with ensemble confidence reinforcement is unique in the landscape
- Phase 9 closed key competitive gaps: bi-temporal edges (Zep), memory evolution (A-MEM), query expansion + LLM reranking (QMD), session capture (claude-mem)
- Remaining competitive gaps: cross-client support (Mem0/OpenMemory), fully local operation (QMD)
- Missing production-readiness features: auth/CORS, Docker Compose, batch ingestion, graph visualization, external benchmarks
- Documentation maintains strong design→implementation→docs consistency with 82 tasks across 9 phases all tracked and completed
- 645 tests passing (all non-Neo4j), all Phase 9 features default to enabled=False for zero regression risk
