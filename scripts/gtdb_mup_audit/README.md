# Initialization/scaling audit

See `docs/GTDB_MUP_INITIALIZATION_AUDIT.md` for the current verdict, valid controls, excluded attempts and launch holds. These scripts are diagnostic only and never authorize full-grid launch. `native_snapshot.py` preserves the pre-audit training implementation; wrappers bind each controlled intervention in a separate protocol. Source snapshots in the report directory preserve earlier versions of instrumentation. Old variants must be replayed with their bound source versions, not the newest dynamic wrapper.

The final `production_cold.py` wrapper uses the actual corrected production code without additional diagnostic hooks. `production_init.py` verifies complete native parameter/master initialization under allocator poisoning. Initializer and launch-gate regression tests are in `tests/test_gtdb_mup_initialization.py` and `tests/test_gtdb_mup_transfer.py`.
