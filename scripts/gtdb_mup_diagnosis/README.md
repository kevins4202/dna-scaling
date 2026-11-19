# Coordinate diagnosis, 2026-11-19

`run.py` and `worker.sh` executed the registered `cold3` versus `recipe33` A/B against the original 5M harness. The exact original scripts and parent harness are preserved under `reports/gtdb-5m-mup-v1/pre-training-repair-2/source-before`. After the production correction, do not run the old dynamic wrapper against the new parent source. Reproduction requires the archived source plus its original registered dependencies; hashes deliberately prevent silent substitution.

`report.py` recomputes paired initialization hashes and all activation ratios from the saved per-case observations. `diagnosis.json` retains the original failed9.100805 gate, successful33-update scheduled cases, and fixed4.0 criterion. This is a recipe-specific implementation check, not a claim that peak-LR cold starts work or proof of hyperparameter transfer.

`repair_protocol.py` records the one-time archive and re-registration operation. Existing checkpoint blobs were not moved or rewritten. The new zero-state receipt binds byte-identical blobs to the corrected preflight protocol. The old smoke namespace and all failed evidence remain available. It is not a general resume command.
