# GTDB 100M initialization correction

The first 100M trial (peak LR 6e-4) started on Presto GPU 0. The 3e-4 trial stopped before its first optimizer update because its complete parameter-and-buffer fingerprint differed. The pending 1e-3 worker on Vivace was held to avoid starting an unmatched comparison.

The difference was isolated to `sequential.3.mixer.mixer.filter.decay`, a fixed FP32 buffer of shape 44 x 4096. It is not a trainable parameter. Its original value was preserved in the running trial's native step-610 checkpoint. Compared with repeated fresh initialization, 44,892 entries differed, with maximum absolute difference 0.00010567903518676758. Every other buffer matched the checkpoint. Substituting this one original buffer into a fresh complete state recovered the original starting fingerprint exactly, demonstrating that all trainable weights also matched.

Fresh initializations at both 3e-4 and 6e-4, including on physical GPUs 0 and 7, matched each other exactly. Standalone buffer construction at 1, 2, 4, and 8 CPU threads also agreed with the fresh value. The original one-time discrepancy was not reproduced; its underlying trigger remains undetermined. There is no evidence that learning rate or physical GPU causes it.

The repair in `scripts/gtdb_init_fix/run.py` restores only the original fixed buffer after native model/optimizer construction and before the original trainer's initialization check. It requires the entire state to match SHA-256 `518cc40428abde44a70784baa0bb715039679118ac48450ca28cd9166c73b6e3`. It does not change trainable weights, optimizer master weights, RNG state, data, evaluation, warmup, cosine schedule, training budget, or acceptance thresholds. The existing 6e-4 run continues untouched. All runs retain their original 61,035-update budget and W&B logging.

The original registered trainer, configs, and protocol are unchanged. The failed initial receipt is archived as `reports/gtdb-initialization-audit-v1/failed-lr3e-4-initial.json`; original logs remain. `correction.json` explicitly binds the repair and reference buffer to the original protocol and checkpoint receipt. Fresh zero-update audits of both repaired pending rates must recover the original fingerprint before training starts. Full snapshots remain on Presto; small receipts and logs are copied locally.

The remaining trials use Presto GPU 7 (3e-4) and GPU 4 (1e-3), each with its own trial and GPU locks. The original Vivace 1e-3 worker remains stopped. The corrected worker also uses the adapter for final native checkpoint verification.
