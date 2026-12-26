# Handoff

- Public snapshot: `main`; derived from the Cold Tail study's v1.6 manuscript and selected analysis artifacts.
- Validation before publication: upstream instrumentation patch checked against WanGP revision `57dacc42903f0e7e7bff46c771edf6f232d5a801`; JSON parsing and Python compilation passed; two analysis functions exercised with synthetic NumPy inputs; secret and privacy-pattern scans completed.
- Limitations: original routing dumps, histogram archive, model weights and videos are not included. GPU generation, PyTorch-based dump processing and full numerical reproduction were not run as part of the public-snapshot preparation. The 40-step records report unspecified local WanGP edits, so exact recreation is not guaranteed.
- Next work: publish eligible original histograms or a fresh representative dataset if available and approved; test the complete workflow on supported hardware; document dependency versions and outcomes. Do not claim a completed GPU reproduction until actually performed.
