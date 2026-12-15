## Summary

- What bottleneck or feature does this PR address?
- Link related issue: Closes #

## Changes

- [ ] `warpfabric-core` (Rust core)
- [ ] `warpfabric-py` (PyO3 bindings / Python wrappers)
- [ ] `warpfabric-cli` (CLI binary)
- [ ] Tests & benchmarks

## Verification Checklist

- [ ] `cargo fmt --all -- --check` passes
- [ ] `cargo test -p warpfabric-core -p warpfabric-cli` passes
- [ ] `cargo clippy -p warpfabric-core -p warpfabric-cli --all-targets -- -D warnings` passes
- [ ] `pytest -v tests/` passes
- [ ] Benchmark impact measured if touching hot paths
