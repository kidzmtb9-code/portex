# Contributing to Portex

1. Build: `cargo build --release`
2. Test: `./target/release/portex test` and run every file in `examples/`
   in both interpreter and compiled mode; outputs must match.
3. No feature is complete without a test in `tests/` or an example.
4. Documentation must describe what the code actually does. No invented
   features, no placeholder implementations presented as finished.
5. Keep changes small and grouped; update CHANGELOG.md and README.md.
