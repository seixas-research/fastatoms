#!/usr/bin/env bash
# Build FastAtoms into the conda prefix: the Rust/PyO3 Python extension and
# the standalone CLI binaries (`fastatoms-run`, `fastatoms-interpolate`).
set -euxo pipefail

# Build and install the Python package via maturin (PEP 517 backend).
"${PYTHON}" -m pip install . --no-deps --no-build-isolation --no-cache-dir -vv

# Build and install the standalone CLI binaries.
cargo install --locked --offline --path crates/fastatoms-cli --root "${PREFIX}" --no-track

# Install the MLIP worker script alongside the prefix share directory.
install -d "${PREFIX}/share/fastatoms/mlip"
install -m 644 python/fastatoms/mlip/worker.py "${PREFIX}/share/fastatoms/mlip/worker.py"
