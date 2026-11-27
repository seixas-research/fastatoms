:: Build FastAtoms into the conda prefix: the Rust/PyO3 Python extension and
:: the standalone CLI binaries (`fastatoms-run`, `fastatoms-interpolate`).
setlocal EnableDelayedExpansion

"%PYTHON%" -m pip install . --no-deps --no-build-isolation --no-cache-dir -vv
if errorlevel 1 exit 1

cargo install --locked --offline --path crates/fastatoms-cli --root "%LIBRARY_PREFIX%" --no-track
if errorlevel 1 exit 1

if not exist "%LIBRARY_PREFIX%\share\fastatoms\mlip" mkdir "%LIBRARY_PREFIX%\share\fastatoms\mlip"
copy /Y "python\fastatoms\mlip\worker.py" "%LIBRARY_PREFIX%\share\fastatoms\mlip\worker.py"
if errorlevel 1 exit 1
