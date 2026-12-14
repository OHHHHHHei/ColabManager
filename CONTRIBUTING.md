# Contributing

Use Python 3.12 or later on macOS or Linux. Use a feature branch and describe the user-visible change and its verification in your pull request.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
ruff check .
ruff format --check .
mypy src
python -m pytest
```

Use fake clients and a temporary controller directory in tests. Keep Google credentials, private accounts, actual run receipts, SSH aliases and real experiment data out of commits, CI and issue reports. Include regression tests for changes to resource allocation, release and recovery.

Keep changes tied to the upstream Colab client in the adapter. When updating the pinned dependency, verify sign-in, refresh, account isolation, read-only observations and a disposable CPU task locally before publishing a new version.
