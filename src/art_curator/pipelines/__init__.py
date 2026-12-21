"""The ingestion pipelines this repository holds (ADR 0004). Each is a package that reads its own
sources into its own working tables and hands the core batches of `contract.py`.

A pipeline reaches the core only through the contract, the loader and the model client, and
nothing outside `pipelines/` imports one: `tests/test_boundaries.py` checks both. The CLI finds
each package's `cli` module and mounts it as `pipeline <name>`.
"""
