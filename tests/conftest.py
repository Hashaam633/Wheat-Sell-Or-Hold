"""Marker of the tests that read the stored results of the paper; all other tests use made-up inputs only (v1.24)."""


def pytest_configure(config):
    config.addinivalue_line('markers', 'stored_results: reads files in results/ (all other tests use made-up inputs)')
