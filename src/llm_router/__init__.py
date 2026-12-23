"""Capacity-aware, session-sticky load balancing proxy for local LLM backends."""

from importlib.metadata import PackageNotFoundError, version

# Read from the installed package, so pyproject.toml is the only place a release
# has to change it.
try:
    __version__ = version("llm-router")
except PackageNotFoundError:  # running from a source tree that was never installed
    __version__ = "0+unknown"
