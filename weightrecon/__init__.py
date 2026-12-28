"""Let one LLM study the weights of another."""

__version__ = "0.1.0"


class ReconError(Exception):
    """An expected failure whose message is safe and useful to show the analyst."""
