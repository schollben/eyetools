# Imports local_config; if missing, explains how to create it.
from pathlib import Path

try:
    import local_config  # type: ignore
except ModuleNotFoundError:
    _example = Path(__file__).with_name("local_config.py.example")
    raise ModuleNotFoundError(
        "local_config.py not found.\n"
        f"Copy {_example.name} to local_config.py in {_example.parent} and fill in your paths.\n"
        "Run scripts from the eyetools root so it can be found.\n\n"
        f"--- {_example.name} ---\n{_example.read_text()}"
    ) from None
