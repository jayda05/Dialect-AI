
import os
from pathlib import Path


def find_project_root(start=None):

    current = Path(
        start or Path.cwd()
    ).resolve()

    for candidate in [
        current,
        *current.parents
    ]:

        if (
            (candidate / "app.py").is_file()
            and (candidate / "src").is_dir()
            and (candidate / "outputs").is_dir()
        ):

            return candidate

    raise FileNotFoundError(
        "Project root not found. "
        "Open the project folder first."
    )


def find_legacy_root():

    value = os.environ.get(
        "DIALECT_AI_V1_ROOT"
    )

    if not value:

        raise FileNotFoundError(
            "Set DIALECT_AI_V1_ROOT to the "
            "original V1 project directory "
            "to reproduce historical comparisons."
        )

    path = Path(value).resolve()

    if not path.is_dir():

        raise FileNotFoundError(path)

    return path
