import json
import os
import tempfile
from pathlib import Path

from src.models import Customer


def save_customers(clients: list[Customer], filepath: str | Path) -> None:
    """Sérialise de manière atomique une liste d'instances Customer en JSON."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = [client.to_dict() for client in clients]

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            dir=path.parent,
            encoding="utf-8",
            delete=False,
            suffix=".tmp",
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            json.dump(data, tmp_file, indent=2, ensure_ascii=False)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def load_customers(filepath: str | Path) -> list[Customer]:
    """Charge une liste d'instances Customer depuis un fichier JSON."""
    path = Path(filepath)
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        content = f.read().strip()
        if not content:
            return []
        raw_data = json.loads(content)
    if not isinstance(raw_data, list):
        raise ValueError(f"Format JSON invalide dans {path} : une liste est attendue.")
    return [Customer.from_dict(item) for item in raw_data]