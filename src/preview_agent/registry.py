from typing import Any
import pandas as pd


class ObjectRegistry:
    """
    Holds live Python objects by key.
    Objects never leave memory — only their previews enter the LLM prompt.
    """

    def __init__(self) -> None:
        self._store: dict[str, Any] = {}

    def register(self, key: str, obj: Any) -> str:
        self._store[key] = obj
        return key

    def update(self, key: str, obj: Any) -> None:
        self._store[key] = obj

    def get(self, key: str) -> Any:
        if key not in self._store:
            raise KeyError(f"'{key}' not in registry. Available: {self.available_keys()}")
        return self._store[key]

    def available_keys(self) -> list[str]:
        return list(self._store.keys())

    def preview(self, key: str) -> str:
        return _generate_preview(key, self._store[key])

    def preview_selected(self, keys: list[str]) -> str:
        lines = []
        for k in keys:
            if k in self._store:
                lines.append(self.preview(k))
        return "\n".join(lines)

    def preview_all(self) -> str:
        return self.preview_selected(self.available_keys())


def _generate_preview(name: str, obj: Any) -> str:
    """
    NOOA-style bounded preview: concrete type + true length + head/tail sample.
    The full object stays in memory — only this string enters the prompt.
    """
    if isinstance(obj, pd.DataFrame):
        head = obj.head(3).to_dict("records")
        tail = obj.tail(3).to_dict("records")
        dtypes = {c: str(t) for c, t in obj.dtypes.items()}
        return (
            f"{name} = DataFrame("
            f"len={len(obj)}, "
            f"columns={obj.columns.tolist()}, "
            f"dtypes={dtypes}, "
            f"[:3]={head}, "
            f"[-3:]={tail})"
        )

    if isinstance(obj, pd.Series):
        return (
            f"{name} = Series("
            f"len={len(obj)}, "
            f"dtype={obj.dtype}, "
            f"[:5]={obj.head(5).to_dict()})"
        )

    if isinstance(obj, list):
        head = obj[:3]
        tail = obj[-3:] if len(obj) > 3 else []
        return (
            f"{name} = list("
            f"len={len(obj)}, "
            f"[:3]={head}, "
            f"[-3:]={tail})"
        )

    if isinstance(obj, dict):
        sample_keys = list(obj.keys())[:5]
        sample = {k: obj[k] for k in sample_keys}
        return f"{name} = dict(len={len(obj)}, sample={sample})"

    if isinstance(obj, str):
        return f"{name} = str(len={len(obj)}, preview={obj[:150]!r})"

    return f"{name} = {type(obj).__name__}({str(obj)[:100]})"


# Module-level singleton shared across nodes and tools
registry = ObjectRegistry()
