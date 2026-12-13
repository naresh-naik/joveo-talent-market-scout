from __future__ import annotations

from langgraph.store.memory import InMemoryStore


# This demo has no login system, so preferences are scoped to one local app user.
PREFERENCE_NAMESPACE = ("joveo_scout", "local_user", "preferences")
_STORE = InMemoryStore()


def get_preference_store() -> InMemoryStore:
    return _STORE


def load_preferred_currency() -> str | None:
    item = _STORE.get(PREFERENCE_NAMESPACE, "profile")
    if item is None:
        return None
    value = item.value.get("currency")
    return value if isinstance(value, str) and value.strip() else None


def save_preferred_currency(currency: str) -> None:
    normalized = currency.strip().upper()
    if normalized:
        _STORE.put(PREFERENCE_NAMESPACE, "profile", {"currency": normalized})
