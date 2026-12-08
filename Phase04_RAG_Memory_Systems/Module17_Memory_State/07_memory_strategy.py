"""Module 17.7 - Memory architecture decision helper."""


def recommend_memory_strategy(expected_turns_per_session: int, sessions_per_user: int, needs_entity_tracking: bool, privacy_sensitive: bool) -> dict:
    primary = "WindowMemory" if expected_turns_per_session <= 20 else "SummaryMemory" if expected_turns_per_session <= 100 else "VectorMemory"
    strategies = [primary]
    if needs_entity_tracking:
        strategies.append("EntityMemory")
    if sessions_per_user > 1:
        strategies.append("PersistentSession")
    return {"primary": primary, "strategies": strategies, "storage": "local-only" if privacy_sensitive else "local or managed"}


if __name__ == "__main__":
    print(recommend_memory_strategy(500, 20, True, True))
