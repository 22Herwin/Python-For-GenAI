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
    inputs = {"expected_turns_per_session": 500, "sessions_per_user": 20, "needs_entity_tracking": True, "privacy_sensitive": True}
    result = recommend_memory_strategy(**inputs)
    print("=== Memory Architecture Decision Helper ===")
    print(f"Input:      {inputs}")
    print(f"Primary:    {result['primary']}")
    print(f"Strategies: {', '.join(result['strategies'])}")
    print(f"Storage:    {result['storage']}")
