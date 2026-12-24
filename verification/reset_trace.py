"""Capture the native Gym subspace seeds at reset, before Push-T draws any variations."""

from copy import deepcopy


def observe_resets(world, recorded=None):
    """Preserve native sampling on first use. Supply its exact draws on a later run."""
    space = world.envs.unwrapped.envs[0].unwrapped.variation_space
    native = space.seed
    entries = []

    def seed_variations(seed=None):
        if recorded is None:
            result = native(seed)
        else:
            index = len(entries)
            if index >= len(recorded) or recorded[index]["requested"] != seed:
                raise ValueError("unexpected variation reset")
            saved = recorded[index]["assigned"]
            result = native(saved if seed is None else seed)
            if result != saved:
                raise ValueError("variation seed mismatch")
        if not isinstance(result, dict) or not result:
            raise ValueError("missing variation subspace seeds")
        entries.append(dict(requested=deepcopy(seed), assigned=deepcopy(result)))
        return result

    space.seed = seed_variations
    return entries
