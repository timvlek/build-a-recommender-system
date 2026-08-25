from __future__ import annotations


def _merge_dicts(
    defaults: dict, 
    overrides: dict | None = None
) -> dict:
    
    overrides = overrides or {}
    keys = defaults.keys() | overrides.keys()
    out = {}

    for k in keys:
        d = defaults.get(k, {})
        o = overrides.get(k, {})

        if isinstance(d, dict) and isinstance(o, dict):
            out[k] = {**d, **o}
        else:
            out[k] = o if k in overrides else d

    return out