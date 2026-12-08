"""Public model names and compatibility with existing checkpoints."""

PUBLIC_VARIANTS = (
    "georad3d",
    "hybrid",
    "radiometry_cfm",
    "full_state_cfm",
)

_VARIANT_ALIASES = {
    **{name: name for name in PUBLIC_VARIANTS},
    "georad_fm3d_tf_lite": "georad3d",
    "georad_fm3d_hybrid": "hybrid",
    "georad_fm3d": "radiometry_cfm",
    "georad_fm3d_fm_all": "full_state_cfm",
}


def canonical_variant(name: str) -> str:
    """Return the public name, accepting names saved in earlier checkpoints."""
    try:
        return _VARIANT_ALIASES[name]
    except KeyError as exc:
        raise ValueError(
            f"Unknown model variant {name!r}; choose from {', '.join(PUBLIC_VARIANTS)}."
        ) from exc
