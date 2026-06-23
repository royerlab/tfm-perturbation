"""Shared pytest configuration."""

# anndata >= 0.11 refuses to write pandas nullable StringArrays by default. The
# synthetic in-memory AnnData fixtures build string obs indices that pandas may
# materialise as StringArray, which trips this on a round-trip write/read. Opt
# in so the tests pass on modern anndata. Skipped entirely when anndata is not
# installed (e.g. the lightweight CLI-only CI job) or on anndata < 0.11 where the
# setting does not exist.
try:
    import anndata as ad

    ad.settings.allow_write_nullable_strings = True
except (ImportError, AttributeError):
    pass
