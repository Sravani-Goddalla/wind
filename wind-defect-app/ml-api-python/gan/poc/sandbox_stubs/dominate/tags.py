"""Stand-in for dominate.tags. `from dominate.tags import meta, h3, ...` succeeds; calling any name raises."""
__poc_stub__ = True


def __getattr__(name):
    def _blocked(*_args, **_kwargs):
        raise RuntimeError(f"dominate.tags.{name} is not available in this PoC (dominate is not installed); "
                           "use --no_html and do not run the official test.py")
    return _blocked
