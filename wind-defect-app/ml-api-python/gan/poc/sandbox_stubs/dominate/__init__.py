"""Stand-in for dominate (LGPL; not installed by decision). Importable, but every use raises.

util/html.py imports dominate at module level, so an import must succeed. Training must use --no_html,
which means no HTML object is ever created. The official test.py is NOT usable with this stand-in.
"""
__poc_stub__ = True


def __getattr__(name):
    def _blocked(*_args, **_kwargs):
        raise RuntimeError(f"dominate is not installed in this PoC (attempted dominate.{name}); "
                           "use --no_html and do not run the official test.py")
    return _blocked
