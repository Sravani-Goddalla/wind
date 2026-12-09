"""Step 5 checker: proves the sandbox network guard and the fail-closed stand-ins work. Run by the sandbox python.

  python check_sandbox.py
Needs PYTHONPATH to include the stubs folder and POC_BLOCK_NETWORK=1 in the environment. Exit code 0 only if every check passes.
Only loopback is used for the control test; no external host is ever contacted (the guard stops it, and the control uses 127.0.0.1).
"""
import json
import os
import socket
import subprocess
import sys

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append({"check": name, "ok": bool(ok), "detail": str(detail)[:200]})
    print(("PASS " if ok else "FAIL ") + name + ("  -> " + str(detail)[:160] if detail else ""))


def raises_blocked(fn):
    try:
        fn()
    except RuntimeError as e:
        return "network blocked" in str(e), str(e)
    except Exception as e:  # noqa: BLE001
        return False, f"{type(e).__name__}: {e}"
    return False, "no exception: connection or lookup was allowed"


def child(code, extra_env=None):
    env = dict(os.environ)
    env.update(extra_env or {})
    p = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60)
    return p.returncode, (p.stdout + p.stderr).strip()


def main():
    check("guard flag is set in this process", getattr(socket, "__poc_network_guard__", False) is True,
          "POC_BLOCK_NETWORK=" + str(os.environ.get("POC_BLOCK_NETWORK")))
    ok, d = raises_blocked(lambda: socket.socket().connect(("93.184.216.34", 80)))
    check("outbound socket.connect fails", ok, d)
    ok, d = raises_blocked(lambda: socket.create_connection(("example.com", 80), timeout=3))
    check("socket.create_connection fails", ok, d)
    ok, d = raises_blocked(lambda: socket.getaddrinfo("example.com", 80))
    check("DNS lookup (getaddrinfo) fails", ok, d)
    ok, d = raises_blocked(lambda: socket.gethostbyname("example.com"))
    check("DNS lookup (gethostbyname) fails", ok, d)
    ok, d = raises_blocked(lambda: socket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto(b"x", ("203.0.113.1", 9)))
    check("UDP sendto fails", ok, d)

    # child Python processes inherit the restriction
    rc, out = child("import socket\ntry:\n    socket.create_connection(('example.com', 80), timeout=3)\n    print('ALLOWED')\nexcept RuntimeError as e:\n    print('BLOCKED', e)")
    check("child python process inherits the block (connect)", "BLOCKED" in out and "ALLOWED" not in out, out)
    rc, out = child("import socket\ntry:\n    socket.getaddrinfo('example.com', 80)\n    print('ALLOWED')\nexcept RuntimeError as e:\n    print('BLOCKED', e)")
    check("child python process inherits the block (DNS)", "BLOCKED" in out and "ALLOWED" not in out, out)

    # control: with the guard disabled in a child, a loopback connection works, so the guard is what blocks
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    srv.settimeout(10)
    port = srv.getsockname()[1]
    code = f"import socket\ns=socket.create_connection(('127.0.0.1',{port}),timeout=5)\nprint('CONNECTED')\ns.close()"
    rc, out = child(code, {"POC_BLOCK_NETWORK": "0"})
    try:
        srv.accept()[0].close()
    except OSError:
        pass
    srv.close()
    check("control: loopback works when the guard is disabled (guard is the blocker)", "CONNECTED" in out, out)
    rc, out = child(code, {"POC_BLOCK_NETWORK": "1"})
    check("loopback is also blocked when the guard is on", "CONNECTED" not in out and "network blocked" in out, out)

    # wandb: import succeeds, any use fails
    import wandb  # noqa: E402
    check("wandb is the local stand-in", getattr(wandb, "__poc_stub__", False) is True, getattr(wandb, "__file__", ""))
    for attr in ("init", "run", "Image", "log"):
        try:
            getattr(wandb, attr)
            check(f"wandb.{attr} fails", False, "attribute access was allowed")
        except RuntimeError as e:
            check(f"wandb.{attr} fails", "wandb is disabled" in str(e), e)
    # dominate: import succeeds, any use fails
    import dominate  # noqa: E402
    from dominate.tags import meta, h3, table, tr, td, p, a, img, br  # noqa: E402,F401
    check("dominate is the local stand-in and the repo's import line works", getattr(dominate, "__poc_stub__", False) is True,
          getattr(dominate, "__file__", ""))
    for label, fn in (("dominate.document(...)", lambda: dominate.document(title="x")), ("dominate.tags.meta(...)", lambda: meta())):
        try:
            fn()
            check(f"{label} fails", False, "call was allowed")
        except RuntimeError as e:
            check(f"{label} fails", "dominate" in str(e), e)
    # the real packages must not be installed
    import importlib.metadata as md
    for dist in ("wandb", "dominate", "visdom", "PyYAML"):
        try:
            md.version(dist)
            check(f"real package {dist} is NOT installed", False, "distribution metadata found")
        except md.PackageNotFoundError:
            check(f"real package {dist} is NOT installed", True)

    ok_all = all(r["ok"] for r in RESULTS)
    print(json.dumps({"all_ok": ok_all, "checks": len(RESULTS), "failed": [r["check"] for r in RESULTS if not r["ok"]]}))
    return 0 if ok_all else 3


if __name__ == "__main__":
    raise SystemExit(main())
