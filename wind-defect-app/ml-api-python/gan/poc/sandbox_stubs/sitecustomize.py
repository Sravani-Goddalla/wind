"""Fail-closed network guard for the CycleGAN PoC sandbox (no admin firewall change).

Imported automatically at interpreter start (also by child Python processes, because PYTHONPATH and
POC_BLOCK_NETWORK are inherited). While POC_BLOCK_NETWORK=1 every outbound socket operation and every
name lookup raises RuntimeError.

LIMIT: this is a user-space guard. It stops accidental or library-initiated network use in Python code.
Native code or direct use of the private _socket.socket type can bypass it; only a firewall closes that gap.
"""
import os
import socket

GUARD_MESSAGE = "network blocked in CycleGAN PoC sandbox (POC_BLOCK_NETWORK=1)"


def _blocked(*_args, **_kwargs):
    raise RuntimeError(GUARD_MESSAGE)


if os.environ.get("POC_BLOCK_NETWORK") == "1":
    for _name in ("connect", "connect_ex", "sendto"):
        setattr(socket.socket, _name, _blocked)
    for _name in ("create_connection", "getaddrinfo", "gethostbyname", "gethostbyname_ex",
                  "gethostbyaddr", "getnameinfo", "getfqdn"):
        setattr(socket, _name, _blocked)
    try:  # the private C module too, so `_socket.getaddrinfo` style calls fail as well
        import _socket
        for _name in ("getaddrinfo", "gethostbyname", "gethostbyname_ex", "gethostbyaddr", "getnameinfo"):
            setattr(_socket, _name, _blocked)
    except ImportError:  # pragma: no cover
        pass
    socket.__poc_network_guard__ = True
