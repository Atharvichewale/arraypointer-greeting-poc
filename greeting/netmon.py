"""Watch for outbound TCP connections while names are being processed.

Reads /proc/net/tcp{,6} (no extra tools needed). Connections that already
existed before the run (e.g. the Kaggle/Jupyter kernel itself) are ignored;
anything new to a non-local address is reported. PoC question 7 passes when
`new_remote` is empty.
"""
from __future__ import annotations

import ipaddress
import socket
import struct
import threading
from pathlib import Path


def _decode(hexaddr: str, v6: bool) -> str:
    ip_hex, port_hex = hexaddr.split(":")
    port = int(port_hex, 16)
    if not v6:
        ip = socket.inet_ntoa(struct.pack("<I", int(ip_hex, 16)))
    else:
        b = bytes.fromhex(ip_hex)
        b = b"".join(b[i:i + 4][::-1] for i in range(0, 16, 4))
        ip = str(ipaddress.IPv6Address(b))
    return f"{ip}:{port}"


def established() -> set[str]:
    out = set()
    for fname, v6 in (("/proc/net/tcp", False), ("/proc/net/tcp6", True)):
        p = Path(fname)
        if not p.exists():
            continue
        for line in p.read_text().splitlines()[1:]:
            parts = line.split()
            if len(parts) < 4 or parts[3] != "01":      # 01 = ESTABLISHED
                continue
            remote = _decode(parts[2], v6)
            host = remote.rsplit(":", 1)[0]
            try:
                ip = ipaddress.ip_address(host)
                if getattr(ip, "ipv4_mapped", None):
                    ip = ip.ipv4_mapped
                if ip.is_loopback or ip.is_unspecified:
                    continue
            except ValueError:
                pass
            out.add(remote)
    return out


class NetMonitor:
    def __init__(self, every_s: float = 0.5):
        self.every = every_s
        self.baseline: set[str] = set()
        self.seen: set[str] = set()
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            self.seen |= established()
            self._stop.wait(self.every)

    def __enter__(self):
        self.baseline = established()
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join(timeout=2)

    @property
    def new_remote(self) -> list[str]:
        return sorted(self.seen - self.baseline)


def is_public(remote: str) -> bool:
    """True for internet addresses; False for private/link-local ones (e.g. Kaggle's 10.x network)."""
    try:
        ip = ipaddress.ip_address(remote.rsplit(":", 1)[0])
        return not (ip.is_private or ip.is_link_local or ip.is_loopback)
    except ValueError:
        return True
