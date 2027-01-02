"""Local address discovery for the master callback selector."""
import socket


def get_network_ips():
    """Keep hostname and default-route addresses first, then other IPv4 adapters."""
    ips = {}
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None):
            ip = info[4][0]
            if ip and not ip.startswith("::"):
                ips[ip] = None
    except OSError:
        pass

    # Ask the OS which interface it would use. No datagram is sent.
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            ips[sock.getsockname()[0]] = None
    except OSError:
        pass

    try:
        import psutil
        for addresses in psutil.net_if_addrs().values():
            for addr in addresses:
                if addr.family == socket.AF_INET and addr.address:
                    ips[addr.address] = None
    except (ImportError, OSError, NotImplementedError):
        # Minimal installs can still use the hostname, route or a manual address.
        pass
    return list(ips)
