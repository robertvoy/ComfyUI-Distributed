"""Native worker checks. Also runs standalone without importing ComfyUI."""
import importlib.util
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import psutil

ROOT = Path(__file__).resolve().parents[1]


def load_util(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "utils" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class WorkerPlatformTests(unittest.TestCase):
    def test_all_native_ipv4_interfaces_are_listed(self):
        expected = {addr.address for group in psutil.net_if_addrs().values()
                    for addr in group if addr.family == socket.AF_INET}
        self.assertTrue(expected)
        ips = load_util("interfaces").get_network_ips()
        self.assertTrue(expected.issubset(ips))
        self.assertEqual(len(ips), len(set(ips)))

    def test_offline_host_keeps_secondary_adapters_and_excludes_link_layer(self):
        interfaces = load_util("interfaces")
        groups = {"VPN": [SimpleNamespace(family=socket.AF_INET, address="10.0.0.2")],
                  "LAN": [SimpleNamespace(family=socket.AF_INET, address="192.168.1.2"),
                          SimpleNamespace(family=-1, address="not an IP")]}
        with patch.object(socket, "getaddrinfo", side_effect=socket.gaierror), \
                patch.object(socket, "socket", side_effect=OSError), \
                patch.object(psutil, "net_if_addrs", return_value=groups):
            self.assertEqual(interfaces.get_network_ips(), ["10.0.0.2", "192.168.1.2"])

    def test_unavailable_interfaces_keep_hostname_and_route_in_order(self):
        interfaces = load_util("interfaces")
        with patch.object(socket, "getaddrinfo", return_value=[(0, 0, 0, "", ("127.0.1.1", 0))]), \
                patch.object(socket, "socket") as sock, \
                patch.object(psutil, "net_if_addrs", side_effect=OSError):
            sock.return_value.__enter__.return_value.getsockname.return_value = ("10.0.0.2", 0)
            self.assertEqual(interfaces.get_network_ips(), ["127.0.1.1", "10.0.0.2"])
            sock.return_value.__exit__.assert_called_once()

    def test_liveness_while_running_and_after_exit(self):
        alive = load_util("process").is_process_alive
        self.assertFalse(alive(0))
        self.assertFalse(alive(-1))
        with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"]) as child:
            try:
                self.assertTrue(alive(child.pid))
            finally:
                child.terminate()
                child.wait(timeout=10)
            # Windows can still open a terminated process while we hold its handle.
            self.assertFalse(alive(child.pid))

    def test_standalone_monitor_stops_worker_when_master_exits(self):
        with tempfile.TemporaryDirectory() as cwd:
            info = Path(cwd) / "pids"
            sleeper = [sys.executable, "-c", "import time; time.sleep(30)"]
            master = subprocess.Popen(sleeper)
            self.addCleanup(master.wait, timeout=10)
            self.addCleanup(master.terminate)
            env = dict(os.environ, WORKER_PID_FILE=str(info), COMFYUI_MASTER_PID=str(master.pid))
            monitor = subprocess.Popen([sys.executable, "-I", "-S", str(ROOT / "workers" / "worker_monitor.py"),
                                        *sleeper], env=env, cwd=cwd)
            try:
                deadline = time.monotonic() + 10
                while not (info.exists() and info.stat().st_size):
                    self.assertIsNone(monitor.poll())
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(0.05)
                pid, worker = map(int, info.read_text().split(","))
                self.assertEqual(pid, monitor.pid)
                child = psutil.Process(worker)
                self.assertEqual(child.ppid(), pid)
                master.terminate()
                master.wait(timeout=10)
                self.assertEqual(monitor.wait(timeout=12), 0)
                self.assertFalse(child.is_running())
            finally:
                if monitor.poll() is None:
                    monitor.terminate()
                    monitor.wait(timeout=10)


if __name__ == "__main__":
    unittest.main()
