"""The tunnel lock stays held until an off-loop stop thread exits, however often
the caller is cancelled, and the caller still sees its cancellation afterwards."""
import asyncio
import threading
import unittest

from test_tunnel_lifecycle import TunnelTestCase, _URL_SCRIPT, tunnel_module


class TunnelStopCancellationTests(TunnelTestCase):
    def _gate_stop(self, manager):
        """Hold ``_stop_locked`` in its worker thread until ``gate`` is set."""
        entered, gate, exited = threading.Event(), threading.Event(), threading.Event()
        real_stop = manager._stop_locked

        def gated_stop():
            entered.set()
            gate.wait(10)
            try:
                return real_stop()
            finally:
                exited.set()

        manager._stop_locked = gated_stop
        # Never leave the worker thread parked if an assertion fails.
        self.addCleanup(gate.set)
        return entered, gate, exited

    async def _assert_lock_held_until_thread_exits(self, manager, task, entered, gate, exited):
        self.assertTrue(await asyncio.to_thread(entered.wait, 10), "stop thread never started")
        for _ in range(2):
            task.cancel()
            await asyncio.sleep(0.05)

        acquired_after_exit = []

        async def competing_lifecycle_operation():
            async with manager._lock:
                acquired_after_exit.append(exited.is_set())

        competitor = asyncio.ensure_future(competing_lifecycle_operation())
        try:
            await asyncio.sleep(0.2)
            self.assertFalse(exited.is_set())
            self.assertFalse(competitor.done(),
                             "another lifecycle operation took the lock while the stop thread was running")
            self.assertTrue(manager._lock.locked())
        finally:
            gate.set()
        await asyncio.wait_for(competitor, timeout=10)
        self.assertEqual(acquired_after_exit, [True])
        # Cancellation is preserved for the caller once the cleanup finished.
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=10)
        self.assertTrue(task.cancelled())
        self.assertFalse(manager._lock.locked())

    async def test_stop_tunnel_keeps_the_lock_through_two_cancellations(self):
        self._start_patches(self._fake_cloudflared(_URL_SCRIPT))
        manager = tunnel_module.CloudflareTunnelManager()
        await asyncio.wait_for(manager.start_tunnel(), timeout=15)
        spawned = self.children[-1]
        entered, gate, exited = self._gate_stop(manager)

        task = asyncio.ensure_future(manager.stop_tunnel())
        await self._assert_lock_held_until_thread_exits(manager, task, entered, gate, exited)
        self.assertIsNotNone(spawned.wait(timeout=10))
        self.assertEqual(manager.status, "stopped")
        self.assertIsNone(manager.pid)

    async def test_stale_stop_in_start_keeps_the_lock_through_two_cancellations(self):
        # start_tunnel first stops a stale restored cloudflared off the loop.
        self._start_patches(self._fake_cloudflared(_URL_SCRIPT))
        child, create_time = self._spawn_sleeper()
        manager = tunnel_module.CloudflareTunnelManager()
        manager.pid = child.pid
        manager.pid_create_time = create_time
        entered, gate, exited = self._gate_stop(manager)
        spawned_before = len(self.children)

        task = asyncio.ensure_future(manager.start_tunnel())
        await self._assert_lock_held_until_thread_exits(manager, task, entered, gate, exited)
        self.assertIsNotNone(child.wait(timeout=10))
        # The cancelled start did not go on to spawn a new cloudflared.
        self.assertEqual(len(self.children), spawned_before)
        self.assertIsNone(manager.pid)


if __name__ == "__main__":
    unittest.main()
