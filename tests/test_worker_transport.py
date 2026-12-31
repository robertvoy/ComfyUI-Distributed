"""Exercise the actual pooled HTTP and WebSocket transport on loopback only."""
import asyncio
import importlib
import json
from pathlib import Path
import sys
import types

import aiohttp
from aiohttp import web
import pytest


def test_network_denial_before_contact_and_no_redirects(tmp_path, monkeypatch):
    pkg = types.ModuleType("policy_transport")
    pkg.__path__ = [str(Path(__file__).parents[1] / "utils")]
    monkeypatch.setitem(sys.modules, pkg.__name__, pkg)
    monkeypatch.setitem(sys.modules, "server", types.SimpleNamespace())
    policy = importlib.import_module("policy_transport.worker_policy")
    network = importlib.import_module("policy_transport.network")
    config = importlib.import_module("policy_transport.config")
    owner = tmp_path / "policy.json"
    monkeypatch.setenv("COMFYUI_DISTRIBUTED_POLICY", str(owner))
    requests = []

    async def endpoint(request):
        requests.append(request.path)
        if request.path == "/move":
            raise web.HTTPFound("/not-allowed")
        if request.path == "/ws":
            socket = web.WebSocketResponse()
            await socket.prepare(request)
            await socket.close()
            return socket
        return web.json_response({"exec_info": {"queue_remaining": 0}})

    async def run():
        app = web.Application()
        app.router.add_route("*", "/{path:.*}", endpoint)
        server = web.AppRunner(app)
        await server.setup()
        try:
            site = web.TCPSite(server, "127.0.0.1", 0)
            await site.start()
            port = server.addresses[0][1]
            worker = dict(type="remote", id="lan", host="127.0.0.1", port=port, enabled=True)
            cfg = {"workers": [worker]}
            monkeypatch.setattr(config, "load_config", lambda: cfg)
            url = f"http://127.0.0.1:{port}"
            session = await network.get_client_session()
            callback = await network.get_client_session(purpose="callback")
            with pytest.raises(ValueError):
                network.build_worker_url(worker)
            assert await network.probe_worker(url) is None
            with pytest.raises(ValueError):
                await session.ws_connect(url + "/ws")
            assert requests == []
            owner.touch(mode=0o600)
            doc = dict(version=1, workers=[policy.profile(worker)])
            owner.write_text(json.dumps(doc))
            assert await network.probe_worker(network.build_worker_url(worker))
            await (await session.ws_connect(url + "/ws")).close()
            with pytest.raises(ValueError, match="redirect"):
                await session.get(url + "/move")
            with pytest.raises(ValueError):
                await callback.post(url + "/distributed/job_complete")
            assert requests == ["/prompt", "/ws", "/move"]
            # A managed tunnel authorises issuing only its live URL. It is
            # never a blanket grant to a Pod sending results to the master.
            status = {"status": "running", "public_url": url}
            manager = types.SimpleNamespace(get_status=lambda: status)
            monkeypatch.setitem(sys.modules, "policy_transport.cloudflare",
                                types.SimpleNamespace(cloudflare_tunnel_manager=manager))
            owner.write_text(json.dumps(dict(doc, allow_tunnel=True)))
            pod = dict(id="pod", type="cloud", host="example.proxy.runpod.net", port=443)
            master = {"master": {"host": url}}
            assert network.build_master_callback_url(pod, master, object()) == url
            with pytest.raises(policy.WorkerPermissionError):
                await callback.post(url + "/distributed/job_complete")
            status["status"] = "stopped"
            with pytest.raises(policy.WorkerPermissionError):
                network.build_master_callback_url(pod, master, object())
            owner.write_text(json.dumps(dict(doc, callbacks=[url])))
            async with callback.post(url + "/distributed/job_complete") as result:
                assert result.status == 200
            cfg["workers"] = [dict(worker, port=8188 if port != 8188 else 8189)]
            with pytest.raises(ValueError):
                network.build_worker_url(worker)
            with pytest.raises(ValueError):
                await session.post(url + "/prompt")
            owner.unlink()
            with pytest.raises(ValueError):
                await callback.post(url + "/distributed/job_complete")
            assert requests == ["/prompt", "/ws", "/move", "/distributed/job_complete"]
        finally:
            await network.cleanup_client_session()
            await server.cleanup()

    asyncio.run(run())