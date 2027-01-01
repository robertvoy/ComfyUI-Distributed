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
    peer_token = 'a' * 64
    token_path = '/distributed/request-token'
    mode = 'ok'
    seen_headers = []

    async def endpoint(request):
        requests.append(request.path)
        seen_headers.append((request.path, request.headers.get('X-Distributed-Token')))
        if request.path == token_path:
            assert request.headers.get('X-Distributed-Request') == '1'
            if mode == 'legacy':
                raise web.HTTPNotFound()
            if mode == 'redirect':
                raise web.HTTPFound('/not-allowed')
            if mode == 'invalid':
                return web.json_response({'token': 'not a token'})
            if mode == 'oversize':
                return web.json_response({'token': peer_token, 'padding': 'x' * 4096})
            if mode == 'revoke':
                owner.unlink()
            return web.json_response({'token': peer_token})
        if request.path == '/prompt' and mode == 'denied':
            raise web.HTTPForbidden()
        if request.path == "/move":
            raise web.HTTPFound("/not-allowed")
        if request.path in ('/ws', '/distributed/worker_ws'):
            socket = web.WebSocketResponse()
            await socket.prepare(request)
            await socket.close()
            return socket
        return web.json_response({"exec_info": {"queue_remaining": 0}})

    async def run():
        nonlocal mode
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
            assert requests == ["/prompt", "/ws", "/move", token_path, "/distributed/job_complete"]
            assert seen_headers[-1][1] == peer_token
            assert all(token is None for _, token in seen_headers[:-1])
            await (await session.ws_connect(url.replace('http:', 'ws:') + '/distributed/worker_ws')).close()
            assert seen_headers[-1] == ('/distributed/worker_ws', peer_token)
            async with session.delete(url + '/distributed/image-list/item/id') as result:
                assert result.status == 200
            assert seen_headers[-1] == ('/distributed/image-list/item/id', peer_token)
            async with session.post(url + '/prompt') as result:
                assert result.status == 200
            assert seen_headers[-1] == ('/prompt', None)
            for mode in ('legacy', 'redirect', 'invalid', 'oversize'):
                with pytest.raises(ValueError):
                    await session.post(url + '/distributed/check_file')
                assert requests[-1] == token_path
            mode = 'denied'
            with pytest.raises(ValueError, match='refused'):
                await network.probe_worker(url, check_guard=True)
            mode = 'legacy'
            with pytest.raises(ValueError, match='upgrade'):
                await network.probe_worker(url, check_guard=True)
            mode = 'revoke'
            with pytest.raises(policy.WorkerPermissionError):
                await callback.post(url + '/distributed/job_complete')
            assert requests[-1] == token_path and requests.count('/distributed/job_complete') == 1
            assert '/not-allowed' not in requests
            owner.touch(mode=0o600)
            owner.write_text(json.dumps(dict(doc, callbacks=[url])))
            before = list(requests)
            cfg["workers"] = [dict(worker, port=8188 if port != 8188 else 8189)]
            with pytest.raises(ValueError):
                network.build_worker_url(worker)
            with pytest.raises(ValueError):
                await session.post(url + "/prompt")
            owner.unlink()
            with pytest.raises(ValueError):
                await callback.post(url + "/distributed/job_complete")
            assert requests == before
        finally:
            await network.cleanup_client_session()
            await server.cleanup()

    asyncio.run(run())