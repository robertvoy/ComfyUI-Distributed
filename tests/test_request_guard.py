"""The guard must run before any body reader, job admission or WS upgrade."""
import re
from types import SimpleNamespace

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer, make_mocked_request
import unittest


FETCH = {"X-Distributed-Request": "1"}
TOKEN = "X-Distributed-Token"
PATH = "/distributed/request-token"


def guarded_app(calls):
    from utils.request_guard import install_request_guard

    @web.middleware
    async def permissive_cors(request, handler):
        response = await handler(request)
        response.headers['Access-Control-Allow-Origin'] = '*'
        return response

    app = web.Application(middlewares=[permissive_cors])
    routes = web.RouteTableDef()
    install_request_guard(SimpleNamespace(app=app, routes=routes))

    async def handler(request):
        calls.append(request.path)
        return web.json_response({"ok": True})

    for method, path in (("POST", "/distributed/queue"), ("DELETE", "/distributed/image-list/item/{id}"),
                         ("GET", "/distributed/worker_ws"), ("GET", "/distributed/config"),
                         ("PATCH", "/distributed/new-control"), ("POST", "/prompt")):
        routes.route(method, path)(handler)
    # PromptServer mirrors every registered route under /api.
    app.add_routes([web.route(r.method, "/api" + r.path, r.handler, **r.kwargs) for r in routes])
    app.add_routes(routes)
    return TestClient(TestServer(app))


class RequestGuardTests(unittest.IsolatedAsyncioTestCase):
    async def test_token_is_local_to_the_running_server_and_never_cached(self):
        async with guarded_app([]) as first, guarded_app([]) as second:
            assert (await first.get(PATH)).status == 403
            response = await first.get(PATH, headers=FETCH)
            assert response.status == 200 and response.headers['Cache-Control'] == 'no-store'
            token = (await response.json())['token']
            assert re.fullmatch(r'[0-9a-f]{64}', token)
            assert (await (await first.get('/api' + PATH, headers=FETCH)).json())['token'] == token
            assert (await (await second.get(PATH, headers=FETCH)).json())['token'] != token
            stale = await second.post('/distributed/queue', headers={TOKEN: token})
            assert stale.status == 403 and stale.headers['X-Distributed-Guard'] == 'invalid-token'
            assert token not in await stale.text()

    async def test_no_unguarded_writes_or_upgrades_in_either_namespace(self):
        calls = []
        async with guarded_app(calls) as client:
            token = (await (await client.get(PATH, headers=FETCH)).json())['token']
            for prefix in ('', '/api'):
                for method, path in (('POST', '/queue'), ('DELETE', '/image-list/item/abc'),
                                     ('GET', '/worker_ws'), ('PATCH', '/new-control')):
                    url = prefix + '/distributed' + path
                    before = list(calls)
                    for headers in ({}, {TOKEN: 'wrong'}, [(TOKEN, token), (TOKEN, token)]):
                        result = await client.request(method, url, headers=headers)
                        assert result.status == 403 and result.headers['X-Distributed-Guard'] == 'invalid-token'
                        assert calls == before
                    assert (await client.request(method, url, headers={TOKEN: token})).status == 200
                    assert calls == [*before, url]
                assert (await client.get(prefix + '/distributed/config')).status == 200
                assert (await client.post(prefix + '/prompt')).status == 200

    async def test_cross_origin_cannot_obtain_or_use_a_token_even_with_cors(self):
        calls = []
        async with guarded_app(calls) as client:
            site = str(client.make_url('/').origin())
            own = [('Origin', site), ('Sec-Fetch-Site', 'same-origin')]
            token = (await (await client.get(PATH, headers=[*FETCH.items(), *own])).json())['token']
            for browser in ([('Origin', 'null')], [('Origin', 'http://unrelated.invalid')],
                            [('Origin', 'http://127.0.0.1:1')], [('Origin', site + '/path')],
                            [('Origin', site), ('Origin', 'https://elsewhere.invalid')],
                            [('Origin', site), ('Sec-Fetch-Site', 'same-site')],
                            [('Sec-Fetch-Site', 'cross-site')], [('Sec-Fetch-Site', 'none')],
                            [('Sec-Fetch-Site', 'same-origin'), ('Sec-Fetch-Site', 'cross-site')],
                            [('Origin', 'https://foreign.invalid'), ('X-Forwarded-Host', 'foreign.invalid')]):
                read = await client.get(PATH, headers=[*FETCH.items(), *browser])
                assert read.headers['Access-Control-Allow-Origin'] == '*'
                assert read.status == 403 and token not in await read.text()
                write = await client.post('/distributed/queue', headers=[(TOKEN, token), *browser])
                assert write.status == 403 and 'X-Distributed-Guard' not in write.headers
                assert not calls
            assert (await client.post('/distributed/queue', headers=[(TOKEN, token), *own])).status == 200
            assert calls == ['/distributed/queue']


def test_origin_includes_scheme_port_and_host_not_forwarded_headers():
    from utils.request_guard import same_origin

    def matches(host, origin, **headers):
        return same_origin(make_mocked_request('POST', '/distributed/queue',
                           headers={'Host': host, 'Origin': origin, **headers}))
    assert matches('HOST.local:80', 'http://host.local')
    assert matches('[::1]:8188', 'http://[::1]:8188')
    assert not matches('host.local:8188', 'http://host.local')
    assert not matches('host.local', 'https://host.local', **{'X-Forwarded-Proto': 'https'})
    assert not matches('host.local', 'http://user@host.local')
    assert not matches('host.local', 'http://host.local:bad')
    # TLS termination is safe with a preserved Host and browser same-origin metadata.
    assert matches('host.local', 'https://host.local', **{'Sec-Fetch-Site': 'same-origin'})
    assert not matches('host.local:8188', 'https://host.local', **{'Sec-Fetch-Site': 'same-origin'})
