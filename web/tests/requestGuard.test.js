import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { createApiClient } from '../apiClient.js';

const base = 'http://localhost:8188';
const bootstrap = `${base}/distributed/request-token`;
const header = 'X-Distributed-Token';
const old = 'f'.repeat(64);
const fresh = 'a'.repeat(64);
const ok = data => Response.json(data);
const refused = () => Response.json({ message: 'refresh' }, {
    status: 403, headers: { 'X-Distributed-Guard': 'invalid-token' },
});

beforeEach(() => {
    vi.stubGlobal('fetch', vi.fn());
    vi.spyOn(console, 'log').mockImplementation(() => {});
});
afterEach(() => { vi.unstubAllGlobals(); vi.restoreAllMocks(); });

describe('Distributed request protection', () => {
    it('shares one in-memory lookup across writes and probes, never attaching tokens to reads', async () => {
        const client = createApiClient(base);
        fetch.mockImplementation(async url => url === bootstrap ? ok({ token: old }) : ok({ exec_info: { queue_remaining: 0 } }));
        await client.getConfig();
        expect(fetch).toHaveBeenCalledTimes(1);
        expect(fetch.mock.calls[0][1].headers[header]).toBeUndefined();
        await Promise.all([client.startTunnel(), client.updateSetting('debug', true), client.probeWorker('1')]);
        expect(fetch.mock.calls.filter(([url]) => url === bootstrap)).toHaveLength(1);
        expect(fetch.mock.calls[1][1]).toMatchObject({
            mode: 'same-origin', redirect: 'error', cache: 'no-store', headers: { 'X-Distributed-Request': '1' },
        });
        for (const [url, options] of fetch.mock.calls.slice(2)) {
            expect(options).toMatchObject({ method: 'POST', mode: 'same-origin', redirect: 'error', headers: { [header]: old } });
            expect(url + options.body).not.toContain(old);
        }
        expect(fetch).toHaveBeenCalledTimes(5);
    });
    it('refreshes only a pre-handler rejection, preserving the exact queue request', async () => {
        const client = createApiClient(base);
        fetch.mockResolvedValueOnce(ok({ token: old })).mockResolvedValueOnce(refused())
            .mockResolvedValueOnce(ok({ token: fresh })).mockResolvedValueOnce(ok({ prompt_id: 'new' }));
        expect(await client.queueDistributed({ trace_execution_id: 'job' })).toEqual({ prompt_id: 'new' });
        const [get, a, refresh, b] = fetch.mock.calls;
        expect([get[0], refresh[0]]).toEqual([bootstrap, bootstrap]);
        expect(a[1].headers[header]).toBe(old);
        expect(b[1].headers).toMatchObject({ [header]: fresh, 'X-Idempotency-Key': 'job' });
        expect(a[1].body).toBe(b[1].body);
    });
    it('limits refresh to once even if the new token is rejected', async () => {
        fetch.mockImplementation(async url => url === bootstrap ? ok({ token: old }) : refused());
        await expect(createApiClient(base).launchWorker('1')).rejects.toMatchObject({ status: 403 });
        expect(fetch).toHaveBeenCalledTimes(4);
    });
    it.each([403, 429, 500, 'network'])('never replays a queue on %s', async status => {
        fetch.mockResolvedValueOnce(ok({ token: old }));
        if (status === 'network') fetch.mockRejectedValueOnce(new TypeError('lost response'));
        else fetch.mockResolvedValueOnce(Response.json({ message: 'failed' }, { status }));
        await expect(createApiClient(base).queueDistributed({})).rejects.toThrow();
        expect(fetch).toHaveBeenCalledTimes(2);
    });
    it('never sends an unguarded write on a missing or malformed bootstrap and can recover later', async () => {
        const client = createApiClient(base);
        fetch.mockResolvedValueOnce(ok({ token: '' })).mockResolvedValueOnce(ok({ token: fresh }))
            .mockResolvedValueOnce(ok({ ok: true }));
        await expect(client.stopWorker('1')).rejects.toThrow(/request token/i);
        expect(fetch).toHaveBeenCalledTimes(1);
        await client.stopWorker('1');
        expect(fetch.mock.calls[2][1].headers[header]).toBe(fresh);
    });
});
