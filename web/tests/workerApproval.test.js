import { describe, expect, it, vi } from 'vitest';
import { createApiClient } from '../apiClient.js';
import { approvedWorkers, checkSelection, labelFor } from '../workerApproval.js';

const worker = { id: 'gpu', type: 'local', enabled: true, port: 8191 };
const entry = { id: 'gpu', state: 'ready', approved: true, target: 'http://127.0.0.1:8191' };
const config = { workers: [worker], worker_policy: { workers: [entry] } };

describe('owner approval', () => {
    it('filters drafts and reports permission separately from enabled state', () => {
        expect(approvedWorkers({ workers: [worker] })).toEqual([]);
        expect(approvedWorkers(config)).toEqual([worker]);
        expect(labelFor(config, { ...worker, enabled: false })).toBe('Off');
        expect(labelFor(config, { id: 'other' })).toBe('Needs approval');
    });
    it('stale tabs cannot send selected work after revocation, disable or replacement', () => {
        for (const current of [
            { ...config, worker_policy: { workers: [] } },
            { ...config, workers: [{ ...worker, enabled: false }] },
            { ...config, worker_policy: { workers: [{ ...entry, target: 'http://127.0.0.1:8192' }] } },
        ]) expect(() => checkSelection(config, current, [worker])).toThrow(/refresh/i);
        expect(() => checkSelection(config, config, [worker])).not.toThrow();
    });
    it('routes direct probes through the master by ID without following redirects', async () => {
        const fetch = vi.fn()
            .mockResolvedValueOnce(Response.json({ token: 'a'.repeat(64) }))
            .mockResolvedValue({ ok: true, status: 200, json: async () => ({ exec_info: { queue_remaining: 0 } }) });
        vi.stubGlobal('fetch', fetch);
        try {
            await createApiClient('http://master').probeWorker('gpu');
            expect(fetch).toHaveBeenCalledWith('http://master/distributed/worker_action', expect.objectContaining({
                method: 'POST', redirect: 'error', body: JSON.stringify({ worker_id: 'gpu', action: 'probe' }),
            }));
        } finally { vi.unstubAllGlobals(); }
    });
});
