import { TIMEOUTS } from './constants.js';
import { normalizeWorkerUrl } from './urlUtils.js';

// A 4xx answer (bad request, not found, conflict...) will not change on retry;
// 408 and 429 are the client-side statuses worth retrying.
function isRetryableError(error) {
    const status = error?.status;
    if (!Number.isInteger(status)) return true; // network failure, timeout, bad JSON
    return status >= 500 || status === 408 || status === 429;
}

async function errorFromResponse(response) {
    const body = await response.json().catch(() => ({}));
    const message = body.message
        || body.error
        || (Array.isArray(body.errors) ? body.errors.join('; ') : null)
        || `HTTP ${response.status}`;
    const error = new Error(message);
    error.status = response.status;
    return error;
}

function guardError(message) {
    return Object.assign(new Error(message), { name: 'DistributedGuardError' });
}

async function fetchToken(baseUrl) {
    const response = await fetch(`${baseUrl}/distributed/request-token`, {
        headers: { 'X-Distributed-Request': '1' },
        cache: 'no-store', mode: 'same-origin', redirect: 'error',
        signal: AbortSignal.timeout(5000),
    });
    if (!response.ok) throw new Error('Request token unavailable');
    const { token } = await response.json();
    if (typeof token !== 'string' || !/^[a-f0-9]{64}$/.test(token)) throw new Error('Invalid request token');
    return token;
}

export function createApiClient(baseUrl) {
    const normalizedBaseUrl = normalizeWorkerUrl(baseUrl);
    // Share concurrent lookups, not a probe's cancellation signal. Never
    // persist the token or attach it to requests to a worker or provider.
    let pendingToken;
    async function send(path, options) {
        const url = `${normalizedBaseUrl}${path}`;
        const init = { ...options, redirect: 'error', mode: 'same-origin' };
        if (!init.method || init.method === 'GET') return fetch(url, init);
        for (let attempt = 0; attempt < 2; attempt++) {
            const current = pendingToken ??= fetchToken(normalizedBaseUrl).catch(() => {
                pendingToken = null;
                throw guardError('Cannot obtain a Distributed request token. Check the ComfyUI address and refresh the page.');
            });
            const token = await current;
            init.signal?.throwIfAborted();
            const response = await fetch(url, {
                ...init, headers: { ...init.headers, 'X-Distributed-Token': token },
            });
            // Only this header proves that no handler ran. Never replay a
            // queue after a timeout, an ordinary 403 or an ambiguous response.
            if (response.status !== 403 || response.headers?.get('X-Distributed-Guard') !== 'invalid-token') {
                return response;
            }
            if (current === pendingToken) pendingToken = null;
            if (attempt === 1) return response;
        }
    }

    const request = async (
        endpoint,
        options = {},
        { retries = TIMEOUTS.MAX_RETRIES, retry = true, redactErrors = false } = {},
    ) => {
        const maxAttempts = retry && (!options.method || options.method === 'GET') ? retries : 1;
        let lastError;
        let delay = TIMEOUTS.RETRY_DELAY; // Initial delay for exponential backoff

        for (let attempt = 0; attempt < maxAttempts; attempt++) {
            try {
                const headers = {
                    'Content-Type': 'application/json',
                    ...(options.headers || {}),
                };
                const response = await send(endpoint, { ...options, headers });
                
                if (!response.ok) {
                    throw await errorFromResponse(response);
                }

                return await response.json();
            } catch (error) {
                lastError = error;
                console.log(`API Error (attempt ${attempt + 1}/${maxAttempts}): ${endpoint} - ${redactErrors ? "[redacted]" : error.message}`);
                if (!isRetryableError(error)) {
                    break;
                }
                if (attempt < maxAttempts - 1) {
                    await new Promise(resolve => setTimeout(resolve, delay));
                    delay *= 2; // Exponential backoff
                }
            }
        }
        throw lastError;
    };

    return {
        // Config endpoints
        async getConfig() {
            return request('/distributed/config');
        },
        
        async updateWorker(workerId, data) {
            const apiKey = data?.api_key;
            try {
                return await request('/distributed/config/update_worker', {
                    method: 'POST',
                    body: JSON.stringify({ worker_id: workerId, ...data })
                }, { retry: false, redactErrors: Boolean(apiKey) });
            } catch (error) {
                if (apiKey && typeof error?.message === "string") {
                    error.message = error.message.split(apiKey).join("[redacted]");
                }
                throw error;
            }
        },

        async testServerlessWorker(workerId) {
            return request('/distributed/serverless/test', {
                method: 'POST',
                body: JSON.stringify({ worker_id: workerId }),
            }, { retry: false });
        },

        async getServerlessStatus(workerId) {
            return request(`/distributed/serverless/status/${encodeURIComponent(workerId)}`);
        },

        async cancelServerlessWorker(workerId) {
            return request('/distributed/serverless/cancel', {
                method: 'POST',
                body: JSON.stringify({ worker_id: workerId }),
            }, { retry: false });
        },
        
        async deleteWorker(workerId) {
            return request('/distributed/config/delete_worker', {
                method: 'POST',
                body: JSON.stringify({ worker_id: workerId })
            }, { retry: false });
        },
        
        async updateSetting(key, value) {
            return request('/distributed/config/update_setting', {
                method: 'POST',
                body: JSON.stringify({ key, value })
            }, { retry: false });
        },
        
        async updateMaster(data) {
            return request('/distributed/config/update_master', {
                method: 'POST',
                body: JSON.stringify(data)
            }, { retry: false });
        },
        
        // Worker management endpoints
        async launchWorker(workerId) {
            return request('/distributed/launch_worker', {
                method: 'POST',
                body: JSON.stringify({ worker_id: workerId })
            }, { retry: false });
        },
        
        async stopWorker(workerId) {
            return request('/distributed/stop_worker', {
                method: 'POST',
                body: JSON.stringify({ worker_id: workerId })
            }, { retry: false });
        },
        
        async getManagedWorkers() {
            return request('/distributed/managed_workers');
        },
        
        async getWorkerLog(workerId, lines = 1000) {
            return request(`/distributed/worker_log/${workerId}?lines=${lines}`);
        },

        async getRemoteWorkerLog(workerId, lines = 300) {
            return request(`/distributed/remote_worker_log/${workerId}?lines=${lines}`);
        },
        
        async clearLaunchingFlag(workerId) {
            return request('/distributed/worker/clear_launching', {
                method: 'POST',
                body: JSON.stringify({ worker_id: workerId })
            }, { retry: false });
        },
        
        async queueDistributed(payload) {
            return request('/distributed/queue', {
                method: 'POST',
                headers: {
                    ...(payload?.trace_execution_id
                        ? { 'X-Idempotency-Key': payload.trace_execution_id }
                        : {}),
                },
                body: JSON.stringify(payload)
            }, { retry: false });
        },

        async probeWorker(workerId, timeoutMs = TIMEOUTS.STATUS_CHECK, signal = null) {
            const master = workerId === null;
            const controller = new AbortController();
            const timeoutId = setTimeout(() => controller.abort(), timeoutMs);
            const effectiveSignal = signal
                ? AbortSignal.any([controller.signal, signal])
                : controller.signal;
            try {
                const path = master ? '/prompt' : '/distributed/worker_action';
                const response = await send(path, {
                    method: master ? 'GET' : 'POST',
                    ...(!master && {
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ worker_id: String(workerId), action: 'probe' }),
                    }),
                    cache: 'no-store',
                    signal: effectiveSignal,
                });

                if (!master && (response.status === 401 || response.status === 403)) {
                    throw guardError((await errorFromResponse(response)).message);
                }
                if (!response.ok) {
                    return { ok: false, status: response.status, queueRemaining: null };
                }

                let data;
                try {
                    data = await response.json();
                } catch {
                    return { ok: false, status: response.status, queueRemaining: null };
                }

                if (!data || typeof data !== "object" || Array.isArray(data)) {
                    return { ok: false, status: response.status, queueRemaining: null };
                }

                const execInfo = data.exec_info;
                if (!execInfo || typeof execInfo !== "object" || Array.isArray(execInfo)) {
                    return { ok: false, status: response.status, queueRemaining: null };
                }

                const rawQueueRemaining = execInfo.queue_remaining;
                const queueRemaining = Number(rawQueueRemaining);
                if (!Number.isFinite(queueRemaining)) {
                    return { ok: false, status: response.status, queueRemaining: null };
                }

                return {
                    ok: true,
                    status: response.status,
                    queueRemaining: Math.max(0, queueRemaining),
                };
            } finally {
                clearTimeout(timeoutId);
            }
        },

        async workerAction(workerId, action) {
            return request('/distributed/worker_action', {
                method: 'POST', body: JSON.stringify({ worker_id: String(workerId), action }),
            }, { retry: false });
        },
        
        // Network info
        async getNetworkInfo() {
            return request('/distributed/network_info');
        },
        
        // Cloudflare tunnel management
        async startTunnel() {
            return request('/distributed/tunnel/start', {
                method: 'POST',
                body: JSON.stringify({})
            }, { retry: false });
        },

        async stopTunnel() {
            return request('/distributed/tunnel/stop', {
                method: 'POST',
                body: JSON.stringify({})
            }, { retry: false });
        },

        async getTunnelStatus() {
            return request('/distributed/tunnel/status');
        }
    };
}