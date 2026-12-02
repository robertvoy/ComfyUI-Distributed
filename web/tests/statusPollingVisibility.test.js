import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { checkAllWorkerStatuses, installVisibilityPolling } from "../workerLifecycle.js";

describe("status polling across a short hidden period", () => {
    let originalDocument;
    let originalWindow;
    let listeners;
    let dispose;

    beforeEach(() => {
        vi.useFakeTimers();
        originalDocument = globalThis.document;
        originalWindow = globalThis.window;
        listeners = new Set();
        globalThis.window = { location: { origin: "http://127.0.0.1:8188" } };
        globalThis.document = {
            hidden: false,
            getElementById: () => null,
            addEventListener: (type, fn) => type === "visibilitychange" && listeners.add(fn),
            removeEventListener: (type, fn) => type === "visibilitychange" && listeners.delete(fn),
        };
    });

    afterEach(() => {
        dispose?.();
        dispose = undefined;
        vi.clearAllTimers();
        vi.useRealTimers();
        globalThis.document = originalDocument;
        globalThis.window = originalWindow;
    });

    function makeExtension(probeWorker) {
        return {
            panelElement: {},
            statusCheckTimeout: null,
            statusCheckAbortController: null,
            config: { workers: [] },
            api: { probeWorker: probeWorker || vi.fn().mockResolvedValue({ ok: true, queueRemaining: 0 }) },
            state: {
                setMasterStatus: vi.fn(),
                getMasterStatus: () => "online",
                getWorker: () => ({}),
            },
            isMasterParticipating: () => true,
        };
    }

    const setHidden = (hidden) => {
        document.hidden = hidden;
        listeners.forEach((fn) => fn());
    };

    it("refreshes immediately when the tab returns before the pending timer fires", async () => {
        const extension = makeExtension();
        dispose = installVisibilityPolling(extension);
        await checkAllWorkerStatuses(extension);
        expect(extension.api.probeWorker).toHaveBeenCalledTimes(1);

        // Hidden for one second only: the 5 s timer has not fired yet.
        setHidden(true);
        expect(extension.statusCheckTimeout).toBeNull();
        expect(vi.getTimerCount()).toBe(0);
        await vi.advanceTimersByTimeAsync(1000);

        setHidden(false);
        await vi.advanceTimersByTimeAsync(0);
        expect(extension.api.probeWorker).toHaveBeenCalledTimes(2);
        // Exactly one loop continues afterwards.
        expect(vi.getTimerCount()).toBe(1);
        await vi.advanceTimersByTimeAsync(5000);
        expect(extension.api.probeWorker).toHaveBeenCalledTimes(3);
        expect(vi.getTimerCount()).toBe(1);
    });

    it("does not start a second check when the tab returns during an in-flight check", async () => {
        let release;
        const probeWorker = vi.fn()
            .mockImplementationOnce(() => new Promise((resolve) => { release = resolve; }))
            .mockResolvedValue({ ok: true, queueRemaining: 0 });
        const extension = makeExtension(probeWorker);
        dispose = installVisibilityPolling(extension);

        const inFlight = checkAllWorkerStatuses(extension);
        setHidden(true);
        setHidden(false);
        await vi.advanceTimersByTimeAsync(0);
        expect(probeWorker).toHaveBeenCalledTimes(1);

        release({ ok: true, queueRemaining: 0 });
        await inFlight;
        // The finished check schedules the one follow-up timer.
        expect(vi.getTimerCount()).toBe(1);
        await vi.advanceTimersByTimeAsync(5000);
        expect(probeWorker).toHaveBeenCalledTimes(2);
        expect(vi.getTimerCount()).toBe(1);
    });
});
