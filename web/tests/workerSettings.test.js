import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { addNewWorker, isRemoteWorker, parseLegacyExtraArgs, getLocalSettingsFromWorker } from "../workerSettings.js";


describe("legacy extra_args parsing", () => {
    it("maps only exact whitespace-separated supported tokens", () => {
        const parsed = parseLegacyExtraArgs("  --listen\t--lowvram\n--disable-smart-memory  ");
        expect(parsed.allow_lan).toBe(true);
        expect(parsed.vram_mode).toBe("lowvram");
        expect(parsed.disable_smart_memory).toBe(true);
        expect(parsed.unsupported).toEqual([]);
        expect(parsed.ambiguous).toBe(false);
        expect(parsed.hasWarning).toBe(false);

        expect(parseLegacyExtraArgs("--listen --normalvram").vram_mode).toBe("normalvram");
        expect(parseLegacyExtraArgs("--highvram").vram_mode).toBe("highvram");
        expect(parseLegacyExtraArgs("--novram").vram_mode).toBe("novram");
    });

    it("defaults to safe values and does not guess at unsupported syntax", () => {
        expect(parseLegacyExtraArgs("")).toMatchObject({
            allow_lan: false, vram_mode: "default", disable_smart_memory: false,
            unsupported: [], ambiguous: false, hasWarning: false,
        });
        for (const value of ["--listen=true", "\"--listen\"", "--lowvram-extra", "--PREVIEW"]) {
            const parsed = parseLegacyExtraArgs(value);
            expect(parsed.hasWarning).toBe(true);
            expect(parsed.allow_lan).toBe(false);
            expect(parsed.vram_mode).toBe("default");
            expect(parsed.unsupported).toEqual([value]);
        }
        const mixed = parseLegacyExtraArgs("--listen --preview-method auto");
        expect(mixed.allow_lan).toBe(true);
        expect(mixed.unsupported).toEqual(["--preview-method", "auto"]);
        expect(mixed.hasWarning).toBe(true);
    });

    it("asks before clearing duplicate or mixed typed and legacy options", () => {
        expect(parseLegacyExtraArgs("--listen --listen").hasWarning).toBe(true);
        expect(parseLegacyExtraArgs("--lowvram --lowvram").hasWarning).toBe(true);
        expect(getLocalSettingsFromWorker({allow_lan: false, extra_args: "--listen"}).legacyWarning).toBe(true);
        expect(getLocalSettingsFromWorker({vram_mode: "default", extra_args: "--novram"}).legacyWarning).toBe(true);
        expect(getLocalSettingsFromWorker({allow_lan: false, extra_args: "--novram"}).legacyWarning).toBe(false);
    });

    it("flags conflicting VRAM flags as ambiguous", () => {
        const parsed = parseLegacyExtraArgs("--lowvram --highvram");
        expect(parsed.ambiguous).toBe(true);
        expect(parsed.vram_mode).toBe("default");
        expect(parsed.hasWarning).toBe(true);
    });
});


describe("workerSettings remote classification", () => {
    let originalWindow;

    beforeEach(() => {
        originalWindow = globalThis.window;
        globalThis.window = {
            location: {
                hostname: "127.0.0.1",
            },
        };
    });

    afterEach(() => {
        globalThis.window = originalWindow;
    });

    it("treats explicit local worker type as local even with non-local host", () => {
        const worker = { type: "local", host: "192.168.1.50" };
        expect(isRemoteWorker({}, worker)).toBe(false);
    });

    it("treats explicit remote worker type as remote", () => {
        const worker = { type: "remote", host: "127.0.0.1" };
        expect(isRemoteWorker({}, worker)).toBe(true);
    });

    it("treats cloud worker type as remote", () => {
        const worker = { type: "cloud", host: "worker.example.com" };
        expect(isRemoteWorker({}, worker)).toBe(true);
    });

    it("falls back to host heuristic for legacy workers", () => {
        expect(isRemoteWorker({}, { host: "127.0.0.1" })).toBe(false);
        expect(isRemoteWorker({}, { host: "worker.example.com" })).toBe(true);
    });
});

describe("addNewWorker GPU availability guard", () => {
    it("falls back to a disabled remote worker when no local CUDA device is available", async () => {
        const toastAdd = vi.fn();
        const updateWorker = vi.fn().mockResolvedValue({});
        const stateUpdateWorker = vi.fn();
        const extension = {
            cudaDeviceCount: 1,
            masterCudaDevice: 0,
            panelElement: null,
            config: {
                workers: [],
                master: { cuda_device: 0 },
            },
            api: { updateWorker },
            state: { updateWorker: stateUpdateWorker, setWorkerExpanded: vi.fn() },
            app: { extensionManager: { toast: { add: toastAdd } } },
        };

        await addNewWorker(extension);

        expect(updateWorker).toHaveBeenCalledTimes(1);
        expect(updateWorker.mock.calls[0][1]).toEqual(
            expect.objectContaining({
                type: "remote",
                enabled: false,
                cuda_device: null,
                host: "",
            })
        );
        expect(extension.config.workers).toHaveLength(1);
        expect(extension.config.workers[0]).toEqual(
            expect.objectContaining({
                type: "remote",
                enabled: false,
                cuda_device: null,
                host: "",
            })
        );
        expect(stateUpdateWorker).toHaveBeenCalledWith(
            expect.any(String),
            expect.objectContaining({ enabled: false })
        );
        expect(toastAdd).toHaveBeenCalledWith(
            expect.objectContaining({
                severity: "warn",
                summary: "Remote Worker Added",
            })
        );
    });

    it("assigns the first free local CUDA device when adding a worker", async () => {
        const toastAdd = vi.fn();
        const updateWorker = vi.fn().mockResolvedValue({});
        const stateUpdateWorker = vi.fn();
        const setWorkerExpanded = vi.fn();
        const extension = {
            cudaDeviceCount: 3,
            masterCudaDevice: 0,
            panelElement: null,
            config: {
                workers: [
                    { id: "w-existing", type: "local", port: 8189, cuda_device: 1, enabled: true },
                ],
                master: { cuda_device: 0 },
            },
            api: { updateWorker },
            state: { updateWorker: stateUpdateWorker, setWorkerExpanded },
            app: { extensionManager: { toast: { add: toastAdd } } },
        };

        await addNewWorker(extension);

        expect(updateWorker).toHaveBeenCalledTimes(1);
        expect(updateWorker.mock.calls[0][1]).toEqual(
            expect.objectContaining({
                cuda_device: 2,
                type: "local",
                host: "localhost",
                extra_args: "",
                allow_lan: false,
                vram_mode: "default",
                disable_smart_memory: false,
            })
        );
    });
});