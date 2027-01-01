import { api } from "../../scripts/api.js";
import { applyProbeResultToWorkerDot, findNodesByClass } from './workerUtils.js';
import { TIMEOUTS, NODE_CLASSES, generateUUID } from './constants.js';
import { checkSelection } from "./workerApproval.js";
import { checkAllWorkerStatuses } from './workerLifecycle.js';

export function setupInterceptor(extension) {
    api.queuePrompt = async (number, prompt, ...rest) => {
        if (extension.isEnabled) {
            const hasCollector = findNodesByClass(prompt.output, NODE_CLASSES.DISTRIBUTED_COLLECTOR).length > 0;
            const hasDistUpscale = findNodesByClass(prompt.output, NODE_CLASSES.UPSCALE_DISTRIBUTED).length > 0;

            const hasImageList = findNodesByClass(prompt.output, NODE_CLASSES.IMAGE_LIST_START).length > 0;

            if (hasCollector || hasDistUpscale || hasImageList) {
                const result = await executeParallelDistributed(extension, prompt, number, ...rest);
                // Immediate status check for instant feedback
                checkAllWorkerStatuses(extension);
                // Another check after a short delay to catch state changes
                setTimeout(() => checkAllWorkerStatuses(extension), TIMEOUTS.POST_ACTION_DELAY);
                return result;
            }
        }
        return extension.originalQueuePrompt(number, prompt, ...rest);
    };
}

// `number` and `queueArgs` are the caller's original queuePrompt arguments
// (queue position and options such as partial-execution targets). They only
// matter when execution falls back to the master's normal queue.
export async function executeParallelDistributed(extension, promptWrapper, number = 0, ...queueArgs) {
    const traceExecutionId = `exec_${Date.now()}_${generateUUID().slice(0, 6)}`;
    try {
        const hasImageList = findNodesByClass(promptWrapper.output, NODE_CLASSES.IMAGE_LIST_START).length > 0;
        // Legacy image-only pools cannot participate in an ordered Image List.
        const enabledWorkers = extension.enabledWorkers.filter(worker => !hasImageList ||
            worker.type !== "serverless" || worker.media_profile === "comfy-media-v1");
        if (!extension.enabledWorkers.length && extension.config?.workers?.some(w => w.enabled)) {
            throw new Error("No enabled worker has approval. Review permissions or turn workers off for master-only execution.");
        }
        if (enabledWorkers.length && extension.api.getConfig) {
            checkSelection(extension.config, await extension.api.getConfig(), enabledWorkers);
        }
        extension.log(`[exec:${traceExecutionId}] Starting distributed execution`, "debug");
        
        // Pre-flight health check on all enabled workers
        const activeWorkers = await performPreflightCheck(extension, enabledWorkers);
        
        if (hasImageList && activeWorkers.length === 0 && extension.config?.settings?.master_delegate_only) {
            throw new Error("Distributed Image List in orchestrator-only mode requires an active direct worker.");
        }

        if (enabledWorkers.some(w => w.type === "serverless" && !activeWorkers.includes(w))) {
            throw new Error("A selected paid pool is unavailable. Check its status or turn it off before running.");
        }

        // Case: Enabled workers but all offline
        if (!hasImageList && activeWorkers.length === 0 && enabledWorkers.length > 0) {
            extension.log("No active workers found. All enabled workers are offline.");
            if (extension.ui?.showToast) {
                extension.ui.showToast(extension.app, "error", "All Workers Offline", 
                    `${enabledWorkers.length} worker(s) enabled but all are offline or unreachable. Check worker connections and try again.`, 5000);
            }
            // Fall back to master-only execution, keeping the caller's queue
            // position (e.g. -1 for "queue front") and options.
            return extension.originalQueuePrompt(number, promptWrapper, ...queueArgs);
        }
        
        extension.log(`Pre-flight check: ${activeWorkers.length} of ${enabledWorkers.length} workers are active`, "debug");

        // Never fetch a saved callback from the browser. The server validates
        // remote return routes before preparing work and again on delivery.

        const queueResponse = await extension.api.queueDistributed({
            prompt: promptWrapper.output,
            workflow: promptWrapper.workflow,
            enabled_worker_ids: activeWorkers.map((worker) => worker.id),
            workers: activeWorkers.map((worker) => ({ id: worker.id })),
            client_id: api.clientId,
            delegate_master: Boolean(extension.config?.settings?.master_delegate_only),
            auto_prepare: true,
            trace_execution_id: traceExecutionId,
        });
        if (queueResponse?.prompt_id) {
            extension.log(
                `[exec:${traceExecutionId}] Distributed queue accepted by backend (prompt_id=${queueResponse.prompt_id}, workers=${queueResponse.worker_count ?? activeWorkers.length})`,
                "debug"
            );
            return queueResponse;
        }
        throw new Error(
            `[exec:${traceExecutionId}] Backend did not return a prompt_id for distributed queue.`
        );
    } catch (error) {
        extension.log(`[exec:${traceExecutionId}] Distributed execution failed: ${error.message}`, "error");
        if (extension.ui?.showToast) {
            extension.ui.showToast(extension.app, "error", "Distributed Failed", error.message, 5000);
        }
        return null;
    }
}

export async function performPreflightCheck(extension, workers) {
    if (workers.length === 0) return [];
    
    extension.log(`Performing pre-flight health check on ${workers.length} workers...`, "debug");
    const startTime = Date.now();
    
    const checkPromises = workers.map(async (worker) => {
        if (worker.type === "serverless") {
            try {
                const providerStatus = await extension.api.getServerlessStatus(worker.id);
                if (providerStatus?.ok) {
                    extension.log(`Serverless worker ${worker.name} is ready to scale`, "debug");
                    return { worker, active: true };
                }
                extension.log(`Serverless worker ${worker.name} is not ready: ${providerStatus?.message || "unavailable"}`, "debug");
                return { worker, active: false };
            } catch (error) {
                extension.log(`Serverless worker ${worker.name} status check failed: ${error.message}`, "debug");
                return { worker, active: false };
            }
        }

        try {
            const probeResult = await extension.api.probeWorker(worker.id, TIMEOUTS.STATUS_CHECK);

            if (probeResult.ok) {
                extension.log(`Worker ${worker.name} is active`, "debug");
                return { worker, active: true };
            } else {
                extension.log(`Worker ${worker.name} returned ${probeResult.status}`, "debug");
                return { worker, active: false };
            }
        } catch (error) {
            // A blocked browser request says nothing about worker availability.
            if (error?.name === 'DistributedGuardError') throw error;
            if (error?.name === 'AbortError') {
                extension.log(`Worker ${worker.name} pre-flight check timed out; assuming active`, "debug");
                return { worker, active: true, uncertain: true };
            }
            extension.log(`Worker ${worker.name} is offline or unreachable: ${error.message}`, "debug");
            return { worker, active: false };
        }
    });
    
    const results = await Promise.all(checkPromises);
    const activeWorkers = results.filter(r => r.active).map(r => r.worker);
    
    const elapsed = Date.now() - startTime;
    extension.log(`Pre-flight check completed in ${elapsed}ms. Active workers: ${activeWorkers.length}/${workers.length}`, "debug");
    
    // Update UI status indicators for inactive workers
    results.filter(r => !r.active).forEach(r => {
        applyProbeResultToWorkerDot(r.worker.id, { ok: false });
    });
    
    return activeWorkers;
}