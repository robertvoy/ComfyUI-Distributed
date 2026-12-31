// Status only. This panel cannot install grants or authorise a destination.
export function approval(config, worker) {
    return config?.worker_policy?.workers?.find(row => row.id === String(worker.id));
}

export function approvedWorkers(config) {
    return (config?.workers || []).filter(w => w.enabled && approval(config, w)?.approved);
}

export function labelFor(config, worker) {
    const entry = approval(config, worker);
    if (entry?.state === 'review') return 'Settings need review';
    if (!entry?.approved) return 'Needs approval';
    return worker.enabled ? 'Ready' : 'Off';
}

export function checkSelection(previous, current, selected) {
    const enabled = approvedWorkers(current);
    for (const worker of selected) {
        const fresh = enabled.find(w => String(w.id) === String(worker.id));
        if (!fresh || fresh.type !== worker.type || fresh.media_profile !== worker.media_profile ||
            approval(previous, worker)?.target !== approval(current, fresh)?.target) {
            throw new Error('Worker settings or permissions changed. Refresh the Distributed panel before queuing.');
        }
    }
}

function element(tag, text) {
    const node = document.createElement(tag);
    if (text) node.textContent = text;
    return node;
}

export function renderApproval(extension) {
    const config = extension.config;
    const review = config?.worker_policy;
    const section = element('details');
    section.className = 'dist-permissions';
    section.append(element('summary', 'Review worker permissions'));
    if (review?.error) section.append(element('p', review.error));
    section.append(element('p', 'Review each ID and destination. Remove unwanted entries. Set paid or launch to false to withhold that permission.'));
    section.append(element('p', 'On the ComfyUI host, save the reviewed JSON to ~/.config/comfyui-distributed/workers.json (owner write only), or the configured policy path. Add permitted master origins to callbacks on both machines.'));
    const refresh = element('button', 'Refresh permissions');
    refresh.type = 'button';
    refresh.onclick = async () => {
        refresh.disabled = true;
        try { await extension.refreshPermissions(); }
        finally { refresh.disabled = false; }
    };
    if (review?.example) {
        const preview = element('textarea');
        preview.setAttribute('aria-label', 'Worker permissions JSON');
        preview.readOnly = true;
        preview.spellcheck = false;
        preview.rows = 10;
        preview.value = JSON.stringify(review.example, null, 2);
        const copy = element('button', 'Copy JSON');
        copy.type = 'button';
        copy.onclick = async () => {
            try {
                await navigator.clipboard.writeText(preview.value);
                copy.textContent = 'Copied';
            } catch {
                preview.focus();
                preview.select();
                copy.textContent = 'Selected – copy manually';
            }
        };
        section.append(preview, copy);
    }
    section.append(refresh);
    return section;
}

export function renderWorkerRecipient(config, worker) {
    const entry = approval(config, worker);
    const line = element('div');
    line.className = 'dist-worker-recipient';
    const label = element('strong', labelFor(config, worker));
    if (!entry?.approved) label.className = 'dist-needs-review';
    line.append(label);
    if (entry?.target) {
        const prefix = worker.type === 'serverless' ? 'Paid · ' : '';
        line.append(element('span', prefix + entry.target));
    }
    return line;
}
