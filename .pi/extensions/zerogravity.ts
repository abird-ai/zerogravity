import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

const checkpoint = `ZeroGravity project reminder, not a new task or authorization. Stay within the user's current
request.
For optimization: what is the largest remaining excess in seconds on a matched real workload?
Split time to first text from decode. If attribution is stale or missing, measure the dominant
interval (compute, copies, waits, host work) before tuning. Does the next action measure,
remove or validate that cost? If not, stop the detour. Remeasure end to end and re-rank before
moving to smaller costs. If blocked, identify the blocker and take the largest unblocked cost.
For inference changes: trace the selected path against existing fast callers. Share
arithmetic, kernels, routing, batching, scheduling, device buffers, lifetimes, completion AND
the connections between operations across compatible callers. Fix bypasses at the shared
owner. No fork of shareable work without explicit scoped user opt-out and measured benefit.
Preserve correctness, admission and release. No periodic status report needed.`;

export default function (pi: ExtensionAPI) {
    let requests = 0;
    let nextCheck = 0;
    function reset() {
        nextCheck = 0;
    }
    pi.on("session_start", reset);
    pi.on("session_tree", reset);
    pi.on("session_compact", reset);

    // Request-local suffix: preserve prompt patches and tool results, never queue a turn.
    pi.on("context_with_system", ({ messages }, ctx) => {
        if (ctx.isIdle()) return;
        const now = Date.now();
        if (++requests < 12 && now < nextCheck) return;
        requests = 0;
        nextCheck = now + 10 * 60_000;
        messages.push({
            role: "custom",
            customType: "zerogravity-strategy",
            content: checkpoint,
            display: false,
            timestamp: now,
        });
        return { messages };
    });
}
