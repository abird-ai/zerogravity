import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

const checkpoint = `ZeroGravity project reminder, not a new task or authorization. Stay within the user's current
request. Split jobs into short bounded stages. No blocking attach. Check real progress
through shutdown at least every 20 minutes (10 for remote or risky jobs). Cap diagnostic
output and shutdown waits on the host that runs the child. No automatic escalation.
For optimization: start with the fastest matched llama.cpp or vLLM time and the excess
seconds before and after first text. Inspect the winning path, separating observed execution
from source inference. What can we reuse or rethink to close a substantial share of the gap?
Self-comparisons are diagnostic only. Use existing evidence to implement the related wins in
bulk first. Never benchmark just one or two implementations unless the user specifically asks
for that benchmark or assigns a single implementation. Helpers and formats don't count.
Keep implementing; this reminder is not a test trigger. Only narrow non-benchmark checks for
concrete blockers mid-batch. Defer routine builds, tests, profiling and benchmarks to one
combined run. Then split first text from decode, verify prior wins and re-rank.
For inference changes: trace the selected path against existing fast callers. Share
arithmetic, kernels, routing, batching, scheduling, device buffers, lifetimes, completion AND
the connections between operations across compatible callers. Fix bypasses at the shared
owner. No fork of shareable work without explicit scoped user opt-out and measured benefit.
Preserve correctness, admission and release. No periodic status report needed.`;

// pi-patty-bg-tasks returns IDs in text, including on foreground promotion.
// Its explicit background bash path does not use the bash timeout.
function supervise(pi: ExtensionAPI) {
    const active = new Set<string>();
    let timer: ReturnType<typeof setInterval> | undefined;
    let due = false;

    function disarm() {
        if (timer) clearInterval(timer);
        timer = undefined;
        due = false;
    }

    function track(id: string, alert: (message: string) => void) {
        active.add(id);
        if (timer) return;
        timer = setInterval(() => {
            const overdue = due;
            due = true;
            const content = `${overdue ? "OVERDUE" : "Check now"}: ${[...active].join(", ")}. ` +
                "Use jobs list and inspect progress on the execution host: child, remote log growth, " +
                "disk, GPU and shutdown. If stalled, report immediately; no follow-ons or unapproved termination.";
            // An independent UI warning must not wait behind a queued model turn.
            if (overdue) alert(content);
            try {
                pi.sendMessage({ customType: "zerogravity-job-check", display: true, content },
                    { deliverAs: "steer", triggerTurn: true });
            } catch {
                alert(content);
            }
        }, 8 * 60_000);
        timer.unref();
    }

    pi.on("tool_call", (event) => {
        const input = event.input as Record<string, unknown>;
        if (event.toolName === "jobs" && input.action === "attach") {
            // A blocking tool call holds even a steer until the call finishes.
            return { block: true, reason: "Use jobs output or list; attach can block supervision." };
        }
        if (event.toolName === "bash" && !input.run_in_background && Number(input.timeout) > 120) {
            input.timeout = 120;
        }
        if (due && (event.toolName === "bash_bg" || (event.toolName === "bash" && input.run_in_background))) {
            return { block: true, reason: "Job check due. Inspect jobs list and actual progress before more work." };
        }
    });

    pi.on("tool_result", (event, ctx) => {
        if (event.isError) return;
        const first = event.content[0];
        if (first?.type !== "text") return;
        if (event.toolName === "bash" || event.toolName === "bash_bg") {
            const id = /^(?:Command running in background with ID: |Process backgrounded as )(job-\d+-\d+)\b/.exec(first.text)?.[1];
            if (id) track(id, text => ctx.ui.notify(text, "error"));
        } else if (event.toolName === "jobs") {
            const { action, jobId } = event.input as { action: string; jobId?: string };
            if (action === "list" && /^(Background Jobs:|No background jobs)/.test(first.text)) {
                due = false;
                for (const id of active) {
                    if (new RegExp(`\\b${id}\\b[^\\n]* - [✓✗] `).test(first.text)) active.delete(id);
                }
                if (first.text === "No background jobs") active.clear();
            } else if (action === "output" && jobId && /\((completed|failed|killed)\)(?:$|\. Log:)/.test(first.text.split("\n", 1)[0])) {
                active.delete(jobId);
            }
        }
        if (!active.size) disarm();
    });

    pi.on("message_end", ({ message }) => {
        if (message.role !== "custom" || message.customType !== "job-finished") return;
        const details = message.details as { jobs?: { jobId: string }[] } | undefined;
        for (const job of details?.jobs ?? []) active.delete(job.jobId);
        if (!active.size) disarm();
    });
    pi.on("session_start", (_, ctx) => {
        const state = ctx.sessionManager.getEntries().findLast(e => e.type === "custom" && e.customType === "background-tasks-state");
        if (state?.type !== "custom") return;
        const saved = state.data as { jobs?: [string, { status: string; kind?: string }][] };
        for (const [id, job] of saved.jobs ?? []) {
            if (job.status === "running" && job.kind !== "monitor") track(id, text => ctx.ui.notify(text, "error"));
        }
    });
    pi.on("session_shutdown", () => {
        disarm();
        active.clear();
    });
}

export default function (pi: ExtensionAPI) {
    supervise(pi);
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
