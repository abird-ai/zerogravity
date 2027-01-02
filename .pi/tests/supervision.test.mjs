// node --test .pi/tests/supervision.test.mjs
import assert from 'node:assert/strict';
import test from 'node:test';
import extension from '../extensions/zerogravity.ts';

test('background work keeps waking Pi through compaction and shutdown stalls', t => {
    t.mock.timers.enable({ apis: ['setInterval'] });
    const handlers = {}, wakes = [], alarms = [];
    const ctx = { ui: { notify: text => alarms.push(text) }, sessionManager: { getEntries: () => [] } };
    extension({
        on(name, handler) { (handlers[name] ??= []).push(handler); },
        sendMessage(message, options) { wakes.push({ message, options }); },
    });
    const emit = (name, event) => handlers[name].map(fn => fn(event, ctx))[0];
    const call = (toolName, input) => emit('tool_call', { toolName, input });
    const result = (toolName, text, input = {}) => emit('tool_result', { toolName, input, content: [{ type: 'text', text }] });
    const tick = () => t.mock.timers.tick(8 * 60_000);
    emit('session_start', {});
    tick();
    assert.equal(wakes.length, 0);
    assert.equal(call('jobs', { action: 'attach', wait: true }).block, true);
    result('bash', 'Command running in background with ID: job-1-2. Name: profiling.');
    tick();
    assert.deepEqual(wakes[0].options, { deliverAs: 'steer', triggerTurn: true });
    assert.equal(call('bash_bg', {}).block, true);
    emit('session_compact', {});
    tick();
    assert.match(alarms[0], /OVERDUE: job-1-2/);
    result('jobs', 'Background Jobs:\nprofiling (job-1-2): trace - ▶ bg (16m)', { action: 'list' });
    result('bash', 'Process backgrounded as job-1-3 (auto-backgrounded after 120s)');
    emit('message_end', { message: { role: 'custom', customType: 'job-finished', details: { jobs: [{ jobId: 'job-1-2' }] } } });
    for (let i = 0; i < 25; ++i) tick();
    assert.equal(wakes.length, 27);
    assert.match(wakes.at(-1).message.content, /OVERDUE: job-1-3/);
    result('jobs', 'Output for trace (failed)\nexit', { action: 'output', jobId: 'job-1-3' });
    tick();
    assert.equal(wakes.length, 27);
    ctx.sessionManager.getEntries = () => [{ type: 'custom', customType: 'background-tasks-state', data: { jobs: [['job-1-4', { status: 'running' }]] } }];
    emit('session_start', {});
    tick();
    assert.equal(wakes.length, 28);
    emit('session_shutdown', {});
    tick();
    assert.equal(wakes.length, 28);
});
