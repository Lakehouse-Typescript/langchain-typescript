import test from 'node:test';
import assert from 'node:assert/strict';
import { setTimeout as sleep } from 'node:timers/promises';
import {
  RunnableLambda,
  RunnableSequence,
  RunnablePassthrough,
  RunnableMap,
  RunnableBranch,
  RunnableGenerator,
  collect,
} from '../dist/runnables.js';

test('sequences, maps, assignment and branches preserve data and config', async () => {
  const double = RunnableLambda.from((x, c) => x * c.configurable.factor);
  const workflow = RunnableSequence.from([
    { raw: new RunnablePassthrough(), double },
    RunnablePassthrough.assign({ sum: ({ raw, double }) => raw + double }),
    RunnableBranch.from([[({ sum }) => sum > 5, ({ sum }) => sum], () => 0]),
  ]).withConfig({ configurable: { factor: 2 } });
  assert.deepEqual(await workflow.batch([1, 2, 3]), [0, 6, 9]);
  assert.equal(await workflow.invoke(3, { configurable: { factor: 3 } }), 12);
  assert.deepEqual(await double.map().invoke([2, 4], { configurable: { factor: 2 } }), [4, 8]);
  assert.deepEqual(
    await RunnableMap.from({ key: (x) => x })
      .pick('key')
      .invoke(1),
    1,
  );
  await assert.rejects(RunnablePassthrough.assign({}).invoke(1), TypeError);
});
test('batch keeps input order, bounds concurrent work and handles errors per item', async () => {
  let running = 0,
    peak = 0;
  const work = RunnableLambda.from(async (n) => {
    peak = Math.max(peak, ++running);
    await sleep(8 - n);
    running--;
    if (n === 3) throw new Error('three');
    return n;
  });
  const output = await work.batch([1, 2, 3, 4, 5, 6], { maxConcurrency: 2 }, { returnExceptions: true });
  assert.deepEqual(
    output.map((n) => n.message ?? n),
    [1, 2, 'three', 4, 5, 6],
  );
  assert.equal(peak, 2);
  await assert.rejects(work.batch([1], []), /configuration/);
  await assert.rejects(work.batch([1], { maxConcurrency: 0 }), RangeError);
});
test('deadlines and caller cancellation propagate through the entire sequence', async () => {
  let calls = 0;
  const work = RunnableLambda.from(async (_, c) => {
    calls++;
    await sleep(100, undefined, { signal: c.signal });
  }).pipe(() => calls++);
  await assert.rejects(work.invoke(0, { signal: AbortSignal.abort() }), { name: 'AbortError' });
  assert.equal(calls, 0);
  await assert.rejects(work.invoke(0, { timeout: 10 }), { name: 'TimeoutError' });
  assert.equal(calls, 1);
});
test('retry before a stream begins and preserve partial output on late failure', async () => {
  let attempts = 0;
  const stream = new RunnableGenerator(async function* () {
    if (++attempts < 3) throw Error('transient');
    yield 'first';
    throw Error('late');
  })
    .withRetry({ initialDelayMs: 0 })
    .withFallbacks({ fallbacks: [RunnableLambda.from(() => 'backup')] });
  const iterator = stream.stream(null);
  assert.equal((await iterator.next()).value, 'first');
  await assert.rejects(iterator.next(), /late/);
  assert.equal(attempts, 3);
  assert.equal(await stream.invoke(null), 'backup');
});
test('tracing links children, filters events, honors backpressure and closes early', async () => {
  let produced = 0,
    closed = false;
  const source = new RunnableGenerator(async function* () {
    try {
      yield String(++produced);
      yield String(++produced);
    } finally {
      closed = true;
    }
  });
  const chain = source.pipe(new RunnablePassthrough());
  for await (const event of chain.streamEvents('input', {
    version: 'v2',
    includeNames: ['RunnableGenerator'],
  })) {
    assert.equal(event.parent_ids.length, 1);
    if (event.event === 'on_chain_stream') {
      assert.equal(produced, 1);
      break;
    }
  }
  assert.equal(closed, true);
  assert.equal(await collect(chain.stream('x')), '23');
  const events = await Array.fromAsync(chain.streamEvents('x', { runName: 'top', tags: ['abc'] }));
  assert.equal(events.at(0).name, 'top');
  assert.deepEqual(events[1].parent_ids, [events[0].run_id]);
  assert.equal(events.at(-1).data.output, '45');
  assert.deepEqual(events.at(-1).tags, ['abc']);
});
test('lambda generators stream chunks and maps interleave their results by key', async () => {
  const parts = RunnableLambda.from(async function* (s) {
    yield s;
    yield s + '!';
  });
  assert.equal(await parts.invoke('x'), 'xx!');
  const map = RunnableMap.from({ a: parts, b: parts });
  const streamed = await Array.fromAsync(map.stream('q'));
  assert.deepEqual(streamed, [{ a: 'q' }, { b: 'q' }, { a: 'q!' }, { b: 'q!' }]);
  assert.deepEqual(await collect(map.stream('q')), await map.invoke('q'));
  assert.deepEqual(await Array.fromAsync(map.stream('q', { maxConcurrency: 1 })), [
    { a: 'q' },
    { a: 'q!' },
    { b: 'q' },
    { b: 'q!' },
  ]);
});
test('abort interrupts a pending generator read and closes it when the producer resumes', async () => {
  const gate = Promise.withResolvers(),
    started = Promise.withResolvers(),
    finished = Promise.withResolvers();
  const controller = new AbortController();
  const blocked = RunnableLambda.from(async function* () {
    try {
      started.resolve();
      await gate.promise;
      yield 'late';
    } finally {
      finished.resolve();
    }
  });
  const next = blocked.stream('x', { signal: controller.signal }).next();
  await started.promise;
  controller.abort();
  await assert.rejects(next, { name: 'AbortError' });
  gate.resolve();
  await finished.promise;
});
test('a matching branch can return any falsy value without invoking the default', async () => {
  for (const value of [false, '', 0, null, undefined]) {
    const branch = RunnableBranch.from([
      [() => true, () => value],
      () => {
        throw Error('unexpected fallback');
      },
    ]);
    assert.equal(await branch.invoke('x'), value);
  }
});
