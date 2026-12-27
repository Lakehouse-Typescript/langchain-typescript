import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, rm, readdir } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { setTimeout as sleep } from 'node:timers/promises';
import { z } from 'zod';
import { ChatModel, FakeListChatModel } from '../dist/chat_models.js';
import { ChatPromptTemplate } from '../dist/prompts.js';
import { StringOutputParser } from '../dist/output_parsers.js';
import { createAgent, IterationLimitError } from '../dist/loop.js';
import { tool, ToolInputError } from '../dist/tools.js';
import {
  MemorySaver,
  FileSaver,
  RunnableWithMessageHistory,
  InMemoryChatMessageHistory,
} from '../dist/history.js';
import { HumanMessage } from '../dist/messages.js';

const input = { messages: [{ role: 'user', content: 'Compute' }] };
const cfg = { configurable: { thread_id: 'a' }, context: { user: 'alex' } };
const call = (n, id = 'one') => ({ name: 'square', args: { n }, id });
const response = (...calls) => ({ content: '', tool_calls: calls });
const square = { name: 'square', description: 'Square a number', schema: z.object({ n: z.number() }) };

test('tool results preserve call order, validated arguments, IDs, runtime context and structured response', async () => {
  let count = 0,
    peak = 0;
  const t = tool(async ({ n }, config) => {
    assert.equal(config.context.user, 'alex');
    assert.equal(config.toolCallId, n === 2 ? 'one' : 'two');
    peak = Math.max(++count, peak);
    await sleep(n === 2 ? 10 : 1);
    count--;
    return n * n;
  }, square);
  const model = new ChatModel((messages, config) => {
    assert.equal(messages[0].type, 'system');
    assert.equal(config.tools[0].name, 'square');
    if (messages.length === 2) return response(call(2), call(3, 'two'));
    assert.deepEqual(
      messages.slice(-2).map((m) => [m.tool_call_id, m.content]),
      [
        ['one', '4'],
        ['two', '9'],
      ],
    );
    return '{"sum":13}';
  });
  const loop = createAgent({
    model,
    systemPrompt: 'calculate',
    tools: [t],
    responseFormat: z.object({ sum: z.number() }),
  });
  const result = await loop.invoke(input, cfg);
  assert.deepEqual(result.structuredResponse, { sum: 13 });
  assert.equal(peak, 2);
  assert.deepEqual(
    result.messages.map((m) => m.type),
    ['human', 'ai', 'tool', 'tool', 'ai'],
  );
});
test('validate every tool request before running any handler and enforce a hard call limit', async () => {
  let ran = 0;
  const t = tool(() => ++ran, square);
  for (const [calls, error] of [
    [[call(1), call('bad', 'two')], ToolInputError],
    [[call(1), call(2)], /Duplicate tool call ID/],
    [[call(1), { ...call(2, 'two'), name: 'missing' }], /Unknown tool/],
  ]) {
    const loop = createAgent({ model: new ChatModel(() => response(...calls)), tools: [t] });
    await assert.rejects(loop.invoke(input), error);
    assert.equal(ran, 0);
  }
  const loop = createAgent({ model: new ChatModel(() => response(call(1))), tools: [t], maxIterations: 2 });
  await assert.rejects(loop.invoke(input), IterationLimitError);
  assert.equal(ran, 1);
  assert.throws(() => createAgent({ model: new ChatModel(() => ''), tools: [t, t] }), /Duplicate tool/);
});
test('error feedback, direct results and message/update streaming', async () => {
  const loop = createAgent({
    model: new FakeListChatModel({ responses: [response(call(3)), 'ok'] }),
    tools: [
      tool(() => {
        throw Error('private detail');
      }, square),
    ],
    handleToolErrors: true,
  });
  const steps = await Array.fromAsync(loop.stream(input, { streamMode: 'updates' }));
  assert.deepEqual(
    steps.map((s) => Object.keys(s)[0]),
    ['model', 'tools', 'model'],
  );
  assert.equal(steps[1].tools.messages[0].status, 'error');
  assert.doesNotMatch(steps[1].tools.messages[0].content, /private detail/);
  const messages = await Array.fromAsync(loop.stream(input, { streamMode: 'messages' }));
  assert.deepEqual(
    messages.map(([, meta]) => meta.langgraph_node),
    ['model', 'tools', 'model', 'model'],
  );
  assert.equal(
    messages
      .slice(-2)
      .map(([m]) => m.text)
      .join(''),
    'ok',
  );
  const direct = createAgent({
    model: new ChatModel(() => response(call(4))),
    tools: [tool(({ n }) => n * n, { ...square, returnDirect: true })],
  });
  assert.equal((await direct.invoke(input)).messages.at(-1).content, '16');
});
test('concurrent turns serialize per thread and cancelled waiters cannot release the preceding turn', async () => {
  const checkpointer = new MemorySaver();
  let release;
  const gate = new Promise((resolve) => {
    release = resolve;
  });
  const model = new ChatModel(async (messages) => {
    if (messages[0].text === 'Compute') await gate;
    return String(messages.length);
  });
  const loop = createAgent({ model, checkpointer });
  const first = loop.invoke(input, cfg);
  const cancelled = loop.invoke(input, { ...cfg, timeout: 10 });
  const last = loop.invoke(input, cfg);
  const other = await loop.invoke({ messages: ['other'] }, { configurable: { thread_id: 'b' } });
  assert.equal(other.messages.length, 2);
  const hold = setTimeout(release, 1000);
  try {
    await assert.rejects(cancelled, { name: 'TimeoutError' });
  } finally {
    release();
    clearTimeout(hold);
  }
  assert.equal((await first).messages.at(-1).text, '1');
  assert.equal((await last).messages.at(-1).text, '3');
  const state = await loop.getState(cfg);
  state.values.messages[0].content = 'modified';
  assert.equal((await checkpointer.get('a'))[0].text, 'Compute');
  await checkpointer.deleteThread('a');
  assert.deepEqual(await checkpointer.get('a'), []);
});
test('file checkpoints survive reopen, and interrupted or failed turns preserve the prior snapshot', async (t) => {
  const dir = await mkdtemp(join(tmpdir(), 'conversation-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const make = (model) => createAgent({ model, checkpointer: new FileSaver(dir) });
  const config = { configurable: { thread_id: 'a/thread' } };
  await make(new ChatModel(() => 'answer')).invoke(input, config);
  const second = make(new FakeListChatModel({ responses: ['next'] }));
  for await (const _ of second.stream(input, { ...config, streamMode: 'messages' })) break;
  await assert.rejects(
    make(
      new ChatModel(() => {
        throw Error('failed');
      }),
    ).invoke(input, config),
    /failed/,
  );
  const state = await second.getState(config);
  assert.deepEqual(
    state.values.messages.map((m) => m.text),
    ['Compute', 'answer'],
  );
  assert.ok(state.values.messages[0] instanceof HumanMessage);
  assert.equal((await readdir(dir)).length, 1);
  assert.equal((await second.invoke(input, config)).messages.length, 4);
});
test('history inserts earlier messages and saves complete streamed turns once', async () => {
  const history = new InMemoryChatMessageHistory();
  const runnable = ChatPromptTemplate.fromMessages([
    ['placeholder', '{history}'],
    ['user', '{q}'],
  ])
    .pipe(new ChatModel((msgs) => 'count=' + msgs.length))
    .pipe(new StringOutputParser());
  const chat = new RunnableWithMessageHistory({
    runnable,
    getMessageHistory: () => history,
    inputMessagesKey: 'q',
    historyMessagesKey: 'history',
  });
  const options = { configurable: { sessionId: 'one' } };
  assert.equal(await chat.invoke({ q: 'hello' }, options), 'count=1');
  assert.deepEqual(await Array.fromAsync(chat.stream({ q: 'again' }, options)), ['count=3']);
  assert.deepEqual(
    (await history.getMessages()).map((m) => m.text),
    ['hello', 'count=1', 'again', 'count=3'],
  );
  await assert.rejects(chat.invoke({ q: 'x' }), /sessionId/);
});
test('cancellation releases the conversation lock even with a stalled model hook', async () => {
  const started = Promise.withResolvers(),
    resume = Promise.withResolvers();
  const store = new MemorySaver();
  const controller = new AbortController();
  let calls = 0;
  const workflow = createAgent({
    model: new ChatModel(() => 'ok'),
    checkpointer: store,
    beforeModel: async (input) => {
      if (++calls === 1) {
        started.resolve();
        await resume.promise;
      }
      return input;
    },
  });
  const pending = workflow.invoke(input, { ...cfg, signal: controller.signal });
  await started.promise;
  controller.abort();
  await assert.rejects(pending, { name: 'AbortError' });
  try {
    const result = await workflow.invoke(input, { ...cfg, timeout: 1000 });
    assert.equal(result.messages.length, 2);
    assert.equal((await store.get('a')).length, 2);
  } finally {
    resume.resolve();
  }
});
test('a larger per-run recursion budget preserves the configured model call ceiling', async () => {
  let calls = 0;
  const workflow = createAgent({
    maxIterations: 1,
    model: new ChatModel(() => {
      calls++;
      return response(call(3));
    }),
    tools: [tool(() => 1, square)],
  });
  await assert.rejects(workflow.invoke(input, { recursionLimit: 4 }), IterationLimitError);
  assert.equal(calls, 1);
});
test('direct tool-call invocation validates raw inputs and transforms arguments exactly once', async () => {
  let parsed = 0;
  const typed = tool(({ n }) => n + 1, {
    name: 'inc',
    description: 'increment',
    schema: z.object({
      n: z.string().transform((s) => {
        parsed++;
        return Number(s);
      }),
    }),
  });
  assert.equal(await typed.invoke({ n: '3' }), 4);
  const result = await typed.invoke({ type: 'tool_call', id: 'abc', name: 'inc', args: { n: '5' } });
  assert.equal(result.tool_call_id, 'abc');
  assert.equal(result.content, '6');
  assert.equal(parsed, 2);
  await assert.rejects(typed.invoke({ n: 1 }), ToolInputError);
});
test('trim by count with role boundaries and preserve the original conversation', async () => {
  const { trimMessages, AIMessage, SystemMessage, ToolMessage, countTokensApproximately } =
    await import('../dist/index.js');
  const history = [
    new SystemMessage('policy'),
    new HumanMessage('one'),
    new AIMessage('a'),
    new HumanMessage('two'),
    new AIMessage('b'),
  ];
  const options = {
    maxTokens: 4,
    includeSystem: true,
    startOn: HumanMessage,
    tokenCounter: async (messages) => messages.length,
  };
  const trimmed = await trimMessages(history, options);
  assert.deepEqual(
    trimmed.map((m) => m.text),
    ['policy', 'two', 'b'],
  );
  assert.deepEqual(await trimMessages(options).invoke(history), trimmed);
  assert.deepEqual(await trimMessages(history, { ...options, maxTokens: 0 }), []);
  assert.deepEqual(await trimMessages(history, { ...options, maxTokens: 1 }), [history[0]]);
  assert.deepEqual(
    await trimMessages(history, {
      maxTokens: 3,
      tokenCounter: (m) => m.length,
      strategy: 'first',
      endOn: 'human',
    }),
    history.slice(0, 2),
  );
  await assert.rejects(trimMessages(history, { ...options, strategy: 'first' }), /last/);
  assert.equal(history.length, 5);
  const content = new HumanMessage({ content: 'one\ntwo\nthree', id: 'a' });
  const chars = {
    maxTokens: 5,
    tokenCounter: (m) => m.reduce((n, x) => n + x.text.length, 0),
    allowPartial: true,
  };
  const [part] = await trimMessages([content], chars);
  assert.equal(part.text, 'three');
  assert.equal(part.id, 'a');
  assert.equal(content.text, 'one\ntwo\nthree');
  assert.equal((await trimMessages([content], { ...chars, strategy: 'first' }))[0].text, 'one\n');
  const reply = new ToolMessage({ content: 'one\ntwo\nthree', tool_call_id: '1' });
  assert.deepEqual(await trimMessages([reply], chars), []);
  assert.ok(countTokensApproximately(history) > 0);
});
