import test from 'node:test';
import assert from 'node:assert/strict';
import { z } from 'zod';
import { ChatOllama, ChatOpenAI, initChatModel, ModelHTTPError } from '../dist/providers.js';
import { FakeListChatModel } from '../dist/chat_models.js';
import {
  AIMessage,
  HumanMessage,
  ToolMessage,
  AIMessageChunk,
  getBufferString,
  mapChatMessagesToStoredMessages,
  mapStoredMessagesToChatMessages,
} from '../dist/messages.js';
import { ChatPromptTemplate, MessagesPlaceholder, PromptTemplate } from '../dist/prompts.js';
import {
  StringOutputParser,
  StructuredOutputParser,
  JsonOutputParser,
  OutputParserException,
} from '../dist/output_parsers.js';
import { collect } from '../dist/runnables.js';
import { tool } from '../dist/tools.js';

function fragments(raw, close = true, onCancel = () => {}) {
  const bytes = new TextEncoder().encode(raw);
  let i = 0;
  return new Response(
    new ReadableStream({
      pull(controller) {
        if (i < bytes.length) controller.enqueue(bytes.slice(i, ++i));
        else if (close) controller.close();
      },
      cancel() {
        onCancel();
      },
    }),
  );
}
test('message storage retains roles, tool IDs, usage, metadata, and content blocks', () => {
  const history = [
    new HumanMessage({
      id: 'id',
      content: [
        { type: 'text', text: 'a' },
        { type: 'image_url', image_url: 'url' },
        { type: 'text', text: 'b' },
      ],
    }),
    new AIMessage({
      content: '',
      tool_calls: [{ name: 'lookup', args: { s: 'q' }, id: 'hit' }],
      usage_metadata: { input_tokens: 1, output_tokens: 1, total_tokens: 2 },
    }),
    new ToolMessage({ content: 'result', tool_call_id: 'hit', status: 'success', artifact: { x: 1 } }),
  ];
  const restored = mapStoredMessagesToChatMessages(
    JSON.parse(JSON.stringify(mapChatMessagesToStoredMessages(history))),
  );
  assert.deepEqual(restored, history);
  assert.equal(getBufferString(restored), 'Human: ab\nAI: \nTool: result');
});
test('escaped and repeated variables, deferred values, required and optional history', async () => {
  let i = 0;
  const p = await PromptTemplate.fromTemplate('{{literal}} {day} {v} {v}').partial({
    day: () => String(++i),
  });
  assert.deepEqual(p.inputVariables, ['v']);
  assert.equal(await p.format({ v: { a: 1 } }), '{literal} 1 {"a":1} {"a":1}');
  assert.equal((await p.invoke({ v: 1 })).toString(), '{literal} 2 1 1');
  assert.throws(() => PromptTemplate.fromTemplate('oops {missing'), /Unclosed/);
  await assert.rejects(PromptTemplate.fromTemplate('{constructor}').invoke({}), /Missing/);
  const chat = ChatPromptTemplate.fromMessages([
    ['system', 'Hi {name}'],
    new MessagesPlaceholder('history'),
    ['placeholder', '{extra}'],
    ['human', '{question}'],
  ]);
  await assert.rejects(chat.invoke({ name: 'Ann' }), /history/);
  const data = { name: 'Ann', history: [['assistant', 'Hello']], question: 'Why?' };
  assert.equal((await chat.invoke(data)).toString(), 'System: Hi Ann\nAI: Hello\nHuman: Why?');
  const model = new FakeListChatModel({ responses: ['hello🌍', 'second'] });
  const chain = chat.pipe(model).pipe(new StringOutputParser());
  assert.deepEqual(await Array.fromAsync(chain.stream(data)), Array.from('hello🌍'));
  assert.equal(await chain.invoke(data), 'second');
});
test('strict JSON and schema parsing reject broken output and validate fenced data', async () => {
  const parser = StructuredOutputParser.fromZodSchema(z.object({ name: z.string().min(2) }));
  assert.deepEqual(await parser.invoke('Here\n```json\n{"name":"Mia"}\n```'), { name: 'Mia' });
  await assert.rejects(parser.invoke('{"name":1}'), OutputParserException);
  await assert.rejects(new JsonOutputParser().invoke('{"a":'), OutputParserException);
  const json = new StructuredOutputParser({
    type: 'object',
    properties: { id: { type: 'integer' } },
    required: ['id'],
  });
  await assert.rejects(json.parse('{"id":"12"}'), OutputParserException);
  assert.deepEqual(await json.parse('{"id":12}'), { id: 12 });
});
test('OpenAI-compatible requests support tool definitions, arguments, replies and structured output', async () => {
  const calls = [];
  const model = new ChatOpenAI({
    model: 'local',
    configuration: {
      baseURL: 'http://local/v1/',
      fetch: async (url, init) => {
        assert.equal(url, 'http://local/v1/chat/completions');
        const request = JSON.parse(init.body);
        calls.push(request);
        const message = request.tools
          ? {
              content: null,
              tool_calls: [{ id: '1', function: { name: 'area', arguments: '{"side":3}' } }],
            }
          : { content: '{"value":9}' };
        return Response.json({
          choices: [{ message, finish_reason: 'stop' }],
          usage: { prompt_tokens: 3, completion_tokens: 4, total_tokens: 7 },
        });
      },
    },
  });
  const area = tool(({ side }) => side * side, {
    name: 'area',
    description: 'Square area',
    schema: z.object({ side: z.number() }),
  });
  const answer = await model.bindTools([area], { tool_choice: 'area' }).invoke('Area?');
  assert.deepEqual(calls[0].tool_choice, { type: 'function', function: { name: 'area' } });
  assert.equal(calls[0].tools[0].function.parameters.properties.side.type, 'number');
  assert.equal(answer.usage_metadata.total_tokens, 7);
  const result = await area.execute(answer.tool_calls[0]);
  const output = await model
    .withStructuredOutput(z.object({ value: z.number() }))
    .invoke(['Area?', answer, result]);
  assert.deepEqual(output, { value: 9 });
  assert.equal(calls[1].messages[1].tool_calls[0].function.arguments, '{"side":3}');
  assert.equal(calls[1].messages[2].tool_call_id, '1');
  assert.equal(calls[1].response_format.type, 'json_schema');
});
test('SSE decodes byte splits, multiple data lines, interleaved tool calls and trailing usage', async () => {
  const delta = (chunk) => 'data: ' + JSON.stringify({ choices: [{ delta: chunk }] }) + '\r\n\r\n';
  const sse =
    ': comment\r\n\r\ndata: {"choices":\r\ndata: [{"delta":{"content":"🌿"}}]}\r\n\r\n' +
    delta({
      tool_calls: [
        { index: 1, id: 'b', function: { name: 'bar', arguments: '{"v":' } },
        { index: 0, id: 'a', function: { name: 'foo', arguments: '{' } },
      ],
    }) +
    delta({
      tool_calls: [
        { index: 0, function: { arguments: '}' } },
        { index: 1, function: { arguments: '1}' } },
      ],
    }) +
    'data: {"choices":[],"usage":{"prompt_tokens":1,"completion_tokens":2,"total_tokens":3}}\n\ndata: [DONE]\n\n';
  let closed = false;
  const model = new ChatOpenAI({
    model: 'x',
    fetch: async () =>
      fragments(sse, false, () => {
        closed = true;
      }),
  });
  const msg = (await collect(model.stream('hello'))).toMessage();
  assert.equal(msg.content, '🌿');
  assert.deepEqual(
    msg.tool_calls.map(({ name, id, args }) => [name, id, args]),
    [
      ['foo', 'a', {}],
      ['bar', 'b', { v: 1 }],
    ],
  );
  assert.equal(msg.usage_metadata.total_tokens, 3);
  assert.equal(closed, true);
  assert.throws(
    () =>
      new AIMessageChunk({
        content: '',
        tool_call_chunks: [{ index: 0, name: 'foo', args: '{' }],
      }).toMessage(),
    /Incomplete/,
  );
});
test('Ollama decodes NDJSON, combines usage and cancels a partially consumed stream', async () => {
  const raw =
    '{"message":{"content":"🐳"},"done":false}\n{"message":{"content":"!"},"done":true,"prompt_eval_count":2,"eval_count":1}';
  let closed = false;
  const m = initChatModel('ollama:tiny', {
    maxTokens: 2,
    fetch: async (url, init) => {
      assert.match(url, /\/api\/chat$/);
      assert.equal(JSON.parse(init.body).options.num_predict, 2);
      return fragments(raw, true, () => {
        closed = true;
      });
    },
  });
  const msg = await collect(m.stream('test'));
  assert.equal(msg.text, '🐳!');
  assert.equal(msg.usage_metadata.total_tokens, 3);
  for await (const _ of m.stream('q')) break;
  assert.ok(closed);
});
test('provider failures and truncated streams are surfaced', async () => {
  const model = new ChatOllama({
    model: 'x',
    fetch: async () => Response.json({ error: 'busy' }, { status: 429 }),
  });
  await assert.rejects(
    model.invoke('x'),
    (e) => e instanceof ModelHTTPError && e.status === 429 && e.message === 'busy',
  );
  for (const [kind, body, reason] of [
    ['openai', 'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n', /DONE/],
    ['ollama', '{"message":{"content":"hi"}}', /final/],
    ['openai', 'data: {bad}\n\n', /JSON/],
    ['ollama', '{"error":"bad model"}', /bad model/],
  ]) {
    const m = initChatModel(kind + ':x', { fetch: async () => new Response(body) });
    await assert.rejects(collect(m.stream('x')), reason);
  }
});
test('JSON streams expose distinct previews, then verify the final input before downstream steps', async () => {
  const model = new FakeListChatModel({ responses: ['{"a":1,"x":"abc"}'] });
  const parse = model.pipe(new JsonOutputParser());
  assert.deepEqual(await Array.fromAsync(parse.stream('q')), [
    {},
    { a: 1 },
    { a: 1, x: '' },
    { a: 1, x: 'a' },
    { a: 1, x: 'ab' },
    { a: 1, x: 'abc' },
  ]);
  assert.equal(await collect(parse.pipe((data) => data.x).stream('q')), 'abc');
  const events = await Array.fromAsync(parse.streamEvents('q', { includeTypes: ['parser'] }));
  assert.deepEqual(events.at(-1).data.output, { a: 1, x: 'abc' });
  const broken = new FakeListChatModel({ responses: ['{"a":12'] }).pipe(new JsonOutputParser());
  await assert.rejects(Array.fromAsync(broken.stream('q')), OutputParserException);
});
test('explicit sampling settings take precedence while custom server options survive', async () => {
  const model = new ChatOpenAI({
    model: 'local',
    modelKwargs: { max_tokens: 9, top_p: 0.9, seed: 42, temperature: 1 },
    temperature: 0,
    fetch: async (_, init) => {
      const body = JSON.parse(init.body);
      assert.equal(body.seed, 42);
      assert.equal(body.temperature, 0);
      assert.equal(body.max_tokens, 9);
      assert.equal(body.top_p, 0.9);
      return Response.json({ choices: [{ message: { content: 'ok' } }] });
    },
  });
  assert.equal((await model.invoke('hi')).text, 'ok');
  const ollama = new ChatOllama({
    model: 'local',
    modelKwargs: { num_ctx: 1024, top_k: 32 },
    fetch: async (_, init) => {
      assert.deepEqual(JSON.parse(init.body).options, { num_ctx: 1024, top_k: 32 });
      return Response.json({ message: { content: 'ok' } });
    },
  });
  assert.equal((await ollama.invoke('hi')).text, 'ok');
});
test('custom transports support deadlines and unconsumed data is released on abort', async () => {
  const hold = setTimeout(() => {}, 1500);
  try {
    const never = new ChatOllama({ model: 'x', timeout: 10, fetch: () => new Promise(() => {}) });
    await assert.rejects(never.invoke('x'), { name: 'TimeoutError' });
    const cancelled = Promise.withResolvers();
    const controller = new AbortController();
    const m = new ChatOpenAI({
      model: 'tiny',
      fetch: async () =>
        new Response(
          new ReadableStream({
            start(c) {
              c.enqueue(new TextEncoder().encode('data: {"choices":[{"delta":{"content":"a"}}]}\r\n\r\n'));
            },
            cancel() {
              cancelled.resolve();
            },
          }),
        ),
    });
    const stream = m.stream('x', { signal: controller.signal });
    assert.equal((await stream.next()).value.text, 'a');
    const pending = stream.next();
    controller.abort();
    await assert.rejects(pending, { name: 'AbortError' });
    await cancelled.promise;
  } finally {
    clearTimeout(hold);
  }
});
test('bytes, list formats, escaped previews and an empty final reply preserve their output', async () => {
  const {
    BytesOutputParser,
    MarkdownListOutputParser,
    NumberedListOutputParser,
    CommaSeparatedListOutputParser,
    parsePartialJson,
  } = await import('../dist/index.js');
  const model = new FakeListChatModel({ responses: ['🔍 café', '- a\n* b', '1. a\n2. b', 'a,b', ''] });
  assert.equal(
    new TextDecoder().decode(await collect(model.pipe(new BytesOutputParser()).stream('x'))),
    '🔍 café',
  );
  for (const parser of [
    new MarkdownListOutputParser(),
    new NumberedListOutputParser(),
    new CommaSeparatedListOutputParser(),
  ]) {
    assert.deepEqual(await Array.fromAsync(model.pipe(parser).stream('q')), [['a'], ['b']]);
  }
  assert.equal(await collect(model.pipe(new StringOutputParser()).stream('q')), '');
  assert.deepEqual(parsePartialJson('{"val":"a\\u00'), { val: 'a' });
  assert.deepEqual(parsePartialJson('{"val":"a\\u00e9\\n'), { val: 'aé\n' });
  assert.equal(parsePartialJson('[}'), undefined);
});
test('draft 2020-12 validates tuple shapes and named schemas provide format instructions', async () => {
  const parser = new StructuredOutputParser({
    $schema: 'https://json-schema.org/draft/2020-12/schema',
    type: 'array',
    prefixItems: [{ type: 'string' }],
    items: false,
  });
  assert.deepEqual(await parser.parse('["ok"]'), ['ok']);
  await assert.rejects(parser.parse('["ok",1]'), OutputParserException);
  const named = StructuredOutputParser.fromNamesAndDescriptions({ city: 'City name' });
  assert.match(named.getFormatInstructions(), /City name/);
  assert.deepEqual(await named.parse('{"city":"Lyon"}'), { city: 'Lyon' });
});

test('model record limits apply to complete lines and multi-line events', async () => {
  const { records } = await import('../dist/http.js');
  const half = ' '.repeat(8 * 1024 * 1024);
  for (const [raw, sse] of [
    [half + half + '{"done":true}\n', false],
    ['data:' + half + '\ndata:' + half + '{}\n\n', true],
  ]) {
    const response = new Response(raw);
    await assert.rejects(records(response, sse).next(), /record exceeds 16 MiB/);
    assert.equal(response.body.locked, false);
  }
});
