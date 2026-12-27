import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdtemp, rm } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import * as local from '../dist/index.js';
import { z } from 'zod';

process.env.LANGSMITH_TRACING = 'false';
process.env.LANGCHAIN_TRACING_V2 = 'false';
const cache = process.env.LANGCHAIN_REFERENCE_ROOT;
const root = cache ? resolve(cache) : await mkdtemp(join(tmpdir(), 'lc-reference-'));
const require = createRequire(join(root, 'package.json'));
const packages = ['@langchain/core', '@langchain/textsplitters', '@langchain/classic', 'langchain'];
let passed = 0;
const check = (actual, expected, label) => {
  assert.deepEqual(actual, expected, label);
  passed++;
};
try {
  if (!cache)
    execFileSync(
      'npm',
      ['install', '--ignore-scripts', '--no-fund', '--no-audit', '--prefix', root, ...packages, 'zod'],
      { stdio: 'inherit' },
    );
  console.log(packages.map((name) => name + ' ' + require(name + '/package.json').version).join(' · '));
  const ref = Object.assign(
    {},
    ...[
      '@langchain/core/prompts',
      '@langchain/core/messages',
      '@langchain/core/output_parsers',
      '@langchain/core/utils/testing',
      '@langchain/core/runnables',
      '@langchain/textsplitters',
      '@langchain/classic/vectorstores/memory',
      'langchain',
    ].map((name) => require(name)),
  );
  await splitters(ref);
  await prompts(ref);
  await pipelines(ref);
  await vectors(ref);
  await tools(ref);
  await history(ref);
  console.log(passed, 'reference comparisons passed');
} finally {
  if (!cache) await rm(root, { recursive: true, force: true });
}

async function splitters(ref) {
  let seed = 707;
  const rand = () => ((seed = Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296;
  const values = ['one', '12', 'abc', 'x', 'fd', '\n', ' ', '\n\n', '   ', 'Q. '];
  for (const type of ['RecursiveCharacterTextSplitter', 'CharacterTextSplitter']) {
    for (let i = 0; i < 1000; i++) {
      const text = Array.from({ length: 30 }, () => values[Math.floor(rand() * values.length)]).join('');
      const chunkSize = Math.floor(rand() * 23) + 4,
        chunkOverlap = Math.floor(rand() * chunkSize);
      const options = { chunkSize, chunkOverlap, separator: ' ' };
      // Character splitting intentionally leaves single long words intact.
      if (type === 'CharacterTextSplitter' && text.split(' ').some((word) => word.length > chunkSize))
        options.separator = '';
      const actual = await new local[type](options).splitText(text);
      const expected = await new ref[type](options).splitText(text);
      check(actual, expected, JSON.stringify({ type, options, text }));
    }
  }
}
async function prompts(ref) {
  for (const input of ['ice', '{value}', null, 123, true, ['salt', 'water'], { file: 'notes' }]) {
    for (const template of ['hello {x} {x}', '{{escaped}} {x}', '{{{x}}}', '{x}\n\t☕']) {
      const make = async (lib) => {
        const p = lib.PromptTemplate.fromTemplate(template);
        return [p.inputVariables, await p.format({ x: input })];
      };
      check(await make(local), await make(ref), template);
    }
  }
  const chat = async (lib) => {
    const p = lib.ChatPromptTemplate.fromMessages([
      ['system', 'Hi {name}'],
      new lib.MessagesPlaceholder('past'),
      ['human', '{input}'],
    ]);
    const partial = await p.partial({ name: 'Mia' });
    const v = await partial.invoke({
      past: [
        ['human', 'Hi'],
        ['ai', 'Hello'],
      ],
      input: 'Next',
    });
    return [
      p.inputVariables,
      partial.inputVariables,
      v.toString(),
      v.toChatMessages().map((m) => [m.type, m.text]),
    ];
  };
  check(await chat(local), await chat(ref), 'chat history');
}
async function pipelines(ref) {
  for (const [parser, output] of [
    ['JsonOutputParser', '{"n":1,"name":"Mia"}'],
    ['JsonOutputParser', '[1,2,3]'],
    ['StringOutputParser', 'hello 🌳'],
    ['CommaSeparatedListOutputParser', 'one, two, three'],
  ]) {
    const run = async (lib) => {
      const chain = lib.ChatPromptTemplate.fromTemplate('{question}')
        .pipe(new lib.FakeListChatModel({ responses: [output] }))
        .pipe(new lib[parser]());
      const input = { question: 'test' };
      return [await chain.invoke(input), await Array.fromAsync(await chain.stream(input))];
    };
    check(await run(local), await run(ref), parser);
  }
  const branch = async (lib) => {
    const r = lib.RunnableLambda.from(async function* (s) {
      yield s;
      yield s + '!';
    });
    const map = lib.RunnableMap.from({ one: r, two: r });
    const choice = lib.RunnableBranch.from([[(n) => n < 0, (n) => -n], (n) => n + 1]);
    return [
      await r.invoke('q'),
      await Array.fromAsync(await map.stream('q')),
      await choice.batch([-2, 0, 4]),
    ];
  };
  check(await branch(local), await branch(ref), 'runnables');
}
async function vectors(ref) {
  const embeddings = {
    embedDocuments: async () => [
      [1, 0],
      [0.99, 0.03],
      [0, 1],
      [-1, 0],
    ],
    embedQuery: async () => [1, 0],
  };
  async function build(lib) {
    return lib.MemoryVectorStore.fromDocuments(
      ['apple', 'pear', 'lemon', 'mint'].map(
        (pageContent, i) => new lib.Document({ pageContent, id: String(i), metadata: { i } }),
      ),
      embeddings,
    );
  }
  const actual = await build(local),
    expected = await build(ref);
  for (const query of [
    [1, 0],
    [0, 1],
    [0.3, 0.1],
    [-1, 1],
    [1, -1],
  ]) {
    for (const k of [1, 2, 3, 4, 7]) {
      const search = async (store) =>
        (await store.similaritySearchVectorWithScore(query, k)).map(([d, score]) => [
          d.id,
          Number(score.toFixed(10)),
        ]);
      check(await search(actual), await search(expected), 'cosine ranking');
    }
  }
  for (const lambda of [0, 0.2, 0.6, 1]) {
    const run = async (store) =>
      (await store.maxMarginalRelevanceSearch('x', { k: 3, fetchK: 4, lambda })).map((d) => d.id);
    check(await run(actual), await run(expected), 'diversity');
  }
}
async function tools(ref) {
  const calls = [{ name: 'square', id: 't1', args: { n: 3 }, type: 'tool_call' }];
  const run = async (lib, model) => {
    const square = lib.tool(({ n }) => String(n * n), {
      name: 'square',
      description: 'Square a number',
      schema: z.object({ n: z.number() }),
    });
    const loop = lib.createAgent({ tools: [square], model });
    const result = await loop.invoke({ messages: [{ role: 'user', content: 'compute' }] });
    return result.messages.map((m) => [
      m.type,
      m.tool_call_id,
      m.tool_calls?.map((t) => [t.name, t.args, t.id]),
      m.type === 'tool' ? m.content : undefined,
    ]);
  };
  const actual = await run(
    local,
    new local.FakeListChatModel({ responses: [{ content: '', tool_calls: calls }, 'done'] }),
  );
  const expected = await run(ref, new ref.FakeToolCallingModel({ toolCalls: [calls, []] }));
  check(actual, expected, 'tool execution');
}
async function history(ref) {
  for (const maxTokens of [3, 4, 5, 6, 7, 8]) {
    for (const options of [
      { strategy: 'first' },
      { strategy: 'last' },
      { strategy: 'first', endOn: 'human' },
      { strategy: 'last', startOn: 'human', includeSystem: true },
      { strategy: 'last', endOn: 'human' },
    ]) {
      const run = async (lib) => {
        const msgs = [new lib.SystemMessage('policy')];
        for (let i = 0; i < 3; i++) msgs.push(new lib.HumanMessage('q' + i), new lib.AIMessage('a' + i));
        const result = await lib.trimMessages(msgs, {
          ...options,
          tokenCounter: (m) => m.length,
          maxTokens,
        });
        return result.map((m) => m.text);
      };
      check(await run(local), await run(ref), JSON.stringify({ maxTokens, ...options }));
    }
  }
  const direct = async (lib) => {
    const t = lib.tool(({ count }) => count * 2, {
      name: 'double',
      description: 'Double',
      schema: z.object({ count: z.number() }),
    });
    const m = await t.invoke({ name: 'double', type: 'tool_call', id: 't', args: { count: 7 } });
    return [m.type, m.name, m.content, m.tool_call_id];
  };
  check(await direct(local), await direct(ref), 'direct tool message');
}
