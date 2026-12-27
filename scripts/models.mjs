import assert from 'node:assert/strict';
import { z } from 'zod';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import {
  ChatOllama,
  MemorySaver,
  createAgent,
  ChatOpenAI,
  ChatPromptTemplate,
  OllamaEmbeddings,
  OpenAIEmbeddings,
  MemoryVectorStore,
  StringOutputParser,
  tool,
  collect,
} from '../dist/index.js';

// Use the local inference projects and their existing model caches.
async function load(root) {
  return import(pathToFileURL(resolve(root, 'dist/index.js')).href);
}
const ollamaRoot = process.env.OLLAMA_TS_ROOT ?? '../ollama-typescript';
const vllmRoot = process.env.VLLM_TS_ROOT ?? '../vllm-typescript';
const ollama = await load(ollamaRoot);
const vllm = await load(vllmRoot);
const store = new ollama.ModelStore(process.env.OLLAMA_TS_MODELS ?? resolve(ollamaRoot, '.local/models'));
const qwen = 'qwen2.5:0.5b',
  mini = 'all-minilm',
  smol = 'smollm2:135m';
const capital = {
  type: 'object',
  properties: { capital: { enum: ['London', 'Paris', 'Berlin'] } },
  required: ['capital'],
};
const weather = tool(({ city }) => city, {
  name: 'weather',
  description: 'Local weather by city',
  schema: { type: 'object', properties: { city: { enum: ['Paris', 'Rome'] } }, required: ['city'] },
});
async function checkChat(model) {
  const chain = ChatPromptTemplate.fromMessages([['user', 'What is the capital of {country}?']])
    .pipe(model)
    .pipe(new StringOutputParser());
  const query = { country: 'France' };
  const full = await chain.invoke(query);
  const chunks = await Array.fromAsync(chain.stream(query));
  assert.ok(chunks.length > 1);
  assert.equal(full, 'The capital of France is Paris.');
  assert.equal(chunks.join(''), full);
  console.log(model.getName(), chunks.length, 'chunks', full);
}
async function checkEmbeddings(embeddings) {
  const index = await MemoryVectorStore.fromTexts(
    ['Database schema migration', 'A puppy runs', 'A train goes by'],
    {},
    embeddings,
  );
  const [[hit, score]] = await index.similaritySearchWithScore('A dog is running', 1);
  assert.equal(index.dimension, 384);
  assert.equal(hit.pageContent, 'A puppy runs');
  console.log(
    embeddings.constructor.name,
    index.dimension,
    'dimensions',
    hit.pageContent,
    score.toFixed(5),
  );
}
async function checkJson(model) {
  const result = await model
    .withStructuredOutput(capital)
    .invoke('Return JSON with the capital of France.');
  assert.deepEqual(result, { capital: 'Paris' });
  console.log(model.getName(), 'validated JSON', result);
}
async function checkInventory(baseUrl) {
  const stock = tool(({ sku }) => ({ filters: 24, grinders: 3 })[sku], {
    name: 'stock',
    description:
      'Read the inventory count. Use filters for coffee filters and grinders for coffee grinders.',
    schema: z.object({ sku: z.enum(['filters', 'grinders']) }),
    returnDirect: true,
  });
  const workflow = createAgent({
    model: new ChatOllama({ baseUrl, model: qwen, temperature: 0, numPredict: 64 }),
    tools: [stock],
    checkpointer: new MemorySaver(),
    maxIterations: 4,
  });
  const cfg = { configurable: { thread_id: 'warehouse' } };
  const result = await workflow.invoke(
    { messages: ['How many filters are in stock? Use the stock tool with sku "filters".'] },
    cfg,
  );
  const answer = result.messages.at(-1);
  assert.equal(answer.type, 'tool');
  assert.equal(answer.text, '24');
  assert.equal((await workflow.getState(cfg)).values.messages.at(-1).tool_call_id, answer.tool_call_id);
  console.log('Saved inventory result', answer.text);
}
const server = await ollama.startServer({ port: 0, threads: 2, store });
try {
  const config = { baseUrl: server.url, temperature: 0, numPredict: 40 };
  await checkEmbeddings(new OllamaEmbeddings({ ...config, model: mini }));
  await checkChat(new ChatOllama({ ...config, model: qwen }));
  await checkInventory(server.url);
  const model = new ChatOllama({ ...config, model: smol });
  await checkJson(model);
  const request = await model
    .bindTools([weather], { tool_choice: 'required' })
    .invoke('Get the weather for Paris.');
  const result = await weather.execute(request.tool_calls[0]);
  assert.ok(['Paris', 'Rome'].includes(result.content));
  console.log('Validated tool call', result.name, result.content);
} finally {
  await server.close();
}
async function local(name, run) {
  const model = store.blob((await store.get(name)).blob);
  const llm = await vllm.LLM.load({ model, servedModelName: name, blockSize: 4, maxNumBatchedTokens: 8 });
  try {
    const endpoint = await vllm.startServer(llm, { port: 0 });
    try {
      await run({ model: name, baseURL: endpoint.url + '/v1', temperature: 0, maxTokens: 40 });
    } finally {
      await endpoint.close();
    }
  } finally {
    await llm.close();
  }
}
await local(mini, (options) => checkEmbeddings(new OpenAIEmbeddings(options)));
await local(qwen, async (options) => {
  const model = new ChatOpenAI(options);
  await checkChat(model);
  const msg = await collect(model.stream('What is the capital of France?'));
  assert.ok(msg.usage_metadata.total_tokens > 0);
});
await local(smol, (options) => checkJson(new ChatOpenAI(options)));
