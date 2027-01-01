# Document retrieval, chat models and typed tools

[Project overview](README.md) · [Quick start](README.md#quick-start) · [Features](FEATURES.md)

- [Use a local build](#use-a-local-build)
- [Stream a reply](#stream-a-reply)
- [Search documents](#search-documents)
- [Call a typed function](#call-a-typed-function)
- [Guides](#guides)
- [Development](#development)

## Use a local build

To use the library in another project, run `npm pack` here and install the resulting archive there.

```sh
npm install /path/to/langchain-typescript-0.1.0.tgz
```

Run `node examples/tools.mjs` from the built checkout to look up inventory with a local function. The example prints `24 units in stock.`

## Stream a reply

This example uses a local Ollama model. To explore retrieval or function
calls offline, start with the [quick start](README.md#quick-start).

With Ollama running and `qwen2.5:0.5b` available, run `node examples/chat.mjs` or compose the same steps in TypeScript. Each step passes its output to the next one. The string parser emits text as the model produces it.

To reuse a running `ollama-typescript` server with `smollm2:135m` installed,
run `CHAT_MODEL=smollm2:135m node examples/chat.mjs` from the built checkout.
The example uses `http://127.0.0.1:11434` by default. Set `OLLAMA_HOST` to the
server root for a different address.

```ts
import { ChatOllama, ChatPromptTemplate, StringOutputParser } from 'langchain-typescript';

const prompt = ChatPromptTemplate.fromMessages<{ country: string }>([
  ['human', 'What is the capital of {country}?'],
]);
const model = new ChatOllama({ model: 'qwen2.5:0.5b', temperature: 0 });
const chain = prompt.pipe(model).pipe(new StringOutputParser());

for await (const text of chain.stream({ country: 'France' }, { timeout: 60_000 })) {
  process.stdout.write(text);
}
```

Use `await chain.invoke({ country: 'France' })` for a complete string. Use `await chain.batch(inputs, { maxConcurrency: 3 })` for an array in input order.

A server exposing OpenAI-compatible Chat Completions can fill the same role. Supply its API root, including the version path, and the served model name.

```ts
import { ChatOpenAI } from 'langchain-typescript';

const model = new ChatOpenAI({ baseURL: 'http://127.0.0.1:8000/v1', model: 'local' });
const answer = await model.invoke('Name a city in France.');
console.log(answer.text, answer.usage_metadata);
```

For a LiteLLM gateway, set `baseURL` to the gateway's API root, such as
`http://127.0.0.1:4000/v1`, and `model` to its public chat alias. Pass a scoped
key as `apiKey` for an authenticated gateway. The client reads `OPENAI_API_KEY`
automatically only when using its default OpenAI endpoint.

## Search documents

`HashEmbeddings` turns shared terms into deterministic local vectors. For semantic similarity, use `OllamaEmbeddings` or `OpenAIEmbeddings` with a trained embedding model.

```ts
import { Document, HashEmbeddings, MemoryVectorStore } from 'langchain-typescript';

const docs = [
  new Document({ pageContent: 'Saturday hours are 10 AM to 4 PM.', metadata: { source: 'hours' } }),
  new Document({ pageContent: 'Cards last three years.', metadata: { source: 'membership' } }),
];
const store = await MemoryVectorStore.fromDocuments(docs, new HashEmbeddings());
const matches = await store.asRetriever({ k: 1 }).invoke('Saturday hours');
console.log(matches[0]?.metadata.source, matches[0]?.pageContent);
```

This prints `hours Saturday hours are 10 AM to 4 PM.` To search just the membership records, use `store.asRetriever({ k: 1, filter: { source: 'membership' } })`. For more complex rules, pass a function as the filter. It sees a snapshot of the documents present when ranking begins.

For a complete retrieval and generation example, run `node examples/retrieval.mjs` with Ollama serving `all-minilm` and `qwen2.5:0.5b`. The example prints the selected source before the answer. Set `OLLAMA_HOST`, `EMBEDDING_MODEL`, and `CHAT_MODEL` to choose your endpoint and models.

### Use float32 embeddings

Set `encodingFormat` to `'base64'` for an OpenAI-compatible endpoint that serves little-endian float32 vectors. This example uses a LiteLLM gateway with an embedding alias called `mini`.

```ts
import { Document, MemoryVectorStore, OpenAIEmbeddings } from 'langchain-typescript';

const model = new OpenAIEmbeddings({
  model: 'mini',
  baseURL: 'http://127.0.0.1:4000/v1',
  encodingFormat: 'base64',
});
const docs = [
  new Document({ id: '9007199254740993', pageContent: 'Printed receipt' }),
  new Document({ id: '9007199254740994', pageContent: 'Return label' }),
];
const rows = await model.embedDocumentsFloat32(docs.map((doc) => doc.pageContent));
const store = new MemoryVectorStore(model);
await store.addVectors(rows, docs);
const query = await model.embedQueryFloat32('Where is my receipt?');
const hits = await store.similaritySearchVectorWithScore(query, 1);
console.log(hits[0]?.[0].id);
```

The float32 methods return a separate `Float32Array` for each text. The regular `embedDocuments` and `embedQuery` methods return arrays of numbers with either encoding. JSON numbers remain the default on the wire. `OllamaEmbeddings` also offers the float32 methods using its native JSON endpoint.

Both clients send repeated texts once per call and restore every position in input order. Choose `deduplicate: false` to send each occurrence to the model. Use `CacheBackedEmbeddings` for reuse across separate calls.

## Rerank close matches

Fetch a wider shortlist from your vector index, then call `rerankByCosine` with the original embeddings from the same snapshot. The function uses double precision for scoring, returns pairs of the original hit and its new score, and keeps input order for ties. The shortlist defines the candidates. A zero vector scores zero.

```ts
import { rerankByCosine } from 'langchain-typescript';

const original = [Float32Array.of(0.1842293, 0.7436627), Float32Array.of(0.1841954, 0.7435666)];
const hits = [{ row: 1 }, { row: 0 }];
const best = rerankByCosine(original[0]!, hits, (hit) => original[hit.row]!, 1);
console.log(best[0]?.[0].row); // 0
```

## Call a typed function

Use Zod 4 to describe the input. The same schema supplies the model's tool definition and validates arguments before the handler runs. Import Zod directly in your application with `npm install zod`.

```ts
import { ChatOllama, MemorySaver, createAgent, tool } from 'langchain-typescript';
import { z } from 'zod';

const stock = tool(({ sku }) => ({ filters: 24, grinders: 3 })[sku], {
  name: 'stock',
  description: 'Read the inventory count. Use filters for coffee filters and grinders for coffee grinders.',
  schema: z.object({ sku: z.enum(['filters', 'grinders']) }),
  returnDirect: true,
});

const workflow = createAgent({
  model: new ChatOllama({ model: 'qwen2.5:0.5b', temperature: 0, numPredict: 64 }),
  tools: [stock],
  checkpointer: new MemorySaver(),
  maxIterations: 4,
});
const config = { configurable: { thread_id: 'warehouse' } };
const result = await workflow.invoke(
  { messages: ['How many filters are in stock? Use the stock tool with sku "filters".'] },
  config,
);
console.log(result.messages.at(-1)?.text);
```

The schema lists the available product codes. With `returnDirect`, the application receives the count straight from the inventory function. Choose a model with tool calling support for this workflow. `examples/tools.mjs` exercises the same path with deterministic decisions. Use trusted application context for authorization, and expose functions that suit the current user.

## Guides

[Streaming](#stream-a-reply) · [Retrieval](#search-documents) · [Tools](#call-a-typed-function)

## Development

| Command | What it checks |
| --- | --- |
| `npm test` | Build, unit tests, stream protocols, conversation storage, document search |
| `npm run typecheck` | Strict TypeScript and public API inference |
| `npm run format:check` | Source, scripts, examples, and tests |
| `npm run test:package` | Tarball contents, clean install, ESM imports, examples, and consumer types |
| `npm run test:reference` | Local behavior compared with official JavaScript packages |
| `npm run test:models` | Real local inference and embeddings with two server implementations |

The [API guide](FEATURES.md) describes the optional reference and model setups, streaming details, data storage, and compatibility scope.
