# LangChain TypeScript — Document search and chat workflows

Build a searchable collection of documents, stream a chat response, and let a model call typed functions. This independent TypeScript library targets Node.js 22.15+ and ESM. Its prompt, runnable, message, retrieval, and tool APIs follow selected LangChain JavaScript conventions.

Node.js 22.15+ · [Quick start](#quick-start) · [Features](FEATURES.md) · [Examples](examples) · [Development](#development) · [License](#license)

## Quick start

From the checkout, build the library and try two offline examples.

```sh
npm ci
npm run build
node examples/search.mjs "How should I keep coffee beans?"
node examples/tools.mjs
```

```text
[storage] Keep coffee beans in an airtight container away from sunlight.
24 units in stock.
```

The search example combines keyword and vector rankings. The tool example uses a local function to request a stock count and summarize the result. Both run entirely in Node.js.

To use the library in another project, run `npm pack` here and install the resulting archive there.

```sh
npm install /path/to/langchain-typescript-0.1.0.tgz
```

## Stream a reply

This example uses a local Ollama model. To explore retrieval or function
calls offline, start with the [quick start](#quick-start).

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

## License

[Apache License 2.0](LICENSE)
