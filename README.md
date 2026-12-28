# LangChain TypeScript — Document retrieval and streaming chat

Search documents with keyword and vector rankings, stream chat replies and call typed functions in Node.js. This independent library follows selected LangChain JavaScript conventions.

Node.js 22.15+ · [Quick start](#quick-start) · [Features](https://github.com/Lakehouse-Typescript/langchain-typescript/blob/main/FEATURES.md) · [Guide](https://github.com/Lakehouse-Typescript/langchain-typescript/blob/main/GUIDE.md) · [Ecosystem](https://github.com/Lakehouse-Typescript/lakehouse-ecosystem-docs) · [Apache 2.0](LICENSE)

## Quick start

Run the [offline search example](examples/search.mjs) from the repository root.

```sh
npm ci
npm run build
node examples/search.mjs "How should I keep coffee beans?"
```

The first match identifies the source and returns its storage advice.

```text
[storage] Keep coffee beans in an airtight container away from sunlight.
```

## Search your own documents

Save this as `search.mts` in the built checkout and run `node --experimental-strip-types search.mts`. The first result gives the storage tip.

```ts
import { BM25Retriever, Document } from 'langchain-typescript';

const search = BM25Retriever.fromDocuments([
  new Document({ pageContent: 'Keep coffee beans in an airtight container.' }),
  new Document({ pageContent: 'Rinse the filter before brewing.' }),
]);
const [hit] = await search.invoke('coffee beans');
console.log(hit.pageContent);
```

## Guides

[Index your own documents](GUIDE.md#search-documents) · [Stream a reply with Ollama](GUIDE.md#stream-a-reply) · [Call a typed function](GUIDE.md#call-a-typed-function) · [Development](GUIDE.md#development)
