# LangChain TypeScript - Build streaming chat with document retrieval

Find passages in your documents by keyword, vector similarity or a mix of both. This independent Node.js library also supports streaming chat and typed function calls. It follows selected LangChain JavaScript conventions.

Node.js 22.15+ · [Quick start](#quick-start) · [Install from source](#install-from-source) · [Read a streamed reply](#read-a-streamed-reply) · [Features](https://github.com/Lakehouse-Typescript/langchain-typescript/blob/main/FEATURES.md) · [Guide](https://github.com/Lakehouse-Typescript/langchain-typescript/blob/main/GUIDE.md) · [Ecosystem](https://github.com/Lakehouse-Typescript/lakehouse-ecosystem-docs) · [Apache 2.0](LICENSE)

## Quick start

Try asking a coffee handbook how to store beans. From the repository root, run the [offline search](examples/search.mjs).

```sh
npm ci
npm run build
node examples/search.mjs "How should I keep coffee beans?"
```

The search combines keyword and vector rankings. The best match comes from the handbook’s `storage` section.

```text
[storage] Keep coffee beans in an airtight container away from sunlight.
```

## Search your own documents

For a keyword-only search, give `BM25Retriever.fromDocuments` a list of documents. Save this as `search.mts` in the same directory and run `node --experimental-strip-types search.mts`.

```ts
import { BM25Retriever, Document } from 'langchain-typescript';

const search = BM25Retriever.fromDocuments([
  new Document({ pageContent: 'Keep coffee beans in an airtight container.' }),
  new Document({ pageContent: 'Rinse the filter before brewing.' }),
]);
const [hit] = await search.invoke('coffee beans');
console.log(hit.pageContent);
```

The top match is `Keep coffee beans in an airtight container.` Try changing the query to `filter` to find the brewing tip.

## Read a streamed reply

The [local streaming example](https://github.com/Lakehouse-Typescript/lakehouse-ecosystem-docs/blob/main/docs/guides/independent-packages.md#stream-a-chat-response) splits a response into single bytes. Compare the final text, `Zürich, 東京`, when the client reads it directly and through a proxy.

## Run the example locally

From the repository root, run `npm run demo` after installing dependencies to try the [local example](examples/search.mjs). The first result explains how to store coffee beans.

## Install from source

Run these commands from the repository root to test the package in a temporary project. The final command prints `BM25Retriever`, confirming that the installed package exports it.

```sh
npm install
app=$(mktemp -d)
npm pack --silent --pack-destination "$app"
npm --prefix "$app" install "$app"/*.tgz
(cd "$app" && node --input-type=module -e "import { BM25Retriever } from 'langchain-typescript'; console.log(BM25Retriever.name)")
```

## Guides

[Index your own documents](GUIDE.md#search-documents) · [Stream a reply with Ollama](GUIDE.md#stream-a-reply) · [Call a typed function](GUIDE.md#call-a-typed-function) · [Development](GUIDE.md#development)
