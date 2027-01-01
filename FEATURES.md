# API guide

[Project overview](README.md) · [Quick start](README.md#quick-start) · [Guide](GUIDE.md)

[Composition](#composition) · [Models and tools](#models-and-tools) · [Storage](#storage) · [Retrieval](#retrieval) · [Local verification](#local-verification)

Import public APIs from `langchain-typescript` or use the focused entry points listed below. The runtime uses Node.js built-ins, Zod for typed schemas, and Ajv for JSON Schema. Reference packages run separately during comparison checks.

## Composition

| Entry point | Main exports |
| --- | --- |
| `/runnables` | `Runnable`, `RunnableLambda`, `RunnableGenerator`, `RunnableSequence`, `RunnableMap`, `RunnableParallel`, `RunnableBranch`, `RunnablePassthrough`, `collect`, `concat` |
| `/messages` | `HumanMessage`, `SystemMessage`, `AIMessage`, `AIMessageChunk`, `ToolMessage`, `filterMessages`, `trimMessages`, message converters and storage helpers |
| `/prompts` | `PromptTemplate`, `ChatPromptTemplate`, `MessagesPlaceholder`, `StringPromptValue`, `ChatPromptValue` |
| `/output_parsers` | String, byte, list, JSON, and structured parsers |

Use `.pipe(step)` for sequential work. A map runs independent branches on one input. During streaming each branch emits a keyed update. `.assign({ key: step })` adds computed fields and `.pick('key')` selects a field. `RunnableBranch.from([[predicate, action], fallback])` evaluates predicates in order and preserves every selected result, including `0`, `false`, and empty text.

`.batch` uses eight workers by default. Its third argument accepts `{ returnExceptions: true }` to return individual errors in their original positions. `.withRetry({ stopAfterAttempt: 3 })` uses exponential delays. `.withFallbacks({ fallbacks: [backup] })` tries alternate steps on failure. Stream recovery applies until the first chunk, so each displayed fragment arrives once. Place retries around repeatable operations.

Pass `signal` or a `timeout` in milliseconds to an invocation. Nested steps receive the same deadline. Functions receive the input and a configuration object, including `context`, `metadata`, `tags`, and `signal`. Pass the signal along to asynchronous work.

```ts
for await (const event of chain.streamEvents(input, { version: 'v2', includeTypes: ['chat_model'] })) {
  console.log(event.event, event.name, event.run_id);
}
```

Events carry parent IDs and start, stream, end, or error data. `callbacks` accepts functions that receive the same event objects. Event data can contain conversation text and tool outputs. Choose fields for logging accordingly.

Templates use `{name}` for substitutions and doubled braces for literal braces. `partial()` accepts text or deferred values. For chat history use `new MessagesPlaceholder('history')` or `['placeholder', '{history}']` for an optional array. Roles accept `human`/`user` and `ai`/`assistant`.

String and byte parsers pass through fragments. List parsers stream one-item arrays. `JsonOutputParser` emits successive snapshots as values become available and checks the completed JSON. Use the last snapshot as the result. `StructuredOutputParser` validates the complete response against a schema. `collect` combines additive chunks such as text, message fragments, and retrieval updates.

Use `trimMessages(history, { maxTokens: 2048, tokenCounter: countTokensApproximately, includeSystem: true, startOn: 'human' })` to keep recent turns with a leading system instruction. Pass your model's counting function for a model-specific budget. `allowPartial` can retain a portion of a text message. Tool requests and replies stay whole.

## Models and tools

| Entry point | Main exports |
| --- | --- |
| `/chat_models` | `BaseChatModel`, `ChatModel` for a callback, `FakeListChatModel` for scripted responses |
| `/providers` | `ChatOllama`, `ChatOpenAI`, `initChatModel`, `ModelHTTPError` |
| `/tools` | `tool`, `StructuredTool`, `createRetrieverTool`, `ToolInputError` |
| `/history` | `InMemoryChatMessageHistory`, `RunnableWithMessageHistory`, `MemorySaver`, `FileSaver` |
| Root | `createAgent`, `ToolLoop`, `IterationLimitError` |

`ChatOllama` uses `/api/chat` with text messages and newline-delimited JSON. `ChatOpenAI` uses `/chat/completions` with server-sent events. It accepts text and OpenAI-format input blocks. Both return `AIMessage` for complete replies and `AIMessageChunk` for streamed replies. `(await collect(model.stream(input))).toMessage()` combines tool arguments, response metadata, and usage into a complete message. Set `streamUsage: false` for compatible servers that expect basic streaming options.

Supply `baseURL`, `headers`, `apiKey`, `timeout`, or a custom `fetch` on the connection. The default OpenAI host reads `OPENAI_API_KEY`. Custom endpoints use the credentials you explicitly pass. `initChatModel` supports `ollama:` and `openai:` prefixes.

Call `tool.invoke(args)` for a typed return value. An invocation with `{ type: 'tool_call', id, name, args }` returns a `ToolMessage` carrying that ID. Zod defaults and transforms run once before the function receives the parsed value.

`bindTools` attaches definitions. `withStructuredOutput(schema)` requests JSON from the provider and validates it locally. Provider support for tool choice, schema constraints, and token accounting depends on the served model. Supply application-owned schemas. JSON Schema validation covers draft 7 and 2020-12 structural constraints. Use Zod refinements for formats and business rules.

`createAgent` accepts a model, tools, an optional system prompt, and an optional checkpointer. The default limit is 20 model calls. Set `maxIterations` to choose a budget. `beforeModel` can select context for each call. `responseFormat` adds a validated `structuredResponse` to the result. The default mode checks the entire tool batch before execution. Calls can run concurrently, with results assembled in request order. Use `maxConcurrency: 1` for sequential work. A handler with `returnDirect` completes the turn with its tool output. Opt in to model-visible error feedback using `handleToolErrors` or a custom error formatter.

| Stream mode | Output |
| --- | --- |
| `values` | Conversation snapshots at the input, model, and tool stages |
| `updates` | New messages keyed by `model` or `tools` |
| `messages` | Tuples of a model fragment or tool result and the producing step |

## Storage

Set `configurable.thread_id` for a saved conversation. `MemorySaver` keeps snapshots in the process. `FileSaver(directory)` stores one JSON file per thread using atomic replacement. Use IDs of 1–170 UTF-8 bytes and a directory private to the application. The file lock coordinates writers inside one Node.js process. For multiple processes, implement `Checkpointer` with coordination in shared storage.

Turns save on successful completion. Consume the whole stream to commit a turn. The previous conversation stays available until a turn finishes successfully. External actions have their own lifecycle, so use idempotent handlers for repeatable operations. `getState(config)` reads a snapshot, and `deleteThread(id)` clears it. `RunnableWithMessageHistory` uses `configurable.sessionId` to wrap a prompt or chain with a separate history store.

## Retrieval

| Entry point | Main exports |
| --- | --- |
| `/documents` | `Document`, `TextLoader`, `JSONLoader`, `DirectoryLoader` |
| `/text_splitter` | `CharacterTextSplitter`, `RecursiveCharacterTextSplitter`, `MarkdownTextSplitter` |
| `/embeddings` | `HashEmbeddings`, `OpenAIEmbeddings`, `OllamaEmbeddings`, `CacheBackedEmbeddings` |
| `/vectorstores` | `MemoryVectorStore`, `VectorStoreRetriever`, `cosineSimilarity`, `rerankByCosine` |
| `/retrievers` | `BaseRetriever`, `BM25Retriever`, `EnsembleRetriever` |
| `/chains` | `createStuffDocumentsChain`, `createHistoryAwareRetriever`, `createRetrievalChain` |

`DirectoryLoader` visits regular files in name order and supports text, Markdown, and JSON by default. JSON pointers select subtrees of string values. Splitters attach one-based inclusive `metadata.loc.lines`. They measure UTF-16 length by default and keep Unicode code points whole. Character splitting treats each separator-delimited unit as indivisible. Recursive splitting falls back from paragraphs to lines, spaces, then code points.

`HashEmbeddings` measures shared tokens with signed feature hashing. For semantic search choose a trained model. The embedding cache has a bounded least-recently-used policy, separate query and document keys, and batch deduplication.

Remote embedding clients group repeated text across batches and keep response indexes aligned with the input. [Float32 embeddings](GUIDE.md#use-float32-embeddings) pass directly into vector search. OpenAI-compatible endpoints can send packed rows as base64.

`MemoryVectorStore` performs exact cosine search over normalized dense vectors. It validates the entire batch before writing, replaces existing IDs, and supplies IDs for new documents. Use `save(path)` and `MemoryVectorStore.load(path, embeddings)` for JSON snapshots. Reopen with the same embedding model and dimensions. Snapshots preserve text, IDs, normalized vectors, and JSON-compatible metadata. Metadata can also contain `bigint` values, including nested IDs and nanosecond timestamps. The writer keeps version 1 for ordinary JSON and uses version 2 for bigints. The reader accepts both versions and preserves exact self matches across restarts.

Use a metadata object for exact matching or supply a predicate. `asRetriever({ searchType: 'mmr', k: 3, searchKwargs: { fetchK: 12, lambda: 0.5 } })` balances relevance and diversity. `BM25Retriever` scores matching terms with document length normalization. `EnsembleRetriever` combines ranked lists using weighted reciprocal rank fusion. Supply a shared metadata key in `idKey` when combining stores that assign different IDs.

`createRetrievalChain` returns the original inputs, `context` documents, and an `answer`. During streaming, the first update contains the sources. Later updates carry answer fragments. `createHistoryAwareRetriever` rephrases follow-up questions when history is present.

## Local verification

`npm run test:reference` installs the official `langchain`, `@langchain/core`, `@langchain/textsplitters`, and `@langchain/classic` packages in a temporary directory and prints their versions. Set `LANGCHAIN_REFERENCE_ROOT` to reuse a directory containing these packages in `node_modules`. The comparisons exercise public outputs, including prompt formatting, chunk boundaries, stream order, cosine ranking, and tool call correlation. Each run checks a selected set of behaviors.

`npm run test:models` uses built sibling checkouts of `ollama-typescript` and `vllm-typescript`. Point `OLLAMA_TS_ROOT` and `VLLM_TS_ROOT` to alternate checkouts. Set `OLLAMA_TS_MODELS` to an Ollama TypeScript store containing `qwen2.5:0.5b`, `smollm2:135m`, and `all-minilm`. The script starts loopback servers on ephemeral ports, checks both protocols, and closes each server after use.
