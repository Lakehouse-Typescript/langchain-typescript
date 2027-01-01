import { z } from 'zod';
import {
  AIMessage,
  filterMessages,
  mapChatMessagesToStoredMessages,
  BaseMessage,
  ChatModel,
  ChatOllama,
  ChatPromptTemplate,
  createAgent,
  createRetrieverTool,
  createRetrievalChain,
  createStuffDocumentsChain,
  Document,
  HashEmbeddings,
  OpenAIEmbeddings,
  MemoryVectorStore,
  rerankByCosine,
  RunnableLambda,
  RunnableMap,
  RunnablePassthrough,
  RunnableSequence,
  StringOutputParser,
  StructuredOutputParser,
  tool,
} from 'langchain-typescript';

function expect<T>(_value: T): void {}
const replies = [new AIMessage('hello')] as const;
expect<AIMessage[]>(filterMessages(replies, { includeTypes: ['ai'] as const }));
mapChatMessagesToStoredMessages(replies);
// @ts-expect-error Filter names come from the supported message types.
filterMessages(replies, { excludeTypes: ['reply'] });
const shortlist = [{ id: 9_007_199_254_740_993n, row: Float32Array.of(1, 2) }];
expect<[(typeof shortlist)[number], number][]>(rerankByCosine([1, 2], shortlist, (hit) => hit.row, 1));
const model = new ChatOllama({ model: 'tiny' });
const prompt = ChatPromptTemplate.fromMessages<{ query: string }>([
  ['system', 'Be brief'],
  ['human', '{query}'],
]);
const chain = prompt.pipe(model).pipe(new StringOutputParser());
expect<Promise<string>>(chain.invoke({ query: 'hello' }));
expect<AsyncIterable<string>>(chain.stream({ query: 'hello' }));
// @ts-expect-error query is required by the prompt
chain.invoke({});
// @ts-expect-error incompatible step input
chain.pipe((n: number) => n + 1);
const len = RunnableLambda.from((s: string) => s.length);
const multi = RunnableMap.from({ size: len, name: new RunnablePassthrough<string>() });
expect<Promise<{ size: number; name: string }>>(multi.invoke('a'));
expect<Promise<number>>(multi.pick('size').invoke('a'));
expect<Promise<{ size: number; name: string; adjective: string }>>(
  multi.assign({ adjective: (v) => (v.size > 4 ? 'long' : 'short') }).invoke('hello'),
);
const seq = RunnableSequence.from([len, (n: number) => String(n)]);
expect<Promise<string>>(seq.invoke('hi'));
const parser = StructuredOutputParser.fromZodSchema(z.object({ ok: z.boolean() }));
expect<Promise<{ ok: boolean }>>(model.pipe(parser).invoke('q'));
const schema = z.object({ a: z.number(), b: z.number() });
const sum = tool(({ a, b }) => a + b, { name: 'sum', description: 'Sum', schema });
expect<Promise<number>>(sum.invoke({ a: 1, b: 2 }));
// @ts-expect-error numeric inputs
sum.invoke({ a: 'one', b: 2 });
expect<Promise<{ a: number; b: number }>>(model.withStructuredOutput(schema).invoke('one and two'));
const loop = createAgent({ model, tools: [sum], responseFormat: schema });
expect<Promise<{ messages: BaseMessage[]; structuredResponse?: { a: number; b: number } }>>(
  loop.invoke({ messages: ['hi'] }),
);
const store = await MemoryVectorStore.fromDocuments(
  [new Document({ pageContent: 'hi' })],
  new HashEmbeddings(),
);
const fetchDocs = createRetrieverTool(store.asRetriever(), { name: 'docs', description: 'Read' });
expect<Promise<string>>(fetchDocs.invoke({ query: 'hi' }));
const llm = new ChatModel(() => new AIMessage('hello'));
const combineDocsChain = await createStuffDocumentsChain({
  llm,
  prompt: ChatPromptTemplate.fromTemplate('{context} {input}'),
});
const retrieval = await createRetrievalChain({ combineDocsChain, retriever: store.asRetriever() });
expect<Promise<{ answer: string; context: Document[] }>>(retrieval.invoke({ input: 'what?' }));
const streamFn = RunnableLambda.from(async function* (s: string) {
  yield s;
  yield s + '!';
});
expect<Promise<string>>(streamFn.invoke('a'));
expect<AsyncIterable<string>>(streamFn.stream('a'));
for await (const [fragment, metadata] of loop.stream({ messages: ['hello'] }, { streamMode: 'messages' })) {
  expect<string>(fragment.text);
  expect<'model' | 'tools'>(metadata.langgraph_node);
}
const transform = tool(({ count }) => count.toFixed(2), {
  name: 'format',
  description: 'Format a count',
  schema: z.object({ count: z.string().transform(Number) }),
});
expect<Promise<string>>(transform.invoke({ count: '3' }));
// @ts-expect-error the public input is the unparsed schema shape
transform.invoke({ count: 3 });
expect<Promise<{ tool_call_id: string }>>(
  sum.invoke({ type: 'tool_call', id: '1', name: 'sum', args: { a: 1, b: 2 } }),
);

const remote = new OpenAIEmbeddings({ model: 'tiny', encodingFormat: 'base64' });
const vectors = await remote.embedDocumentsFloat32(['hi'] as const);
expect<Float32Array[]>(vectors);
expect<Promise<number[][]>>(remote.embedDocuments(['hi']));
expect<Promise<string[]>>(store.addVectors(vectors, [new Document({ pageContent: 'hi' })]));
const queryVector = await remote.embedQueryFloat32('hi');
expect<Promise<[Document, number][]>>(store.similaritySearchVectorWithScore(queryVector));
