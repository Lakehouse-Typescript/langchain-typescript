import {
  ChatOllama,
  ChatPromptTemplate,
  Document,
  MemoryVectorStore,
  OllamaEmbeddings,
  PromptTemplate,
  createRetrievalChain,
  createStuffDocumentsChain,
} from 'langchain-typescript';

const baseUrl = process.env.OLLAMA_HOST;
const llm = new ChatOllama({
  baseUrl,
  model: process.env.CHAT_MODEL ?? 'qwen2.5:0.5b',
  temperature: 0,
  numPredict: 80,
});
const embeddings = new OllamaEmbeddings({ baseUrl, model: process.env.EMBEDDING_MODEL ?? 'all-minilm' });
const source = [
  new Document({ pageContent: 'The library opens at 10 AM on Saturdays.', metadata: { source: 'hours' } }),
  new Document({
    pageContent: 'A library card is valid for three years.',
    metadata: { source: 'membership' },
  }),
];
const store = await MemoryVectorStore.fromDocuments(source, embeddings);
const prompt = ChatPromptTemplate.fromMessages([
  ['system', 'Answer in one sentence using this reference.\n{context}'],
  ['human', '{input}'],
]);
const combineDocsChain = await createStuffDocumentsChain({
  llm,
  prompt,
  documentPrompt: PromptTemplate.fromTemplate('[{source}] {page_content}'),
});
const chain = await createRetrievalChain({ retriever: store.asRetriever({ k: 1 }), combineDocsChain });
const input = process.argv.slice(2).join(' ') || 'When does the library open on Saturday?';
for await (const part of chain.stream({ input }, { timeout: 120000 })) {
  if (part.context) console.log('Sources', part.context.map((doc) => doc.metadata.source).join(', '));
  if (part.answer) process.stdout.write(part.answer);
}
process.stdout.write('\n');
