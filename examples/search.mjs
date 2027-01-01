// Run `npm run demo` from the repository root.

import {
  BM25Retriever,
  Document,
  EnsembleRetriever,
  HashEmbeddings,
  MemoryVectorStore,
  RecursiveCharacterTextSplitter,
} from 'langchain-typescript';

const handbook = [
  new Document({
    pageContent: 'Keep coffee beans in an airtight container away from sunlight.',
    metadata: { source: 'storage' },
  }),
  new Document({
    pageContent: 'For a pour-over, rinse the filter before adding the grounds.',
    metadata: { source: 'brewing' },
  }),
  new Document({
    pageContent: 'Clean the grinder every week with a soft brush.',
    metadata: { source: 'maintenance' },
  }),
];
const splitter = new RecursiveCharacterTextSplitter({ chunkSize: 90, chunkOverlap: 12 });
const chunks = await splitter.splitDocuments(handbook);
const index = await MemoryVectorStore.fromDocuments(chunks, new HashEmbeddings());
const search = new EnsembleRetriever({
  retrievers: [BM25Retriever.fromDocuments(chunks), index.asRetriever({ k: 3 })],
  weights: [0.6, 0.4],
  idKey: 'source',
  k: 1,
});
const query = process.argv.slice(2).join(' ') || 'How should I keep coffee beans?';
for (const hit of await search.invoke(query)) {
  console.log(`[${hit.metadata.source}] ${hit.pageContent}`);
}
