import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, rm, writeFile, mkdir } from 'node:fs/promises';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import {
  Document,
  DirectoryLoader,
  JSONLoader,
  CharacterTextSplitter,
  RecursiveCharacterTextSplitter,
  HashEmbeddings,
  CacheBackedEmbeddings,
  OpenAIEmbeddings,
  OllamaEmbeddings,
  MemoryVectorStore,
  BM25Retriever,
  EnsembleRetriever,
  cosineSimilarity,
  createRetrievalChain,
  createStuffDocumentsChain,
  createHistoryAwareRetriever,
  ChatPromptTemplate,
  PromptTemplate,
  ChatModel,
  FakeListChatModel,
  createRetrieverTool,
  collect,
} from '../dist/index.js';

async function temp(t) {
  const dir = await mkdtemp(join(tmpdir(), 'docs-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  return dir;
}
const make = (pageContent, id, metadata = {}) => new Document({ pageContent, metadata, id });
test('directory ingestion is deterministic and preserves JSON pointer escaping', async (t) => {
  const dir = await temp(t);
  await mkdir(join(dir, 'sub'));
  await writeFile(
    join(dir, 'sub', 'x.json'),
    JSON.stringify({ 'a/b': [{ body: 'A' }, { body: 'B' }], title: 'T' }),
  );
  await writeFile(join(dir, 'readme.md'), '\ufeffNotes');
  await writeFile(join(dir, 'image.jpg'), 'x');
  const docs = await new DirectoryLoader(dir).load();
  assert.deepEqual(
    docs.map((d) => d.pageContent),
    ['Notes', 'A', 'B', 'T'],
  );
  const values = await new JSONLoader(join(dir, 'sub', 'x.json'), '/a~1b').load();
  assert.deepEqual(
    values.map((v) => v.metadata.pointer),
    ['/a~1b/0/body', '/a~1b/1/body'],
  );
});
test('splitters respect overlap, repeated lines, nested location metadata and Unicode boundaries', async () => {
  const split = new RecursiveCharacterTextSplitter({ chunkSize: 9, chunkOverlap: 2 });
  const src = 'A\nB\nC\nD\nE\nF\nG\nH\nI';
  const docs = await split.createDocuments(
    [src],
    [{ source: 'book', loc: { page: 2, lines: { from: 11, to: 19 } } }],
  );
  assert.deepEqual(
    docs.map((d) => d.metadata.loc.lines),
    [
      { from: 11, to: 15 },
      { from: 15, to: 18 },
      { from: 18, to: 19 },
    ],
  );
  assert.equal(docs[1].metadata.loc.page, 2);
  assert.deepEqual(
    await new CharacterTextSplitter({ separator: ' ', chunkSize: 10, chunkOverlap: 3 }).splitText(
      'one two three four five six',
    ),
    ['one two', 'two three', 'four five', 'six'],
  );
  const unicode = await new RecursiveCharacterTextSplitter({ chunkSize: 5, chunkOverlap: 1 }).splitText(
    '🌳'.repeat(8),
  );
  assert.ok(unicode.every((str) => str.isWellFormed() && str.length <= 5));
  assert.equal(unicode.join(''), '🌳'.repeat(8));
  assert.throws(() => new RecursiveCharacterTextSplitter({ chunkSize: 4, chunkOverlap: 4 }), RangeError);
  assert.deepEqual(await split.splitText('   '), []);
});
test('batch embeddings restore index order and reject malformed remote responses', async () => {
  const sent = [];
  const embeddings = new OpenAIEmbeddings({
    model: 'tiny',
    batchSize: 2,
    fetch: async (_, init) => {
      const { input } = JSON.parse(init.body);
      sent.push(input);
      return Response.json({
        data: input.map((s, index) => ({ index, embedding: [s.length, 1] })).reverse(),
      });
    },
  });
  assert.deepEqual(await embeddings.embedDocuments(['a', 'bb', 'ccc']), [
    [1, 1],
    [2, 1],
    [3, 1],
  ]);
  assert.deepEqual(sent, [['a', 'bb'], ['ccc']]);
  const bad = new OpenAIEmbeddings({
    model: 'x',
    fetch: async () =>
      Response.json({
        data: [
          { index: 0, embedding: [1] },
          { index: 0, embedding: [1] },
        ],
      }),
  });
  await assert.rejects(bad.embedDocuments(['a', 'b']), /index/);
  const other = new OllamaEmbeddings({
    model: 'x',
    fetch: async () => Response.json({ embeddings: [[1], [1, 2]] }),
  });
  await assert.rejects(other.embedDocuments(['a', 'b']), /dimension/);
});
test('cache deduplicates batches, isolates query and document vectors and returns private copies', async () => {
  const calls = [];
  const cached = new CacheBackedEmbeddings(
    {
      async embedDocuments(texts) {
        calls.push(texts);
        return texts.map((s) => [s.length]);
      },
      async embedQuery() {
        return [0];
      },
    },
    2,
  );
  const vectors = await cached.embedDocuments(['cat', 'dog', 'cat']);
  vectors[0][0] = 100;
  assert.deepEqual(await cached.embedDocuments(['cat']), [[3]]);
  assert.deepEqual(await cached.embedQuery('cat'), [0]);
  assert.deepEqual(calls, [['cat', 'dog']]);
  assert.deepEqual(vectors[2], [3]);
  await cached.embedDocuments(['dog']);
  assert.equal(calls.length, 2);
});
const sample = [
  make('apple', 'a', { category: 'fruit' }),
  make('pear', 'p', { category: 'fruit' }),
  make('tree', 't', { category: 'plant' }),
];
const fixed = {
  async embedQuery() {
    return [1, 0];
  },
  async embedDocuments() {
    return [
      [1, 0],
      [0.99, 0.01],
      [0, 1],
    ];
  },
};
test('vector search supports score, filter, MMR, stable ties, finite values and copy isolation', async () => {
  const store = await MemoryVectorStore.fromDocuments(sample, fixed);
  const hits = await store.similaritySearchWithScore('x');
  assert.deepEqual(
    hits.map(([doc]) => doc.id),
    ['a', 'p', 't'],
  );
  assert.equal(hits[0][1], 1);
  hits[0][0].metadata.category = 'edited';
  assert.deepEqual(
    (await store.similaritySearch('x', 5, { category: 'fruit' })).map((d) => d.id),
    ['a', 'p'],
  );
  assert.equal((await store.similaritySearch('x', 1, (d) => d.metadata.category === 'plant'))[0].id, 't');
  const diverse = store.asRetriever({ searchType: 'mmr', k: 2, searchKwargs: { lambda: 0.2, fetchK: 3 } });
  assert.deepEqual(
    (await diverse.invoke('x')).map((d) => d.id),
    ['a', 't'],
  );
  assert.equal((await store.asRetriever({ scoreThreshold: 0.99 }).invoke('x')).length, 2);
  assert.equal(cosineSimilarity([0, 0], [3, 4]), 0);
  assert.equal(cosineSimilarity([1e308, 0], [1e308, 0]), 1);
  assert.throws(() => cosineSimilarity([1, NaN], [1, 2]), /finite/);
  await assert.rejects(store.similaritySearchVectorWithScore([1]), /dimension/);
});
test('similarity search stops before ranking if the embedding call is cancelled', async () => {
  const controller = new AbortController();
  const reason = new Error('cancelled during embedding');
  const store = await MemoryVectorStore.fromDocuments(sample, {
    ...fixed,
    async embedQuery() {
      controller.abort(reason);
      return [1, 0];
    },
  });
  await assert.rejects(
    store.similaritySearchWithScore('x', 1, () => assert.fail('unexpected ranking'), {
      signal: controller.signal,
    }),
    (error) => error === reason,
  );
});
test('bounded ranking matches a stable full sort across batches, filters and ties', async () => {
  const store = new MemoryVectorStore(fixed);
  const vectors = Array.from({ length: 125 }, (_, i) => [((i * 7) % 17) - 8, 1]);
  const docs = vectors.map((_, i) => make('row', String(i), { group: i % 2 }));
  await store.addVectors(vectors, docs);
  const reference = vectors
    .map((v, i) => ({ id: String(i), score: cosineSimilarity(v, [1, 0]) }))
    .sort((a, b) => b.score - a.score);
  for (const k of [0, 1, 3, 12, 125, 200]) {
    const hits = await store.similaritySearchVectorWithScore([1, 0], k);
    assert.deepEqual(
      hits.map(([doc, score]) => ({ id: doc.id, score })),
      reference.slice(0, k),
    );
    const filtered = await store.search('x', { k, filter: { group: 1 }, scoreThreshold: 0 });
    assert.deepEqual(
      filtered.map((d) => d.id),
      reference
        .filter((r) => Number(r.id) % 2 && r.score >= 0)
        .slice(0, k)
        .map((r) => r.id),
    );
  }
});
test('atomic upserts, deletion, persistence and malformed snapshots', async (t) => {
  const store = await MemoryVectorStore.fromDocuments(sample, fixed);
  await assert.rejects(
    store.addVectors([[1, 0], [1]], [make('new', 'n'), make('wrong', 'w')]),
    /dimension/,
  );
  assert.equal(store.size, 3);
  await assert.rejects(
    store.addVectors(
      [
        [1, 0],
        [2, 0],
      ],
      [make('new', 'n'), make('other', 'n')],
    ),
    /distinct/,
  );
  await store.addVectors([[0.8, 0.6]], [make('green apple', 'a')]);
  assert.equal(store.size, 3);
  const file = join(await temp(t), 'store.json');
  await store.save(file);
  const restored = await MemoryVectorStore.load(file, fixed);
  assert.equal((await restored.getByIds(['a']))[0].pageContent, 'green apple');
  await restored.delete({ filter: { category: 'plant' } });
  assert.equal(restored.size, 2);
  await restored.delete({ ids: ['a', 'p'] });
  assert.equal(restored.dimension, undefined);
  await writeFile(file, '{"version":1,"rows":[{}]}');
  await assert.rejects(MemoryVectorStore.load(file, fixed), /document/);
});
test('BM25 preserves exhaustive scores and input-order ties for frequent and rare words', async () => {
  const docs = Array.from({ length: 512 }, (_, i) =>
    make(['base', i % 4 ? 'oak' : 'ash', i % 3 ? 'oak' : 'fir', 'id' + i].join(' '), String(i)),
  );
  const tokens = docs.map((d) => d.pageContent.split(' '));
  for (const query of ['fir ash oak oak', 'id490 id3', 'id511 base', 'missing']) {
    const scores = Array(docs.length).fill(0);
    for (const term of query.split(' ')) {
      const counts = tokens.map((words) => words.filter((w) => w === term).length);
      const df = counts.filter(Boolean).length;
      const idf = Math.log1p((docs.length - df + 0.5) / (df + 0.5));
      counts.forEach((f, i) => {
        scores[i] += (idf * f * 2.5) / (f + 1.5);
      });
    }
    const expected = scores
      .map((s, i) => [String(i), s])
      .filter(([, s]) => s)
      .sort((a, b) => b[1] - a[1]);
    for (const k of [0, 1, 7, 600]) {
      const result = await BM25Retriever.fromDocuments(docs, { k }).searchWithScore(query);
      assert.deepEqual(
        result.map(([d, score]) => [d.id, score]),
        expected.slice(0, k),
      );
    }
  }
});
test('BM25 stays finite when large k1 overflows the intermediate products', async () => {
  const docs = Array.from({ length: 300 }, (_, i) => (i % 3 ? 'snow' : 'rain rain rain rain'));
  const store = BM25Retriever.fromTexts(docs, {}, { k: 3, k1: Number.MAX_VALUE, b: 1 });
  const idf = Math.log1p(200.5 / 100.5);
  const hits = await store.searchWithScore('rain');
  assert.equal(hits.length, 3);
  for (const [doc, score] of hits) {
    assert.equal(doc.pageContent, 'rain rain rain rain');
    assert.equal(score, idf * 2);
  }
});
test('search filters see the rows present when ranking begins', async () => {
  const store = new MemoryVectorStore({});
  await store.addVectors([[1], [1]], [make('a', 'a'), make('b', 'b')]);
  const hits = await store.similaritySearchVectorWithScore([1], 3, (doc) => {
    if (doc.id === 'a') {
      void store.delete({ ids: ['b'] });
      void store.addVectors([[1]], [make('c', 'c')]);
    }
    return true;
  });
  assert.deepEqual(
    hits.map(([doc]) => doc.id),
    ['a', 'b'],
  );
  assert.deepEqual(
    (await store.getByIds(['a', 'b', 'c'])).map((doc) => doc.id),
    ['a', 'c'],
  );
});
test('vector filters use own metadata and keep deletion atomic on a callback error', async () => {
  const store = new MemoryVectorStore({});
  await store.addVectors([[1], [1]], [make('a', 'a', { k: false }), make('b', 'b', { k: true })]);
  const match = async (filter) =>
    (await store.similaritySearchVectorWithScore([1], 2, filter)).map(([d]) => d.id);
  assert.deepEqual(await match({ constructor: Object }), []);
  assert.deepEqual(await match({ k: false }), ['a']);
  await assert.rejects(
    store.delete({
      filter(doc) {
        doc.metadata.k = true;
        if (doc.id === 'b') throw new Error('cancel');
        return true;
      },
    }),
    /cancel/,
  );
  assert.deepEqual(await match({ k: false }), ['a']);
  assert.equal(store.size, 2);
  await store.delete({
    filter(doc) {
      if (doc.id === 'a') void store.addVectors([[1]], [make('new', 'new')]);
      return true;
    },
  });
  assert.deepEqual(await match({}), ['new']);
});
test('keyword and hybrid retrieval feed a source-aware streaming answer', async () => {
  const docs = [
    make('Lake water freezes at zero degrees.', 'lake', { source: 'guide' }),
    make('Pines are evergreen.', 'pine', { source: 'book' }),
  ];
  const vectors = await MemoryVectorStore.fromDocuments(docs, new HashEmbeddings());
  const words = BM25Retriever.fromDocuments(docs);
  assert.deepEqual(await words.invoke('absent'), []);
  const retriever = new EnsembleRetriever({
    retrievers: [words, vectors.asRetriever()],
    weights: [0.6, 0.4],
    k: 1,
  });
  const query = { input: 'When does lake water freeze?' };
  assert.equal((await retriever.invoke(query.input))[0].id, 'lake');
  const tool = createRetrieverTool(retriever, { name: 'notes', description: 'Find notes' });
  assert.equal(await tool.invoke({ query: 'lake' }), docs[0].pageContent);
  const llm = new FakeListChatModel({ responses: ['zero'] });
  const prompt = ChatPromptTemplate.fromMessages([
    ['system', 'Use {context}'],
    ['human', '{input}'],
  ]);
  const combineDocsChain = await createStuffDocumentsChain({
    llm,
    prompt,
    documentPrompt: PromptTemplate.fromTemplate('[{source}] {page_content}'),
  });
  let rendered;
  const chain = await createRetrievalChain({ retriever, combineDocsChain });
  const result = await chain.invoke(query, {
    callbacks: [
      (event) => {
        if (event.event === 'on_chat_model_start') rendered = event.data.input.toString();
      },
    ],
  });
  assert.match(rendered, /\[guide\] Lake water/);
  assert.equal(result.answer, 'zero');
  assert.equal(result.context[0].metadata.source, 'guide');
  assert.deepEqual(await collect(chain.stream(query)), result);
  const chunks = await Array.fromAsync(chain.stream(query));
  assert.equal(chunks[0].context.length, 1);
  assert.deepEqual(
    chunks.slice(1).map((c) => c.answer),
    ['z', 'e', 'r', 'o'],
  );
});
test('history-aware retrieval rewrites only follow-up questions', async () => {
  let calls = 0;
  const retriever = await createHistoryAwareRetriever({
    llm: new ChatModel(() => {
      calls++;
      return 'pear';
    }),
    retriever: BM25Retriever.fromDocuments(sample),
    rephrasePrompt: PromptTemplate.fromTemplate('{chat_history} {input}'),
  });
  assert.equal((await retriever.invoke({ input: 'tree' }))[0].id, 't');
  assert.equal(calls, 0);
  assert.equal((await retriever.invoke({ input: 'what about it?', chat_history: 'a pear' }))[0].id, 'p');
  assert.equal(calls, 1);
});
