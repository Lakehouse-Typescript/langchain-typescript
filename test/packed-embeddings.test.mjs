import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  CacheBackedEmbeddings,
  Document,
  MemoryVectorStore,
  OpenAIEmbeddings,
  OllamaEmbeddings,
  cosineSimilarity,
  rerankByCosine,
} from 'langchain-typescript';

function encode(...row) {
  const bytes = Buffer.alloc(row.length * 4);
  row.forEach((n, i) => bytes.writeFloatLE(n, i * 4));
  return bytes.toString('base64');
}
const model = 'tiny';

test('rerank an external shortlist by original vectors at double precision', () => {
  const padded = Float32Array.of(8, 0.1842292994260788, 0.7436627149581909, 9);
  const query = padded.subarray(1, 3);
  const near = Float32Array.of(0.18419542908668518, 0.7435665726661682);
  const rows = [query, near];
  const hits = [
    { id: 9007199254740994n, score: 1, index: 1 },
    { id: 9007199254740993n, score: 0.99999994, index: 0 },
  ];
  const ranked = rerankByCosine(query, hits.values(), (hit) => rows[hit.index]);
  assert.equal(ranked[0][0], hits[1]);
  assert.equal(ranked[0][1], 1);
  assert.equal(ranked[1][1], cosineSimilarity(query, near));
  assert.ok(ranked[1][1] < 1);
  assert.equal(hits[0].score, 1);
  assert.equal(hits[1].score, 0.99999994);
});

test('reranking preserves ties across cutoffs and validates the entire shortlist', () => {
  const query = [1, 0];
  const rows = [
    [0, 0],
    [-1, 0],
    [1, 0],
    [1, 0],
    [2, 0],
    [1, 1],
    [1, 0],
  ];
  const ids = rows.map((_, i) => i);
  const sorted = ids.map((i) => [i, cosineSimilarity(query, rows[i])]).sort((a, b) => b[1] - a[1]);
  for (let k = 0; k <= rows.length + 1; k++)
    assert.deepEqual(
      rerankByCosine(query, ids, (i) => rows[i], k),
      sorted.slice(0, k),
    );
  assert.deepEqual(
    rerankByCosine(query, [], () => assert.fail()),
    [],
  );
  assert.throws(() => rerankByCosine(query, ids, (i) => (i === 6 ? [1] : rows[i]), 1), /dimension/);
  assert.throws(() => rerankByCosine(query, ids, () => [0, Infinity]), /finite/);
  assert.throws(() => rerankByCosine(query, ids, () => query, -1), /k/);
});

test('packed vectors keep their indexes across reordered batches and repeated inputs', async () => {
  const calls = [];
  const first = Promise.withResolvers();
  const remote = new OpenAIEmbeddings({
    model,
    batchSize: 2,
    encodingFormat: 'base64',
    fetch: async (_, init) => {
      const { input, encoding_format } = JSON.parse(init.body);
      assert.equal(encoding_format, 'base64');
      calls.push(input);
      if (input[0] === 'a') await first.promise;
      else first.resolve();
      return Response.json({
        data: input
          .map((text, index) => ({ index, embedding: encode(text.length, -0, -2.5, 1.25) }))
          .reverse(),
      });
    },
  });
  const input = ['a', 'bb', 'a', 'ccc', 'bb', 'dddd'];
  const pending = remote.embedDocumentsFloat32(input);
  input.reverse();
  const rows = await pending;
  assert.deepEqual(calls, [
    ['a', 'bb'],
    ['ccc', 'dddd'],
  ]);
  assert.deepEqual(
    rows,
    [1, 2, 1, 3, 2, 4].map((n) => Float32Array.of(n, -0, -2.5, 1.25)),
  );
  assert.notEqual(rows[0].buffer, rows[2].buffer);
  rows[0][0] = 99;
  assert.equal(rows[2][0], 1);
  assert.deepEqual(await remote.embedQuery('bb'), [2, -0, -2.5, 1.25]);
  assert.deepEqual(await remote.embedQueryFloat32('bb'), Float32Array.of(2, -0, -2.5, 1.25));
  assert.deepEqual(await remote.embedDocumentsFloat32([]), []);
});

test('packed vectors enforce byte layout, finite numbers, indexes and dimensions', async () => {
  const make = (response, options = {}) =>
    new OpenAIEmbeddings({
      model,
      encodingFormat: 'base64',
      ...options,
      fetch: async () => Response.json({ data: response }),
    });
  for (const value of [
    '',
    [1],
    'AAA=',
    'AAAAAA== ',
    'A!AAAA==',
    'AAAAAB==',
    encode(NaN),
    encode(Infinity),
  ]) {
    await assert.rejects(
      make([{ index: 0, embedding: value }]).embedQueryFloat32('x'),
      /base64|float32|finite/,
    );
  }
  assert.throws(() => make([], { encodingFormat: 'binary' }), /encoding/);
  await assert.rejects(
    make([{ index: 0, embedding: encode(1) }], { dimensions: 2 }).embedQuery('x'),
    /dimension/,
  );
  const entry = { index: 0, embedding: encode(1) };
  await assert.rejects(make([entry, entry]).embedDocumentsFloat32(['a', 'b']), /index/);
  await assert.rejects(make([{ index: 1, embedding: encode(1) }]).embedQuery('x'), /index/);
  await assert.rejects(
    make([{ index: 0, embedding: [1e99] }], { encodingFormat: 'float' }).embedQueryFloat32('x'),
    /range/,
  );
  const remote = new OpenAIEmbeddings({
    model,
    batchSize: 1,
    encodingFormat: 'base64',
    fetch: async (_, init) => {
      const { input } = JSON.parse(init.body);
      return Response.json({
        data: [{ index: 0, embedding: input[0] === 'x' ? encode(1) : encode(1, 2) }],
      });
    },
  });
  await assert.rejects(remote.embedDocumentsFloat32(['x', 'y']), /dimension/);
});

test('remote calls support one row per occurrence with native Ollama and JSON numbers', async () => {
  for (const deduplicate of [true, false]) {
    const remote = new OllamaEmbeddings({
      model,
      deduplicate,
      fetch: async (_, init) => {
        const body = JSON.parse(init.body);
        assert.deepEqual(body, { model, input: deduplicate ? ['x'] : ['x', 'x'] });
        return Response.json({ embeddings: body.input.map((_, i) => [i + 1, 0.5]) });
      },
    });
    const rows = await remote.embedDocuments(['x', 'x']);
    assert.deepEqual(rows, [
      [1, 0.5],
      [deduplicate ? 1 : 2, 0.5],
    ]);
    assert.notEqual(rows[0], rows[1]);
    assert.deepEqual(
      await remote.embedDocumentsFloat32(['x', 'x']),
      rows.map((row) => Float32Array.from(row)),
    );
  }
});

test('packed subviews keep exact matches at threshold one and insert atomically', async () => {
  const store = new MemoryVectorStore({
    async embedQuery() {
      return [1, 1];
    },
  });
  const data = Float32Array.of(NaN, 1, 1, Infinity);
  const v = data.subarray(1, 3);
  const docs = ['9007199254740993', '9007199254740994'].map(
    (id) => new Document({ pageContent: 'receipt', id }),
  );
  await store.addVectors([v, v], docs);
  assert.deepEqual(
    (await store.search('receipt', { scoreThreshold: 1 })).map((d) => d.id),
    docs.map((d) => d.id),
  );
  assert.equal(cosineSimilarity(v, v), 1);
  assert.ok(cosineSimilarity(v, [1, 1.000001]) < 1);
  assert.equal(cosineSimilarity(v, [0, 0]), 0);
  data[1] = 0;
  assert.equal((await store.similaritySearchVectorWithScore(Float32Array.of(1, 1)))[0][1], 1);
  await assert.rejects(store.addVectors([v, data.subarray(2)], docs), /finite/);
  await assert.rejects(store.addVectors([new Uint8Array(2), v], docs), /vector/);
  assert.equal((await store.similaritySearchVectorWithScore(Float32Array.of(1, 1)))[0][1], 1);
});

test('identifiers and cache keys stay paired with their text while embedding', async () => {
  const provider = {
    async embedDocuments(texts) {
      return texts.map((text) => [text.length, 1]);
    },
  };
  const cache = new CacheBackedEmbeddings(provider);
  const keys = ['a', 'bb'];
  const pending = cache.embedDocuments(keys);
  keys.reverse();
  assert.deepEqual(await pending, [
    [1, 1],
    [2, 1],
  ]);
  const docs = keys.map((pageContent) => new Document({ pageContent }));
  const store = new MemoryVectorStore(cache);
  const ids = ['9007199254740993', '9007199254740994'];
  const write = store.addDocuments(docs, { ids });
  ids.reverse();
  assert.deepEqual(await write, ids.toReversed());
  assert.deepEqual(
    (await store.getByIds(ids)).map((d) => d.pageContent),
    ['a', 'bb'],
  );
});
