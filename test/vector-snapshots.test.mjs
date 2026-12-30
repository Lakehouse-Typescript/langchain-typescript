import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Document, MemoryVectorStore } from 'langchain-typescript';

async function file(t) {
  const dir = await mkdtemp(join(tmpdir(), 'vector-snapshot-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  return join(dir, 'data.json');
}

const input = Float32Array.of(0.3815696, 0.8598039, 2.0874103227180862e-12, -0.25, 0, 0, 0.5, 0);
const model = {
  async embedQuery() {
    return input;
  },
};

test('save and reopen preserve bigint filters, decimal strings and tag-like text', async (t) => {
  const path = await file(t);
  const store = new MemoryVectorStore(model);
  const docs = [9007199254740992n, 9007199254740993n].map(
    (id, i) =>
      new Document({
        id: '~' + id,
        pageContent: i ? '~' : '~~42',
        metadata: {
          id,
          decimal: String(id),
          '~1': ['~0', '~~', 0n, -1n, false, null, { ns: 1798550000000000000n + BigInt(i) }],
          bounds: [-(1n << 63n), (1n << 64n) - 1n, 1n << 128n],
          literal: { bigint: '~200', value: '~123' },
          unicode: '東京',
        },
      }),
  );
  await store.addVectors([input, input], docs);
  await store.save(path);
  const saved = JSON.parse(await readFile(path, 'utf8'));
  assert.equal(saved.version, 2);
  const restored = await MemoryVectorStore.load(path, model);
  assert.deepEqual(await restored.getByIds(docs.map((d) => d.id)), docs);
  assert.deepEqual(await restored.similaritySearchVectorWithScore(input, 2, { id: 9007199254740993n }), [
    [docs[1], 1],
  ]);
  assert.deepEqual(
    await restored.similaritySearchVectorWithScore(input, 2, { id: '9007199254740993' }),
    [],
  );
  await restored.save(path);
  assert.deepEqual(JSON.parse(await readFile(path, 'utf8')), saved);
});

test('a normalized snapshot keeps exact scores after multiple restarts', async (t) => {
  const path = await file(t);
  let store = new MemoryVectorStore(model);
  const doc = new Document({ id: '~42', pageContent: '~123', metadata: { n: '~-5' } });
  await store.addVectors([input], [doc]);
  for (let run = 0; run < 4; run++) {
    await store.save(path);
    assert.equal(JSON.parse(await readFile(path, 'utf8')).version, 1);
    store = await MemoryVectorStore.load(path, model);
    assert.deepEqual(await store.search('self', { k: 1, scoreThreshold: 1 }), [doc]);
    assert.equal((await store.similaritySearchVectorWithScore(input, 1))[0][1], 1);
  }
});

test('load checks tags, document IDs and vector dimensions before returning a store', async (t) => {
  const path = await file(t);
  const row = { doc: { id: 'x', pageContent: 'quoted', metadata: { n: '~4' } }, vector: [3, 4] };
  const write = (rows) => writeFile(path, JSON.stringify({ version: 2, rows }));
  await write([row]);
  const store = await MemoryVectorStore.load(path, model);
  assert.equal((await store.similaritySearchVectorWithScore([1, 0]))[0][1], 0.6);
  for (const tag of ['~', '~01', '~-0', '~12.3', '~+7', '~1e2']) {
    await write([{ ...row, doc: { ...row.doc, metadata: { n: tag } } }]);
    await assert.rejects(MemoryVectorStore.load(path, model), /bigint/);
  }
  await write([row, row]);
  await assert.rejects(MemoryVectorStore.load(path, model), /document/);
  await write([row, { doc: { ...row.doc, id: 'y' }, vector: [1] }]);
  await assert.rejects(MemoryVectorStore.load(path, model), /dimension/);
});
