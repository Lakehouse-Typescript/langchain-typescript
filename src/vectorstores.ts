import { randomUUID } from 'node:crypto';
import { readFile, rename, rm, writeFile } from 'node:fs/promises';
import { Document, copyDocument } from './documents.js';
import {
  normalize,
  validateVectors,
  type EmbeddingVector,
  type EmbeddingsInterface,
} from './embeddings.js';
import { BaseRetriever } from './retrievers.js';
import { integer, record, type Dict, type RunnableConfig } from './runtime.js';

export type DocumentFilter = ((doc: Document) => boolean) | Dict;
export interface SearchOptions {
  k?: number;
  filter?: DocumentFilter;
  scoreThreshold?: number;
}
export interface MMRSettings {
  fetchK?: number;
  lambda?: number;
}
export interface RetrieverOptions extends SearchOptions {
  searchType?: 'similarity' | 'mmr';
  searchKwargs?: MMRSettings;
}
interface Row {
  doc: Document;
  vector: number[];
}
interface Candidate extends Row {
  score: number;
}

function snapshot(rows: Row[]): string {
  try {
    return JSON.stringify({ version: 1, rows });
  } catch (error) {
    if (!(error instanceof TypeError)) throw error;
    // Only a snapshot carrying bigints needs the tagged format. Doubling a
    // leading tilde distinguishes ordinary text from an integer of any width.
    return JSON.stringify({ version: 2, rows }, (_, value: unknown) => {
      if (typeof value === 'bigint') return '~' + value;
      return typeof value === 'string' && value.startsWith('~') ? '~' + value : value;
    });
  }
}

function restoreTags(value: unknown): unknown {
  if (typeof value === 'string' && value.startsWith('~')) {
    if (value.startsWith('~~')) return value.slice(1);
    if (!/^~(?:0|-?[1-9]\d*)$/.test(value)) throw new Error('Invalid stored bigint');
    return BigInt(value.slice(1));
  }
  if (Array.isArray(value)) {
    for (let i = 0; i < value.length; i++) value[i] = restoreTags(value[i]);
  } else if (record(value)) {
    for (const key of Object.keys(value)) value[key] = restoreTags(value[key]);
  }
  return value;
}

// Saved vectors are already normalized. Running normalization a second time
// can change their last bits and exclude a self match at scoreThreshold 1.
function restoredVector(vector: number[]) {
  let squared = 0;
  for (const x of vector) squared += x * x;
  if (Math.abs(1 - squared) <= Number.EPSILON * vector.length * 2) return vector;
  return normalize(vector);
}

function dot(a: number[], b: number[]) {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += a[i]! * b[i]!;
  // A normalized vector can have a squared length just below one. Preserve
  // exact self matches at threshold 1 without rounding close neighbours up.
  if (sum < 1 && sum > 1 - Number.EPSILON * a.length * 2 && a.every((v, i) => v === b[i])) return 1;
  return Math.max(-1, Math.min(1, sum));
}
export function cosineSimilarity(left: EmbeddingVector, right: EmbeddingVector) {
  validateVectors([left, right], 2, undefined, true);
  return dot(normalize(left), normalize(right));
}

/** Rescore a shortlist using the original embeddings. Equal scores retain input order. */
export function rerankByCosine<T>(
  query: EmbeddingVector,
  hits: Iterable<T>,
  vectorFor: (hit: T) => EmbeddingVector,
  k = 4,
): [T, number][] {
  integer(k, 'k', 0);
  validateVectors([query], 1, undefined, true);
  if (!k) return [];
  const unit = normalize(query);
  const best: [T, number][] = [];
  const byScore = (a: [T, number], b: [T, number]) => b[1] - a[1];
  let cutoff = -Infinity;
  for (const hit of hits) {
    const row = vectorFor(hit);
    validateVectors([row], 1, unit.length, true);
    const score = dot(unit, normalize(row));
    if (score <= cutoff) continue;
    best.push([hit, score]);
    if (best.length === 2 * k) {
      best.sort(byScore);
      best.length = k;
      cutoff = best[k - 1]![1];
    }
  }
  return best.sort(byScore).slice(0, k);
}

function matcher(filter: DocumentFilter) {
  if (typeof filter === 'function') return (doc: Document) => filter(copyDocument(doc));
  const entries = Object.entries(filter);
  return (doc: Document) => {
    for (const [key, value] of entries)
      if (!Object.hasOwn(doc.metadata, key) || doc.metadata[key] !== value) return false;
    return true;
  };
}
function diversify(candidates: Candidate[], k: number, lambda: number) {
  if (!Number.isFinite(lambda) || lambda < 0 || lambda > 1) throw new RangeError('lambda must be in [0,1]');
  if (!k || !candidates.length) return [];
  const selected = [candidates[0]!];
  const similarity = new Float64Array(candidates.length).fill(-Infinity);
  const used = new Set([0]);
  while (selected.length < Math.min(k, candidates.length)) {
    const last = selected.at(-1)!;
    let best = -Infinity,
      index = -1;
    candidates.forEach((candidate, i) => {
      if (used.has(i)) return;
      similarity[i] = Math.max(similarity[i]!, dot(candidate.vector, last.vector));
      const value = lambda * candidate.score - (1 - lambda) * similarity[i]!;
      if (value > best) {
        best = value;
        index = i;
      }
    });
    used.add(index);
    selected.push(candidates[index]!);
  }
  return selected;
}

export class MemoryVectorStore {
  private readonly rows = new Map<string, Row>();
  private dimensions?: number;
  constructor(readonly embeddings: EmbeddingsInterface) {}
  get size() {
    return this.rows.size;
  }
  get dimension() {
    return this.dimensions;
  }
  static async fromDocuments(
    docs: Document[],
    embeddings: EmbeddingsInterface,
    config: RunnableConfig = {},
  ) {
    const store = new MemoryVectorStore(embeddings);
    await store.addDocuments(docs, config);
    return store;
  }
  static async fromTexts(
    texts: string[],
    metadatas: Dict | Dict[],
    embeddings: EmbeddingsInterface,
    config: RunnableConfig = {},
  ) {
    if (Array.isArray(metadatas) && metadatas.length && metadatas.length !== texts.length)
      throw new Error('Supply one metadata object per text');
    return this.fromDocuments(
      texts.map(
        (pageContent, i) =>
          new Document({ pageContent, metadata: Array.isArray(metadatas) ? metadatas[i] : metadatas }),
      ),
      embeddings,
      config,
    );
  }
  async addDocuments(docs: Document[], options: RunnableConfig & { ids?: string[] } = {}) {
    options.signal?.throwIfAborted();
    if (!docs.length) return [];
    const snapshot = docs.map(copyDocument);
    const ids = options.ids?.slice();
    const vectors = await this.embeddings.embedDocuments(
      snapshot.map((d) => d.pageContent),
      options,
    );
    options.signal?.throwIfAborted();
    return this.addVectors(vectors, snapshot, { ids });
  }
  async addVectors(
    vectors: readonly EmbeddingVector[],
    docs: Document[],
    options: { ids?: string[] } = {},
  ): Promise<string[]> {
    validateVectors(vectors, docs.length, this.dimensions, true);
    if (options.ids && options.ids.length !== docs.length) throw new Error('Supply one id per document');
    const staged = new Map<string, Row>();
    for (const [i, doc] of docs.entries()) {
      const id = options.ids?.[i] ?? doc.id ?? randomUUID();
      if (typeof id !== 'string' || !id || staged.has(id))
        throw new Error('Expected a distinct nonempty id per document in a batch');
      const stored = copyDocument(doc);
      stored.id = id;
      staged.set(id, { doc: stored, vector: normalize(vectors[i]!) });
    }
    this.dimensions ??= vectors[0]?.length;
    for (const [id, row] of staged) this.rows.set(id, row);
    return [...staged.keys()];
  }
  async getByIds(ids: string[]) {
    return ids.flatMap((id) => {
      const row = this.rows.get(id);
      return row ? [copyDocument(row.doc)] : [];
    });
  }
  async delete(options: { ids: string[] } | { filter: DocumentFilter } | { deleteAll: true }) {
    if ('ids' in options) for (const id of options.ids) this.rows.delete(id);
    else if ('filter' in options && options.filter) {
      const matches = matcher(options.filter);
      const keys: string[] = [];
      // A callback can add documents while it runs. Only visit the original rows.
      const rows = typeof options.filter === 'function' ? [...this.rows] : this.rows;
      for (const [key, row] of rows) if (matches(row.doc)) keys.push(key);
      for (const key of keys) this.rows.delete(key);
    } else if ('deleteAll' in options && options.deleteAll === true) this.rows.clear();
    else throw new Error('Supply ids, a filter, or deleteAll');
    if (!this.rows.size) this.dimensions = undefined;
  }
  private rank(
    query: EmbeddingVector,
    k: number,
    filter?: DocumentFilter,
    threshold = -Infinity,
  ): Candidate[] {
    integer(k, 'k', 0);
    validateVectors([query], 1, this.dimensions, true);
    if (!k) return [];
    const vector = normalize(query);
    const matches = filter && matcher(filter);
    const candidates: Candidate[] = [];
    const byScore = (a: Candidate, b: Candidate) => b.score - a.score;
    let cutoff = -Infinity;
    // A filter callback can write to the store while ranking is in progress.
    const rows = typeof filter === 'function' ? [...this.rows.values()] : this.rows.values();
    if (k === 1) {
      // Keep the first match on ties and allocate only the final candidate.
      let best: Row | undefined;
      let bestScore = -Infinity;
      for (const row of rows) {
        if (matches && !matches(row.doc)) continue;
        const score = dot(vector, row.vector);
        if (score >= threshold && score > bestScore) {
          best = row;
          bestScore = score;
        }
      }
      return best ? [{ ...best, score: bestScore }] : [];
    }
    for (const row of rows) {
      if (matches && !matches(row.doc)) continue;
      const score = dot(vector, row.vector);
      if (score <= cutoff || !(score >= threshold)) continue;
      candidates.push({ ...row, score });
      // A stable sort keeps earlier rows on ties. Later ties at the cutoff can be skipped.
      if (candidates.length === 2 * k) {
        candidates.sort(byScore);
        candidates.length = k;
        cutoff = candidates[k - 1]!.score;
      }
    }
    return candidates.sort(byScore).slice(0, k);
  }
  async similaritySearchVectorWithScore(
    query: EmbeddingVector,
    k = 4,
    filter?: DocumentFilter,
  ): Promise<[Document, number][]> {
    return this.rank(query, k, filter).map(({ doc, score }) => [copyDocument(doc), score]);
  }
  async similaritySearchWithScore(
    query: string,
    k = 4,
    filter?: DocumentFilter,
    config: RunnableConfig = {},
  ): Promise<[Document, number][]> {
    integer(k, 'k', 0);
    config.signal?.throwIfAborted();
    if (!this.size || !k) return [];
    const embedding = await this.embeddings.embedQuery(query, config);
    config.signal?.throwIfAborted();
    return this.similaritySearchVectorWithScore(embedding, k, filter);
  }
  async similaritySearch(query: string, k = 4, filter?: DocumentFilter, config: RunnableConfig = {}) {
    return (await this.similaritySearchWithScore(query, k, filter, config)).map(([doc]) => doc);
  }
  async maxMarginalRelevanceSearch(
    query: string,
    options: SearchOptions & MMRSettings = {},
    config: RunnableConfig = {},
  ) {
    return this.search(query, { ...options, searchType: 'mmr', searchKwargs: options }, config);
  }
  async search(query: string, options: RetrieverOptions, config: RunnableConfig = {}) {
    const k = integer(options.k ?? 4, 'k', 0);
    config.signal?.throwIfAborted();
    if (!this.size || !k) return [];
    const mmr = options.searchType === 'mmr';
    const n = mmr ? (options.searchKwargs?.fetchK ?? Math.max(20, k)) : k;
    const embedding = await this.embeddings.embedQuery(query, config);
    config.signal?.throwIfAborted();
    const ranked = this.rank(embedding, n, options.filter, options.scoreThreshold);
    const results = mmr ? diversify(ranked, k, options.searchKwargs?.lambda ?? 0.5) : ranked;
    return results.map(({ doc }) => copyDocument(doc));
  }
  asRetriever(options: number | RetrieverOptions = 4, filter?: DocumentFilter) {
    return new VectorStoreRetriever(this, typeof options === 'number' ? { k: options, filter } : options);
  }
  async save(path: string) {
    const tmp = path + '.' + randomUUID() + '.tmp';
    const data = snapshot([...this.rows.values()]);
    try {
      await writeFile(tmp, data, { flag: 'wx', mode: 0o600 });
      await rename(tmp, path);
    } finally {
      await rm(tmp, { force: true });
    }
  }
  static async load(path: string, embeddings: EmbeddingsInterface) {
    const payload: unknown = JSON.parse(await readFile(path, 'utf8'));
    if (
      !record(payload) ||
      (payload.version !== 1 && payload.version !== 2) ||
      !Array.isArray(payload.rows)
    )
      throw new Error('Invalid vector store file');
    const store = new MemoryVectorStore(embeddings);
    for (const row of payload.rows) {
      if (!record(row)) throw new Error('Invalid stored document');
      const doc = payload.version === 2 ? restoreTags(row.doc) : row.doc;
      if (
        !record(doc) ||
        typeof doc.pageContent !== 'string' ||
        typeof doc.id !== 'string' ||
        !doc.id ||
        store.rows.has(doc.id) ||
        !record(doc.metadata)
      )
        throw new Error('Invalid stored document');
      const values = [row.vector];
      validateVectors(values, 1, store.dimensions);
      const vector = values[0]!;
      store.dimensions ??= vector.length;
      store.rows.set(doc.id, {
        doc: new Document({ id: doc.id, pageContent: doc.pageContent, metadata: doc.metadata }),
        vector: restoredVector(vector),
      });
    }
    return store;
  }
}
export class VectorStoreRetriever extends BaseRetriever {
  constructor(
    readonly vectorStore: MemoryVectorStore,
    readonly options: RetrieverOptions = {},
  ) {
    super();
  }
  protected _getRelevantDocuments(query: string, config: RunnableConfig) {
    return this.vectorStore.search(query, this.options, config);
  }
  addDocuments(docs: Document[], config?: RunnableConfig) {
    return this.vectorStore.addDocuments(docs, config);
  }
}
