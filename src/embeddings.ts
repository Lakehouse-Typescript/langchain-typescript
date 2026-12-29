import { endianness } from 'node:os';
import { Transport, type Connection } from './http.js';
import { integer, parallel, record, timed, type RunnableConfig } from './runtime.js';

export interface EmbeddingsInterface {
  embedDocuments(texts: string[], config?: RunnableConfig): Promise<number[][]>;
  embedQuery(text: string, config?: RunnableConfig): Promise<number[]>;
}

export type EmbeddingVector = number[] | Float32Array;
export function validateVectors(
  input: unknown,
  count: number,
  dimensions?: number,
): asserts input is number[][];
export function validateVectors(
  input: unknown,
  count: number,
  dimensions: number | undefined,
  allowFloat32: true,
): asserts input is EmbeddingVector[];
export function validateVectors(
  input: unknown,
  count: number,
  dimensions?: number,
  allowFloat32 = false,
): asserts input is EmbeddingVector[] {
  if (!Array.isArray(input) || input.length !== count)
    throw new Error(`Expected ${count} embedding vectors`);
  for (const row of input) {
    if (!(Array.isArray(row) || (allowFloat32 && row instanceof Float32Array)) || !row.length)
      throw new TypeError('Expected a nonempty embedding vector');
    dimensions ??= row.length;
    if (dimensions !== row.length)
      throw new RangeError(`Expected embedding dimension ${dimensions}, received ${row.length}`);
    for (const n of row)
      if (!Number.isFinite(n)) throw new TypeError('Embedding values must be finite numbers');
  }
}
export function normalize(vector: EmbeddingVector): number[] {
  let scale = 0;
  for (const n of vector) scale = Math.max(scale, Math.abs(n));
  if (scale === 0) return [...vector];
  const scaled = new Array<number>(vector.length);
  let sum = 0;
  for (let i = 0; i < vector.length; i++) {
    const value = vector[i]! / scale;
    scaled[i] = value;
    sum += value * value;
  }
  const norm = Math.sqrt(sum);
  for (let i = 0; i < scaled.length; i++) scaled[i] = scaled[i]! / norm;
  return scaled;
}
export function tokenize(text: string) {
  return (
    text
      .normalize('NFKC')
      .toLowerCase()
      .match(/[\p{L}\p{M}\p{N}]+/gu) ?? []
  );
}

export class HashEmbeddings implements EmbeddingsInterface {
  readonly dimensions: number;
  constructor({ dimensions = 1024 }: { dimensions?: number } = {}) {
    this.dimensions = integer(dimensions, 'dimensions');
  }
  private vector(text: string) {
    const vector = new Array<number>(this.dimensions).fill(0);
    for (const token of tokenize(text)) {
      let hash = 2166136261;
      for (let i = 0; i < token.length; i++) hash = Math.imul(hash ^ token.charCodeAt(i), 16777619);
      const index = (hash >>> 0) % this.dimensions;
      vector[index] = vector[index]! + (hash < 0 ? -1 : 1);
    }
    return normalize(vector);
  }
  async embedDocuments(texts: string[], config: RunnableConfig = {}) {
    config.signal?.throwIfAborted();
    return texts.map((text) => this.vector(text));
  }
  async embedQuery(text: string, config: RunnableConfig = {}) {
    config.signal?.throwIfAborted();
    return this.vector(text);
  }
}

export interface EmbeddingOptions extends Connection {
  model: string;
  batchSize?: number;
  dimensions?: number;
  configuration?: Connection;
  /** Send repeated texts once per call. Defaults to true. */
  deduplicate?: boolean;
}
export interface OpenAIEmbeddingOptions extends EmbeddingOptions {
  /** Response encoding on the wire. Defaults to JSON numbers. */
  encodingFormat?: 'float' | 'base64';
}

function decodeBase64(value: unknown): Float32Array {
  if (typeof value !== 'string' || !value.length || value.length % 4)
    throw new TypeError('Expected a base64 float32 embedding');
  const size = Buffer.byteLength(value, 'base64');
  if (!size || size % 4) throw new TypeError('Invalid float32 embedding length');
  const row = new Float32Array(size / 4);
  const bytes = Buffer.from(row.buffer);
  // Node's decoder tolerates whitespace and truncated data. Require canonical padding and bits.
  if (bytes.write(value, 'base64') !== size || bytes.toString('base64') !== value)
    throw new TypeError('Invalid base64 embedding');
  if (endianness() === 'BE') bytes.swap32();
  return row;
}

abstract class RemoteEmbeddings implements EmbeddingsInterface {
  private readonly batchSize: number;
  private readonly http: Transport;
  constructor(
    private readonly provider: 'ollama' | 'openai',
    readonly options: EmbeddingOptions,
    private readonly encodingFormat: 'float' | 'base64' = 'float',
  ) {
    this.batchSize = integer(options.batchSize ?? 64, 'batchSize');
    if (options.dimensions !== undefined) integer(options.dimensions, 'dimensions');
    if (encodingFormat !== 'float' && encodingFormat !== 'base64')
      throw new TypeError('Choose float or base64 as the embedding encoding');
    this.http = new Transport(provider, { ...options.configuration, ...options });
  }
  private async request(input: string[], config: RunnableConfig): Promise<EmbeddingVector[]> {
    const { model, dimensions } = this.options;
    const open = this.provider === 'openai';
    const data = await this.http.json(
      open ? '/embeddings' : '/api/embed',
      { model, input, dimensions, ...(open ? { encoding_format: this.encodingFormat } : {}) },
      config.signal,
    );
    let vectors: unknown = data.embeddings;
    if (open) {
      if (!Array.isArray(data.data) || data.data.length !== input.length)
        throw new Error('Missing embedding data');
      const sorted = new Array<unknown>(input.length);
      for (const entry of data.data) {
        if (
          !record(entry) ||
          typeof entry.index !== 'number' ||
          !Number.isSafeInteger(entry.index) ||
          entry.index < 0 ||
          entry.index >= input.length ||
          Object.hasOwn(sorted, entry.index)
        )
          throw new Error('Invalid embedding index');
        sorted[entry.index] =
          this.encodingFormat === 'base64' ? decodeBase64(entry.embedding) : entry.embedding;
      }
      vectors = sorted;
    }
    validateVectors(vectors, input.length, dimensions, true);
    return vectors;
  }

  private async collect(texts: readonly string[], config: RunnableConfig): Promise<EmbeddingVector[]> {
    config = timed(config);
    config.signal?.throwIfAborted();
    // Record positions before any request starts, including duplicates across batch boundaries.
    let unique = texts;
    let order: number[] | undefined;
    if (texts.length > 1 && this.options.deduplicate !== false) {
      const positions = new Map<string, number>();
      for (const text of texts) if (!positions.has(text)) positions.set(text, positions.size);
      if (positions.size < texts.length) {
        unique = [...positions.keys()];
        order = texts.map((text) => positions.get(text)!);
      }
    }
    const batches: string[][] = [];
    for (let i = 0; i < unique.length; i += this.batchSize)
      batches.push(unique.slice(i, i + this.batchSize));
    const results = await parallel(
      batches,
      (batch) => this.request(batch, config),
      config.maxConcurrency ?? 2,
      config.signal,
    );
    const dimensions = results[0]?.[0]?.length;
    for (const batch of results) {
      if (batch[0]?.length !== dimensions)
        throw new RangeError(`Expected embedding dimension ${dimensions}, received ${batch[0]?.length}`);
    }
    const rows = results.length === 1 ? results[0]! : results.flat();
    if (!order) return rows;
    let next = 0;
    return order.map((index) => (index === next ? rows[next++]! : rows[index]!.slice()));
  }

  async embedDocuments(texts: readonly string[], config: RunnableConfig = {}): Promise<number[][]> {
    const rows = await this.collect(texts, config);
    return rows.map((row) => (Array.isArray(row) ? row : Array.from(row)));
  }
  async embedQuery(text: string, config?: RunnableConfig) {
    return (await this.embedDocuments([text], config))[0]!;
  }
  /** One independent float32 vector per text, in input order. */
  async embedDocumentsFloat32(
    texts: readonly string[],
    config: RunnableConfig = {},
  ): Promise<Float32Array[]> {
    const rows = await this.collect(texts, config);
    return rows.map((row) => {
      if (row instanceof Float32Array) return row;
      const packed = new Float32Array(row);
      for (const n of packed)
        if (!Number.isFinite(n)) throw new RangeError('Embedding exceeds float32 range');
      return packed;
    });
  }
  async embedQueryFloat32(text: string, config?: RunnableConfig) {
    return (await this.embedDocumentsFloat32([text], config))[0]!;
  }
}
export class OpenAIEmbeddings extends RemoteEmbeddings {
  constructor(options: OpenAIEmbeddingOptions) {
    super('openai', options, options.encodingFormat);
  }
}
export class OllamaEmbeddings extends RemoteEmbeddings {
  constructor(options: EmbeddingOptions) {
    super('ollama', options);
  }
}

export class CacheBackedEmbeddings implements EmbeddingsInterface {
  private readonly cache = new Map<string, number[]>();
  constructor(
    readonly underlying: EmbeddingsInterface,
    readonly capacity = 1000,
  ) {
    integer(capacity, 'capacity');
  }
  clear() {
    this.cache.clear();
  }
  private hit(key: string) {
    const vector = this.cache.get(key);
    if (vector) {
      this.cache.delete(key);
      this.cache.set(key, vector);
    }
    return vector;
  }
  private put(key: string, vector: number[]) {
    this.cache.set(key, [...vector]);
    if (this.cache.size > this.capacity) this.cache.delete(this.cache.keys().next().value!);
  }
  async embedDocuments(texts: string[], config: RunnableConfig = {}) {
    config.signal?.throwIfAborted();
    const inputs = texts.slice();
    const found = new Map<string, number[]>(),
      missing: string[] = [];
    for (const text of new Set(inputs)) {
      const v = this.hit('d' + text);
      if (v) found.set(text, v);
      else missing.push(text);
    }
    if (missing.length) {
      const vectors = await this.underlying.embedDocuments(missing, config);
      validateVectors(vectors, missing.length);
      missing.forEach((text, i) => {
        found.set(text, vectors[i]!);
        this.put('d' + text, vectors[i]!);
      });
    }
    return inputs.map((text) => [...found.get(text)!]);
  }
  async embedQuery(text: string, config: RunnableConfig = {}) {
    config.signal?.throwIfAborted();
    const key = 'q' + text,
      v = this.hit(key);
    if (v) return [...v];
    const query = await this.underlying.embedQuery(text, config);
    validateVectors([query], 1);
    this.put(key, query);
    return query;
  }
}
