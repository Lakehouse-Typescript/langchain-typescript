import { Document, copyDocument } from './documents.js';
import { tokenize } from './embeddings.js';
import { Runnable, type RunnableConfig } from './runnables.js';
import { integer, parallel } from './runtime.js';

export abstract class BaseRetriever extends Runnable<string, Document[]> {
  override readonly runType = 'retriever';
  protected abstract _getRelevantDocuments(query: string, config: RunnableConfig): Promise<Document[]>;
  protected _invoke(query: string, c: RunnableConfig) {
    return this._getRelevantDocuments(query, c);
  }
  getRelevantDocuments(query: string, c?: RunnableConfig) {
    return this.invoke(query, c);
  }
}

export interface BM25Options {
  k?: number;
  k1?: number;
  b?: number;
  preprocessFunc?: (text: string) => string[];
}
export class BM25Retriever extends BaseRetriever {
  private readonly postings = new Map<string, Map<number, number>>();
  private readonly documents: Document[];
  private readonly lengths: number[] = [];
  private readonly avg: number;
  private readonly preprocess: (text: string) => string[];
  readonly k: number;
  readonly k1: number;
  readonly b: number;
  static fromDocuments(docs: Document[], options: BM25Options = {}) {
    return new BM25Retriever({ docs, ...options });
  }
  static fromTexts(
    texts: string[],
    metadatas: Record<string, unknown>[] | Record<string, unknown> = {},
    options: BM25Options = {},
  ) {
    return this.fromDocuments(
      texts.map(
        (pageContent, i) =>
          new Document({ pageContent, metadata: Array.isArray(metadatas) ? metadatas[i] : metadatas }),
      ),
      options,
    );
  }
  constructor({
    docs,
    k = 4,
    k1 = 1.5,
    b = 0.75,
    preprocessFunc = tokenize,
  }: BM25Options & { docs: Document[] }) {
    super();
    this.documents = docs.map(copyDocument);
    this.k = integer(k, 'k', 0);
    this.k1 = k1;
    this.b = b;
    this.preprocess = preprocessFunc;
    if (!Number.isFinite(k1) || k1 < 0 || !Number.isFinite(b) || b < 0 || b > 1)
      throw new RangeError('Expected k1 >= 0 and b in [0,1]');
    let total = 0;
    docs.forEach((doc, index) => {
      const tokens = preprocessFunc(doc.pageContent);
      this.lengths.push(tokens.length);
      total += tokens.length;
      for (const word of tokens) {
        let posting = this.postings.get(word);
        if (!posting) {
          posting = new Map();
          this.postings.set(word, posting);
        }
        posting.set(index, (posting.get(index) ?? 0) + 1);
      }
    });
    this.avg = total / Math.max(1, docs.length);
  }
  async searchWithScore(query: string): Promise<[Document, number][]> {
    const terms = this.preprocess(query);
    const n = this.documents.length;
    if (!this.k || !n) return [];
    // Dense scores pay for a full scan only when a frequent term guarantees many hits.
    const dense =
      n >= 256 && terms.some((term) => (this.postings.get(term)?.size ?? 0) * 8 >= n)
        ? new Float64Array(n).fill(-1)
        : undefined;
    const scores = new Map<number, number>();
    for (const term of terms) {
      const posting = this.postings.get(term);
      if (!posting) continue;
      const idf = Math.log1p((n - posting.size + 0.5) / (posting.size + 0.5));
      for (const [id, freq] of posting) {
        const norm = 1 - this.b + (this.b * this.lengths[id]!) / this.avg;
        const numerator = idf * freq * (this.k1 + 1);
        const denominator = freq + this.k1 * norm;
        // Dividing both terms by k1 keeps the rank finite even if a product overflows.
        const score =
          Number.isFinite(numerator) && Number.isFinite(denominator)
            ? numerator / denominator
            : (idf * freq * (1 + 1 / this.k1)) / (freq / this.k1 + norm);
        if (dense) dense[id] = (dense[id] === -1 ? 0 : dense[id]!) + score;
        else scores.set(id, (scores.get(id) ?? 0) + score);
      }
    }
    if (!dense && !scores.size) return [];
    type Hit = [id: number, score: number];
    const byScore = ([i, a]: Hit, [j, b]: Hit) => b - a || i - j;
    const hits = [...scores];
    if (dense) {
      // Visiting IDs in input order lets earlier documents win ties at the cutoff.
      let cutoff = -1;
      for (let id = 0; id < n; id++) {
        const score = dense[id]!;
        if (score <= cutoff) continue;
        hits.push([id, score]);
        if (hits.length === this.k * 2) {
          hits.sort(byScore);
          hits.length = this.k;
          cutoff = hits[this.k - 1]![1];
        }
      }
    }
    return hits
      .sort(byScore)
      .slice(0, this.k)
      .map(([id, score]) => [copyDocument(this.documents[id]!), score]);
  }
  protected async _getRelevantDocuments(query: string) {
    return (await this.searchWithScore(query)).map(([doc]) => doc);
  }
}

export interface EnsembleOptions {
  retrievers: Runnable<string, Document[], unknown>[];
  weights?: number[];
  c?: number;
  k?: number;
  idKey?: string;
}
export class EnsembleRetriever extends BaseRetriever {
  private readonly weights: number[];
  private readonly c: number;
  private readonly k?: number;
  constructor(private readonly options: EnsembleOptions) {
    super();
    const {
      retrievers,
      weights = Array<number>(retrievers.length).fill(1 / retrievers.length),
      c = 60,
      k,
    } = options;
    if (
      !retrievers.length ||
      weights.length !== retrievers.length ||
      weights.some((v) => !Number.isFinite(v) || v < 0) ||
      !weights.some((v) => v > 0)
    )
      throw new RangeError('Supply one nonnegative weight per retriever and at least one positive weight');
    this.weights = [...weights];
    this.c = integer(c, 'c', 0);
    if (k !== undefined) this.k = integer(k, 'k', 0);
  }
  protected async _getRelevantDocuments(query: string, config: RunnableConfig) {
    const lists = await parallel(
      this.options.retrievers,
      (r) => r.invoke(query, config),
      config.maxConcurrency,
      config.signal,
    );
    const scores = new Map<unknown, { doc: Document; score: number }>();
    lists.forEach((list, i) => {
      const seen = new Set<unknown>();
      if (!this.weights[i]) return;
      list.forEach((doc, j) => {
        const key = this.options.idKey ? doc.metadata[this.options.idKey] : (doc.id ?? doc.pageContent);
        if (key == null) throw new Error(`Missing document key ${this.options.idKey}`);
        if (seen.has(key)) return;
        seen.add(key);
        const item = scores.get(key) ?? { doc, score: 0 };
        item.score += this.weights[i]! / (this.c + j + 1);
        scores.set(key, item);
      });
    });
    return [...scores.values()]
      .sort((a, b) => b.score - a.score)
      .slice(0, this.k)
      .map((item) => item.doc);
  }
}
