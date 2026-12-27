import { setTimeout as sleep } from 'node:timers/promises';

export type Awaitable<T> = T | PromiseLike<T>;
export type Dict = Record<string, unknown>;
export type RunType = 'chain' | 'prompt' | 'chat_model' | 'tool' | 'retriever' | 'parser' | 'embedding';
export interface StreamEvent {
  event: `on_${RunType}_${'start' | 'stream' | 'end' | 'error'}`;
  name: string;
  run_id: string;
  parent_ids: string[];
  tags: string[];
  metadata: Dict;
  data: Dict;
}
export type Callback = (event: StreamEvent) => Awaitable<void>;
export interface RunnableConfig {
  signal?: AbortSignal;
  timeout?: number;
  maxConcurrency?: number;
  recursionLimit?: number;
  runName?: string;
  runId?: string;
  tags?: string[];
  metadata?: Dict;
  configurable?: Dict;
  context?: Dict;
  callbacks?: Callback[];
  stop?: string[];
  streamMode?: 'values' | 'updates' | 'messages';
  parentIds?: string[];
}

export function integer(n: number, label: string, min = 1): number {
  if (!Number.isSafeInteger(n) || n < min) throw new RangeError(`${label} must be an integer >= ${min}`);
  return n;
}

export function record(value: unknown): value is Dict {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

export function mergeConfigs(a: RunnableConfig, b: RunnableConfig): RunnableConfig {
  return {
    ...a,
    ...b,
    signal: a.signal && b.signal ? AbortSignal.any([a.signal, b.signal]) : (b.signal ?? a.signal),
    callbacks: [...(a.callbacks ?? []), ...(b.callbacks ?? [])],
    tags: [...new Set([...(a.tags ?? []), ...(b.tags ?? [])])],
    metadata: { ...a.metadata, ...b.metadata },
    configurable: { ...a.configurable, ...b.configurable },
    context: { ...a.context, ...b.context },
  };
}

export function timed(config: RunnableConfig): RunnableConfig {
  const { timeout, ...rest } = config;
  if (timeout === undefined) return config;
  const deadline = AbortSignal.timeout(integer(timeout, 'timeout', 0));
  return { ...rest, signal: rest.signal ? AbortSignal.any([rest.signal, deadline]) : deadline };
}

// Detach listeners even when the underlying operation finishes before the deadline.
export async function cancellable<T>(value: Awaitable<T>, signal?: AbortSignal): Promise<T> {
  if (!signal) return value;
  return new Promise<T>((resolve, reject) => {
    const abort = () => reject(signal.reason);
    if (signal.aborted) abort();
    else signal.addEventListener('abort', abort, { once: true });
    Promise.resolve(value)
      .then(resolve, reject)
      .finally(() => signal.removeEventListener('abort', abort));
  });
}

// A generator queues return() behind an outstanding next(). Let callers
// cancel immediately even when user code is still waiting on its own I/O.
export async function* abortable<T>(source: AsyncIterable<T>, signal?: AbortSignal): AsyncGenerator<T> {
  if (!signal) {
    yield* source;
    return;
  }
  const iterator = source[Symbol.asyncIterator]();
  let finished = false;
  try {
    for (;;) {
      signal.throwIfAborted();
      const next = await cancellable(iterator.next(), signal);
      if (next.done) {
        finished = true;
        return;
      }
      yield next.value;
    }
  } finally {
    if (!finished && iterator.return) {
      const closed = iterator.return();
      if (signal.aborted) void closed.catch(() => {});
      else await closed;
    }
  }
}

export async function parallel<T, U>(
  items: readonly T[],
  mapper: (item: T, i: number) => Awaitable<U>,
  limit = 8,
  signal?: AbortSignal,
): Promise<U[]> {
  integer(limit, 'maxConcurrency');
  const output = new Array<U>(items.length);
  let next = 0,
    stopped = false;
  async function worker() {
    try {
      while (!stopped && next < items.length) {
        signal?.throwIfAborted();
        const i = next++;
        output[i] = await cancellable(mapper(items[i]!, i), signal);
      }
    } catch (error) {
      stopped = true;
      throw error;
    }
  }
  await Promise.all(Array.from({ length: Math.min(limit, items.length) }, worker));
  return output;
}

export interface RetryOptions {
  stopAfterAttempt?: number;
  initialDelayMs?: number;
  maxDelayMs?: number;
  retryIf?: (error: unknown, attempt: number) => boolean;
  onFailedAttempt?: (error: unknown, attempt: number) => Awaitable<void>;
}

export async function retry<T>(
  call: () => Promise<T>,
  options: RetryOptions,
  signal?: AbortSignal,
): Promise<T> {
  const attempts = integer(options.stopAfterAttempt ?? 3, 'stopAfterAttempt');
  const min = integer(options.initialDelayMs ?? 100, 'initialDelayMs', 0);
  const max = integer(options.maxDelayMs ?? 5000, 'maxDelayMs', 0);
  for (let attempt = 1; ; attempt++) {
    signal?.throwIfAborted();
    try {
      return await call();
    } catch (error) {
      signal?.throwIfAborted();
      await options.onFailedAttempt?.(error, attempt);
      if (attempt >= attempts || options.retryIf?.(error, attempt) === false) throw error;
      const delay = Math.min(max, min * 2 ** (attempt - 1));
      if (delay)
        await sleep(delay, undefined, { signal }).catch((e) => {
          signal?.throwIfAborted();
          throw e;
        });
    }
  }
}

export function concat<T>(a: T, b: T): T {
  if (typeof a === 'string' && typeof b === 'string') return (a + b) as T;
  if (a instanceof Uint8Array && b instanceof Uint8Array) {
    const bytes = new Uint8Array(a.length + b.length);
    bytes.set(a);
    bytes.set(b, a.length);
    return bytes as T;
  }
  if (Array.isArray(a) && Array.isArray(b)) return [...a, ...b] as T;
  if (record(a) && record(b)) {
    if (typeof a.concat === 'function') return a.concat(b);
    const merged: Dict = { ...a, ...b };
    for (const key of Object.keys(b)) if (Object.hasOwn(a, key)) merged[key] = concat(a[key], b[key]);
    return merged as T;
  }
  return b;
}

export async function collect<T>(source: AsyncIterable<T>): Promise<T> {
  let result!: T,
    empty = true;
  for await (const chunk of source) {
    result = empty ? chunk : concat(result, chunk);
    empty = false;
  }
  if (empty) throw new Error('Stream produced no output');
  return result;
}

export async function* fromEvents<T>(
  run: (push: (item: T) => Promise<void>, signal: AbortSignal) => Promise<void>,
): AsyncGenerator<T> {
  const controller = new AbortController();
  const queue: { item: T; resume: () => void }[] = [];
  let wake = () => {},
    finished = false,
    failed = false,
    failure: unknown;
  const task = run(
    (item) =>
      new Promise<void>((resume) => {
        if (controller.signal.aborted) return resume();
        queue.push({ item, resume });
        wake();
      }),
    controller.signal,
  )
    .catch((error) => {
      failed = true;
      failure = error;
    })
    .finally(() => {
      finished = true;
      wake();
    });
  try {
    while (!finished || queue.length) {
      if (!queue.length)
        await new Promise<void>((resolve) => {
          wake = resolve;
        });
      const entry = queue.shift();
      if (entry) {
        try {
          yield entry.item;
        } finally {
          entry.resume();
        }
      }
    }
    if (failed) throw failure;
  } finally {
    controller.abort();
    for (const { resume } of queue) resume();
    await task;
  }
}
