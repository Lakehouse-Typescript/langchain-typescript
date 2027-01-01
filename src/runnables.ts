import { randomUUID } from 'node:crypto';
import {
  abortable,
  cancellable,
  collect,
  concat,
  fromEvents,
  mergeConfigs,
  parallel,
  record,
  retry,
  timed,
  type Awaitable,
  type Dict,
  type RetryOptions,
  type RunnableConfig,
  type RunType,
  type StreamEvent,
} from './runtime.js';
export { collect, concat, mergeConfigs } from './runtime.js';
export type {
  Awaitable,
  Callback,
  Dict,
  RetryOptions,
  RunnableConfig,
  RunType,
  StreamEvent,
} from './runtime.js';

export type RunnableFunc<I, O> = (input: I, config: RunnableConfig) => Awaitable<O | AsyncGenerator<O>>;
export type RunnableLike<I, O, C = O> = Runnable<I, O, C> | RunnableFunc<I, O>;
type Steps<I, O> = { [K in keyof O]: RunnableLike<I, O[K], unknown> };
type AnyStep = Runnable<any, any, any>;
type BatchOptions = { returnExceptions?: boolean };
export type EventOptions = RunnableConfig & {
  version?: 'v2';
  includeNames?: string[];
  includeTypes?: RunType[];
  excludeNames?: string[];
};
type RunPhase = 'start' | 'stream' | 'end' | 'error';

function trace(config: RunnableConfig, name: string, kind: RunType) {
  const { runName = name, runId = randomUUID(), parentIds = [], ...options } = timed(config);
  const child = { ...options, parentIds: [...parentIds, runId] };
  const emit = async (phase: RunPhase, data: Dict) => {
    if (!options.callbacks?.length) return;
    const event: StreamEvent = {
      event: `on_${kind}_${phase}`,
      name: runName,
      run_id: runId,
      parent_ids: parentIds,
      tags: options.tags ?? [],
      metadata: options.metadata ?? {},
      data,
    };
    for (const cb of options.callbacks) {
      if (options.signal?.aborted) return;
      await cancellable(cb(event), options.signal);
    }
  };
  return { child, emit };
}

export abstract class Runnable<I = unknown, O = unknown, C = O> {
  readonly runType: RunType = 'chain';
  getName(): string {
    return this.constructor.name;
  }
  protected abstract _invoke(input: I, config: RunnableConfig): Awaitable<O>;
  protected async *_stream(input: I, config: RunnableConfig): AsyncGenerator<C> {
    yield (await cancellable(this._invoke(input, config), config.signal)) as unknown as C;
  }
  invoke(input: I, config: RunnableConfig = {}): Promise<O> {
    return this.invokeWith(input, config, (c) => this._invoke(input, c));
  }
  protected async invokeWith(
    input: I,
    config: RunnableConfig,
    run: (config: RunnableConfig) => Awaitable<O>,
  ): Promise<O> {
    const { child, emit } = trace(config, this.getName(), this.runType);
    child.signal?.throwIfAborted();
    await emit('start', { input });
    try {
      child.signal?.throwIfAborted();
      const output = await cancellable(run(child), child.signal);
      await emit('end', { output });
      return output;
    } catch (error) {
      await emit('error', { error });
      throw error;
    }
  }
  get streamsSnapshots(): boolean {
    return false;
  }
  stream(input: I, config: RunnableConfig = {}): AsyncGenerator<C> {
    return this.streamWith(input, config, (c) => this._stream(input, c));
  }
  protected async *streamWith(
    input: unknown,
    config: RunnableConfig,
    run: (c: RunnableConfig) => AsyncIterable<C>,
  ): AsyncGenerator<C> {
    const { child, emit } = trace(config, this.getName(), this.runType);
    child.signal?.throwIfAborted();
    await emit('start', { input });
    let output: C | undefined;
    try {
      child.signal?.throwIfAborted();
      for await (const chunk of abortable(run(child), child.signal)) {
        child.signal?.throwIfAborted();
        if (child.callbacks?.length) {
          output = output === undefined || this.streamsSnapshots ? chunk : concat<C>(output, chunk);
          await emit('stream', { chunk });
        }
        yield chunk;
        child.signal?.throwIfAborted();
      }
      await emit('end', { output });
    } catch (error) {
      await emit('error', { error });
      throw error;
    }
  }
  async *transform(source: AsyncIterable<I>, config: RunnableConfig = {}): AsyncGenerator<C> {
    yield* this.stream(await collect(source), config);
  }
  streamEvents(input: I, options: EventOptions = {}): AsyncGenerator<StreamEvent> {
    const { includeNames, includeTypes, excludeNames, version: _, ...config } = options;
    return fromEvents(async (push, signal) => {
      const c = mergeConfigs(config, {
        signal,
        callbacks: [
          (event) => {
            const kind = event.event.slice(3, event.event.lastIndexOf('_')) as RunType;
            if (
              (!includeTypes || includeTypes.includes(kind)) &&
              (!includeNames || includeNames.includes(event.name)) &&
              !excludeNames?.includes(event.name)
            )
              return push(event);
          },
        ],
      });
      for await (const _chunk of this.stream(input, c)) {
        /* callbacks deliver each event */
      }
    });
  }
  batch(
    inputs: readonly I[],
    options?: RunnableConfig | RunnableConfig[],
    batchOptions?: { returnExceptions?: false },
  ): Promise<O[]>;
  batch(
    inputs: readonly I[],
    options: RunnableConfig | RunnableConfig[] | undefined,
    batchOptions: { returnExceptions: true },
  ): Promise<(O | Error)[]>;
  async batch(
    inputs: readonly I[],
    options: RunnableConfig | RunnableConfig[] = {},
    batchOptions: BatchOptions = {},
  ): Promise<(O | Error)[]> {
    if (Array.isArray(options) && options.length !== inputs.length)
      throw new Error('Pass one configuration per input');
    const config = Array.isArray(options) ? options[0] : options;
    return parallel(
      inputs,
      async (input, i) => {
        try {
          return await this.invoke(input, Array.isArray(options) ? options[i] : options);
        } catch (error) {
          if (!batchOptions.returnExceptions) throw error;
          return error instanceof Error ? error : new Error(String(error));
        }
      },
      config?.maxConcurrency,
      Array.isArray(options) || batchOptions.returnExceptions ? undefined : config?.signal,
    );
  }
  pipe<N, D>(next: Runnable<O, N, D>): RunnableSequence<I, N, D>;
  pipe<N>(next: RunnableFunc<O, N>): RunnableSequence<I, N>;
  pipe<N extends Dict>(next: Steps<O, N>): RunnableSequence<I, N, Partial<N>>;
  pipe(next: AnyStep | RunnableFunc<O, unknown> | Steps<O, Dict>): RunnableSequence<I, unknown, unknown> {
    return new RunnableSequence([
      ...(this instanceof RunnableSequence ? this.steps : [this]),
      coerce(next),
    ]);
  }
  map(): Runnable<I[], O[]> {
    return RunnableLambda.from((input: I[], config) => this.batch(input, config));
  }
  pick<K extends keyof O>(key: K): Runnable<I, O[K]> {
    return this.pipe((value) => value[key]);
  }
  assign<N extends Dict>(steps: Steps<O, N>): Runnable<I, O & N> {
    return this.pipe(RunnablePassthrough.assign(steps));
  }
  withConfig(config: RunnableConfig): Runnable<I, O, C> {
    return new RunnableBinding(this, config);
  }
  bind(config: RunnableConfig): Runnable<I, O, C> {
    return this.withConfig(config);
  }
  withRetry(options: RetryOptions = {}): Runnable<I, O, C> {
    return new Recovery(this, options, []);
  }
  withFallbacks({ fallbacks }: { fallbacks: Runnable<I, O, C>[] }): Runnable<I, O, C> {
    return new Recovery(this, { stopAfterAttempt: 1 }, fallbacks);
  }
}

function coerce<I, O>(step: RunnableLike<I, O, unknown> | Steps<I, Dict>): Runnable<I, O, unknown> {
  if (step instanceof Runnable) return step;
  if (typeof step === 'function') return RunnableLambda.from(step);
  if (record(step)) return RunnableMap.from(step) as Runnable<I, O, unknown>;
  throw new TypeError('Expected a runnable, function or map of steps');
}

function isGenerator<T>(value: T | AsyncGenerator<T>): value is AsyncGenerator<T> {
  return value != null && typeof value === 'object' && Symbol.asyncIterator in value && 'next' in value;
}

export class RunnableLambda<I, O> extends Runnable<I, O> {
  constructor(private readonly fn: RunnableFunc<I, O>) {
    super();
  }
  static from<I, O>(fn: RunnableFunc<I, O>): RunnableLambda<I, O> {
    return new RunnableLambda(fn);
  }
  protected async _invoke(input: I, config: RunnableConfig): Promise<O> {
    const result = await this.fn(input, config);
    return isGenerator(result) ? collect(abortable(result, config.signal)) : result;
  }
  protected override async *_stream(input: I, config: RunnableConfig): AsyncGenerator<O> {
    const result = await cancellable(this.fn(input, config), config.signal);
    if (isGenerator(result)) yield* result;
    else yield result;
  }
}

export class RunnableGenerator<I, C> extends Runnable<I, C, C> {
  constructor(private readonly generate: (input: I, config: RunnableConfig) => AsyncGenerator<C>) {
    super();
  }
  protected _invoke(input: I, config: RunnableConfig) {
    return collect(abortable(this.generate(input, config), config.signal));
  }
  protected override _stream(input: I, config: RunnableConfig) {
    return this.generate(input, config);
  }
}

async function* finalSnapshot(source: AsyncIterable<unknown>) {
  let last: unknown;
  for await (const item of source) last = item;
  yield last;
}

export class RunnableSequence<I, O, C = O> extends Runnable<I, O, C> {
  constructor(readonly steps: readonly AnyStep[]) {
    super();
    if (steps.length < 2) throw new RangeError('A sequence needs at least two steps');
  }
  static from<I, A, O, C = O>(
    steps: [RunnableLike<I, A, unknown> | Steps<I, A>, RunnableLike<A, O, C>],
  ): RunnableSequence<I, O, C>;
  static from<I, A, B, O, C = O>(
    steps: [RunnableLike<I, A, unknown> | Steps<I, A>, RunnableLike<A, B, unknown>, RunnableLike<B, O, C>],
  ): RunnableSequence<I, O, C>;
  static from<I = unknown, O = unknown, C = O>(
    steps: readonly (RunnableLike<any, any, any> | Steps<any, Dict>)[],
  ): RunnableSequence<I, O, C>;
  static from(steps: readonly (RunnableLike<any, any, any> | Steps<any, Dict>)[]) {
    return new RunnableSequence(steps.map((step) => coerce(step)));
  }
  override get streamsSnapshots() {
    return this.steps.at(-1)!.streamsSnapshots;
  }
  protected async _invoke(input: I, config: RunnableConfig): Promise<O> {
    let value: unknown = input;
    for (const step of this.steps) value = await step.invoke(value, config);
    return value as O;
  }
  protected override async *_stream(input: I, config: RunnableConfig): AsyncGenerator<C> {
    let flow: AsyncIterable<unknown> = this.steps[0]!.stream(input, config);
    for (let i = 1; i < this.steps.length; i++) {
      if (this.steps[i - 1]!.streamsSnapshots) flow = finalSnapshot(flow);
      flow = this.steps[i]!.transform(flow, config);
    }
    yield* flow as AsyncIterable<C>;
  }
}

export class RunnableMap<I, O extends Dict> extends Runnable<I, O, Partial<O>> {
  private readonly steps: [string, AnyStep][];
  constructor({ steps }: { steps: Steps<I, O> }) {
    super();
    this.steps = Object.entries(steps).map(([key, step]) => [
      key,
      coerce(step as RunnableLike<I, unknown>),
    ]);
  }
  static from<I, O extends Dict>(steps: Steps<I, O>): RunnableMap<I, O> {
    return new RunnableMap({ steps });
  }
  protected async _invoke(input: I, config: RunnableConfig): Promise<O> {
    const pairs = await parallel(
      this.steps,
      async ([key, step]) => [key, await step.invoke(input, config)] as const,
      config.maxConcurrency,
      config.signal,
    );
    return Object.fromEntries(pairs) as O;
  }
  protected override async *_stream(input: I, config: RunnableConfig): AsyncGenerator<Partial<O>> {
    if (!this.steps.length) {
      yield {};
      return;
    }
    yield* fromEvents<Partial<O>>(async (push, signal) => {
      const child = mergeConfigs(config, { signal });
      await parallel(
        this.steps,
        async ([key, step]) => {
          const stream = step.stream(input, child);
          for await (const chunk of step.streamsSnapshots ? finalSnapshot(stream) : stream) {
            await push({ [key]: chunk } as Partial<O>);
          }
        },
        child.maxConcurrency,
        child.signal,
      );
    });
  }
}
export { RunnableMap as RunnableParallel };

export class RunnablePassthrough<I = unknown> extends Runnable<I, I> {
  static assign<I, O extends Dict>(steps: Steps<I, O>): Runnable<I, I & O> {
    const map = RunnableMap.from(steps);
    return RunnableLambda.from(async (input: I, config) => {
      if (!record(input)) throw new TypeError('assign expects an object');
      return { ...input, ...(await map.invoke(input, config)) };
    });
  }
  protected _invoke(input: I) {
    return input;
  }
  override async *transform(source: AsyncIterable<I>): AsyncGenerator<I> {
    yield* source;
  }
}

type Choice<I, O> = [RunnableLike<I, boolean>, RunnableLike<I, O>];
export class RunnableBranch<I, O> extends Runnable<I, O> {
  private constructor(
    private readonly choices: Choice<I, O>[],
    private readonly otherwise: RunnableLike<I, O>,
  ) {
    super();
  }
  static from<I, O>(branches: [Choice<I, O>, ...Choice<I, O>[], RunnableLike<I, O>]): RunnableBranch<I, O> {
    return new RunnableBranch(
      branches.slice(0, -1) as Choice<I, O>[],
      branches.at(-1) as RunnableLike<I, O>,
    );
  }
  private async select(input: I, c: RunnableConfig) {
    for (const [check, step] of this.choices) if (await coerce(check).invoke(input, c)) return coerce(step);
    return coerce(this.otherwise);
  }
  protected async _invoke(input: I, c: RunnableConfig) {
    return (await this.select(input, c)).invoke(input, c);
  }
  protected override async *_stream(input: I, c: RunnableConfig) {
    yield* (await this.select(input, c)).stream(input, c) as AsyncGenerator<O>;
  }
}

class RunnableBinding<I, O, C> extends Runnable<I, O, C> {
  constructor(
    private readonly inner: Runnable<I, O, C>,
    private readonly defaults: RunnableConfig,
  ) {
    super();
  }
  override get streamsSnapshots() {
    return this.inner.streamsSnapshots;
  }
  override invoke(input: I, c: RunnableConfig = {}) {
    return this.inner.invoke(input, mergeConfigs(this.defaults, c));
  }
  override stream(input: I, c: RunnableConfig = {}) {
    return this.inner.stream(input, mergeConfigs(this.defaults, c));
  }
  override transform(source: AsyncIterable<I>, c: RunnableConfig = {}) {
    return this.inner.transform(source, mergeConfigs(this.defaults, c));
  }
  protected _invoke(input: I, c: RunnableConfig) {
    return this.invoke(input, c);
  }
}

class Recovery<I, O, C> extends Runnable<I, O, C> {
  constructor(
    private readonly first: Runnable<I, O, C>,
    private readonly options: RetryOptions,
    private readonly fallbacks: Runnable<I, O, C>[],
  ) {
    super();
  }
  override get streamsSnapshots() {
    return this.first.streamsSnapshots;
  }
  private async attempt<T>(call: (step: Runnable<I, O, C>) => Promise<T>, c: RunnableConfig) {
    try {
      return await retry(() => call(this.first), this.options, c.signal);
    } catch (error) {
      for (const fallback of this.fallbacks) {
        c.signal?.throwIfAborted();
        try {
          return await call(fallback);
        } catch {
          c.signal?.throwIfAborted();
        }
      }
      throw error;
    }
  }
  protected _invoke(input: I, c: RunnableConfig) {
    return this.attempt((step) => step.invoke(input, c), c);
  }
  protected override async *_stream(input: I, c: RunnableConfig) {
    // Once the first chunk reaches a caller, replay would duplicate visible output.
    const { iterator, head } = await this.attempt(async (step) => {
      const iterator = step.stream(input, c);
      return { iterator, head: await iterator.next() };
    }, c);
    try {
      if (!head.done) {
        yield head.value;
        yield* iterator;
      }
    } finally {
      await iterator.return(undefined);
    }
  }
}
