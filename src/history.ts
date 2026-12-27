import { randomUUID } from 'node:crypto';
import { mkdir, readFile, rename, rm, writeFile } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import {
  BaseMessage,
  AIMessage,
  HumanMessage,
  cloneMessages,
  coerceMessageLikeToMessage,
  mapChatMessagesToStoredMessages,
  mapStoredMessagesToChatMessages,
} from './messages.js';
import { Runnable, type RunnableConfig, type Awaitable, concat } from './runnables.js';
import { cancellable, record } from './runtime.js';

// A cancelled waiter must still queue behind its predecessor, otherwise the
// next writer could read a snapshot from the middle of an earlier turn.
class KeyedLock {
  private readonly tails = new Map<string, Promise<void>>();
  async acquire(id: string, signal?: AbortSignal): Promise<() => void> {
    const previous = this.tails.get(id) ?? Promise.resolve();
    const { promise, resolve } = Promise.withResolvers<void>();
    const tail = previous.then(() => promise);
    this.tails.set(id, tail);
    const release = () => {
      resolve();
      void tail.then(() => {
        if (this.tails.get(id) === tail) this.tails.delete(id);
      });
    };
    try {
      await cancellable(previous, signal);
      signal?.throwIfAborted();
      return release;
    } catch (error) {
      release();
      throw error;
    }
  }
}
export interface BaseChatMessageHistory {
  getMessages(): Promise<BaseMessage[]>;
  addMessages(messages: BaseMessage[]): Promise<void>;
  clear(): Promise<void>;
}
export class InMemoryChatMessageHistory implements BaseChatMessageHistory {
  private messages: BaseMessage[] = [];
  constructor(messages: BaseMessage[] = []) {
    this.messages = cloneMessages(messages);
  }
  async getMessages() {
    return cloneMessages(this.messages);
  }
  async addMessages(messages: BaseMessage[]) {
    this.messages.push(...cloneMessages(messages));
  }
  async addMessage(message: BaseMessage) {
    return this.addMessages([message]);
  }
  async addUserMessage(text: string) {
    return this.addMessage(new HumanMessage(text));
  }
  async addAIMessage(text: string) {
    return this.addMessage(new AIMessage(text));
  }
  async clear() {
    this.messages = [];
  }
}
export { InMemoryChatMessageHistory as ChatMessageHistory };

export interface Checkpointer {
  acquire(threadId: string, signal?: AbortSignal): Promise<() => void>;
  get(threadId: string): Promise<BaseMessage[]>;
  put(threadId: string, messages: BaseMessage[]): Promise<void>;
  deleteThread(threadId: string): Promise<void>;
}
export class MemorySaver implements Checkpointer {
  private readonly lock = new KeyedLock();
  private readonly threads = new Map<string, BaseMessage[]>();
  acquire(id: string, signal?: AbortSignal) {
    return this.lock.acquire(id, signal);
  }
  async get(id: string) {
    return cloneMessages(this.threads.get(id) ?? []);
  }
  async put(id: string, messages: BaseMessage[]) {
    this.threads.set(id, cloneMessages(messages));
  }
  async deleteThread(id: string) {
    const release = await this.acquire(id);
    try {
      this.threads.delete(id);
    } finally {
      release();
    }
  }
}

const files = new KeyedLock();
export class FileSaver implements Checkpointer {
  constructor(readonly directory: string) {}
  private path(id: string) {
    if (typeof id !== 'string' || !id || !id.isWellFormed() || Buffer.byteLength(id) > 170)
      throw new RangeError('Use thread IDs of 1–170 bytes');
    return resolve(this.directory, Buffer.from(id).toString('base64url') + '.json');
  }
  acquire(id: string, signal?: AbortSignal) {
    return files.acquire(this.path(id), signal);
  }
  async get(id: string): Promise<BaseMessage[]> {
    let data: string;
    try {
      data = await readFile(this.path(id), 'utf8');
    } catch (error) {
      if (record(error) && error.code === 'ENOENT') return [];
      throw error;
    }
    return mapStoredMessagesToChatMessages(JSON.parse(data));
  }
  async put(id: string, messages: BaseMessage[]) {
    const target = this.path(id),
      temporary = join(this.directory, randomUUID() + '.tmp');
    await mkdir(this.directory, { recursive: true, mode: 0o700 });
    try {
      await writeFile(temporary, JSON.stringify(mapChatMessagesToStoredMessages(messages)), {
        flag: 'wx',
        mode: 0o600,
      });
      await rename(temporary, target);
    } finally {
      await rm(temporary, { force: true });
    }
  }
  async deleteThread(id: string) {
    const release = await this.acquire(id);
    try {
      await rm(this.path(id), { force: true });
    } finally {
      release();
    }
  }
}

function asMessages(value: unknown, output = false): BaseMessage[] {
  if (typeof value === 'string') return [output ? new AIMessage(value) : new HumanMessage(value)];
  if (value instanceof BaseMessage) return [value];
  if (Array.isArray(value)) return value.map(coerceMessageLikeToMessage);
  throw new TypeError('Expected text, a message or an array of messages');
}

export interface HistoryOptions<I, O, C> {
  runnable: Runnable<I, O, C>;
  getMessageHistory: (sessionId: string) => Awaitable<BaseChatMessageHistory>;
  inputMessagesKey?: string;
  outputMessagesKey?: string;
  historyMessagesKey?: string;
}
export class RunnableWithMessageHistory<I, O, C = O> extends Runnable<I, O, C> {
  private readonly lock = new KeyedLock();
  constructor(readonly options: HistoryOptions<I, O, C>) {
    super();
  }
  private async prepare(input: I, config: RunnableConfig) {
    const { inputMessagesKey, historyMessagesKey, outputMessagesKey, getMessageHistory } = this.options;
    const id = config.configurable?.sessionId;
    if (typeof id !== 'string' || !id)
      throw new Error('Provide configurable.sessionId to use message history');
    const release = await this.lock.acquire(id, config.signal);
    try {
      const history = await cancellable(getMessageHistory(id), config.signal);
      const previous = await cancellable(history.getMessages(), config.signal);
      const incoming = asMessages(inputMessagesKey && record(input) ? input[inputMessagesKey] : input);
      let value: unknown = [...previous, ...incoming];
      if (historyMessagesKey || inputMessagesKey) {
        if (!record(input)) throw new TypeError('Message keys require an object input');
        value = historyMessagesKey
          ? { ...input, [historyMessagesKey]: previous }
          : { ...input, [inputMessagesKey!]: value };
      }
      const commit = async (output: unknown) => {
        config.signal?.throwIfAborted();
        const messages = asMessages(
          outputMessagesKey && record(output) ? output[outputMessagesKey] : output,
          true,
        );
        await history.addMessages([...incoming, ...messages]);
      };
      return { value: value as I, commit, release };
    } catch (error) {
      release();
      throw error;
    }
  }
  protected async _invoke(input: I, config: RunnableConfig) {
    const { value, commit, release } = await this.prepare(input, config);
    try {
      const output = await this.options.runnable.invoke(value, config);
      await commit(output);
      return output;
    } finally {
      release();
    }
  }
  protected override async *_stream(input: I, config: RunnableConfig) {
    const { value, commit, release } = await this.prepare(input, config);
    try {
      let output: C | undefined;
      for await (const chunk of this.options.runnable.stream(value, config)) {
        output = output === undefined ? chunk : concat<C>(output, chunk);
        yield chunk;
      }
      if (output !== undefined) await commit(output);
    } finally {
      release();
    }
  }
}
