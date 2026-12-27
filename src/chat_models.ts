import { setTimeout as sleep } from 'node:timers/promises';
import { AIMessage, AIMessageChunk, type BaseMessage, type AIMessageFields } from './messages.js';
import { toMessages, type ChatInput } from './prompts.js';
import { Runnable, type Awaitable, type RunnableConfig, type Dict } from './runnables.js';
import { StructuredOutputParser } from './output_parsers.js';
import { jsonSchema, type Schema } from './schema.js';
import type { AnyTool, ToolDefinition } from './tools.js';

export interface ModelOptions {
  tools?: ToolDefinition[];
  toolChoice?: 'auto' | 'none' | 'required' | string;
  responseFormat?: { name: string; schema: Dict; strict?: boolean };
}
export interface ModelConfig extends RunnableConfig, ModelOptions {}
export interface StructuredOptions {
  name?: string;
  strict?: boolean;
}
export abstract class BaseChatModel extends Runnable<ChatInput, AIMessage, AIMessageChunk> {
  override readonly runType = 'chat_model';
  protected abstract _call(messages: BaseMessage[], config: ModelConfig): Awaitable<AIMessage>;
  protected async *_streamResponseChunks(
    messages: BaseMessage[],
    config: ModelConfig,
  ): AsyncGenerator<AIMessageChunk> {
    yield new AIMessageChunk(await this._call(messages, config));
  }
  protected _invoke(input: ChatInput, config: ModelConfig) {
    return this._call(toMessages(input), config);
  }
  protected override _stream(input: ChatInput, config: ModelConfig) {
    return this._streamResponseChunks(toMessages(input), config);
  }
  private configured(options: ModelOptions): BaseChatModel {
    const model = this,
      call = this._call.bind(this),
      stream = this._streamResponseChunks.bind(this);
    return new (class extends BaseChatModel {
      override getName() {
        return model.getName();
      }
      protected _call(messages: BaseMessage[], config: ModelConfig) {
        return call(messages, { ...options, ...config });
      }
      protected override _streamResponseChunks(messages: BaseMessage[], config: ModelConfig) {
        return stream(messages, { ...options, ...config });
      }
    })();
  }
  bindTools(
    tools: readonly (AnyTool | ToolDefinition)[],
    options: { tool_choice?: string } = {},
  ): BaseChatModel {
    return this.configured({
      tools: tools.map((t) => ('definition' in t ? t.definition() : t)),
      toolChoice: options.tool_choice,
    });
  }
  withStructuredOutput<T>(schema: Schema<T>, options: StructuredOptions = {}): Runnable<ChatInput, T> {
    const parser = new StructuredOutputParser(schema);
    const bound = this.configured({
      responseFormat: {
        name: options.name ?? 'extract',
        schema: jsonSchema(schema),
        strict: options.strict,
      },
    });
    return bound.pipe(parser);
  }
}
type Reply = string | AIMessage | AIMessageFields;
export class ChatModel extends BaseChatModel {
  constructor(
    private readonly respond: (messages: BaseMessage[], config: ModelConfig) => Awaitable<Reply>,
  ) {
    super();
  }
  protected async _call(messages: BaseMessage[], config: ModelConfig) {
    const result = await this.respond(messages, config);
    return result instanceof AIMessage ? result : new AIMessage(result);
  }
}
export class FakeListChatModel extends BaseChatModel {
  private index = 0;
  private readonly responses: readonly Reply[];
  private readonly delay: number;
  constructor(options: { responses: readonly Reply[]; sleep?: number }) {
    super();
    if (!options.responses.length) throw new RangeError('At least one response is required');
    this.responses = options.responses;
    this.delay = options.sleep ?? 0;
  }
  protected _call(_messages: BaseMessage[], config: ModelConfig) {
    const reply = this.responses[this.index++ % this.responses.length]!;
    const message = new AIMessage(reply);
    if (config.stop?.length && typeof message.content === 'string') {
      for (const stop of config.stop) message.content = message.content.split(stop, 1)[0]!;
    }
    return message;
  }
  protected override async *_streamResponseChunks(messages: BaseMessage[], config: ModelConfig) {
    const message = this._call(messages, config);
    if (!message.text || message.tool_calls.length || Array.isArray(message.content)) {
      yield new AIMessageChunk(message);
      return;
    }
    for (const char of message.text) {
      if (this.delay) await sleep(this.delay, undefined, { signal: config.signal });
      yield new AIMessageChunk(char);
    }
  }
}
