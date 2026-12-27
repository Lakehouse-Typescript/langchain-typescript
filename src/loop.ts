import { randomUUID } from 'node:crypto';
import { BaseChatModel, type ModelConfig } from './chat_models.js';
import type { Checkpointer } from './history.js';
import {
  BaseMessage,
  AIMessage,
  AIMessageChunk,
  SystemMessage,
  ToolMessage,
  coerceMessageLikeToMessage,
  type MessageLike,
  type ToolCall,
} from './messages.js';
import { initChatModel } from './providers.js';
import { StructuredOutputParser } from './output_parsers.js';
import { Runnable, type RunnableConfig, type Awaitable, type Dict } from './runnables.js';
import { cancellable, integer, parallel } from './runtime.js';
import { jsonSchema, type Schema } from './schema.js';
import type { AnyTool } from './tools.js';

export interface ConversationInput {
  messages: readonly MessageLike[];
}
export interface ConversationState<T = unknown> {
  messages: BaseMessage[];
  structuredResponse?: T;
}
export type StepUpdate =
  | { model: { messages: AIMessage[]; structuredResponse?: unknown } }
  | { tools: { messages: ToolMessage[] } };
export type MessageUpdate = [AIMessageChunk | ToolMessage, { langgraph_node: 'model' | 'tools' }];
export type ConversationStream<T> = ConversationState<T> | StepUpdate | MessageUpdate;
export interface LoopOptions<T> {
  model: BaseChatModel | string;
  tools?: readonly AnyTool[];
  systemPrompt?: string | SystemMessage;
  maxIterations?: number;
  checkpointer?: Checkpointer;
  responseFormat?: Schema<T>;
  handleToolErrors?: boolean | ((error: unknown, call: ToolCall) => Awaitable<string>);
  beforeModel?: (
    messages: readonly BaseMessage[],
    config: RunnableConfig,
  ) => Awaitable<readonly MessageLike[]>;
}
export class IterationLimitError extends Error {
  override name = 'IterationLimitError';
  constructor(readonly limit: number) {
    super(`Reached the model call limit of ${limit}`);
  }
}

export class ToolLoop<T = unknown> extends Runnable<
  ConversationInput,
  ConversationState<T>,
  ConversationStream<T>
> {
  private readonly model: BaseChatModel;
  private readonly tools = new Map<string, AnyTool>();
  private readonly parser?: StructuredOutputParser<T>;
  private readonly format?: ModelConfig['responseFormat'];
  private readonly system?: SystemMessage;
  private readonly maxIterations: number;
  constructor(private readonly options: LoopOptions<T>) {
    super();
    for (const tool of options.tools ?? []) {
      if (this.tools.has(tool.name)) throw new Error(`Duplicate tool ${tool.name}`);
      this.tools.set(tool.name, tool);
    }
    const model = typeof options.model === 'string' ? initChatModel(options.model) : options.model;
    this.model = this.tools.size ? model.bindTools([...this.tools.values()]) : model;
    this.system =
      typeof options.systemPrompt === 'string'
        ? new SystemMessage(options.systemPrompt)
        : options.systemPrompt;
    this.maxIterations = integer(options.maxIterations ?? 20, 'maxIterations');
    if (options.responseFormat) {
      this.parser = new StructuredOutputParser(options.responseFormat);
      this.format = { name: 'response', schema: jsonSchema(options.responseFormat) };
    }
  }
  private thread(config: RunnableConfig) {
    const id = config.configurable?.thread_id;
    if (typeof id !== 'string' || !id)
      throw new Error('Provide configurable.thread_id for saved conversations');
    return id;
  }
  async getState(config: RunnableConfig) {
    if (!this.options.checkpointer) throw new Error('Configure a checkpointer to read state');
    return { values: { messages: await this.options.checkpointer.get(this.thread(config)) } };
  }
  private async execute(call: ToolCall, config: RunnableConfig) {
    try {
      const tool = this.tools.get(call.name);
      if (!tool) throw new Error(`Unknown tool ${call.name}`);
      return await tool.execute(call, config);
    } catch (error) {
      config.signal?.throwIfAborted();
      const handler = this.options.handleToolErrors;
      if (!handler) throw error;
      const content =
        typeof handler === 'function'
          ? await cancellable(handler(error, call), config.signal)
          : `Tool ${call.name} failed. Check its name and arguments.`;
      return new ToolMessage({ name: call.name, tool_call_id: call.id!, content, status: 'error' });
    }
  }
  private async *run(
    input: ConversationInput,
    config: RunnableConfig,
    mode?: RunnableConfig['streamMode'],
  ): AsyncGenerator<ConversationStream<T>, ConversationState<T>> {
    const { checkpointer, beforeModel } = this.options;
    const limit = Math.min(
      this.maxIterations,
      integer(config.recursionLimit ?? this.maxIterations, 'recursionLimit'),
    );
    const id = checkpointer ? this.thread(config) : '';
    const release = await checkpointer?.acquire(id, config.signal);
    try {
      const previous = checkpointer ? await cancellable(checkpointer.get(id), config.signal) : [];
      const messages = [...previous, ...input.messages.map(coerceMessageLikeToMessage)];
      if (mode === 'values') yield { messages: [...messages] };
      const modelConfig: ModelConfig = { ...config, responseFormat: this.format };
      const finish = async (state: ConversationState<T>) => {
        config.signal?.throwIfAborted();
        await checkpointer?.put(id, state.messages);
        return state;
      };
      for (let turn = 0; turn < limit; turn++) {
        config.signal?.throwIfAborted();
        const context = beforeModel
          ? (await cancellable(beforeModel([...messages], config), config.signal)).map(
              coerceMessageLikeToMessage,
            )
          : messages;
        const prompt = this.system ? [this.system, ...context] : [...context];
        let answer: AIMessage;
        if (mode === 'messages') {
          let accumulated: AIMessageChunk | undefined;
          for await (const chunk of this.model.stream(prompt, modelConfig)) {
            accumulated = accumulated ? accumulated.concat(chunk) : chunk;
            yield [chunk, { langgraph_node: 'model' }];
          }
          if (!accumulated) throw new Error('Model returned an empty stream');
          answer = accumulated.toMessage();
        } else answer = await this.model.invoke(prompt, modelConfig);
        const ids = new Set<string>();
        const calls = answer.tool_calls.map((call) => {
          const id = call.id || randomUUID();
          if (ids.has(id)) throw new Error(`Duplicate tool call ID ${id}`);
          ids.add(id);
          return { ...call, id };
        });
        answer = new AIMessage({ ...answer, tool_calls: calls });
        messages.push(answer);
        const extra =
          !calls.length && this.parser
            ? { structuredResponse: await this.parser.invoke(answer, config) }
            : {};
        const state = { messages: [...messages], ...extra };
        if (mode === 'values') yield state;
        if (mode === 'updates') yield { model: { messages: [answer], ...extra } };
        if (!calls.length) return await finish(state);
        if (!this.options.handleToolErrors) {
          const missing = calls.find((call) => !this.tools.has(call.name));
          if (missing) throw new Error(`Unknown tool ${missing.name}`);
        }
        const direct = calls.some((call) => this.tools.get(call.name)?.returnDirect);
        if (turn + 1 === limit && !direct) throw new IterationLimitError(limit);
        const actions = this.options.handleToolErrors
          ? calls.map((call) => () => this.execute(call, config))
          : await parallel(
              calls,
              (call) => this.tools.get(call.name)!.prepare(call, config),
              config.maxConcurrency,
              config.signal,
            );
        const results = await parallel(actions, (action) => action(), config.maxConcurrency, config.signal);
        messages.push(...results);
        if (mode === 'messages') for (const tool of results) yield [tool, { langgraph_node: 'tools' }];
        if (mode === 'updates') yield { tools: { messages: results } };
        if (mode === 'values') yield { messages: [...messages] };
        if (direct) return await finish({ messages });
      }
      throw new IterationLimitError(limit);
    } finally {
      release?.();
    }
  }
  protected async _invoke(input: ConversationInput, config: RunnableConfig) {
    const result = await this.run(input, config).next();
    if (!result.done) throw new Error('Unexpected intermediate result');
    return result.value;
  }
  override stream(
    input: ConversationInput,
    config: RunnableConfig & { streamMode: 'messages' },
  ): AsyncGenerator<MessageUpdate>;
  override stream(
    input: ConversationInput,
    config: RunnableConfig & { streamMode: 'updates' },
  ): AsyncGenerator<StepUpdate>;
  override stream(
    input: ConversationInput,
    config?: RunnableConfig & { streamMode?: 'values' },
  ): AsyncGenerator<ConversationState<T>>;
  override stream(input: ConversationInput, config?: RunnableConfig): AsyncGenerator<ConversationStream<T>>;
  override stream(
    input: ConversationInput,
    config: RunnableConfig = {},
  ): AsyncGenerator<ConversationStream<T>> {
    return super.stream(input, config);
  }
  override get streamsSnapshots() {
    return true;
  }
  protected override async *_stream(input: ConversationInput, config: RunnableConfig) {
    yield* this.run(input, config, config.streamMode ?? 'values');
  }
}
export function createAgent<T = Dict>(options: LoopOptions<T>): ToolLoop<T> {
  return new ToolLoop(options);
}
