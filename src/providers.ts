import { randomUUID } from 'node:crypto';
import { BaseChatModel, type ModelConfig } from './chat_models.js';
import {
  AIMessage,
  AIMessageChunk,
  ToolMessage,
  parseToolArguments,
  type BaseMessage,
  type ToolCall,
  type ToolCallChunk,
  type UsageMetadata,
} from './messages.js';
import { Transport, records, type Connection } from './http.js';
import { record, integer, type Dict } from './runtime.js';
export { ModelHTTPError, type Connection } from './http.js';

export interface ChatModelOptions extends Connection {
  model: string;
  temperature?: number;
  maxTokens?: number;
  topP?: number;
  stop?: string[];
  seed?: number;
  modelKwargs?: Dict;
}
export interface OpenAIOptions extends ChatModelOptions {
  configuration?: Connection;
  streamUsage?: boolean;
}
export interface OllamaOptions extends ChatModelOptions {
  numPredict?: number;
  numCtx?: number;
  keepAlive?: number | string;
  format?: 'json' | Dict;
}

function serialize(message: BaseMessage, ollama = false): Dict {
  const role = { human: 'user', ai: 'assistant', system: 'system', tool: 'tool' }[message.type];
  const wire: Dict = { role, content: message.content };
  if (ollama && typeof message.content !== 'string')
    throw new TypeError('ChatOllama expects text messages');
  if (message.name && !ollama) wire.name = message.name;
  if (message instanceof ToolMessage) {
    wire.tool_call_id = message.tool_call_id;
    if (ollama) wire.tool_name = message.name;
  }
  if (message instanceof AIMessage && message.tool_calls.length) {
    wire.tool_calls = message.tool_calls.map((call) => ({
      id: call.id,
      type: 'function',
      function: { name: call.name, arguments: ollama ? call.args : JSON.stringify(call.args) },
    }));
  }
  return wire;
}
function withDefaults(defaults: Dict | undefined, fields: Dict): Dict {
  const request = { ...defaults };
  for (const [key, value] of Object.entries(fields)) if (value !== undefined) request[key] = value;
  return request;
}
function toolFields(c: ModelConfig) {
  const tools = c.tools?.map((fn) => ({ type: 'function', function: fn }));
  const choice = c.toolChoice;
  const tool_choice =
    choice && !['auto', 'required', 'none'].includes(choice)
      ? { type: 'function', function: { name: choice } }
      : choice;
  return { tools, tool_choice };
}
function toolCalls(item: Dict): ToolCall[] {
  if (item.tool_calls == null) return [];
  if (!Array.isArray(item.tool_calls)) throw new TypeError('Expected tool calls to be an array');
  return item.tool_calls.map((call) => {
    if (
      !record(call) ||
      !record(call.function) ||
      typeof call.function.name !== 'string' ||
      !call.function.name
    )
      throw new TypeError('Invalid tool call');
    const raw = call.function.arguments;
    const args = typeof raw === 'string' ? parseToolArguments(raw) : raw;
    if (!record(args)) throw new TypeError('Expected an object for tool arguments');
    return {
      name: call.function.name,
      args,
      id: typeof call.id === 'string' ? call.id : randomUUID(),
      type: 'tool_call',
    };
  });
}
function usage(raw: unknown, ollama = false): UsageMetadata | undefined {
  if (!record(raw)) return;
  const input = raw[ollama ? 'prompt_eval_count' : 'prompt_tokens'],
    output = raw[ollama ? 'eval_count' : 'completion_tokens'];
  if (typeof input !== 'number' || typeof output !== 'number') return;
  return {
    input_tokens: input,
    output_tokens: output,
    total_tokens: typeof raw.total_tokens === 'number' ? raw.total_tokens : input + output,
  };
}
function content(message: Dict, allowEmpty = false) {
  if (typeof message.content === 'string') return message.content;
  if (
    message.content == null &&
    (allowEmpty || (Array.isArray(message.tool_calls) && message.tool_calls.length > 0))
  )
    return '';
  throw new TypeError('Missing text in model response');
}
function openAIChunk(data: Dict, stream: boolean): AIMessageChunk {
  if (!Array.isArray(data.choices)) throw new Error('Missing response choices');
  const choice: unknown = data.choices[0];
  const usage_metadata = usage(data.usage);
  if (stream && !choice && usage_metadata) return new AIMessageChunk({ content: '', usage_metadata });
  if (!record(choice)) throw new Error('Empty response choices');
  const message = stream ? choice.delta : choice.message;
  if (!record(message)) throw new Error('Missing completion message');
  if (message.refusal) throw new Error(String(message.refusal));
  const chunks: ToolCallChunk[] = [];
  if (stream && message.tool_calls != null) {
    if (!Array.isArray(message.tool_calls)) throw new TypeError('Expected tool call deltas');
    for (const call of message.tool_calls) {
      if (!record(call) || typeof call.index !== 'number') throw new TypeError('Missing tool call index');
      const fn = record(call.function) ? call.function : {};
      chunks.push({
        index: integer(call.index, 'tool call index', 0),
        id: typeof call.id === 'string' ? call.id : undefined,
        name: typeof fn.name === 'string' ? fn.name : undefined,
        args: typeof fn.arguments === 'string' ? fn.arguments : undefined,
      });
    }
  }
  return new AIMessageChunk({
    content: content(message, stream),
    id: typeof data.id === 'string' ? data.id : undefined,
    response_metadata: {
      ...(data.model ? { model_name: data.model } : {}),
      ...(choice.finish_reason ? { finish_reason: choice.finish_reason } : {}),
    },
    usage_metadata,
    tool_calls: stream ? [] : toolCalls(message),
    tool_call_chunks: chunks,
  });
}

export class ChatOpenAI extends BaseChatModel {
  private readonly connection: Transport;
  constructor(readonly options: OpenAIOptions) {
    super();
    this.connection = new Transport('openai', { ...options.configuration, ...options });
  }
  private payload(messages: BaseMessage[], c: ModelConfig, stream: boolean): Dict {
    const o = this.options;
    return withDefaults(o.modelKwargs, {
      model: o.model,
      messages: messages.map((m) => serialize(m)),
      stream,
      temperature: o.temperature,
      max_tokens: o.maxTokens,
      top_p: o.topP,
      seed: o.seed,
      stop: c.stop ?? o.stop,
      ...toolFields(c),
      ...(stream && o.streamUsage !== false ? { stream_options: { include_usage: true } } : {}),
      ...(c.responseFormat
        ? { response_format: { type: 'json_schema', json_schema: c.responseFormat } }
        : {}),
    });
  }
  protected async _call(messages: BaseMessage[], c: ModelConfig) {
    return openAIChunk(
      await this.connection.json('/chat/completions', this.payload(messages, c, false), c.signal),
      false,
    ).toMessage();
  }
  protected override async *_streamResponseChunks(messages: BaseMessage[], c: ModelConfig) {
    const { response, signal } = await this.connection.post(
      '/chat/completions',
      this.payload(messages, c, true),
      c.signal,
    );
    let seen = false;
    for await (const data of records(response, true, signal)) {
      const chunk = openAIChunk(data, true);
      seen = true;
      yield chunk;
    }
    if (!seen) throw new Error('Empty completion stream');
  }
}
function ollamaChunk(data: Dict): AIMessageChunk {
  if (!record(data.message)) throw new Error('Missing chat message');
  return new AIMessageChunk({
    content: content(data.message),
    tool_calls: toolCalls(data.message),
    usage_metadata: usage(data, true),
    response_metadata: {
      model_name: data.model,
      ...(data.done_reason ? { finish_reason: data.done_reason } : {}),
    },
  });
}
export class ChatOllama extends BaseChatModel {
  private readonly connection: Transport;
  constructor(readonly options: OllamaOptions) {
    super();
    this.connection = new Transport('ollama', options);
  }
  private payload(messages: BaseMessage[], c: ModelConfig, stream: boolean): Dict {
    const o = this.options;
    return {
      model: o.model,
      messages: messages.map((m) => serialize(m, true)),
      stream,
      keep_alive: o.keepAlive,
      format: c.responseFormat?.schema ?? o.format,
      ...toolFields(c),
      options: withDefaults(o.modelKwargs, {
        temperature: o.temperature,
        num_predict: o.numPredict ?? o.maxTokens,
        top_p: o.topP,
        num_ctx: o.numCtx,
        seed: o.seed,
        stop: c.stop ?? o.stop,
      }),
    };
  }
  protected async _call(messages: BaseMessage[], c: ModelConfig) {
    return ollamaChunk(
      await this.connection.json('/api/chat', this.payload(messages, c, false), c.signal),
    ).toMessage();
  }
  protected override async *_streamResponseChunks(messages: BaseMessage[], c: ModelConfig) {
    const { response, signal } = await this.connection.post(
      '/api/chat',
      this.payload(messages, c, true),
      c.signal,
    );
    for await (const data of records(response, false, signal)) yield ollamaChunk(data);
  }
}

export function initChatModel(
  model: string,
  options: Omit<ChatModelOptions, 'model'> & { modelProvider?: 'openai' | 'ollama' } = {},
): BaseChatModel {
  const match = /^(ollama|openai):(.+)$/.exec(model);
  const provider = options.modelProvider ?? match?.[1] ?? 'openai';
  const config = { ...options, model: match?.[2] ?? model };
  if (!config.model) throw new TypeError('Specify a model name');
  if (provider === 'ollama') return new ChatOllama(config);
  if (provider === 'openai') return new ChatOpenAI(config);
  throw new TypeError(`Unknown provider ${provider}`);
}
