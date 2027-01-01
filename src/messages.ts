import { integer, record, type Awaitable, type Dict } from './runtime.js';
import { RunnableLambda } from './runnables.js';

export type MessageType = 'human' | 'ai' | 'system' | 'tool';
export type Role = MessageType | 'user' | 'assistant';
export type MessageContent = string | Array<{ type: string; text?: string; [key: string]: unknown }>;
export interface ToolCall {
  id?: string;
  name: string;
  args: Dict;
  type?: 'tool_call';
}
export interface ToolCallChunk {
  index: number;
  id?: string;
  name?: string;
  args?: string;
  type?: 'tool_call_chunk';
}
export interface UsageMetadata {
  input_tokens: number;
  output_tokens: number;
  total_tokens: number;
}
export interface MessageFields {
  content: MessageContent;
  id?: string;
  name?: string;
  additional_kwargs?: Dict;
  response_metadata?: Dict;
}
export interface AIMessageFields extends MessageFields {
  tool_calls?: ToolCall[];
  usage_metadata?: UsageMetadata;
}
export interface ToolMessageFields extends MessageFields {
  tool_call_id: string;
  status?: 'success' | 'error';
  artifact?: unknown;
}
type InputFields = string | MessageFields;
export abstract class BaseMessage {
  abstract readonly type: MessageType;
  content: MessageContent;
  id?: string;
  name?: string;
  additional_kwargs: Dict;
  response_metadata: Dict;
  constructor(value: InputFields) {
    const fields = typeof value === 'string' ? { content: value } : value;
    if (typeof fields.content !== 'string' && !Array.isArray(fields.content))
      throw new TypeError('Expected text or message content blocks');
    this.content = fields.content;
    this.id = fields.id;
    this.name = fields.name;
    this.additional_kwargs = fields.additional_kwargs ?? {};
    this.response_metadata = fields.response_metadata ?? {};
  }
  get text() {
    return typeof this.content === 'string'
      ? this.content
      : this.content
          .filter((block) => block.type === 'text')
          .map((block) => block.text)
          .join('');
  }
  getType(): MessageType {
    return this.type;
  }
  _getType(): MessageType {
    return this.type;
  }
  toDict(): StoredMessage {
    const { type, ...data } = this;
    return {
      type,
      data: Object.fromEntries(
        Object.entries(data).filter(([, value]) => value !== undefined),
      ) as unknown as StoredMessage['data'],
    };
  }
}
export class HumanMessage extends BaseMessage {
  readonly type = 'human';
}
export class SystemMessage extends BaseMessage {
  readonly type = 'system';
}
export class AIMessage extends BaseMessage {
  readonly type = 'ai';
  tool_calls: ToolCall[];
  usage_metadata?: UsageMetadata;
  constructor(value: string | AIMessageFields) {
    super(value);
    this.tool_calls = typeof value === 'string' ? [] : (value.tool_calls ?? []);
    this.usage_metadata = typeof value === 'string' ? undefined : value.usage_metadata;
  }
}
export class ToolMessage extends BaseMessage {
  readonly type = 'tool';
  tool_call_id: string;
  status?: 'success' | 'error';
  artifact?: unknown;
  constructor(fields: ToolMessageFields) {
    super(fields);
    if (!fields.tool_call_id) throw new TypeError('Tool messages need a tool_call_id');
    this.tool_call_id = fields.tool_call_id;
    this.status = fields.status;
    this.artifact = fields.artifact;
  }
}
export function parseToolArguments(value: string): Dict {
  const parsed: unknown = JSON.parse(value);
  if (!record(parsed)) throw new TypeError('Tool arguments must be a JSON object');
  return parsed;
}

function mergeCalls(chunks: ToolCallChunk[]): ToolCallChunk[] {
  const calls = new Map<number, ToolCallChunk>();
  for (const { index, id, name, args } of chunks) {
    const prior = calls.get(index);
    calls.set(index, {
      index,
      id: id ?? prior?.id,
      name: (prior?.name ?? '') + (name ?? ''),
      args: (prior?.args ?? '') + (args ?? ''),
    });
  }
  return [...calls.values()].sort((a, b) => a.index - b.index);
}

function combineContent(a: MessageContent, b: MessageContent): MessageContent {
  if (typeof a === 'string' && typeof b === 'string') return a + b;
  const blocks = (c: MessageContent) =>
    typeof c === 'string' ? (c ? [{ type: 'text', text: c }] : []) : c;
  return [...blocks(a), ...blocks(b)];
}

export class AIMessageChunk extends AIMessage {
  tool_call_chunks: ToolCallChunk[];
  constructor(value: string | (AIMessageFields & { tool_call_chunks?: ToolCallChunk[] })) {
    super(value);
    this.tool_call_chunks = typeof value === 'string' ? [] : (value.tool_call_chunks ?? []);
    if (this.tool_call_chunks.length) {
      this.tool_calls = this.tool_call_chunks.flatMap((chunk) => {
        if (!chunk.name || !chunk.args) return [];
        try {
          return [
            {
              name: chunk.name,
              id: chunk.id,
              args: parseToolArguments(chunk.args),
              type: 'tool_call' as const,
            },
          ];
        } catch {
          return [];
        }
      });
    }
  }
  concat(other: AIMessageChunk): AIMessageChunk {
    const a = this.usage_metadata,
      b = other.usage_metadata;
    return new AIMessageChunk({
      content: combineContent(this.content, other.content),
      name: this.name ?? other.name,
      id: this.id ?? other.id,
      additional_kwargs: { ...this.additional_kwargs, ...other.additional_kwargs },
      response_metadata: { ...this.response_metadata, ...other.response_metadata },
      usage_metadata:
        a && b
          ? {
              input_tokens: a.input_tokens + b.input_tokens,
              output_tokens: a.output_tokens + b.output_tokens,
              total_tokens: a.total_tokens + b.total_tokens,
            }
          : (a ?? b),
      tool_calls: [...this.tool_calls, ...other.tool_calls],
      tool_call_chunks: mergeCalls([...this.tool_call_chunks, ...other.tool_call_chunks]),
    });
  }
  toMessage(): AIMessage {
    if (this.tool_call_chunks.length && this.tool_calls.length !== this.tool_call_chunks.length)
      throw new Error('Incomplete tool call in model output');
    return new AIMessage(this);
  }
}
export type MessageLike =
  | BaseMessage
  | string
  | readonly [Role, MessageContent]
  | (AIMessageFields & Partial<ToolMessageFields> & ({ role: Role } | { type: Role }));
export type BaseMessageLike = MessageLike;
export type StoredMessage = { type: MessageType; data: AIMessageFields & Partial<ToolMessageFields> };

export function coerceMessageLikeToMessage(value: MessageLike): BaseMessage {
  if (value instanceof BaseMessage) return value;
  if (typeof value === 'string') return new HumanMessage(value);
  const fields = (Array.isArray(value) ? { role: value[0], content: value[1] } : value) as AIMessageFields &
    Partial<ToolMessageFields> & { role?: Role; type?: Role };
  const role = fields.role ?? fields.type;
  switch (role) {
    case 'human':
    case 'user':
      return new HumanMessage(fields);
    case 'ai':
    case 'assistant':
      return new AIMessage(fields);
    case 'system':
      return new SystemMessage(fields);
    case 'tool':
      return new ToolMessage(fields as ToolMessageFields);
    default:
      throw new TypeError(`Unsupported message role: ${role}`);
  }
}
export function isBaseMessage(m: unknown): m is BaseMessage {
  return m instanceof BaseMessage;
}
export function isAIMessage(m: unknown): m is AIMessage {
  return m instanceof AIMessage;
}
export function isHumanMessage(m: unknown): m is HumanMessage {
  return m instanceof HumanMessage;
}
export function isSystemMessage(m: unknown): m is SystemMessage {
  return m instanceof SystemMessage;
}
export function isToolMessage(m: unknown): m is ToolMessage {
  return m instanceof ToolMessage;
}
export function isAIMessageChunk(m: unknown): m is AIMessageChunk {
  return m instanceof AIMessageChunk;
}
export function mapChatMessagesToStoredMessages(messages: readonly BaseMessage[]): StoredMessage[] {
  return messages.map((m) => m.toDict());
}
export function mapStoredMessagesToChatMessages(messages: readonly StoredMessage[]): BaseMessage[] {
  return messages.map(({ type, data }) => coerceMessageLikeToMessage({ ...data, type }));
}
export function cloneMessages(messages: readonly BaseMessage[]): BaseMessage[] {
  return mapStoredMessagesToChatMessages(structuredClone(mapChatMessagesToStoredMessages(messages)));
}
export function getBufferString(messages: readonly BaseMessage[], humanPrefix = 'Human', aiPrefix = 'AI') {
  const labels = { human: humanPrefix, ai: aiPrefix, system: 'System', tool: 'Tool' };
  return messages.map((m) => `${labels[m.type]}: ${m.text}`).join('\n');
}
export interface FilterMessagesOptions {
  includeTypes?: readonly MessageType[];
  excludeTypes?: readonly MessageType[];
  includeNames?: readonly string[];
  excludeNames?: readonly string[];
  includeIds?: readonly string[];
  excludeIds?: readonly string[];
}
export function filterMessages<M extends BaseMessage>(
  messages: readonly M[],
  options: FilterMessagesOptions = {},
): M[] {
  const { includeTypes, excludeTypes, includeNames, excludeNames, includeIds, excludeIds } = options;
  return messages.filter((m) => {
    if (excludeTypes?.includes(m.type) || excludeNames?.includes(m.name!) || excludeIds?.includes(m.id!))
      return false;
    return (
      !(includeTypes || includeNames || includeIds) ||
      includeTypes?.includes(m.type) ||
      includeNames?.includes(m.name!) ||
      includeIds?.includes(m.id!)
    );
  });
}
type MessageKind = MessageType | (abstract new (...args: never[]) => BaseMessage);
type Boundary = MessageKind | readonly MessageKind[];
export interface TrimMessagesFields {
  maxTokens: number;
  tokenCounter: (messages: BaseMessage[]) => Awaitable<number>;
  strategy?: 'first' | 'last';
  includeSystem?: boolean;
  startOn?: Boundary;
  endOn?: Boundary;
  allowPartial?: boolean;
  textSplitter?: ((text: string) => Awaitable<string[]>) | { splitText(text: string): Awaitable<string[]> };
}

export function countTokensApproximately(
  messages: readonly BaseMessage[],
  { charsPerToken = 4, extraTokensPerMessage = 3 } = {},
) {
  if (!Number.isFinite(charsPerToken) || charsPerToken <= 0)
    throw new RangeError('charsPerToken must be positive');
  integer(extraTokensPerMessage, 'extraTokensPerMessage', 0);
  let total = 0;
  for (const message of messages) {
    let chars =
      typeof message.content === 'string' ? message.content.length : JSON.stringify(message.content).length;
    if (message instanceof AIMessage && message.tool_calls.length)
      chars += JSON.stringify(message.tool_calls).length;
    total += Math.ceil(chars / charsPerToken) + extraTokensPerMessage;
  }
  return total;
}

function matchesBoundary(message: BaseMessage, boundary: Boundary) {
  const kinds: readonly MessageKind[] = Array.isArray(boundary) ? boundary : [boundary as MessageKind];
  return kinds.some((kind) => (typeof kind === 'string' ? kind === message.type : message instanceof kind));
}
function until(messages: BaseMessage[], boundary?: Boundary) {
  if (!boundary) return messages;
  return messages.slice(0, messages.findLastIndex((m) => matchesBoundary(m, boundary)) + 1);
}
async function longestFit(length: number, fits: (count: number) => Promise<boolean>) {
  let lo = 0,
    hi = length;
  while (lo < hi) {
    const mid = Math.ceil((lo + hi) / 2);
    if (await fits(mid)) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}
async function trim(input: readonly BaseMessage[], options: TrimMessagesFields) {
  const {
    strategy = 'last',
    includeSystem = false,
    startOn,
    endOn,
    allowPartial = false,
    tokenCounter,
  } = options;
  const max = integer(options.maxTokens, 'maxTokens', 0);
  if (strategy !== 'first' && strategy !== 'last')
    throw new Error('Choose first or last for the trimming strategy');
  const last = strategy === 'last';
  if (!last && (includeSystem || startOn))
    throw new Error('Use the last strategy with includeSystem or startOn');
  const list = last ? until([...input], endOn) : [...input];
  const system = includeSystem && list[0] instanceof SystemMessage ? [list.shift()!] : [];
  const fits = async (messages: BaseMessage[]) =>
    integer(await tokenCounter([...system, ...messages]), 'tokenCounter result', 0) <= max;
  if (system.length && !(await fits([]))) return [];
  const window = (n: number) => (last ? list.slice(list.length - n) : list.slice(0, n));
  const count = await longestFit(list.length, (n) => fits(window(n)));
  let kept = window(count);
  const edge = list[last ? list.length - 1 - count : count];
  if (
    allowPartial &&
    edge &&
    !(edge instanceof ToolMessage) &&
    !(edge instanceof AIMessage && edge.tool_calls.length)
  ) {
    const splitter = options.textSplitter ?? ((s: string) => s.split(/(?<=\n)/));
    const tokens =
      typeof edge.content === 'string'
        ? await (typeof splitter === 'function' ? splitter(edge.content) : splitter.splitText(edge.content))
        : edge.content;
    const withPartial = (n: number) => {
      const units = last ? tokens.slice(tokens.length - n) : tokens.slice(0, n);
      const content = typeof edge.content === 'string' ? units.join('') : (units as MessageContent);
      const { data, type } = edge.toDict();
      const part = coerceMessageLikeToMessage({ ...data, type, content });
      return last ? [part, ...kept] : [...kept, part];
    };
    const n = await longestFit(tokens.length, (n) => fits(withPartial(n)));
    if (n) kept = withPartial(n);
  }
  if (startOn) {
    const from = kept.findIndex((m) => matchesBoundary(m, startOn));
    kept = from < 0 ? [] : kept.slice(from);
  }
  return last ? [...system, ...kept] : until(kept, endOn);
}
export function trimMessages(options: TrimMessagesFields): RunnableLambda<BaseMessage[], BaseMessage[]>;
export function trimMessages(
  messages: readonly BaseMessage[],
  options: TrimMessagesFields,
): Promise<BaseMessage[]>;
export function trimMessages(
  input: TrimMessagesFields | readonly BaseMessage[],
  options?: TrimMessagesFields,
) {
  if (Array.isArray(input)) {
    if (!options) throw new TypeError('Supply trimming options');
    return trim(input, options);
  }
  return RunnableLambda.from((messages: BaseMessage[]) => trim(messages, input as TrimMessagesFields));
}
