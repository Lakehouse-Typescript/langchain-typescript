import { Runnable, type Awaitable, type Dict } from './runnables.js';
import {
  BaseMessage,
  coerceMessageLikeToMessage,
  getBufferString,
  HumanMessage,
  type MessageLike,
  type Role,
} from './messages.js';

export class StringPromptValue {
  constructor(readonly value: string) {}
  toString() {
    return this.value;
  }
  toChatMessages(): BaseMessage[] {
    return [new HumanMessage(this.value)];
  }
}
export class ChatPromptValue {
  constructor(readonly messages: BaseMessage[]) {}
  toString() {
    return getBufferString(this.messages);
  }
  toChatMessages() {
    return [...this.messages];
  }
}
export type PromptValue = StringPromptValue | ChatPromptValue;
type Part = { literal: string } | { variable: string };

function tokenize(template: string): Part[] {
  const parts: Part[] = [];
  let literal = '';
  for (let i = 0; i < template.length; i++) {
    const char = template[i]!;
    if (char !== '{' && char !== '}') {
      literal += char;
      continue;
    }
    if (template[i + 1] === char) {
      literal += char;
      i++;
      continue;
    }
    if (char === '}') throw new Error(`Unexpected } at position ${i}`);
    const end = template.indexOf('}', i + 1);
    if (end === -1) throw new Error(`Unclosed { at position ${i}`);
    const variable = template.slice(i + 1, end);
    if (!variable || variable.includes('{')) throw new Error(`Invalid variable at position ${i}`);
    if (literal) {
      parts.push({ literal });
      literal = '';
    }
    parts.push({ variable });
    i = end;
  }
  if (literal) parts.push({ literal });
  return parts;
}
function render(parts: Part[], values: Dict): string {
  return parts
    .map((part) => {
      if ('literal' in part) return part.literal;
      const name = part.variable;
      if (!Object.hasOwn(values, name) || values[name] === undefined)
        throw new Error(`Missing value for input ${name}`);
      const v = values[name];
      return typeof v === 'string' ? v : JSON.stringify(v);
    })
    .join('');
}
export type PartialValues = Record<string, string | (() => Awaitable<string>)>;
async function resolve(partials: PartialValues, values: Dict): Promise<Dict> {
  const pairs = await Promise.all(
    Object.entries(partials).map(async ([key, value]) => [
      key,
      typeof value === 'function' ? await value() : value,
    ]),
  );
  return { ...Object.fromEntries(pairs), ...values };
}

export class PromptTemplate<I extends Dict = Dict> extends Runnable<I, StringPromptValue> {
  override readonly runType = 'prompt';
  readonly inputVariables: string[];
  readonly template: string;
  private readonly parts: Part[];
  private readonly partials: PartialValues;
  constructor({
    template,
    partialVariables = {},
    inputVariables,
  }: {
    template: string;
    partialVariables?: PartialValues;
    inputVariables?: string[];
  }) {
    super();
    this.template = template;
    this.partials = partialVariables;
    this.parts = tokenize(template);
    this.inputVariables = [
      ...new Set(
        this.parts.flatMap((p) =>
          'variable' in p && !Object.hasOwn(partialVariables, p.variable) ? [p.variable] : [],
        ),
      ),
    ];
    if (inputVariables)
      for (const key of this.inputVariables)
        if (!inputVariables.includes(key)) throw new Error(`Undeclared prompt input ${key}`);
  }
  static fromTemplate<I extends Dict = Dict>(
    template: string,
    options: { partialVariables?: PartialValues } = {},
  ): PromptTemplate<I> {
    return new PromptTemplate<I>({ template, ...options });
  }
  async partial(values: PartialValues) {
    return new PromptTemplate({
      template: this.template,
      partialVariables: { ...this.partials, ...values },
    });
  }
  async format(values: I) {
    return render(this.parts, await resolve(this.partials, values));
  }
  async formatPromptValue(values: I) {
    return new StringPromptValue(await this.format(values));
  }
  protected _invoke(input: I) {
    return this.formatPromptValue(input);
  }
}

export class MessagesPlaceholder {
  readonly variableName: string;
  readonly optional: boolean;
  constructor(fields: string | { variableName: string; optional?: boolean }) {
    this.variableName = typeof fields === 'string' ? fields : fields.variableName;
    this.optional = typeof fields === 'string' ? false : (fields.optional ?? false);
  }
  formatMessages(values: Dict): BaseMessage[] {
    const list = Object.hasOwn(values, this.variableName) ? values[this.variableName] : undefined;
    if (this.optional && list == null) return [];
    if (!Array.isArray(list)) throw new TypeError(`Expected an array of messages for ${this.variableName}`);
    return list.map(coerceMessageLikeToMessage);
  }
}

export type MessageSpec =
  BaseMessage | MessagesPlaceholder | ChatPromptTemplate | readonly [Role | 'placeholder', string] | string;
type TemplatePart =
  BaseMessage | MessagesPlaceholder | ChatPromptTemplate | { role: Role; prompt: PromptTemplate };
function chatPart(message: MessageSpec): TemplatePart {
  if (
    message instanceof BaseMessage ||
    message instanceof MessagesPlaceholder ||
    message instanceof ChatPromptTemplate
  )
    return message;
  const [role, template] = typeof message === 'string' ? ['human' as const, message] : message;
  if (role === 'placeholder') {
    if (!/^\{[^{}]+\}$/.test(template)) throw new Error('Use {name} for a message placeholder');
    return new MessagesPlaceholder({ variableName: template.slice(1, -1), optional: true });
  }
  return { role, prompt: PromptTemplate.fromTemplate(template) };
}
export class ChatPromptTemplate<I extends Dict = Dict> extends Runnable<I, ChatPromptValue> {
  override readonly runType = 'prompt';
  readonly inputVariables: string[];
  private readonly parts: TemplatePart[];
  private constructor(
    private readonly messages: readonly MessageSpec[],
    private readonly partials: PartialValues,
  ) {
    super();
    this.parts = messages.map(chatPart);
    const keys = this.parts.flatMap((part) => {
      if (part instanceof BaseMessage) return [];
      if (part instanceof MessagesPlaceholder) return [part.variableName];
      if (part instanceof ChatPromptTemplate) return part.inputVariables;
      return part.prompt.inputVariables;
    });
    this.inputVariables = [...new Set(keys.filter((k) => !Object.hasOwn(partials, k)))];
  }
  static fromMessages<I extends Dict = Dict>(
    messages: readonly MessageSpec[],
    options: { partialVariables?: PartialValues } = {},
  ): ChatPromptTemplate<I> {
    return new ChatPromptTemplate<I>(messages, options.partialVariables ?? {});
  }
  static fromTemplate(template: string) {
    return ChatPromptTemplate.fromMessages([['human', template]]);
  }
  async partial(values: PartialValues) {
    return new ChatPromptTemplate(this.messages, { ...this.partials, ...values });
  }
  async formatMessages(input: I): Promise<BaseMessage[]> {
    const values = await resolve(this.partials, input);
    const result: BaseMessage[] = [];
    for (const part of this.parts) {
      if (part instanceof BaseMessage) result.push(part);
      else if (part instanceof MessagesPlaceholder || part instanceof ChatPromptTemplate)
        result.push(...(await part.formatMessages(values)));
      else result.push(coerceMessageLikeToMessage([part.role, await part.prompt.format(values)]));
    }
    return result;
  }
  async format(input: I) {
    return getBufferString(await this.formatMessages(input));
  }
  async formatPromptValue(input: I) {
    return new ChatPromptValue(await this.formatMessages(input));
  }
  protected _invoke(input: I) {
    return this.formatPromptValue(input);
  }
}

export type ChatInput = string | PromptValue | readonly MessageLike[] | BaseMessage;
export function toMessages(input: ChatInput): BaseMessage[] {
  if (typeof input === 'string' || input instanceof BaseMessage) return [coerceMessageLikeToMessage(input)];
  if ('toChatMessages' in input) return input.toChatMessages();
  return input.map(coerceMessageLikeToMessage);
}
