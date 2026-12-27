import { parsePartialJson } from './partial_json.js';
export { parsePartialJson } from './partial_json.js';
import { BaseMessage } from './messages.js';
import { Runnable, type RunnableConfig, type Awaitable, type Dict } from './runnables.js';
import { jsonSchema, validator, type Schema } from './schema.js';
import * as z from 'zod';

type ParseInput = string | BaseMessage;
function text(input: ParseInput): string {
  if (typeof input === 'string') return input;
  if (input instanceof BaseMessage) return input.text;
  throw new TypeError('Expected a message or text');
}
export class OutputParserException extends Error {
  override name = 'OutputParserException';
  constructor(
    message: string,
    readonly llmOutput: string,
    cause?: unknown,
  ) {
    super(message, { cause });
  }
}
export abstract class BaseOutputParser<T> extends Runnable<ParseInput, T> {
  override readonly runType = 'parser';
  abstract parse(value: string): Awaitable<T>;
  getFormatInstructions() {
    return 'Return plain text.';
  }
  protected _invoke(input: ParseInput) {
    return this.parse(text(input));
  }
}
export class StringOutputParser extends BaseOutputParser<string> {
  async parse(value: string) {
    return value;
  }
  override transform(source: AsyncIterable<ParseInput>, config: RunnableConfig = {}) {
    return this.streamWith(undefined, config, (c) => this.chunks(source, c));
  }
  private async *chunks(source: AsyncIterable<ParseInput>, config: RunnableConfig) {
    let emitted = false;
    for await (const chunk of source) {
      config.signal?.throwIfAborted();
      const str = text(chunk);
      if (str) {
        emitted = true;
        yield str;
      }
    }
    if (!emitted) yield '';
  }
}
export class BytesOutputParser extends BaseOutputParser<Uint8Array> {
  private readonly encoder = new TextEncoder();
  async parse(value: string) {
    return this.encoder.encode(value);
  }
  override async *transform(source: AsyncIterable<ParseInput>) {
    for await (const part of source) yield this.encoder.encode(text(part));
  }
}
export abstract class ListOutputParser extends BaseOutputParser<string[]> {
  protected delimiter = '\n';
  override transform(source: AsyncIterable<ParseInput>, config: RunnableConfig = {}) {
    return this.streamWith(undefined, config, () => this.items(source));
  }
  private async *items(source: AsyncIterable<ParseInput>) {
    let pending = '';
    for await (const chunk of source) {
      const fields = (pending + text(chunk)).split(this.delimiter);
      pending = fields.pop()!;
      for (const field of fields) for (const value of await this.parse(field)) yield [value];
    }
    for (const value of await this.parse(pending)) yield [value];
  }
}
export class CommaSeparatedListOutputParser extends ListOutputParser {
  protected override delimiter = ',';
  override getFormatInstructions() {
    return 'Return a comma-separated list.';
  }
  async parse(value: string) {
    return value
      .trim()
      .split(',')
      .map((i) => i.trim());
  }
}
export class MarkdownListOutputParser extends ListOutputParser {
  override getFormatInstructions() {
    return 'Return a Markdown list.';
  }
  async parse(value: string) {
    return Array.from(value.matchAll(/^\s*[-*+] +(.*)$/gm), (m) => m[1]!.trim());
  }
}
export class NumberedListOutputParser extends ListOutputParser {
  override getFormatInstructions() {
    return 'Return a numbered list.';
  }
  async parse(value: string) {
    return Array.from(value.matchAll(/^\s*\d+\. +(.*)$/gm), (m) => m[1]!.trim());
  }
}
export function parseJsonMarkdown(value: string): unknown {
  const str = value.trim();
  try {
    return JSON.parse(str);
  } catch (cause) {
    const fenced = /```(?:json)?\s*([\s\S]*?)```/i.exec(str);
    if (fenced)
      try {
        return JSON.parse(fenced[1]!);
      } catch (e) {
        cause = e;
      }
    throw new OutputParserException('Expected valid JSON', value, cause);
  }
}
export class JsonOutputParser<T = Dict> extends BaseOutputParser<T> {
  override getFormatInstructions() {
    return 'Return valid JSON.';
  }
  async parse(value: string): Promise<T> {
    return parseJsonMarkdown(value) as T;
  }
  override get streamsSnapshots() {
    return true;
  }
  override transform(source: AsyncIterable<ParseInput>, config: RunnableConfig = {}) {
    return this.streamWith(undefined, config, () => this.snapshots(source));
  }
  private async *snapshots(source: AsyncIterable<ParseInput>) {
    let buffer = '',
      previous: string | undefined;
    for await (const chunk of source) {
      buffer += text(chunk);
      const partial = parsePartialJson(buffer);
      if (partial === undefined) continue;
      const serialized = JSON.stringify(partial);
      if (serialized !== previous) {
        previous = serialized;
        yield partial as T;
      }
    }
    const final = await this.parse(buffer);
    if (JSON.stringify(final) !== previous) yield final;
  }
}
export class StructuredOutputParser<T> extends BaseOutputParser<T> {
  private readonly validate: (value: unknown) => Promise<T>;
  constructor(readonly schema: Schema<T>) {
    super();
    this.validate = validator(schema);
  }
  static fromZodSchema<T>(schema: z.ZodType<T>) {
    return new StructuredOutputParser(schema);
  }
  static fromNamesAndDescriptions<K extends string>(descriptions: Record<K, string>) {
    const shape = Object.fromEntries(
      Object.entries(descriptions).map(([key, desc]) => [key, z.string().describe(String(desc))]),
    ) as Record<K, z.ZodString>;
    return new StructuredOutputParser(z.object(shape));
  }
  override getFormatInstructions() {
    return 'Return JSON that follows this schema.\n' + JSON.stringify(jsonSchema(this.schema));
  }
  async parse(value: string) {
    const json = parseJsonMarkdown(value);
    try {
      return await this.validate(json);
    } catch (error) {
      throw new OutputParserException('Response does not match the schema', value, error);
    }
  }
}
