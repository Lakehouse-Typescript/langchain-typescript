import { record } from './runtime.js';
import { Runnable, type Awaitable, type Dict, type RunnableConfig } from './runnables.js';
import { ToolMessage, type ToolCall } from './messages.js';
import { jsonSchema, validator, type Schema, type SchemaInput, type InferSchema } from './schema.js';

export interface ToolDefinition {
  name: string;
  description: string;
  parameters: Dict;
}
export interface ToolRuntime extends RunnableConfig {
  toolCallId?: string;
}
export interface ToolOptions<S extends Schema = Schema> {
  name: string;
  description: string;
  schema: S;
  returnDirect?: boolean;
}
export class ToolInputError extends Error {
  override name = 'ToolInputError';
  constructor(name: string, cause: unknown) {
    super(`Invalid input for tool ${name}`, { cause });
  }
}
type IdentifiedCall = ToolCall & { type: 'tool_call'; id: string };
export class StructuredTool<I = Dict, O = unknown, Parsed = I> extends Runnable<I, O> {
  override readonly runType = 'tool';
  readonly name: string;
  readonly description: string;
  readonly schema: Schema<Parsed>;
  readonly returnDirect: boolean;
  private readonly validate: (value: unknown) => Promise<Parsed>;
  constructor(
    private readonly fn: (input: Parsed, runtime: ToolRuntime) => Awaitable<O>,
    options: ToolOptions<Schema<Parsed>>,
  ) {
    super();
    if (!/^[a-zA-Z0-9_-]{1,64}$/.test(options.name))
      throw new TypeError('Tool names need 1–64 letters, digits, underscores or hyphens');
    this.name = options.name;
    this.description = options.description;
    this.schema = options.schema;
    this.returnDirect = options.returnDirect ?? false;
    this.validate = validator(this.schema);
  }
  override getName() {
    return this.name;
  }
  definition(): ToolDefinition {
    return { name: this.name, description: this.description, parameters: jsonSchema(this.schema) };
  }
  private async parse(input: unknown) {
    try {
      return await this.validate(input);
    } catch (cause) {
      throw new ToolInputError(this.name, cause);
    }
  }
  override invoke(input: IdentifiedCall, config?: RunnableConfig): Promise<ToolMessage>;
  override invoke(input: I, config?: RunnableConfig): Promise<O>;
  override invoke(input: I | IdentifiedCall, config: RunnableConfig = {}): Promise<O | ToolMessage> {
    if (
      record(input) &&
      input.type === 'tool_call' &&
      typeof input.id === 'string' &&
      typeof input.name === 'string' &&
      record(input.args)
    ) {
      return this.execute({ type: 'tool_call', name: input.name, id: input.id, args: input.args }, config);
    }
    return super.invoke(input as I, config);
  }
  protected async _invoke(input: I, config: ToolRuntime): Promise<O> {
    const parsed = await this.parse(input);
    config.signal?.throwIfAborted();
    return this.fn(parsed, config);
  }
  async prepare(call: ToolCall, config: RunnableConfig = {}) {
    if (!call.id || call.name !== this.name) throw new Error('Tool call needs a matching name and id');
    const runtime: ToolRuntime = { ...config, toolCallId: call.id };
    const parsed = await this.parse(call.args);
    const id = call.id;
    return async () => {
      const result = await this.invokeWith(call.args as I, runtime, (c) => this.fn(parsed, c));
      const content = typeof result === 'string' ? result : (JSON.stringify(result) ?? '');
      return new ToolMessage({ name: this.name, content, tool_call_id: id, status: 'success' });
    };
  }
  async execute(call: ToolCall, config: RunnableConfig = {}): Promise<ToolMessage> {
    return (await this.prepare(call, config))();
  }
}
export type AnyTool = StructuredTool<any, any, any>;
export function tool<S extends Schema, O>(
  fn: (input: InferSchema<S>, runtime: ToolRuntime) => Awaitable<O>,
  options: ToolOptions<S>,
): StructuredTool<SchemaInput<S>, O, InferSchema<S>> {
  return new StructuredTool<SchemaInput<S>, O, InferSchema<S>>(
    fn,
    options as ToolOptions<Schema<InferSchema<S>>>,
  );
}
export function createRetrieverTool(
  retriever: Runnable<string, { pageContent: string }[], unknown>,
  options: { name: string; description: string; documentSeparator?: string },
) {
  return tool(
    async ({ query }, c) =>
      (await retriever.invoke(String(query), c))
        .map((d) => d.pageContent)
        .join(options.documentSeparator ?? '\n\n'),
    {
      ...options,
      schema: {
        type: 'object',
        properties: { query: { type: 'string' } },
        required: ['query'],
        additionalProperties: false,
      },
    },
  );
}
