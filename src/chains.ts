import { BaseChatModel } from './chat_models.js';
import { Document } from './documents.js';
import { BaseMessage } from './messages.js';
import { StringOutputParser, type BaseOutputParser } from './output_parsers.js';
import { PromptTemplate, type ChatPromptTemplate, type PromptValue } from './prompts.js';
import { BaseRetriever } from './retrievers.js';
import { Runnable, RunnableLambda, type Dict, type RunnableConfig } from './runnables.js';

export type RetrievalInput = Dict & { input: string; chat_history?: BaseMessage[] | string };
type Prompt = PromptTemplate | ChatPromptTemplate;
type FormatOptions = {
  prompt: Prompt;
  llm: BaseChatModel;
  documentPrompt?: PromptTemplate;
  documentSeparator?: string;
};
export function createStuffDocumentsChain<T>(
  options: FormatOptions & { outputParser: BaseOutputParser<T> },
): Promise<Runnable<Dict, T>>;
export function createStuffDocumentsChain(options: FormatOptions): Promise<Runnable<Dict, string>>;
export async function createStuffDocumentsChain({
  llm,
  prompt,
  outputParser,
  documentPrompt = PromptTemplate.fromTemplate('{page_content}'),
  documentSeparator = '\n\n',
}: FormatOptions & { outputParser?: BaseOutputParser<unknown> }): Promise<Runnable<Dict, unknown>> {
  if (!prompt.inputVariables.includes('context')) throw new Error('The prompt needs a {context} variable');
  const format = RunnableLambda.from(async (input: Dict) => {
    if (!Array.isArray(input.context)) throw new Error('Expected a list of documents in context');
    const docs = await Promise.all(
      input.context.map((doc: Document) =>
        documentPrompt.format({ ...doc.metadata, page_content: doc.pageContent }),
      ),
    );
    return { ...input, context: docs.join(documentSeparator) };
  });
  const template: Runnable<Dict, PromptValue> = prompt;
  const parser: BaseOutputParser<unknown> = outputParser ?? new StringOutputParser();
  return format.pipe(template).pipe(llm).pipe(parser);
}

export async function createHistoryAwareRetriever({
  llm,
  retriever,
  rephrasePrompt,
}: {
  llm: BaseChatModel;
  retriever: Runnable<string, Document[], unknown>;
  rephrasePrompt: Prompt;
}) {
  if (!rephrasePrompt.inputVariables.includes('input'))
    throw new Error('The prompt needs an {input} variable');
  const template: Runnable<Dict, PromptValue> = rephrasePrompt;
  const query = template.pipe(llm).pipe(new StringOutputParser());
  return RunnableLambda.from(async (input: RetrievalInput, config) => {
    const text = input.chat_history?.length ? await query.invoke(input, config) : input.input;
    return retriever.invoke(text, config);
  });
}
type RetrievalResult<T> = RetrievalInput & { context: Document[]; answer: T };
export type RetrievalOptions<T> = {
  retriever: BaseRetriever | Runnable<RetrievalInput, Document[], unknown>;
  combineDocsChain: Runnable<Dict, T>;
};
class RetrievalChain<T> extends Runnable<RetrievalInput, RetrievalResult<T>, Partial<RetrievalResult<T>>> {
  constructor(private readonly steps: RetrievalOptions<T>) {
    super();
  }
  private async prepare(input: RetrievalInput, config: RunnableConfig) {
    if (typeof input.input !== 'string') throw new TypeError('Expected a string in input');
    const { retriever } = this.steps;
    const context =
      retriever instanceof BaseRetriever
        ? await retriever.invoke(input.input, config)
        : await retriever.invoke(input, config);
    return { ...input, chat_history: input.chat_history ?? [], context };
  }
  protected async _invoke(input: RetrievalInput, config: RunnableConfig) {
    const data = await this.prepare(input, config);
    return { ...data, answer: await this.steps.combineDocsChain.invoke(data, config) };
  }
  protected override async *_stream(input: RetrievalInput, config: RunnableConfig) {
    const data = await this.prepare(input, config);
    yield data;
    for await (const answer of this.steps.combineDocsChain.stream(data, config)) yield { answer };
  }
}
export async function createRetrievalChain<T>(options: RetrievalOptions<T>) {
  return new RetrievalChain(options);
}
