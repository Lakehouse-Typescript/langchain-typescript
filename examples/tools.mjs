import { ChatModel, MemorySaver, createAgent, tool } from 'langchain-typescript';
import { z } from 'zod';

const inventory = new Map([
  ['filters', 24],
  ['grinders', 3],
]);
const lookup = tool(({ sku }) => inventory.get(sku) ?? 0, {
  name: 'stock',
  description: 'Look up stock for a product.',
  schema: z.object({ sku: z.string().min(1) }),
});

// This local function follows a simple two-step protocol for a repeatable example.
const model = new ChatModel((messages) => {
  const last = messages.at(-1);
  if (last.type === 'tool') return `${last.text} units in stock.`;
  return { content: '', tool_calls: [{ name: 'stock', args: { sku: last.text } }] };
});
const workflow = createAgent({ model, tools: [lookup], checkpointer: new MemorySaver() });
const result = await workflow.invoke(
  { messages: [{ role: 'user', content: 'filters' }] },
  { configurable: { thread_id: 'warehouse' } },
);
console.log(result.messages.at(-1).text);
