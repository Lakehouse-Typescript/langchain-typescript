import { ChatOllama, ChatPromptTemplate, StringOutputParser } from 'langchain-typescript';

const model = new ChatOllama({
  baseUrl: process.env.OLLAMA_HOST,
  model: process.env.CHAT_MODEL ?? 'qwen2.5:0.5b',
  temperature: 0,
  numPredict: 64,
});
const prompt = ChatPromptTemplate.fromMessages([['human', '{question}']]);
const chain = prompt.pipe(model).pipe(new StringOutputParser());
const question = process.argv.slice(2).join(' ') || 'What is the capital of France?';
for await (const chunk of chain.stream({ question }, { timeout: 120000 })) {
  process.stdout.write(chunk);
}
process.stdout.write('\n');
