import { cancellable, integer, record, type Dict } from './runtime.js';

export interface Connection {
  baseURL?: string;
  baseUrl?: string;
  apiKey?: string;
  headers?: HeadersInit;
  fetch?: typeof fetch;
  timeout?: number;
}
export class ModelHTTPError extends Error {
  override name = 'ModelHTTPError';
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
  }
}
export function providerError(payload: unknown, status: number) {
  const error = record(payload) ? payload.error : payload;
  const detail = record(error) ? error.message : error;
  return new ModelHTTPError(
    typeof detail === 'string' && detail ? detail : `Model request failed (HTTP ${status})`,
    status,
  );
}

export class Transport {
  private readonly url: string;
  private readonly headers: Headers;
  private readonly send: typeof fetch;
  private readonly timeout?: number;
  constructor(provider: 'openai' | 'ollama', options: Connection) {
    const custom = options.baseURL ?? options.baseUrl;
    this.url = (
      custom ?? (provider === 'openai' ? 'https://api.openai.com/v1' : 'http://127.0.0.1:11434')
    ).replace(/\/+$/, '');
    const key =
      options.apiKey ?? (provider === 'openai' && !custom ? process.env.OPENAI_API_KEY : undefined);
    this.headers = new Headers(options.headers);
    this.headers.set('content-type', 'application/json');
    if (key) this.headers.set('authorization', `Bearer ${key}`);
    this.timeout = options.timeout === undefined ? undefined : integer(options.timeout, 'timeout');
    this.send = options.fetch ?? globalThis.fetch;
  }
  async post(path: string, body: Dict, signal?: AbortSignal) {
    if (this.timeout) {
      const deadline = AbortSignal.timeout(this.timeout);
      signal = signal ? AbortSignal.any([signal, deadline]) : deadline;
    }
    signal?.throwIfAborted();
    const response = await cancellable(
      this.send(this.url + path, {
        method: 'POST',
        headers: new Headers(this.headers),
        body: JSON.stringify(body),
        signal,
        redirect: 'error',
      }),
      signal,
    );
    if (!response.ok) {
      const raw = await cancellable(response.text(), signal);
      let payload: unknown = raw;
      try {
        payload = JSON.parse(raw);
      } catch {
        /* plain text response */
      }
      throw providerError(payload, response.status);
    }
    return { response, signal };
  }
  async json(path: string, body: Dict, signal?: AbortSignal): Promise<Dict> {
    const result = await this.post(path, body, signal);
    return parseRecord(await cancellable(result.response.text(), result.signal));
  }
}

function parseRecord(value: string): Dict {
  let data: unknown;
  try {
    data = JSON.parse(value);
  } catch (cause) {
    throw new Error('Invalid JSON from model', { cause });
  }
  if (!record(data)) throw new Error('Expected a JSON object from model');
  if (data.error) throw providerError(data, 502);
  return data;
}

const MAX_RECORD = 16 * 1024 * 1024;

function checkSize(length: number) {
  if (length > MAX_RECORD) throw new RangeError('Model record exceeds 16 MiB');
}

// Decode UTF-8 once and preserve a trailing CR across transport boundaries.
async function* lines(response: Response, signal?: AbortSignal): AsyncGenerator<string> {
  if (!response.body) throw new Error('Missing response body');
  const reader = response.body.getReader(),
    decoder = new TextDecoder('utf-8', { fatal: true });
  const cancel = () => {
    void reader.cancel(signal?.reason).catch(() => {});
  };
  signal?.addEventListener('abort', cancel, { once: true });
  let tail = '',
    cr = false;
  try {
    for (;;) {
      signal?.throwIfAborted();
      const { done, value } = await reader.read();
      signal?.throwIfAborted();
      let part = decoder.decode(value, { stream: !done });
      if (cr && part) {
        if (part.startsWith('\n')) part = part.slice(1);
        cr = false;
      }
      if (part.length) {
        cr = part.endsWith('\r');
        const pieces = part.split(/\r\n|\r|\n/);
        pieces[0] = tail + pieces[0];
        tail = pieces.pop()!;
        for (const line of pieces) {
          signal?.throwIfAborted();
          checkSize(line.length);
          yield line;
        }
        checkSize(tail.length);
      }
      if (done) {
        if (tail) yield tail;
        return;
      }
    }
  } finally {
    signal?.removeEventListener('abort', cancel);
    cancel();
    reader.releaseLock();
  }
}
export async function* records(
  response: Response,
  sse: boolean,
  signal?: AbortSignal,
): AsyncGenerator<Dict> {
  let data: string[] = [];
  let size = 0;
  for await (const line of lines(response, signal)) {
    if (!sse) {
      if (!line.trim()) continue;
      const item = parseRecord(line);
      yield item;
      if (item.done === true) return;
    } else if (line === 'data' || line.startsWith('data:')) {
      const part = line.slice(line[5] === ' ' ? 6 : 5);
      size += part.length + (data.length ? 1 : 0);
      checkSize(size);
      data.push(part);
    } else if (!line && data.length) {
      size = 0;
      const raw = data.join('\n');
      data = [];
      if (raw.trim() === '[DONE]') return;
      yield parseRecord(raw);
    }
  }
  if (sse && data.join('\n').trim() === '[DONE]') return;
  throw new Error(`Stream ended before ${sse ? '[DONE]' : 'the final record'}`);
}
