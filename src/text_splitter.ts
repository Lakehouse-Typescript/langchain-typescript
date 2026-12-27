import { Document } from './documents.js';
import { integer, record, type Dict } from './runtime.js';

export interface SplitterOptions {
  chunkSize?: number;
  chunkOverlap?: number;
  keepSeparator?: boolean;
  lengthFunction?: (text: string) => number;
}
interface Piece {
  text: string;
  start: number;
  end: number;
}
function trim(piece: Piece): Piece[] {
  const text = piece.text.trim();
  if (!text) return [];
  return [
    {
      text,
      start: piece.start + piece.text.length - piece.text.trimStart().length,
      end: piece.end - piece.text.length + piece.text.trimEnd().length,
    },
  ];
}
function separate(source: Piece, sep: string, keep: boolean): Piece[] {
  const { text, start } = source;
  const out: Piece[] = [];
  if (!sep) {
    let index = start;
    for (const char of text) {
      out.push({ text: char, start: index, end: index + char.length });
      index += char.length;
    }
    return out;
  }
  let from = 0;
  for (let at = text.indexOf(sep); at >= 0; at = text.indexOf(sep, at + (keep ? 1 : sep.length))) {
    if (at > from) out.push({ text: text.slice(from, at), start: start + from, end: start + at });
    from = keep ? at : at + sep.length;
  }
  if (from < text.length) out.push({ text: text.slice(from), start: start + from, end: source.end });
  return out;
}

function lineNumbers(text: string) {
  const starts = [0];
  for (let at = text.indexOf('\n'); at >= 0; at = text.indexOf('\n', at + 1)) starts.push(at + 1);
  return (pos: number) => {
    let lo = 0,
      hi = starts.length;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (starts[mid]! <= pos) lo = mid + 1;
      else hi = mid;
    }
    return lo;
  };
}
export abstract class TextSplitter {
  readonly chunkSize: number;
  readonly chunkOverlap: number;
  readonly keepSeparator: boolean;
  protected readonly size: (text: string) => number;
  constructor(options: SplitterOptions = {}) {
    this.chunkSize = integer(options.chunkSize ?? 1000, 'chunkSize');
    this.chunkOverlap = integer(
      options.chunkOverlap ?? Math.min(200, Math.floor(this.chunkSize / 5)),
      'chunkOverlap',
      0,
    );
    if (this.chunkOverlap >= this.chunkSize)
      throw new RangeError('chunkOverlap must be smaller than chunkSize');
    this.keepSeparator = options.keepSeparator ?? false;
    this.size = options.lengthFunction ?? ((text) => text.length);
  }
  protected abstract split(source: Piece): Piece[];
  protected merge(parts: Piece[], separator: string): Piece[] {
    const chunks: Piece[] = [];
    const lengths = parts.map((part) => integer(this.size(part.text), 'lengthFunction result', 0));
    const sep = this.size(separator);
    let head = 0,
      total = 0;
    const flush = (end: number) => {
      if (end > head)
        chunks.push(
          ...trim({
            text: parts
              .slice(head, end)
              .map((p) => p.text)
              .join(separator),
            start: parts[head]!.start,
            end: parts[end - 1]!.end,
          }),
        );
    };
    for (let i = 0; i < parts.length; i++) {
      const n = lengths[i]!;
      if (head < i && total + n + (i - head) * sep > this.chunkSize) {
        flush(i);
        while (head < i && (total > this.chunkOverlap || total + n + (i - head) * sep > this.chunkSize))
          total -= lengths[head++]!;
      }
      total += n;
    }
    flush(parts.length);
    return chunks;
  }
  async splitText(text: string) {
    return this.split({ text, start: 0, end: text.length }).map((p) => p.text);
  }
  async createDocuments(texts: string[], metadatas: Dict[] = []): Promise<Document[]> {
    if (metadatas.length && metadatas.length !== texts.length)
      throw new Error('Supply one metadata object per text');
    return texts.flatMap((text, i) => {
      const line = lineNumbers(text);
      const metadata = metadatas[i] ?? {};
      const loc = record(metadata.loc) ? metadata.loc : {};
      const base = record(loc.lines) && typeof loc.lines.from === 'number' ? loc.lines.from - 1 : 0;
      return this.split({ text, start: 0, end: text.length }).map(
        (p) =>
          new Document({
            pageContent: p.text,
            metadata: {
              ...metadata,
              loc: { ...loc, lines: { from: base + line(p.start), to: base + line(p.end - 1) } },
            },
          }),
      );
    });
  }
  async splitDocuments(docs: Document[]) {
    return this.createDocuments(
      docs.map((d) => d.pageContent),
      docs.map((d) => d.metadata),
    );
  }
}
export class CharacterTextSplitter extends TextSplitter {
  readonly separator: string;
  constructor(options: SplitterOptions & { separator?: string } = {}) {
    super(options);
    this.separator = options.separator ?? '\n\n';
  }
  protected split(source: Piece) {
    return this.merge(
      separate(source, this.separator, this.keepSeparator),
      this.keepSeparator ? '' : this.separator,
    );
  }
}
export class RecursiveCharacterTextSplitter extends TextSplitter {
  readonly separators: readonly string[];
  constructor(options: SplitterOptions & { separators?: readonly string[] } = {}) {
    super({ keepSeparator: true, ...options });
    this.separators = options.separators ?? ['\n\n', '\n', ' ', ''];
    if (!this.separators.length) throw new RangeError('Specify at least one separator');
  }
  protected split(source: Piece, seps = this.separators): Piece[] {
    const index = seps.findIndex((sep) => source.text.includes(sep));
    if (index < 0) return trim(source);
    const sep = seps[index]!,
      remaining = seps.slice(index + 1);
    const chunks: Piece[] = [],
      pending: Piece[] = [];
    const flush = () => {
      for (const piece of this.merge(pending, this.keepSeparator ? '' : sep)) chunks.push(piece);
      pending.length = 0;
    };
    for (const part of separate(source, sep, this.keepSeparator)) {
      if (this.size(part.text) < this.chunkSize) pending.push(part);
      else {
        flush();
        if (remaining.length) for (const piece of this.split(part, remaining)) chunks.push(piece);
        else chunks.push(...trim(part));
      }
    }
    flush();
    return chunks;
  }
}
export class MarkdownTextSplitter extends RecursiveCharacterTextSplitter {
  constructor(options: SplitterOptions = {}) {
    super({ ...options, separators: ['\n# ', '\n## ', '\n### ', '\n```', '\n---', '\n\n', '\n', ' ', ''] });
  }
}
