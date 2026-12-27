import { readFile, readdir } from 'node:fs/promises';
import { extname, join } from 'node:path';
import { record, type Dict } from './runtime.js';

export interface DocumentInput<M extends Dict = Dict> {
  pageContent: string;
  metadata?: M;
  id?: string;
}
export class Document<M extends Dict = Dict> {
  pageContent: string;
  metadata: M;
  id?: string;
  constructor({ pageContent, metadata, id }: DocumentInput<M>) {
    if (typeof pageContent !== 'string') throw new TypeError('Document pageContent must be a string');
    if (metadata !== undefined && !record(metadata))
      throw new TypeError('Document metadata must be an object');
    if (id !== undefined && typeof id !== 'string') throw new TypeError('Document id must be a string');
    this.pageContent = pageContent;
    this.metadata = metadata ?? ({} as M);
    this.id = id;
  }
}
export function copyDocument(doc: Document) {
  return new Document(structuredClone(doc));
}

export abstract class BaseDocumentLoader {
  abstract load(): Promise<Document[]>;
  async loadAndSplit(splitter: { splitDocuments(docs: Document[]): Promise<Document[]> }) {
    return splitter.splitDocuments(await this.load());
  }
}
export class TextLoader extends BaseDocumentLoader {
  constructor(readonly path: string | Blob) {
    super();
  }
  async load() {
    const text = typeof this.path === 'string' ? await readFile(this.path, 'utf8') : await this.path.text();
    return [
      new Document({
        pageContent: text.replace(/^\uFEFF/, ''),
        metadata: { source: typeof this.path === 'string' ? this.path : 'blob' },
      }),
    ];
  }
}
export class JSONLoader extends BaseDocumentLoader {
  private readonly pointers: Set<string>;
  constructor(
    readonly path: string | Blob,
    pointers: string | string[] = [],
  ) {
    super();
    this.pointers = new Set(typeof pointers === 'string' ? [pointers] : pointers);
    if ([...this.pointers].some((p) => p !== '' && !p.startsWith('/')))
      throw new Error('JSON pointers start with /');
  }
  async load(): Promise<Document[]> {
    const [doc] = await new TextLoader(this.path).load();
    const documents: Document[] = [];
    const walk = (value: unknown, path: string, selected: boolean) => {
      selected ||= this.pointers.has(path);
      if (typeof value === 'string' && selected)
        documents.push(new Document({ pageContent: value, metadata: { ...doc!.metadata, pointer: path } }));
      if (record(value) || Array.isArray(value))
        for (const [key, child] of Object.entries(value)) {
          walk(child, path + '/' + key.replaceAll('~', '~0').replaceAll('/', '~1'), selected);
        }
    };
    walk(JSON.parse(doc!.pageContent), '', !this.pointers.size);
    return documents;
  }
}
export class DirectoryLoader extends BaseDocumentLoader {
  constructor(
    readonly directory: string,
    readonly loaders: Record<string, (path: string) => BaseDocumentLoader> = {
      '.txt': (p) => new TextLoader(p),
      '.md': (p) => new TextLoader(p),
      '.json': (p) => new JSONLoader(p),
    },
    readonly recursive = true,
  ) {
    super();
  }
  async load(): Promise<Document[]> {
    const out: Document[] = [];
    const walk = async (dir: string) => {
      const entries = await readdir(dir, { withFileTypes: true });
      entries.sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
      for (const entry of entries) {
        const path = join(dir, entry.name);
        if (entry.isDirectory() && this.recursive) await walk(path);
        if (entry.isFile()) {
          const loader = this.loaders[extname(entry.name).toLowerCase()];
          if (loader) out.push(...(await loader(path).load()));
        }
      }
    };
    await walk(this.directory);
    return out;
  }
}
