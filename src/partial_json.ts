// Complete only the open containers and the current string value. Keys
// and incomplete literals stay out of the preview until they have a value.
export function parsePartialJson(value: string): unknown {
  const source = value
    .trimStart()
    .replace(/^```(?:json)?\s*/i, '')
    .replace(/\s*```\s*$/, '');
  const closers: string[] = [];
  let safe = 0,
    prev = '',
    string = false,
    key = false,
    escape = false,
    escapeAt = -1,
    unicode = 0;
  for (let i = 0; i < source.length; i++) {
    const char = source[i]!;
    if (string) {
      if (unicode) {
        unicode--;
        continue;
      }
      if (escape) {
        escape = false;
        if (char === 'u') unicode = 4;
        continue;
      }
      if (char === '\\') {
        escape = true;
        escapeAt = i;
        continue;
      }
      if (char === '"') {
        string = false;
        if (!key) safe = i + 1;
        prev = char;
      }
      continue;
    }
    if (/\s/.test(char)) continue;
    if (char === '"') {
      string = true;
      key = closers.at(-1) === '}' && (prev === '{' || prev === ',');
    } else if (char === '{' || char === '[') {
      closers.push(char === '{' ? '}' : ']');
      safe = i + 1;
    } else if (char === '}' || char === ']') {
      if (closers.pop() !== char) return undefined;
      safe = i + 1;
    } else if (char !== ',' && char !== ':') {
      const token = /^(?:true|false|null|-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][-+]?\d+)?)/.exec(
        source.slice(i),
      );
      if (!token) break;
      i += token[0].length - 1;
      safe = i + 1;
    }
    prev = char;
  }
  const prefix =
    string && !key
      ? source.slice(0, escape || unicode ? escapeAt : source.length) + '"'
      : source.slice(0, safe);
  if (!prefix) return undefined;
  try {
    return JSON.parse(prefix + closers.reverse().join(''));
  } catch {
    return undefined;
  }
}
