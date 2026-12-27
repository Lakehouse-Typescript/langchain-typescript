import AjvModule from 'ajv';
import Ajv2020Module from 'ajv/dist/2020.js';
import * as z from 'zod';
import type { Dict } from './runtime.js';

export type Schema<T = unknown> = z.ZodType<T> | Dict;
export type SchemaInput<S> = S extends z.ZodType ? z.input<S> : Dict;
export type InferSchema<S> = S extends z.ZodType ? z.output<S> : Dict;
export function jsonSchema(schema: Schema): Dict {
  if (!isZod(schema)) return schema;
  const { $schema: _, ...json } = z.toJSONSchema(schema, { io: 'input', target: 'draft-7' });
  return json;
}
function isZod<T>(schema: Schema<T>): schema is z.ZodType<T> {
  return '_zod' in schema && typeof schema.parseAsync === 'function';
}

export function validator<T>(schema: Schema<T>): (input: unknown) => Promise<T> {
  if (isZod(schema)) return (input) => schema.parseAsync(input);
  const options = { ownProperties: true, strict: false, allErrors: true, validateFormats: false };
  const ajv = String(schema.$schema).includes('2020-12')
    ? new Ajv2020Module.default(options)
    : new AjvModule.default(options);
  if (schema.$async) throw new TypeError('Use a synchronous JSON Schema or an async Zod refinement');
  const check = ajv.compile<T>(schema);
  return async (input) => {
    if (!check(input)) throw new TypeError(ajv.errorsText(check.errors, { dataVar: 'value' }));
    return input;
  };
}
