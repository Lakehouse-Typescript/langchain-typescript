import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdtemp, readFile, writeFile, copyFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';

const root = await mkdtemp(join(tmpdir(), 'lc-package-'));
const run = (cli, args, cwd = root) =>
  execFileSync(cli, args, { cwd, encoding: 'utf8', stdio: ['ignore', 'pipe', 'inherit'] });
try {
  const manifest = JSON.parse(await readFile('package.json', 'utf8'));
  const [packed] = JSON.parse(
    run('npm', ['pack', '--json', '--silent', '--pack-destination', root], process.cwd()),
  );
  for (const file of packed.files) {
    assert.match(
      file.path,
      /^(dist\/.+\.([dm]\.)?js|dist\/.+\.d\.ts|examples\/.+\.mjs|README\.md|FEATURES\.md|GUIDE\.md|LICENSE|package\.json)$/,
    );
  }
  await writeFile(join(root, 'package.json'), JSON.stringify({ type: 'module', private: true }));
  run('npm', [
    'install',
    '--no-audit',
    '--no-fund',
    '--ignore-scripts',
    join(root, packed.filename),
    '@types/node@>=22',
  ]);
  const installed = join(root, 'node_modules', manifest.name);
  for (const path of ['README.md', 'FEATURES.md', 'GUIDE.md', 'LICENSE'])
    assert.ok((await readFile(join(installed, path))).length);
  for (const [example, output] of [
    ['search', '[storage]'],
    ['tools', '24 units in stock.'],
  ]) {
    const result = run(process.execPath, [join(installed, 'examples', example + '.mjs')]);
    assert.ok(result.includes(output), result);
  }
  const imports = Object.keys(manifest.exports)
    .filter((key) => key !== './package.json')
    .map((key) => manifest.name + key.slice(1));
  await writeFile(join(root, 'smoke.mjs'), imports.map((name) => `await import('${name}');`).join('\n'));
  run(process.execPath, ['smoke.mjs']);
  await copyFile('test/types.ts', join(root, 'types.ts'));
  const readme = await readFile(join(installed, 'README.md'), 'utf8');
  const snippets = Array.from(readme.matchAll(/^```ts\n([\s\S]*?)^```/gm));
  assert.ok(snippets.length > 0);
  for (const [index, match] of snippets.entries()) {
    await writeFile(join(root, 'example-' + index + '.ts'), match[1]);
  }
  await writeFile(
    join(root, 'tsconfig.json'),
    JSON.stringify({
      compilerOptions: {
        module: 'NodeNext',
        target: 'ES2023',
        types: ['node'],
        strict: true,
        noEmit: true,
        skipLibCheck: false,
      },
    }),
  );
  const tsc = resolve('node_modules/.bin/tsc');
  run(tsc, ['-p', 'tsconfig.json']);
  console.log(
    `Installed ${packed.filename} (${packed.size} bytes), verified ${imports.length} imports, consumer types, ${snippets.length} README snippets and offline examples`,
  );
} catch (error) {
  if (error.stdout) console.error(error.stdout);
  throw error;
} finally {
  await rm(root, { force: true, recursive: true });
}
