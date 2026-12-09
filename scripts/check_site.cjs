const assert = require('node:assert/strict');
const { createHash } = require('node:crypto');
const { readFileSync, readdirSync } = require('node:fs');
const vm = require('node:vm');

const release = JSON.parse(readFileSync('dist/release.json', 'utf8'));
const html = readFileSync('dist/index.html', 'utf8');
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
new vm.Script(script, { filename: 'dist/index.html' });
const parser = vm.runInNewContext(script.slice(0, script.indexOf('    const def = defaultRangeLastMonths(120);'))
  + '\n({buildSeriesByCodeFromCsvText, buildSeriesByCodeFromCsvResponse, parseCsv, buildHierarchyModel})', {
  TextDecoder,
  document: { getElementById: () => ({ content: './' }) },
});

async function check() {
  const assets = Object.keys(release.assets);
  const files = readdirSync('dist', { recursive: true, withFileTypes: true })
    .filter(entry => entry.isFile()).map(entry => `${entry.parentPath}/${entry.name}`.slice(5));
  assert.deepEqual(files.sort(), ['index.html', 'methodology.html', '_headers', 'release.json',
    'core_non_housing.json', ...assets].sort());
  assert.equal(assets.length, 3);
  assert.ok(html.includes(`content="./data/${release.dataDigest}/"`));
  const dataDir = process.argv[2] || '.';
  for (const asset of assets) {
    const name = asset.split('/').at(-1);
    const raw = readFileSync(`${dataDir}/${name}`);
    const compact = readFileSync(`dist/${asset}`);
    assert.ok(compact.length > 0 && compact.length <= 25 * 1024 ** 2, name);
    assert.equal(createHash('sha256').update(compact).digest('hex'), release.assets[asset]);
    if (name.endsWith('_hierarchy.csv')) {
      assert.deepEqual(compact, raw);
      assert.equal(parser.buildHierarchyModel(parser.parseCsv(compact.toString())).rootLine, 1);
    } else {
      const expected = parser.buildSeriesByCodeFromCsvText(raw.toString());
      const actual = await parser.buildSeriesByCodeFromCsvResponse(new Response(compact));
      assert.deepEqual(actual, expected, name);
    }
  }
  console.log(`Public asset allowlist and original data equivalence passed through ${release.latestMonth}`);
}

check().catch(error => { console.error(error); process.exitCode = 1; });
