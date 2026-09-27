// Исполняем реальные TS-модули в Node VM, без браузера и сетевых запросов.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { test } = require('node:test');
const { createRequire } = require('node:module');
const root = path.resolve(__dirname, '..');
const webRequire = createRequire(path.join(root, 'web/package.json'));
const ts = webRequire('typescript');
const React = webRequire('react');
const { renderToStaticMarkup } = webRequire('react-dom/server');
const em = '\u2014', en = '\u2013';
const url = `https://example.org/a${em}b?q=c${em}d#e${em}f`;
const uri = `gpt://folder${em}id/model${em}name/latest`;
const plain = value => JSON.parse(JSON.stringify(value));

function freeze(value) {
  if (value && typeof value === 'object') {
    Object.values(value).forEach(freeze);
    Object.freeze(value);
  }
  return value;
}

function runtime({ mock = false, fetch, fixtures = {} } = {}) {
  let now = 1000;
  class Clock extends Date { static now() { return now; } }
  const context = vm.createContext({
    Date: Clock, fetch: fetch ?? (() => { throw new Error('unexpected network call'); }),
    setTimeout: callback => { callback(); return 0; },
  });
  const cache = new Map();
  function load(file) {
    if (cache.has(file)) return cache.get(file).exports;
    const module = { exports: {} };
    cache.set(file, module);
    const source = fs.readFileSync(file, 'utf8')
      .replaceAll('import.meta.env.VITE_MOCK', JSON.stringify(mock ? '1' : '0'));
    const js = ts.transpileModule(source, { compilerOptions: {
      target: ts.ScriptTarget.ES2020, module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX,
    } }).outputText;
    const require = name => {
      if (!name.startsWith('.')) return webRequire(name);
      const target = path.resolve(path.dirname(file), name);
      if (name.endsWith('.json')) {
        return fixtures[path.basename(name)] ?? JSON.parse(fs.readFileSync(target, 'utf8'));
      }
      return load(fs.existsSync(`${target}.ts`) ? `${target}.ts` : `${target}.tsx`);
    };
    vm.runInContext(`(function(require,module,exports){${js}\n})`, context, { filename: file })
      (require, module, module.exports);
    return module.exports;
  }
  return {
    typography: load(path.join(root, 'web/src/typography.ts')),
    api: () => load(path.join(root, 'web/src/api.ts')),
    format: () => load(path.join(root, 'web/src/format.ts')),
    component: name => load(path.join(root, 'web/src/components', `${name}.tsx`)),
    advance: () => { now += 30000; },
  };
}

function jobFixture() {
  return freeze({
    status: 'done', stage: `карточки ${em} готовы`, log: [`шаг ${em} готов`],
    error: `ошибка ${em} ${url}`, progress: 1,
    result: {
      query: `тема ${em} уточнение`, model: uri,
      model_log: [{ step: 'card', model: uri, tokens_in: 42, tokens_out: 17 }],
      parsed: { topic_ru: `тема ${em} часть`, terms_en: [`search${em}term`] },
      stats: {
        seconds: 2.7, classifier: { name: `модель ${em} рабочая`, file: `model${em}.joblib` },
        предупреждения_источников: [`источник ${em} ограничен`],
        источники: { [`source${em}id`]: { название: `имя ${em} пояснение`, причина: `лимит ${em} достигнут` } },
        hypotheses: { title: `LLM ${em} гипотезы`, model: uri, error: `лимит ${em} достигнут` },
      },
      trends: [{
        name_en: `technology ${em} name`, name_ru: `технология ${em} имя`, probability: 0.82,
        card: { description: `описание ${em} [источник ${em} ссылка](${url})`,
          reports_assessment: `LLM ${em} не подтверждено`, card_warnings: { case: `кейс ${em} не найден` } },
        predictors: [{ feature: `feature${em}id`, ru: `признак ${em} подпись`, contribution: 0.2 }],
        documents: [{ title: `Original ${em} title`, snippet: `Original ${em} quote`, url,
          source_name: `Source ${em} name`, summary_ru: `резюме ${em} текст`,
          extra: { id: `doc${em}id`, file: `file${em}.pdf` } }],
        knowledge_base: { id: `kb${em}id`, why: `основание ${em} текст`, sources: [{ title: `Source ${em} title`, url }] },
        hypothesis: { model: uri, why: `гипотеза ${em} обоснование` },
      }],
      also_included: [{ name_ru: `ещё ${em} сигнал`, sources: [{ title: `Original ${em} title`, url }] }],
      excluded: [{ exclusion_reason: `снят ${em} зрелый` }],
      feature_names_ru: { [`feature${em}id`]: `признак ${em} подпись` },
    },
  });
}

const modelFixture = () => freeze({
  query_model: `key${em}id`, threshold: 0.5,
  report_md: `# Модель ${em} паспорт\n[источник ${em} ссылка](${url})\n\`file${em}.json\``,
  classify_rule: `правило ${em} текст`, stage2_rule: `этап ${em} текст`, warnings: [`LLM ${em} оговорка`],
  coefficients: [{ feature: `feature${em}id`, ru: `признак ${em} подпись`, coef: 0.2 }],
  models: { [`key${em}id`]: {
    name: `имя ${em} модель`, role: `рабочая ${em} классификация`, file: `model${em}.joblib`,
    features: `features${em}.jsonl`, report: `report${em}.md`, train_cmd: `train --name model${em}`,
    variant: `variant${em}id`, actual_variant: `variant${em}id`, terms_style: `terms${em}id`,
    checks: { coverage: `данные ${em} ограничены` }, metrics: { score: 0.82 },
  } },
});

test('U+2014 becomes U+2013; ranges, ASCII hyphens, URLs and Markdown code stay exact', () => {
  const { displayText } = runtime().typography;
  const text = `A ${em} B, 12${en}18, top-15; ${url}; [A ${em} B](/a${em}b); \`file${em}.md\`\n\`\`\`\ncode${em}id\n\`\`\``;
  const expected = text.replace(`A ${em} B`, `A ${en} B`).replace(`[A ${em} B]`, `[A ${en} B]`);
  assert.equal(displayText(text), expected);
  assert.equal(displayText(displayText(text)), expected);
  assert.equal(displayText(uri), uri);
  assert.equal(displayText(`https://x/a(${em})/${em}b`), `https://x/a(${em})/${em}b`);
  assert.equal(displayText(`поставка ${em} data/model${em}name/file${em}.jsonl`),
    `поставка ${en} data/model${em}name/file${em}.jsonl`);
});

test('job projection changes display fields without touching original evidence, IDs or model data', () => {
  const original = jobFixture(), before = JSON.stringify(original);
  const output = runtime().typography.displayData(original, 'job');
  assert.equal(output.stage, `карточки ${en} готовы`);
  assert.equal(output.log[0], `шаг ${en} готов`);
  assert.equal(output.result.trends[0].card.description, `описание ${en} [источник ${en} ссылка](${url})`);
  assert.equal(output.result.trends[0].card.card_warnings.case, `кейс ${en} не найден`);
  assert.equal(output.result.trends[0].documents[0].summary_ru, `резюме ${en} текст`);
  assert.equal(output.result.trends[0].documents[0].title, `Original ${em} title`);
  assert.equal(output.result.trends[0].documents[0].snippet, `Original ${em} quote`);
  assert.equal(output.result.trends[0].documents[0].url, url);
  assert.equal(output.result.trends[0].documents[0].extra.file, `file${em}.pdf`);
  assert.equal(output.result.trends[0].knowledge_base.id, `kb${em}id`);
  assert.equal(output.result.trends[0].hypothesis.model, uri);
  assert.deepEqual(plain(output.result.model_log), plain(original.result.model_log));
  assert.deepEqual(plain(output.result.parsed.terms_en), [`search${em}term`]);
  assert.equal(output.result.trends[0].predictors[0].feature, `feature${em}id`);
  assert.equal(output.result.feature_names_ru[`feature${em}id`], `признак ${en} подпись`);
  assert.equal(output.result.stats.seconds, 2.7);
  assert.equal(output.result.excluded[0].exclusion_reason, `снят ${en} зрелый`);
  assert.equal(JSON.stringify(original), before);
});

test('model Markdown and warnings change; routing keys, files, commands and metrics do not', () => {
  const original = modelFixture(), output = runtime().typography.displayData(original, 'model');
  assert.equal(output.report_md, `# Модель ${en} паспорт\n[источник ${en} ссылка](${url})\n\`file${em}.json\``);
  assert.equal(output.warnings[0], `LLM ${en} оговорка`);
  assert.equal(output.query_model, original.query_model);
  const card = output.models[original.query_model], source = original.models[original.query_model];
  for (const key of ['file', 'features', 'report', 'train_cmd', 'variant', 'actual_variant', 'terms_style']) {
    assert.equal(card[key], source[key]);
  }
  assert.deepEqual(plain(card.metrics), plain(source.metrics));
  assert.equal(card.checks.coverage, `данные ${en} ограничены`);
});

test('all HTTP readers use display projection; POST input and job IDs stay exact', async () => {
  const calls = [], jobId = `job${em}id`;
  const body = {
    '/api/query': { job_id: jobId }, [`/api/job/${encodeURIComponent(jobId)}`]: jobFixture(),
    '/api/jobs?limit=8&offset=0': { items: [{ job_id: jobId, query: `тема ${em} текст`, error: `сбой ${em} текст` }] },
    '/api/model': modelFixture(),
    '/api/sources': { sources: [{ key: `source${em}id`, name: `источник ${em} имя`, url }] },
    '/api/health': { страж: { итог: `стенд ${em} ограничен`, тревоги: [`сбой ${em} текст`],
      вердикты: [{ источник: `source${em}id`, текст: `текст ${em} ${url}` }] } },
  };
  const api = runtime({ fetch: async (target, options) => {
    calls.push([target, options]);
    assert.ok(target in body);
    return { ok: target !== '/api/health', status: target === '/api/health' ? 503 : 200,
      json: async () => body[target] };
  } }).api();
  assert.equal(await api.postQuery(`тема ${em} текст`, 15, { hypotheses: false }), jobId);
  assert.equal(JSON.parse(calls[0][1].body).text, `тема ${em} текст`);
  assert.equal((await api.getJob(jobId)).stage, `карточки ${en} готовы`);
  assert.equal((await api.getRecentJobs())[0].job_id, jobId);
  assert.equal((await api.getRecentJobs())[0].query, `тема ${en} текст`);
  assert.equal((await api.getModel()).warnings[0], `LLM ${en} оговорка`);
  assert.equal((await api.getSources()).sources[0].name, `источник ${en} имя`);
  assert.equal((await api.getSources()).sources[0].key, `source${em}id`);
  assert.equal((await api.getWatchdog()).вердикты[0].текст, `текст ${en} ${url}`);
});

test('mock result, progress, archive, model and sources take the same display path', async () => {
  const original = jobFixture().result;
  const env = runtime({ mock: true, fixtures: {
    'result.json': original, 'model.json': modelFixture(),
    'jobs.json': { items: [{ job_id: `mock${em}id`, query: `архив ${em} текст` }] },
    'sources.json': { sources: [{ key: `source${em}id`, name: `источник ${em} имя`, url }] },
  } });
  const api = env.api();
  api.PIPELINE_STAGES[0] = `шаг ${em} текст`;
  const id = await api.postQuery(`тема ${em} текст`);
  assert.equal((await api.getJob(id)).stage, `шаг ${en} текст`);
  env.advance();
  const done = await api.getJob(id);
  assert.equal(done.log[0], `шаг ${en} текст`);
  assert.equal(done.result.query, `тема ${en} текст`);
  assert.equal(done.result.trends[0].documents[0].url, url);
  assert.equal((await api.getJob('missing', `новая ${em} тема`)).result.query, `новая ${en} тема`);
  assert.equal((await api.getRecentJobs())[0].query, `архив ${en} текст`);
  assert.equal((await api.getModel()).warnings[0], `LLM ${en} оговорка`);
  assert.equal((await api.getSources()).sources[0].name, `источник ${en} имя`);
  assert.equal(await api.getWatchdog(), null);
  assert.equal(original.query, `тема ${em} уточнение`);
});

test('every error-producing HTTP helper formats server messages but preserves URL in them', async () => {
  const api = runtime({ fetch: async () => ({ ok: false, status: 400, statusText: 'Bad Request',
    json: async () => ({ detail: `ошибка ${em} ${url}` }) }) }).api();
  for (const request of [() => api.postQuery('x'), () => api.getJob('x'),
    () => api.getRecentJobs(), () => api.getModel(), () => api.getSources()]) {
    await assert.rejects(request, error => error.message === `ошибка ${en} ${url}`);
  }
});

test('structured server errors preserve input, locations, id/file/model URI and non-JSON fallback works', async () => {
  const detail = freeze([{ msg: `ошибка ${em} ${url}`, loc: ['body', `key${em}id`],
    input: `raw${em}value`, id: `item${em}id`, file: `file${em}.pdf`, model: uri,
    errors: [{ detail: `повтор ${em} текст`, url, id: `nested${em}id` }] }]);
  const formatted = JSON.parse(runtime().typography.displayError(detail));
  assert.equal(formatted[0].msg, `ошибка ${en} ${url}`);
  for (const key of ['loc', 'input', 'id', 'file', 'model']) assert.deepEqual(formatted[0][key], detail[0][key]);
  assert.equal(formatted[0].errors[0].detail, `повтор ${en} текст`);
  assert.equal(formatted[0].errors[0].id, `nested${em}id`);
  const api = runtime({ fetch: async () => ({ ok: false, status: 503,
    statusText: `сбой ${em} текст`, json: async () => { throw new Error('not JSON'); } }) }).api();
  await assert.rejects(() => api.getModel(), error => error.message === `503 сбой ${en} текст`);
  assert.equal(await api.getWatchdog(), null);
});

test('static TS/TSX text contains no literal U+2014, and missing-value formatters use U+2013', () => {
  function check(dir) {
    for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
      const file = path.join(dir, entry.name);
      if (entry.isDirectory()) check(file);
      else if (/\.tsx?$/.test(file)) assert.ok(!fs.readFileSync(file, 'utf8').includes(em), file);
    }
  }
  check(path.join(root, 'web/src'));
  const format = runtime().format();
  assert.equal(format.percent(null), en);
  assert.equal(format.ruNumber(undefined), en);
  assert.equal(format.ruDate(undefined), en);
});

test('document names, types and original snippets get display-only typography; href and raw documents stay exact', () => {
  const env = runtime();
  const document = freeze({ title: `Original ${em} title`, url, snippet: `Original ${em} quote`,
    source_type: `статья ${em} исследование`, source_name: `Source ${em} name`, language: 'ru' });
  const before = JSON.stringify(document);
  const { DocumentsTable } = env.component('DocumentsTable');
  const html = renderToStaticMarkup(React.createElement(DocumentsTable, { documents: [document] }));
  for (const text of [`Original ${en} title`, `Original ${en} quote`, `статья ${en} исследование`, `Source ${en} name`]) {
    assert.ok(html.includes(text), text);
  }
  assert.ok(html.includes(`href="${url}"`));
  assert.equal(JSON.stringify(document), before);
  const { AlsoIncludedSection } = env.component('AlsoIncluded');
  const also = renderToStaticMarkup(React.createElement(AlsoIncludedSection, {
    items: [{ name_en: 'technology', name_ru: 'технология', sources: [document] }], topCount: 15,
  }));
  assert.ok(also.includes(`Original ${en} title`));
  assert.ok(also.includes(`href="${url}"`));
  const { KnowledgeBlock } = env.component('Origin');
  const knowledge = renderToStaticMarkup(React.createElement(KnowledgeBlock, {
    kb: { sources: [document] }, featuresSource: `поставка ${em} data/model${em}.jsonl`,
  }));
  assert.ok(knowledge.includes(`Original ${en} title`));
  assert.ok(knowledge.includes(`поставка ${en} data/model${em}.jsonl`));
  assert.ok(knowledge.includes(`href="${url}"`));
});

test('summary refusals, classifier, methodology and usage labels render en dashes without changing technical logs or counters', () => {
  const env = runtime();
  const stats = freeze({ предупреждения_источников: [`отказ ${em} подробности`, `исчерпан бюджет обращений ${em} кэш`],
    classifier: { name: `классификатор ${em} имя`, file: `model${em}.joblib`, threshold: 0.5 },
    timings: { [`шаг ${em} подробности`]: 2.7 } });
  const { SourceNotice } = env.component('SourceNotice');
  const notices = renderToStaticMarkup(React.createElement(SourceNotice, { stats }));
  assert.ok(notices.includes(`отказ ${en} подробности`));
  assert.ok(notices.includes(`исчерпан бюджет обращений ${en} кэш`));
  const { ModelBar } = env.component('ModelBar');
  const log = freeze([{ step: `карточка ${em} пояснение`, model: uri, tokens_in: 42, tokens_out: 17, latency_ms: 2700 }]);
  const bar = renderToStaticMarkup(React.createElement(ModelBar, { classifier: stats.classifier, log, model: uri }));
  assert.ok(bar.includes(`классификатор ${en} имя`));
  assert.ok(bar.includes('42 → 17'));
  assert.ok(bar.includes(`model${em}.joblib`));
  assert.ok(bar.includes(uri));
  const result = freeze({ stats, model_log: log, excluded: [{ exclusion_reason: `отсев ${em} причина` }] });
  const before = JSON.stringify(result);
  const { ScoreMethod } = env.component('ScoreMethod');
  const method = renderToStaticMarkup(React.createElement(ScoreMethod, { result }));
  for (const text of [`классификатор ${en} имя`, `карточка ${en} пояснение`, `шаг ${en} подробности`, `отсев ${en} причина`]) {
    assert.ok(method.includes(text), text);
  }
  assert.ok(method.includes(uri));
  assert.equal(JSON.stringify(result), before);
});
