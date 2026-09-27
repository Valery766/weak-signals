import type { ReactNode } from 'react';
import { ruNumber, seconds, TRUST_HINTS, TRUST_LABELS } from '../format';
import { displayText } from '../typography';
import type { ModelLogEntry, QueryResult, Trend } from '../types';
import { groupByReason } from './ExcludedTable';

/** Шкала стадии: та же, что в src/ws/stage2.py (STAGE_RU). */
const STAGES: Array<[number, string, string]> = [
  [1, 'концепция/исследование', 'публикации и препринты есть, продукта и пилотов нет'],
  [2, 'прототип/PoC', 'появился код, демонстрации, ранние реализации'],
  [3, 'пилот', 'проверка у заказчиков, внедрения ограниченного масштаба'],
  [4, 'раннее внедрение', 'запуски и раунды: две новости о запуске либо компания и новость'],
];

/** Шкала тренда: та же, что в src/ws/stage2.py (TREND_RU). */
const TRENDS: Array<[number, string, string]> = [
  [1, 'стабильный', 'упоминания держатся на уровне прошлых лет'],
  [2, 'растёт', 'последние два года выше предыдущих'],
  [3, 'растёт быстро', 'рост не меньше чем в полтора раза по двум и более источникам'],
];

/**
 * Блок «Как считалась оценка» – методическая часть отчёта.
 *
 * Документ для жюри обязан объяснять свои числа на своих же данных, поэтому
 * шкалы идут рядом с фактическим распределением сигналов этого запроса, а
 * правила отсева – рядом со счётчиком «сколько кандидатов ушло по этой причине».
 * Пункты нумеруются по факту: если шага в данных нет (например, тайминги не
 * пришли), номера не рвутся.
 */
export function ScoreMethod({ result }: { result: QueryResult }) {
  const trends = result.trends ?? [];
  const excluded = result.excluded ?? [];
  const classifier = result.stats?.classifier;
  const timings = result.stats?.timings ?? {};
  const reasons = groupByReason(excluded);
  const models = modelsUsed(result.model_log);

  const blocks: Array<{ title: string; body: ReactNode }> = [];

  blocks.push({
    title: 'Балл сигнала',
    body: (
      <>
        <p>
          Балл повторяет методику организаторов: <b>стадия (1–4) + тренд (1–3)</b>, то есть от 2 до 7.
          Обе составляющие считаются правилами по найденным документам и годовым рядам упоминаний,
          а не моделью, – поэтому балл в отчёте можно перепроверить вручную по таблице источников.
        </p>
        <div className="table-wrap">
          <table className="grid">
            <thead>
              <tr>
                <th className="num">Стадия</th>
                <th>Что означает</th>
                <th>Чем подтверждается</th>
                <th className="num">Сигналов в отчёте</th>
              </tr>
            </thead>
            <tbody>
              {STAGES.map(([n, name, hint]) => (
                <tr key={n}>
                  <td className="num">{n}</td>
                  <td>{name}</td>
                  <td className="muted">{hint}</td>
                  <td className="num">{trends.filter((t) => t.stage === n).length}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="table-wrap" style={{ marginTop: 10 }}>
          <table className="grid">
            <thead>
              <tr>
                <th className="num">Тренд</th>
                <th>Что означает</th>
                <th>Чем подтверждается</th>
                <th className="num">Сигналов в отчёте</th>
              </tr>
            </thead>
            <tbody>
              {TRENDS.map(([n, name, hint]) => (
                <tr key={n}>
                  <td className="num">{n}</td>
                  <td>{name}</td>
                  <td className="muted">{hint}</td>
                  <td className="num">{trends.filter((t) => t.trend === n).length}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </>
    ),
  });

  blocks.push({
    title: 'Вероятность «слабый сигнал»',
    body: (
      <>
        <p>
          Вероятность даёт логистическая регрессия на признаках годовых рядов упоминаний из открытых
          источников. Модель интерпретируемая: вклад признака в вердикт равен коэффициенту, умноженному
          на стандартизованное значение признака, – эти вклады показаны у каждого сигнала в разделе
          «Ключевые предикторы».
        </p>
        <ul className="notes">
          <li>
            Классификатор: <b>{displayText(classifier?.name ?? 'не указан')}</b>
            {classifier?.file ? <> ({classifier.file})</> : null}
            {classifier?.fallback ? <> – откат: рабочей модели не было</> : null}
          </li>
          {classifier?.threshold !== undefined && (
            <li>
              Порог отнесения к слабым сигналам: <b>{ruNumber(classifier.threshold)}</b> – кандидаты
              с вероятностью ниже порога в ТОП не попадают.
            </li>
          )}
          {classifier?.scored !== undefined && (
            <li>
              Оценено кандидатов: <b>{classifier.scored}</b>
              {classifier.labelled_signal !== undefined && (
                <>
                  , модель отнесла к слабым сигналам: <b>{classifier.labelled_signal}</b>
                </>
              )}
              . Остальные отсеяны правилами до классификатора – у них в таблице исключённых стоит «–».
            </li>
          )}
        </ul>
      </>
    ),
  });

  blocks.push({
    title: 'Порядок в ТОП',
    body: (
      <>
        <p>
          Позиция в ТОП определяется рангом – одиннадцатью взвешенными слагаемыми с суммой весов 1,
          в том числе:{' '}
          <span className="formula">
            0,18 · вероятность² + 0,19 · разнообразие подтверждений + 0,04 · первичные подтверждения
          </span>
          , где разнообразие – число разных типов источников, подтвердивших сигнал: слагаемое
          достигает потолка на трёх типах и дальше не растёт (RANK_KINDS_FULL в src/ws/stage2.py).
          Первичные подтверждения – число первичных документов за названием, делённое на шесть,
          с потолком 1: отчёт должен называть технологию, рыночное событие – относиться к кандидату.
          Остальные восемь слагаемых – след имени в пуле, независимые редакции (у них потолок – две),
          свежесть, собственный индексный след, балл методики, венчурный след, узость названия и
          рыночное событие у кандидата. Разнообразие, редакции, след имени и индексный след
          домножаются на коэффициент узости названия от 0,70 до 1. К рангу применяются понижающие
          множители; каждое понижение
          выписано у сигнала пометкой «Ранг понижен».
        </p>
        <ul className="notes">
          <li>подтверждения преимущественно научные – сигнал ещё не вышел из лаборатории;</li>
          <li>название встречается у одного издателя – одна публикация не делает сигнала;</li>
          <li>нет практики: только публикации, без кода, продуктов и новостей;</li>
          <li>кейс не назван – в карточке нет исполнителя;</li>
          <li>зонтичное имя – называет класс технологий, а не технологию;</li>
          <li>
            то же понятие, что у соседа по ТОП, только уже или другими словами – чтобы дубли не
            занимали два места.
          </li>
        </ul>
        <p className="block__note">
          В этом отчёте ранг понижен у {trends.filter((t) => (t.rank_penalty ?? '').trim()).length} из{' '}
          {trends.length} {plural(trends.length, 'сигнала', 'сигналов', 'сигналов')}.
        </p>
      </>
    ),
  });

  blocks.push({
    title: 'Уровни доверия источников',
    body: (
      <>
        <p>
          У каждого документа в отчёте проставлен уровень доверия 1–4. Соцсети, блоги, агрегаторы и
          пресс-релизы (уровень 4) не могут быть единственным основанием сигнала – если подтверждение
          пришло только от них, сервис пишет об этом в оговорках к карточке.
        </p>
        <div className="table-wrap">
          <table className="grid">
            <thead>
              <tr>
                <th className="num">Уровень</th>
                <th>Что это</th>
                <th>Источники</th>
                <th className="num">Документов в отчёте</th>
              </tr>
            </thead>
            <tbody>
              {[1, 2, 3, 4].map((level) => (
                <tr key={level}>
                  <td className="num">{level}</td>
                  <td>{TRUST_LABELS[level]}</td>
                  <td className="muted">{TRUST_HINTS[level]}</td>
                  <td className="num">{documentsByTrust(trends, level)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </>
    ),
  });

  blocks.push({
    title: 'Почему кандидаты отсеиваются',
    body:
      reasons.length > 0 ? (
        <>
          <p>
            Зрелые технологии, стандарты, хайп и шум исключаются с явной причиной. По этому запросу
            причины распределились так:
          </p>
          <div className="table-wrap">
            <table className="grid">
              <thead>
                <tr>
                  <th>Причина</th>
                  <th className="num">Кандидатов</th>
                </tr>
              </thead>
              <tbody>
                {reasons.map((r) => (
                  <tr key={r.head}>
                    <td>{displayText(r.head)}</td>
                    <td className="num">{r.count}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      ) : (
        <p className="muted">По этому запросу ни один кандидат не был отсеян.</p>
      ),
  });

  if (models.length > 0) {
    blocks.push({
      title: 'Какие модели участвовали',
      body: (
        <>
          <p>
            ТЗ требует раскрывать выбор модели и логировать вызовы. Ниже – полный журнал: ни одно
            утверждение отчёта не написано «из знаний модели», у каждого есть документ-источник.
          </p>
          <div className="table-wrap">
            <table className="grid">
              <thead>
                <tr>
                  <th>Модель</th>
                  <th>Шаги</th>
                  <th className="num">Вызовов</th>
                  <th className="num">Токенов вход</th>
                  <th className="num">Токенов выход</th>
                  <th className="num">Время</th>
                </tr>
              </thead>
              <tbody>
                {models.map((m) => (
                  <tr key={m.model}>
                    <td>{m.model}</td>
                    <td className="muted">{displayText(m.steps.join(', '))}</td>
                    <td className="num">{m.calls}</td>
                    <td className="num">{m.tokensIn.toLocaleString('ru-RU')}</td>
                    <td className="num">{m.tokensOut.toLocaleString('ru-RU')}</td>
                    <td className="num">{seconds(m.ms / 1000)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      ),
    });
  }

  if (Object.keys(timings).length > 0) {
    blocks.push({
      title: 'Сколько заняли шаги',
      body: (
        <div className="table-wrap">
          <table className="grid">
            <thead>
              <tr>
                <th>Шаг конвейера</th>
                <th className="num">Время</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(timings).map(([step, value]) => (
                <tr key={step}>
                  <td>{displayText(step)}</td>
                  <td className="num">{seconds(value)}</td>
                </tr>
              ))}
              <tr>
                <td>
                  <b>всего</b>
                </td>
                <td className="num">
                  <b>{seconds(result.stats?.seconds)}</b>
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      ),
    });
  }

  return (
    <>
      {blocks.map((b, i) => (
        <div className="block" key={b.title}>
          <h4>
            {i + 1}. {b.title}
          </h4>
          {b.body}
        </div>
      ))}
    </>
  );
}

interface ModelUse {
  model: string;
  steps: string[];
  calls: number;
  tokensIn: number;
  tokensOut: number;
  ms: number;
}

/** Журнал вызовов, свёрнутый по моделям: одна строка на модель. */
export function modelsUsed(log?: ModelLogEntry[]): ModelUse[] {
  const byModel = new Map<string, ModelUse>();
  for (const entry of log ?? []) {
    const model = entry.model?.trim() || 'модель не указана';
    const use = byModel.get(model) ?? { model, steps: [], calls: 0, tokensIn: 0, tokensOut: 0, ms: 0 };
    use.calls += 1;
    use.tokensIn += entry.tokens_in ?? 0;
    use.tokensOut += entry.tokens_out ?? 0;
    use.ms += entry.latency_ms ?? 0;
    // «разбор запроса (кэш)», «карточка (повтор)» и «карточка» – для жюри это
    // один шаг: уточнение в скобках относится к вызову, а не к этапу работы.
    const step = entry.step.replace(/\s*\([^)]*\)\s*$/, '').trim();
    if (step && !use.steps.includes(step)) use.steps.push(step);
    byModel.set(model, use);
  }
  return [...byModel.values()].sort((a, b) => b.calls - a.calls || a.model.localeCompare(b.model, 'ru'));
}

/**
 * Модель, которая писала карточки, – по логу вызовов, а не по `result.model`:
 * то базовая модель сервиса (разбор запроса, извлечение), и до 22.09.2026 и
 * страница поиска, и отчёт называли её моделью карточек. Без лога – что дали.
 */
export function cardModelOf(log?: ModelLogEntry[], fallback?: string): string {
  return (
    modelsUsed(log).find((m) => m.steps.some((s) => s.startsWith('карточк')))?.model ??
    fallback ??
    'не указана'
  );
}

function documentsByTrust(trends: Trend[], level: number): number {
  let n = 0;
  for (const t of trends) for (const d of t.documents ?? []) if (d.trust_level === level) n++;
  return n;
}

function plural(n: number, one: string, few: string, many: string): string {
  const mod10 = n % 10;
  const mod100 = n % 100;
  if (mod10 === 1 && mod100 !== 11) return one;
  if (mod10 >= 2 && mod10 <= 4 && (mod100 < 12 || mod100 > 14)) return few;
  return many;
}
