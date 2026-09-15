import type { ReactNode } from 'react';

/**
 * Небольшой конвертер Markdown: заголовки, таблицы, списки, абзацы,
 * жирный текст, код и ссылки. Внешняя библиотека ради отчёта модели не нужна.
 * Рендерим React-узлами (без dangerouslySetInnerHTML).
 */
export function Markdown({ text }: { text?: string }) {
  if (!text) return null;
  return <div className="md">{parseBlocks(text.replace(/\r\n/g, '\n').split('\n'))}</div>;
}

function parseBlocks(lines: string[]): ReactNode[] {
  const out: ReactNode[] = [];
  let paragraph: string[] = [];
  let key = 0;

  const flushParagraph = () => {
    if (paragraph.length) {
      out.push(<p key={`p${key++}`}>{inline(paragraph.join(' '))}</p>);
      paragraph = [];
    }
  };

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const trimmed = line.trim();

    if (!trimmed) {
      flushParagraph();
      continue;
    }

    // горизонтальная линия
    if (/^(-{3,}|\*{3,}|_{3,})$/.test(trimmed)) {
      flushParagraph();
      out.push(<hr key={`hr${key++}`} />);
      continue;
    }

    // заголовок
    const head = /^(#{1,4})\s+(.*)$/.exec(trimmed);
    if (head) {
      flushParagraph();
      const level = head[1].length;
      const content = inline(head[2]);
      out.push(
        level === 1 ? <h1 key={`h${key++}`}>{content}</h1>
          : level === 2 ? <h2 key={`h${key++}`}>{content}</h2>
            : <h3 key={`h${key++}`}>{content}</h3>,
      );
      continue;
    }

    // таблица: строка с | и следующая строка-разделитель |---|---|
    if (trimmed.startsWith('|') && i + 1 < lines.length && /^\s*\|[\s:|-]+\|\s*$/.test(lines[i + 1])) {
      flushParagraph();
      const header = splitRow(trimmed);
      const rows: string[][] = [];
      let j = i + 2;
      while (j < lines.length && lines[j].trim().startsWith('|')) {
        rows.push(splitRow(lines[j].trim()));
        j++;
      }
      out.push(
        <div className="table-wrap" key={`t${key++}`}>
          <table>
            <thead>
              <tr>
                {header.map((cell, c) => (
                  <th key={c}>{inline(cell)}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((row, r) => (
                <tr key={r}>
                  {row.map((cell, c) => (
                    <td key={c}>{inline(cell)}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>,
      );
      i = j - 1;
      continue;
    }

    // маркированный список
    if (/^[-*]\s+/.test(trimmed)) {
      flushParagraph();
      const items: string[] = [];
      let j = i;
      while (j < lines.length && /^[-*]\s+/.test(lines[j].trim())) {
        items.push(lines[j].trim().replace(/^[-*]\s+/, ''));
        j++;
      }
      out.push(
        <ul key={`ul${key++}`}>
          {items.map((it, n) => (
            <li key={n}>{inline(it)}</li>
          ))}
        </ul>,
      );
      i = j - 1;
      continue;
    }

    paragraph.push(trimmed);
  }

  flushParagraph();
  return out;
}

function splitRow(line: string): string[] {
  return line
    .replace(/^\||\|$/g, '')
    .split('|')
    .map((c) => c.trim());
}

const INLINE = /\*\*(.+?)\*\*|`([^`]+)`|\[([^\]]+)\]\(([^)]+)\)/g;

/** Строчная разметка: **жирный**, `код`, [ссылка](url). */
function inline(text: string): ReactNode[] {
  const nodes: ReactNode[] = [];
  let last = 0;
  let m: RegExpExecArray | null;
  INLINE.lastIndex = 0;
  let key = 0;

  while ((m = INLINE.exec(text)) !== null) {
    if (m.index > last) nodes.push(text.slice(last, m.index));
    if (m[1] !== undefined) nodes.push(<b key={key++}>{m[1]}</b>);
    else if (m[2] !== undefined) nodes.push(<code key={key++}>{m[2]}</code>);
    else if (m[3] !== undefined)
      nodes.push(
        <a key={key++} href={m[4]} target="_blank" rel="noopener noreferrer">
          {m[3]}
        </a>,
      );
    last = m.index + m[0].length;
  }
  if (last < text.length) nodes.push(text.slice(last));
  return nodes;
}
