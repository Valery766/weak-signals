import type { ReactNode } from 'react';
import { REPORT_SIGNATURE, SERVICE_URL } from '../config';

/**
 * Лист печатного отчёта: содержимое документа плюс колонтитул на каждой странице.
 *
 * Колонтитул нельзя просто прижать к низу листа через `position: fixed`:
 * Chrome такой блок действительно повторяет на каждой странице, но места под
 * него не оставляет — текст уходит под колонтитул (на боевом прогоне run1
 * перекрывались последние строки листов 1, 4, 40 и 45). Поэтому документ
 * завёрнут в таблицу, а колонтитул лежит в её `tfoot`: браузер повторяет
 * `tfoot` на каждом листе и резервирует под него место. На экране таблица
 * разложена обычными блоками (styles.css), поэтому вёрстка страницы не меняется.
 */
export function PrintSheet({ footer, children }: { footer: ReactNode; children: ReactNode }) {
  return (
    <table className="sheet">
      <tfoot>
        <tr>
          <td>{footer}</td>
        </tr>
      </tfoot>
      <tbody>
        <tr>
          <td>{children}</td>
        </tr>
      </tbody>
    </table>
  );
}

/**
 * Колонтитул печатной версии отчёта: подпись сервиса, постоянный адрес отчёта
 * и номер задания с датой. По распечатке должно быть понятно, какой сервис и
 * какое задание её породили, поэтому реквизиты повторяются на каждом листе.
 * На экране блок скрыт (`display: none` в styles.css).
 */
export function PrintFooter({ jobId, date }: { jobId: string; date: string }) {
  return (
    <div className="print-footer" aria-hidden="true">
      <span className="print-footer__left">{REPORT_SIGNATURE}</span>
      <span className="print-footer__mid">{SERVICE_URL}/report/{jobId}</span>
      <span className="print-footer__right">
        Задание № {jobId} · {date}
      </span>
    </div>
  );
}
