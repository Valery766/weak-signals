import { TRUST_HINTS, TRUST_LABELS } from '../format';

/** Бейдж уровня доверия источника: цифра 1–4 и подпись (методология, раздел 2). */
export function TrustBadge({ level, short = false }: { level?: number; short?: boolean }) {
  if (!level) return <span className="muted">—</span>;
  return (
    <span className={`trust trust--${level}`} title={TRUST_HINTS[level] ?? ''}>
      <b>{level}</b>
      {!short && <span>{TRUST_LABELS[level] ?? ''}</span>}
    </span>
  );
}
