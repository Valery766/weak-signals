"""Забыть сохранённый прогон: удалить задание из базы стенда.

    docker compose exec -T api python tools/stand_forget_job.py <job_id> [<job_id> ...]

Зачем. Перед экспертизой шесть тем датасета считаются глубоким поиском
несколько раз, и в базе остаётся лучший прогон каждой темы — тот, что
отдаётся жюри дедупликацией (`app._submit`: последний свежий прогон с тем же
ключом). Прогон, который решено не показывать, удаляется отсюда; иначе именно
он, как более поздний, и достался бы жюри. Всё честно: остающийся прогон —
настоящий результат живого поиска со своей датой и документами.

После удаления перезапустите контейнер `api`: реестр заданий в памяти
(`app.JOBS`/`app.INDEX`) удалённую строку ещё помнит и отдал бы её по
дедупликации до перезапуска.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sqlalchemy import delete, select  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from ws import db  # noqa: E402


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    factory = db.init_db()
    with factory() as s:
        for job_id in argv:
            row = s.execute(select(db.Job.id, db.Job.text, db.Job.status)
                            .where(db.Job.id == job_id)).first()
            if row is None:
                print(f"{job_id}: в базе нет")
                continue
            s.execute(delete(db.Job).where(db.Job.id == job_id))
            print(f"{job_id}: удалён — «{row.text}» ({row.status})")
        s.commit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
