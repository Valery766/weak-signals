import { createContext, useContext, type ReactNode } from 'react';
import { useJob } from './useJob';

type JobApi = ReturnType<typeof useJob>;

const Ctx = createContext<JobApi | null>(null);

/** Одно состояние запроса на всё приложение: навигация и страницы видят один результат. */
export function JobProvider({ children }: { children: (api: JobApi) => ReactNode }) {
  const api = useJob();
  return <Ctx.Provider value={api}>{children(api)}</Ctx.Provider>;
}

export function useJobContext(): JobApi {
  const value = useContext(Ctx);
  if (!value) throw new Error('useJobContext вызван вне JobProvider');
  return value;
}
