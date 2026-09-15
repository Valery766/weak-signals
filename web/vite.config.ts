import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// В обычном режиме dev-сервер проксирует /api на локальный FastAPI.
// В режиме VITE_MOCK=1 запросы к сети не уходят вовсе (см. src/api.ts).
export default defineConfig({
  base: '/',
  plugins: [react()],
  server: {
    port: 5173,
    host: '127.0.0.1',
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
        // поиск идёт минуты — таймаут прокси должен быть щедрым
        timeout: 600000,
        proxyTimeout: 600000,
      },
    },
  },
  build: {
    outDir: 'dist',
    sourcemap: false,
    chunkSizeWarningLimit: 900,
  },
});
