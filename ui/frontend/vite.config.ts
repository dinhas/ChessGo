import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// Dev: backend (play_ui.py) on 8911, Vite serves the app and proxies API/WS.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/api': 'http://127.0.0.1:8911',
      '/ws': { target: 'ws://127.0.0.1:8911', ws: true },
    },
  },
});
