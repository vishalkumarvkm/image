import tailwindcss from '@tailwindcss/vite';
import react from '@vitejs/plugin-react';
import path from 'path';
import {defineConfig, loadEnv} from 'vite';

export default defineConfig(({mode}) => {
  const env = loadEnv(mode, '.', '');
  return {
    plugins: [
      react(),
      tailwindcss(),
      {
        name: 'client-log-bridge',
        configureServer(server) {
          server.middlewares.use('/__client-log', (req, res) => {
            if (req.method !== 'POST') {
              res.statusCode = 405;
              res.end('Method Not Allowed');
              return;
            }

            let body = '';
            req.on('data', (chunk) => {
              body += chunk.toString();
            });
            req.on('end', () => {
              try {
                const parsed = JSON.parse(body || '{}');
                const level = parsed.level ?? 'info';
                const message = parsed.message ?? '';
                const details = parsed.details ?? null;

                const ts = new Date().toISOString();
                if (details) {
                  console.log(`[client:${level}] ${ts} ${message}`, details);
                } else {
                  console.log(`[client:${level}] ${ts} ${message}`);
                }
              } catch (error) {
                console.error('[client:error] Failed to parse client log payload');
              }

              res.statusCode = 204;
              res.end();
            });
          });
        },
      },
    ],
    define: {
      'process.env.GEMINI_API_KEY': JSON.stringify(env.GEMINI_API_KEY),
    },
    resolve: {
      alias: {
        '@': path.resolve(__dirname, '.'),
      },
    },
    server: {
      // HMR is disabled in AI Studio via DISABLE_HMR env var.
      // Do not modifyâfile watching is disabled to prevent flickering during agent edits.
      hmr: process.env.DISABLE_HMR !== 'true',
      allowedHosts: ['untackling-adelyn-justly.ngrok-free.dev'],
    },
  };
});
