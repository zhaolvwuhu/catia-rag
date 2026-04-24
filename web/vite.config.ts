import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    /** 服务器上监听所有网卡，便于 SSH 外远程打开 */
    host: '0.0.0.0',
    port: 5173,
    strictPort: true,
    /** 通过局域网 IP / 域名访问时避免 Vite 拦截 */
    allowedHosts: true,
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
      },
    },
  },
})
