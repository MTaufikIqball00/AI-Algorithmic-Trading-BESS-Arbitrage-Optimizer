import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

// https://vite.dev/config/
export default defineConfig({
  plugins: [
    tailwindcss(),
    react()
  ],
  server: {
    host: '127.0.0.1',
    port: 3230,
    strictPort: true,
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8230',
        changeOrigin: true,
        ws: true,
      }
    }
  },
  build: {
    rolldownOptions: {
      output: {
        codeSplitting: {
          groups: [
            {
              name: 'vendor-react',
              test: /node_modules[\\/](react|react-dom|scheduler)[\\/]/,
              priority: 30,
            },
            {
              name: 'vendor-recharts',
              test: /node_modules[\\/](recharts|victory-vendor|d3-.*)[\\/]/,
              priority: 20,
              maxSize: 380000,
            },
            {
              name: 'vendor-icons',
              test: /node_modules[\\/]lucide-react[\\/]/,
              priority: 15,
            },
            {
              name: 'vendor-libs',
              test: /node_modules[\\/]/,
              priority: 10,
              maxSize: 380000,
            },
          ],
        },
      },
    },
  }
})
