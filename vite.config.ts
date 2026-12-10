import { defineConfig } from 'vite';

export default defineConfig({
  // Relative base: works at a domain root, a GitHub Pages project path, or any static host.
  base: './',
  build: {
    target: 'es2022',
    cssCodeSplit: false,
    modulePreload: { polyfill: false },
  },
});
