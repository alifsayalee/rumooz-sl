@echo off
rem EXPERIMENT: dev server for compare_v2.html with local source videos
cd /d "%~dp0"
echo Open: http://localhost:5173/compare_v2.html
npx vite --config vite.compare.config.ts
