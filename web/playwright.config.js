import {defineConfig} from '@playwright/test'
const server='http://127.0.0.1:18765'
export default defineConfig({
  testDir:'./tests', workers:1, timeout:45000,
  use:{baseURL:server, channel:process.env.BROWSER_CHANNEL || undefined},
  webServer:{
    cwd:'..',
    command:process.platform==='win32'?'.venv\\Scripts\\python.exe -m lab --observer-only --port 18765':'python -m lab --observer-only --port 18765',
    url:server+'/api/catalog',timeout:45000
  }
})
