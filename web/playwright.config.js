import {defineConfig} from '@playwright/test'
import {tmpdir} from 'node:os'
import {join} from 'node:path'
const server='http://127.0.0.1:18765'
const python=process.env.OBSERVER_PYTHON||(process.platform==='win32'?'.venv\\Scripts\\python.exe':'python')
// Browser tests never read the real data folder.
const data=process.env.OBSERVER_DATA=join(tmpdir(),'universelab-observer-e2e')
process.env.OBSERVER_PYTHON=python
export default defineConfig({
  testDir:'./tests', workers:1, timeout:60000,
  use:{baseURL:server, channel:process.env.BROWSER_CHANNEL || undefined},
  webServer:{
    cwd:'..',
    command:`${python} web/tests/fixture.py "${data}" && ${python} -m lab --observer-only --port 18765`,
    env:{UNIVERSELAB_DATA:data, UNIVERSELAB_LEDGERS:''},
    url:server+'/api/catalog',timeout:60000
  }
})
