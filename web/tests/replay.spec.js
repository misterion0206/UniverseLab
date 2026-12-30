import {test, expect} from '@playwright/test'

test('immutable replay, playback controls and projection',async ({page})=>{
  const errors=[]
  page.on('pageerror',e=>errors.push(e.message))
  await page.setViewportSize({width:1360,height:1040})
  await page.goto('/')
  const click=name=>page.getByRole('button',{name,exact:true}).click()
  const diff=page.getByTestId('difference')
  await click('第 46 步')
  await expect(diff).toHaveText('0 / 9,216')
  await page.getByLabel('回放時間軸').press('ArrowRight')
  await expect(page.getByTestId('tick')).toHaveText('47')
  if(process.env.CAPTURE_OBSERVER==='1'){
    const area=await page.locator('.layout').boundingBox()
    await page.screenshot({path:'../docs/observer.png',clip:{x:0,y:0,width:1360,height:area.y+area.height+12}})
  }
  await click('對照組')
  await click('第 46 步')
  await expect(diff).toHaveText('2,373 / 9,216')
  await click('播放')
  await expect(page.getByTestId('tick')).not.toHaveText('46')
  await click('暫停')
  await click('第 16 步')
  await expect(diff).toHaveText('0 / 9,216')
  for(const name of ['3D 網格','連續場','圖結構']){
    await click(name)
    await expect(page.locator('canvas')).toBeVisible()
    if(name==='3D 網格')await page.getByLabel('切片').selectOption('5')
    await click('下一步')
    await expect(page.getByTestId('tick')).toHaveText('17')
  }
  await page.setViewportSize({width:375,height:810})
  await page.getByLabel('先導案例').selectOption('p001')
  await expect(page.locator('h2').first()).toHaveText('B3/S23')
  expect(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth)).toBeTruthy()
  expect(errors).toEqual([])
})
