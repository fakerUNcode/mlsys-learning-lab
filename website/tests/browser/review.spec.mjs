/** 真实浏览器行为回归：验证章节覆盖、关键交互、原文、存储与移动端布局。 */
import {test,expect} from '@playwright/test';

test('首页覆盖十九章，流程可步进，搜索可定位',async({page})=>{
 await page.goto('/');await expect(page.locator('.chapter-card')).toHaveCount(19);
 await page.evaluate(()=>document.fonts.ready);expect(await page.evaluate(()=>document.fonts.check('16px ReviewSans','中文复习'))).toBe(true);
 await page.getByRole('button',{name:'沿流程走一步'}).click();await expect(page.locator('#hero-stage')).toContainText('嵌入查表');
 await page.locator('#search-open').click();await page.locator('#search-input').fill('manifest');
 await expect(page.locator('.search-result')).toHaveCount(1);await page.locator('.search-result').click();
 await expect(page).toHaveURL(/T17/);await expect(page.locator('#lab')).toContainText('程序是否读取共享清单');
});

test('十九章均能载入实验和完整原文，所有控件可响应',async({page})=>{
 const errors=[];page.on('pageerror',e=>errors.push(e.message));
 for(let i=1;i<=19;i++){
  const id='T'+String(i).padStart(2,'0');await page.goto('/#/chapter/'+id);
  await expect(page.locator('#lab .lab-result')).not.toBeEmpty();
  await expect(page.locator('#source-content .prose')).toBeVisible();
  const selectors=await page.locator('#lab select').count();
  for(let j=0;j<selectors;j++){const select=page.locator('#lab select').nth(j);const options=await select.locator('option').count();if(options>1)await select.selectOption({index:options-1});}
  for(const slider of await page.locator('#lab input[type=range]').all()){await slider.evaluate(el=>{el.value=el.max;el.dispatchEvent(new Event('input',{bubbles:true}));});}
  for(const button of await page.locator('#lab [data-action]').all())await button.click();
  await expect(page.locator('#lab .lab-result')).not.toBeEmpty();
 }
 expect(errors).toEqual([]);
});

test('广播冲突、缓存选出未写入、采样差异',async({page})=>{
 await page.goto('/#/chapter/T02');await page.getByRole('button',{name:'制造轴冲突'}).click();await expect(page.locator('#lab')).toContainText('不能广播');
 await page.goto('/#/chapter/T15');await page.getByRole('button',{name:'下一步',exact:false}).click();await page.getByRole('button',{name:'下一步',exact:false}).click();
 await expect(page.locator('#lab')).toContainText('选出 d');await expect(page.locator('#lab .metric').first()).toContainText('3');
 await page.goto('/#/chapter/T18');await expect(page.locator('#lab')).toContainText('真实调用接线已修复');
 await page.locator('[data-key="k"]').fill('5');
 const left=page.locator('[data-distribution="historical"] .prob-bar').first();
 const right=page.locator('[data-distribution="repaired"] .prob-bar').first();
 const beforeLeft=await left.getAttribute('style'),beforeRight=await right.getAttribute('style');
 await page.locator('[data-key="temperature"]').fill('0.5');
 expect(await left.getAttribute('style')).toBe(beforeLeft);expect(await right.getAttribute('style')).not.toBe(beforeRight);
});

test('复习标记和个人提醒持久化，支持导出与导入',async({page})=>{
 await page.goto('/#/chapter/T17');await page.locator('#mark-reviewed').click();await page.locator('#review-notes').fill('配方存在，不等于程序真的读取了它。');
 await page.reload();await expect(page.locator('#mark-reviewed')).toContainText('已复习');await expect(page.locator('#review-notes')).toHaveValue('配方存在，不等于程序真的读取了它。');
 const download=page.waitForEvent('download');await page.locator('#export-progress').click();expect((await download).suggestedFilename()).toBe('mlsys-review-progress.json');
 await page.locator('#progress-file').setInputFiles({name:'progress.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify({version:1,done:['T02'],notes:{T02:'广播从右侧对齐'},last:'T02'}))});
 await expect(page.locator('#progress-count')).toHaveText('1 / 19');await page.goto('/#/chapter/T02');await expect(page.locator('#review-notes')).toHaveValue('广播从右侧对齐');
});

test('数学渲染与源码切换、原文链接与下载',async({page})=>{
 await page.goto('/#/chapter/T14');await expect(page.locator('#source-content .katex').first()).toBeVisible();
 expect(await page.locator('#source-content .katex').count()).toBeGreaterThan(50);
 await page.getByRole('button',{name:'程序与配置',exact:true}).click();await expect(page.locator('#source-content .code-view')).toBeVisible();
 const download=page.waitForEvent('download');await page.locator('#source-download').click();expect((await download).suggestedFilename()).toMatch(/\.py$/);
 await page.getByRole('button',{name:'完整原笔记',exact:true}).click();const link=page.locator('#source-content a[href^="#/file/"]').first();await link.click();await expect(page.locator('.file-head')).toBeVisible();
});

test('移动端导航、实验与页面没有横向溢出',async({page})=>{
 await page.setViewportSize({width:390,height:844});await page.goto('/');await expect(page.locator('.chapter-card')).toHaveCount(19);
 await page.locator('#menu-toggle').click();await expect(page.locator('#sidebar')).toHaveClass(/open/);await page.locator('.nav-link[href="#/chapter/T16"]').click();
 await expect(page.locator('#lab')).toBeVisible();expect(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth)).toBe(true);
 await page.goto('/#/chapter/T18');await expect(page.locator('#lab')).toBeVisible();expect(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth)).toBe(true);
});
