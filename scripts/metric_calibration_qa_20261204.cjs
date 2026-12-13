const {chromium}=require('/Users/baekkyunghwan/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
const fs=require('fs');const {pathToFileURL}=require('url');
const base='/Users/baekkyunghwan/Desktop/3d_reconstruction/experiments/metric_calibration_20261204/deliverables';
(async()=>{
 const browser=await chromium.launch({executablePath:'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',headless:true,args:['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader']});
 const page=await browser.newPage({viewport:{width:1440,height:1050}});let errors=[];page.on('pageerror',e=>errors.push(e.message));
 await page.goto(pathToFileURL(base+'/RGB_3D_비교.html').href);await page.waitForFunction(()=>document.querySelectorAll('.loading:not(.hidden)').length===0,{},{timeout:60000});
 const cases=await page.evaluate(()=>Object.keys(data.models));const rows=[];
 for(const id of cases){await page.evaluate(async id=>{await viewers[1].load(id)},id);const state=await page.evaluate(()=>({id:viewers[1].method,triangles:viewers[1].count/3,glError:viewers[1].gl.getError()}));if(!state.triangles||state.glError)throw Error(JSON.stringify(state));rows.push(state)}
 await page.evaluate(async()=>{await choose(data.best)});await page.click('#front');const canvas=page.locator('#candidate');await canvas.hover();await page.mouse.down();await page.mouse.move(1100,450);await page.mouse.up();const sync=await page.evaluate(()=>viewers[0].yaw===viewers[1].yaw);if(!sync)throw Error('Orbit sync failed');await page.click('#front');await page.screenshot({path:base+'/viewer_preview.png',fullPage:true});
 await page.setViewportSize({width:390,height:844});if(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth+1))throw Error('Horizontal overflow');if(errors.length)throw Error(errors.join('\n'));
 fs.writeFileSync(base+'/viewer_qa.json',JSON.stringify({cases:rows,orbit_sync:sync,mobile_layout:true,page_errors:errors},null,2));await browser.close();console.log('PASS',cases.length,'meshes');
})().catch(e=>{console.error(e);process.exit(1)});
