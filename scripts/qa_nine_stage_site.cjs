const {chromium}=require('/Users/baekkyunghwan/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
const fs=require('fs');
(async()=>{
 const browser=await chromium.launch({executablePath:'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',headless:true,args:['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader']});
 const page=await browser.newPage({viewport:{width:1440,height:1100}});const errors=[];page.on('pageerror',e=>errors.push(e.message));
 await page.goto('http://127.0.0.1:8795/#step-1');await page.waitForFunction(()=>window.viewerReady,{timeout:120000});
 const rows=[];
 for(let n=1;n<=9;n++){
  await page.evaluate(n=>{location.hash='step-'+n},n);
  await page.waitForFunction(n=>activeStage.n===n&&viewers[0].method===$('left').value&&viewers[1].method===$('right').value&&document.querySelectorAll('.loading:not(.hidden)').length===0,n,{timeout:120000});
  const state=await page.evaluate(()=>({step:activeStage.n,title:$('title').textContent,left:viewers[0].method,right:viewers[1].method,triangles:viewers.map(v=>v.count/3),glErrors:viewers.map(v=>v.gl.getError())}));rows.push(state);
  if(state.glErrors.some(Boolean)||state.triangles.some(x=>!x))throw Error('Mesh draw failure '+n);
  if(n===8)await page.screenshot({path:'/Users/baekkyunghwan/Desktop/3d_reconstruction/outputs/rgb_post_midterm_flow_20261125/site-preview.png',fullPage:true});
 }
 const all=await page.evaluate(()=>Object.keys(data.models));
 for(const id of all){await page.evaluate(async id=>{await viewers[1].load(id)},id);const err=await page.evaluate(()=>viewers[1].gl.getError());if(err)throw Error(id+' GL error '+err)}
 await page.goto('http://127.0.0.1:8795/#step-9');await page.waitForFunction(()=>window.viewerReady);await page.click('#branch-b');await page.waitForFunction(()=>viewers[0].method==='D15'&&viewers[1].method==='D32');
 const before=await page.evaluate(()=>viewers[0].yaw);await page.locator('#baseline').hover();await page.mouse.down();await page.mouse.move(300,600);await page.mouse.up();
 const synced=await page.evaluate(()=>viewers[0].yaw===viewers[1].yaw);if(!synced)throw Error('Camera sync failed');
 await page.setViewportSize({width:390,height:844});const overflow=await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth);if(overflow)throw Error('Mobile horizontal overflow');
 const qa={stages:rows,all_models_loaded:all,stage9_branch_b_passed:true,synchronized_orbit:true,mobile_no_overflow:true,page_errors:errors};
 if(errors.length)throw Error(errors.join('\n'));
 fs.writeFileSync('/Users/baekkyunghwan/Desktop/3d_reconstruction/outputs/rgb_post_midterm_flow_20261125/site-qa.json',JSON.stringify(qa,null,2));
 console.log(JSON.stringify({status:'PASS',stages:rows.length,models:all.length}));await browser.close();
})().catch(e=>{console.error(e);process.exit(1)});
