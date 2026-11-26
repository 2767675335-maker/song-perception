// 使用最小DOM/Canvas替身检查交互状态，不冒充真实浏览器渲染验收。
const fs=require('fs'),vm=require('vm'),assert=require('assert'),path=require('path');
const template=fs.readFileSync(path.join(__dirname,'../src/visualization/pointcloud_viewer.html'),'utf8');
const scripts=[...template.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g)];
const counters={rects:0,strokes:0};
const graphics={fillRect(){counters.rects++;},stroke(){counters.strokes++;},beginPath(){},moveTo(){},lineTo(){},fillText(){},setTransform(){}};
const elements={};
function element(id){return elements[id]??=( {id,value:id==='threshold'?'0.3':id==='size'?'1.5':id==='color'?'height':'',checked:['points','gt','pred'].includes(id),
 textContent:'',events:{},addEventListener(k,v){this.events[k]=v;},appendChild(){},getContext(){return graphics;},
 getBoundingClientRect(){return {width:1200,height:700};},setPointerCapture(){},toDataURL(){return 'data:image/png;base64,fixture';},click(){}});}
const corners=[[12,1,-1],[12,-1,-1],[8,-1,-1],[8,1,-1],[12,1,1],[12,-1,1],[8,-1,1],[8,1,1]];
const fixture={metadata:{scope:'fov'},frames:[
 {id:'000001',points:[[10,0,0],[15,2,-1]],gt:[{corners}],pred:[{corners,score:.9}],display_points:2,eligible_points:2},
 {id:'000002',points:[[20,0,0]],gt:[],pred:[],display_points:1,eligible_points:1}]};
element('song-data').textContent=JSON.stringify(fixture);
const queue=[];
const context=vm.createContext({console,JSON,Math,Number,String,Array,devicePixelRatio:1,
 document:{getElementById:element,createElement:()=>element('temporary'),addEventListener(){}},
 requestAnimationFrame:fn=>queue.push(fn),ResizeObserver:class{constructor(fn){this.fn=fn;}observe(){this.fn();}}});
vm.runInContext(scripts.at(-1)[1],context);
function flush(){while(queue.length)queue.shift()();}
flush();assert(element('overlay').textContent.includes('000001'));assert(counters.rects>0);assert(counters.strokes>0);
element('next').onclick();flush();assert(element('overlay').textContent.includes('000002'));
element('next').onclick();flush();assert(element('overlay').textContent.includes('000001'));
element('threshold').value='1';element('threshold').events.input();flush();assert(element('overlay').textContent.includes('预测框 0'));
element('top').onclick();flush();assert.equal(vm.runInContext('pitch',context),1.56);
const previousYaw=vm.runInContext('yaw',context);
element('view').events.pointerdown({clientX:0,clientY:0,pointerId:1});
element('view').events.pointermove({clientX:40,clientY:10,shiftKey:false});flush();assert.notEqual(vm.runInContext('yaw',context),previousYaw);
element('view').events.pointerup();
const distance=vm.runInContext('distance',context);
element('view').events.wheel({preventDefault(){},deltaY:100});flush();assert(vm.runInContext('distance',context)>distance);
element('reset').onclick();flush();assert.equal(vm.runInContext('distance',context),62);
console.log('查看器脚本交互检查通过：初始化绘制、换帧循环、阈值、鸟瞰、旋转、缩放及重置。真实浏览器渲染另行检查。');
