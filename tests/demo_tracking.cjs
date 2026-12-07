// 用最小 DOM/Canvas 替身检查演示页对跟踪字段的处理，不冒充真实浏览器渲染验收。
const fs = require('fs');
const vm = require('vm');
const assert = require('assert');
const path = require('path');

const template = fs.readFileSync(path.join(__dirname, '../tools/perception_demo.html'), 'utf8');
const script = [...template.matchAll(/<script>([\s\S]*?)<\/script>/g)].at(-1)[1];

const counters = {strokes: 0, texts: [], fills: 0};
const graphics = {
  fillRect() { counters.fills += 1; }, stroke() { counters.strokes += 1; },
  beginPath() {}, moveTo() {}, lineTo() {}, closePath() {}, setLineDash() {},
  fillText(text) { counters.texts.push(String(text)); },
  measureText(text) { return {width: text.length * 7}; }, drawImage() {},
  set lineWidth(v) {}, set strokeStyle(v) {}, set fillStyle(v) {}, set font(v) {},
  set lineJoin(v) {}, set lineCap(v) {}, canvas: {width: 1240, height: 375},
};

class Option { constructor(text, value) { this.text = text; this.value = value; } }

function makeElement(id) {
  const state = {
    id, value: '0.30', textContent: '', hidden: false, checked: true, disabled: false,
    selectedIndex: 0, options: [], events: {}, style: {},
    add(option) { this.options.push(option); },
    addEventListener(kind, fn) { this.events[kind] = fn; },
    getContext() { return graphics; },
    getBoundingClientRect() { return {width: 1200, height: 700}; },
  };
  return state;
}

const elements = {};
const element = id => (elements[id] ??= makeElement(id));
const object = {track: 4, speed: 7.2, category: 0, score: .81, edges: [[[10, 10], [20, 10]]],
  bev: [[100, 100], [110, 100], [110, 120], [100, 120]],
  trail: [[90, 90], [95, 95], [100, 100]], cloud: 0, lidar_box: [12, -5, 0, 4, 2, 1.5, 0]};
const fixture = {
  split: 'KITTI holdout', classes: ['Car', 'Pedestrian', 'Cyclist'], minimum_score: .1,
  camera_filter_available: false, balanced_available: false, cyclist_recall_available: false,
  tracking: {drive: 'drive_x', mode: 'pointpillars', frames: ['000001', '000002'], tracks: 1,
    frames_with_tracks: 2, median_observed_frames: 2, longest_track_frames: 2, association_rate: 1},
  frames: [
    {id: '000001', width: 1242, height: 375, track_seq: 0, yolo: [], pointpillars: [object],
      clouds: [[[101, 101], [102, 105], [105, 110]]]},
    {id: '000002', width: 1242, height: 375, track_seq: 1, yolo: [], pointpillars: [object],
      clouds: [[[101, 101], [102, 105], [105, 110]]]},
  ],
};

class Image {
  set src(value) { this._src = value; setImmediate(() => this.onload()); }
  get naturalWidth() { return 1242; }
  get naturalHeight() { return 375; }
}

const context = vm.createContext({
  console, JSON, Math, Number, String, Array, Boolean, Object, Set, Map, Promise, Option, Image,
  setInterval: () => 1, clearInterval: () => {}, setTimeout, setImmediate,
  document: {getElementById: element, querySelectorAll: () => [
    Object.assign(makeElement('c0'), {value: '0'}), Object.assign(makeElement('c1'), {value: '1'}),
    Object.assign(makeElement('c2'), {value: '2'})]},
});

element('filter-mode').options = [{}, {}, {}, {}, {}, {}];
element('target-select').options = [new Option('选择目标查看距离', '')];
element('demo-data').textContent = JSON.stringify(fixture);
element('scene').value = '000001';
vm.runInContext(script, context);

setImmediate(async () => {
  const scene = element('scene');
  assert.deepStrictEqual(scene.options.map(o => o.text), ['000001 · 跟踪序列 1/2', '000002 · 跟踪序列 2/2']);
  assert.strictEqual(element('play').hidden, false, '播放按钮应在有跟踪数据时显示');
  assert(counters.texts.some(text => text === '#4 汽车 0.81 · 7.2 m/s'), `三维标签应含轨迹与速度，实际 ${counters.texts}`);
  assert(counters.texts.some(text => text.startsWith('#4')), '鸟瞰图应标注轨迹编号');
  assert(counters.strokes >= 2, '应绘制拖尾和框');
  assert(counters.fills >= 3, `鸟瞰图应按类着色框内点，实际 fillRect 次数 ${counters.fills}`);
  const target = element('target-select');
  assert.strictEqual(target.options[1].text, '汽车 · 前向 12.0 m · 右 5.0 m');
  const previousStrokes = counters.strokes;
  target.value = '0';
  await target.events.change();
  assert.strictEqual(element('target-distance').textContent, '前向 12.0 m · 右 5.0 m · 水平直线距离 13.0 m');
  assert(counters.strokes - previousStrokes >= 6, '应在三维投影和鸟瞰图上额外描边');
  scene.selectedIndex = 1;
  scene.events.change();
  await new Promise(resolve => setImmediate(resolve));
  assert.strictEqual(target.value, '', '换帧应清除上一个目标');
  console.log('demo tracking interaction ok');
});
