/** 纯规则回归：验证教学交互的数值关系，尤其避免把简化模型误画成错误机制。 */
import test from 'node:test';import assert from 'node:assert/strict';
import * as M from '../src/models.js';
import {chapters} from '../src/chapters.mjs';
const near=(a,b,eps=1e-10)=>assert.ok(Math.abs(a-b)<eps,`${a} vs ${b}`);
test('19 个稳定 ID 和独立交互入口',()=>{assert.equal(chapters.length,19);assert.equal(new Set(chapters.map(x=>x.id)).size,19);assert.ok(chapters.every(x=>x.why&&x.analogy&&x.steps.length===4&&x.lab));});
test('广播右对齐且拒绝冲突',()=>{assert.deepEqual(M.broadcast([2,3,1],[1,3,4]).shape,[2,3,4]);assert.equal(M.broadcast([2,3],[2,4]).ok,false);assert.deepEqual(M.broadcast([0,3],[1,3]).shape,[0,3]);});
test('稳定 softmax 保持共同偏移并处理全屏蔽',()=>{const a=M.stableSoftmax([0,1,2]),b=M.stableSoftmax([1000,1001,1002]);a.forEach((x,i)=>near(x,b[i]));near(a.reduce((s,x)=>s+x),1);assert.deepEqual(M.stableSoftmax([-Infinity,-Infinity]),[0,0]);});
test('top-k=1 只留最高分，边界并列保留',()=>{assert.deepEqual(M.sampleDistribution([0,1,2,3,4],{k:1}),[0,0,0,0,1]);const a=M.sampleDistribution([2,2,0],{k:1});assert.deepEqual(a,[.5,.5,0]);});
test('核采样在 top-k 后计算且归一化',()=>{const a=M.sampleDistribution([0,1,2,3,4],{k:3,p:.8,temperature:.6});near(a.reduce((s,x)=>s+x),1);assert.equal(a[0],0);assert.equal(a[1],0);assert.ok(a[4]>0);});
test('36 层 GQA 容量与仓库 4096 账本一致',()=>{assert.equal(M.kvBytes({layers:36,batch:1,heads:8,length:4096,dim:128,bytes:2}),603979776);});
test('序列翻倍时缓存翻倍',()=>{const a=M.memoryBudget({length:4096}),b=M.memoryBudget({length:8192});near(b.kv,2*a.kv);near(b.weights,a.weights);});
test('RMSNorm 不减均值，旋转保持范数',()=>{const a=M.rmsNorm([1,2,3,4]);near(a.reduce((s,x)=>s+x*x,0)/4,1,1e-6);assert.ok(a.every(x=>x>0));const r=M.rotate([3,4],1.2);near(r[0]**2+r[1]**2,25);});
test('二维注意力有归一化权重与加权输出',()=>{const a=M.attention([1,0],[[1,0],[0,1]],[[2,0],[0,3]]);near(a.weights.reduce((s,x)=>s+x),1);near(a.out[0],2*a.weights[0]);near(a.out[1],3*a.weights[1]);});
test('链式梯度与有限差分相符',()=>{for(const w of [-2,0,3,5]){const a=M.gradient(w);near(a.numeric,a.analytic,1e-8);}});
test('选出编号不改变物理缓存，终止时不喂回最后项',()=>{assert.equal(M.cacheState(1).cache,3);assert.equal(M.cacheState(2).cache,3);assert.equal(M.cacheState(3).cache,4);assert.equal(M.cacheState(4).cache,4);assert.deepEqual(M.cacheState(4).output,['d','e']);});
test('K 次分阶段 vs K−1 次完整请求，包含 K=1',()=>{for(const budget of [1,2,128]){const a=M.timing({prefill:100,decode:20,gap:10,budget});assert.equal(a.phased-a.full,20);assert.equal(a.fullCalls,budget-1);}});
