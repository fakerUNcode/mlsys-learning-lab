/**
 * 浏览器教学小模型：纯函数输入→结果，不调用 PyTorch、GPU 或网络。
 * 与仓库实验采用相同的核心规则，但不作为原模型的数值/性能复测。
 * 函数不修改输入，供交互视图与 Node 单元测试共用；无共享可变状态。
 */
export function broadcast(a,b){
  // 从最右侧对齐；缺失的前导轴按 1 看待，相等或其中一个为 1 才能扩展。
  const out=[], axes=[];const n=Math.max(a.length,b.length);
  for(let i=0;i<n;i++){const x=a[a.length-1-i]??1,y=b[b.length-1-i]??1;
    if(x!==y&&x!==1&&y!==1)return{ok:false,axis:n-1-i,a:x,b:y,axes};
    const size=x===1?y:x;out.unshift(size);axes.unshift({a:x,b:y,out:size});
  }return{ok:true,shape:out,axes};
}
export function stableSoftmax(values){
  // 全部屏蔽时没有可归一化的概率质量；这里明确定义输出全零，而不做 0/0。
  const max=Math.max(...values);if(max===-Infinity)return values.map(()=>0);
  const e=values.map(x=>Math.exp(x-max)),sum=e.reduce((a,b)=>a+b,0);return e.map(x=>x/sum);
}
export function sampleDistribution(raw,{temperature=1,k=raw.length,p=1}={}){
  // 温度→top-k 阈值→top-p。阈值并列均保留，遵循现有独立变换函数的边界规则。
  let scores=raw.map(x=>x/temperature);
  const threshold=[...scores].sort((a,b)=>b-a)[Math.min(k,scores.length)-1];
  scores=scores.map(x=>x<threshold?-Infinity:x);
  if(p<1){const probs=stableSoftmax(scores),indices=scores.map((_,i)=>i).sort((a,b)=>scores[a]-scores[b]);let mass=0;
    for(let j=0;j<indices.length-1;j++){const i=indices[j];mass+=probs[i];if(mass<=1-p)scores[i]=-Infinity;}
  }return stableSoftmax(scores);
}
export function kvBytes({layers,batch,heads,length,dim,bytes}){return 2*layers*batch*heads*length*dim*bytes;}
export function rmsNorm(x,epsilon=1e-6){const rms=Math.sqrt(x.reduce((s,v)=>s+v*v,0)/x.length+epsilon);return x.map(v=>v/rms);}
export function rotate([x,y],angle){return[x*Math.cos(angle)-y*Math.sin(angle),x*Math.sin(angle)+y*Math.cos(angle)];}
export function attention(q,keys,values){const scores=keys.map(k=>q.reduce((s,v,i)=>s+v*k[i],0)/Math.sqrt(q.length));const weights=stableSoftmax(scores);return{scores,weights,out:values[0].map((_,i)=>weights.reduce((s,w,j)=>s+w*values[j][i],0))};}
export function gradient(w,target=3,epsilon=.01){const loss=x=>(x-target)**2;return{loss:loss(w),analytic:2*(w-target),numeric:(loss(w+epsilon)-loss(w-epsilon))/(2*epsilon)};}
export function cacheState(step,prompt=3){
  // 0 空，1 预填充，2 选第一项，3 喂回第一项，4 选第二项后停止。
  const states=[{cache:0,output:[],action:'输入就绪，尚未前向。'},{cache:prompt,output:[],action:'预填充完成，得到预测下一项的分数。'},
    {cache:prompt,output:['d'],action:'选出 d；还没有送回模型，物理缓存不变。'},
    {cache:prompt+1,output:['d'],action:'把 d 送回，位置为已有长度；缓存追加 d 的键和值。'},
    {cache:prompt+1,output:['d','e'],action:'选出 e 并达到输出上限，停止；e 不再进入物理缓存。'}];
  return states[Math.max(0,Math.min(4,step))];
}
export function timing({prefill,decode,gap,budget}){return{phased:prefill+budget*decode+gap,full:prefill+Math.max(0,budget-1)*decode+gap,phasedCalls:budget,fullCalls:Math.max(0,budget-1)};}
export function memoryBudget({params=4.022491,bits=16,length=4096,batch=1,layers=36,heads=8,dim=128,activation=2,capacity=16,safety=.1}){
  const weights=params*1e9*bits/8/2**30,kv=kvBytes({layers,batch,heads,length,dim,bytes:bits/8})/2**30,reserve=capacity*safety;
  return{weights,kv,activation,reserve,total:weights+kv+activation+reserve,capacity};
}
