/**
 * 构建入口：把真实章节、直接引用的资料和源文件导出为静态阅读快照。
 * 以仓库文件为唯一原文来源，教学摘要由 src/chapters.mjs 单独维护。
 * 输入：MLSYS_SOURCE_ROOT 可覆盖仓库根目录；默认 website 的父目录。
 * 输出：dist 中按文件哈希命名的内容、目录及离线数学依赖，不执行原实验。
 * 文件写入属于单次构建事务，请不要在同一目录并发构建。
 */
import fs from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';
import {fileURLToPath} from 'node:url';
import {Marked} from 'marked';
import katex from 'katex';
import {chapters,units} from '../src/chapters.mjs';
const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..');
const repo=path.resolve(process.env.MLSYS_SOURCE_ROOT||path.join(root,'..'));
const dist=path.join(root,'dist');
// 删除旧快照后重建，避免移出课程的材料仍留在公开静态目录中被旧 URL 访问。
await fs.rm(dist,{recursive:true,force:true});
await fs.mkdir(dist,{recursive:true});
for (const name of ['index.html','app.js','widgets.js','models.js','styles.css'])
  await fs.copyFile(path.join(root,'src',name),path.join(dist,name));
const allowed=['learning/','reports/','plan/','benchmarks/','scripts/'];
const sourceFiles=new Map(),index={},warnings=[];let mathCount=0;
const key=p=>crypto.createHash('sha256').update(p).digest('hex').slice(0,20);
const esc=v=>String(v).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const slash=p=>p.split(path.sep).join('/');
function sourcePath(from,link){
  let target=link.split('#')[0];try{target=decodeURIComponent(target);}catch{return null;}
  if(target.startsWith('file://'))target=target.slice(7);
  if(/^[a-z]+:/i.test(target)||!target)return null;
  const abs=path.isAbsolute(target)?target:path.resolve(repo,path.dirname(from),target),rel=slash(path.relative(repo,abs));
  if(rel.startsWith('../')||(!allowed.some(a=>rel.startsWith(a))&&!['README.md','Infra Introduction.md'].includes(rel)))return null;
  return rel;
}
async function add(p){
  if(sourceFiles.has(p))return;
  try{const stat=await fs.stat(path.join(repo,p));if(!stat.isFile()||stat.size>4_000_000)return;
    if(!/\.(md|py|cpp|hpp|h|json|txt|sh)$/.test(p)&&!p.endsWith('CMakeLists.txt'))return;
    let raw=await fs.readFile(path.join(repo,p),'utf8');
    // 快照展示保留复现相对路径，隐藏与教学无关的个人缓存位置。
    raw=raw.replaceAll(repo,'[仓库根目录]').replace(/\/home\/[^/\s"']+\/\.cache\/huggingface\/[^\s"']+/g,'[本机模型缓存目录]');
    sourceFiles.set(p,raw);index[p]=key(p);
  }catch{}
}
async function seed(dir){for(const entry of await fs.readdir(path.join(repo,dir),{withFileTypes:true})){if(entry.name.startsWith('.')||entry.name==='__pycache__')continue;const p=slash(path.join(dir,entry.name));if(entry.isDirectory())await seed(p);else await add(p);}}
for(const c of chapters)await seed(`learning/batches/${c.source}`);
// 仅加入章节原文直接链接的本地资料，不递归采集整仓库、虚拟环境或模型权重。
for(const [p,raw] of [...sourceFiles])if(p.endsWith('.md')){
  for(const match of raw.matchAll(/\[[^\]]*\]\(([^\n)]+)\)/g)){const target=sourcePath(p,match[1].replace(/^<|>$/g,''));if(target)await add(target);}
}
await fs.cp(path.join(root,'assets'),path.join(dist,'assets'),{recursive:true});
await fs.mkdir(path.join(dist,'content'),{recursive:true});
await fs.mkdir(path.join(dist,'assets','source'),{recursive:true});
function math(text,display){mathCount++;
  // 原笔记这一句把 Unicode 不等号放进 text，KaTeX 会按数学关系符解析。
  // 仅将说明语改为等价中文；原始 Markdown 保留不变，数学表达式不改。
  text=text.replaceAll('\\text{筛除v≠目标的零项}','\\text{筛除非目标词元的零项}');
  try{return katex.renderToString(text,{displayMode:display,throwOnError:true,strict:'ignore',trust:false});}catch(error){warnings.push({type:'math',source:currentPath,message:error.message});return `<pre class="math-fallback">${esc(text)}</pre>`;}}
let currentPath='';
const marked=new Marked({gfm:true,breaks:false,extensions:[
  {name:'displayMath',level:'block',start:src=>src.indexOf('$$'),tokenizer(src){const m=/^\$\$\s*\n?([\s\S]*?)\$\$(?:\n|$)/.exec(src);if(m)return{type:'displayMath',raw:m[0],text:m[1]};},renderer:token=>math(token.text,true)},
  {name:'inlineMath',level:'inline',start:src=>src.indexOf('$'),tokenizer(src){const m=/^\$(?!\$)((?:\\.|[^$\n])+?)\$(?!\$)/.exec(src);if(m)return{type:'inlineMath',raw:m[0],text:m[1]};},renderer:token=>math(token.text,false)},
],renderer:{
  link(token){const label=this.parser.parseInline(token.tokens);if(token.href.startsWith('#'))return `<span>${label}</span>`;const target=sourcePath(currentPath,token.href);
    if(target&&index[target])return `<a href="#/file/${encodeURIComponent(target)}">${label}</a>`;
    if(/^https?:\/\//.test(token.href))return `<a href="${esc(token.href)}" target="_blank" rel="noopener noreferrer">${label} ↗</a>`;
    return `<span title="原仓库引用：${esc(token.href)}">${label}</span>`;
  },
  image(token){const target=sourcePath(currentPath,token.href);if(target&&/\.(svg|png|jpg|jpeg|webp)$/.test(target))return `<img src="assets/source/${key(target)}${path.extname(target)}" alt="${esc(token.text||'章节示意图')}" loading="lazy">`;return `<small>原笔记插图：${esc(token.text||'外部插图')}（本快照未引入远程图片）</small>`;},
  code(token){return `<pre class="${token.lang==='mermaid'?'diagram-source':''}"><code>${esc(token.text)}</code></pre>`;},
}});
// 将原笔记直接使用的本地图片作为资产复制，路径由哈希约束到发布目录。
for(const [p,raw] of sourceFiles)if(p.endsWith('.md'))for(const m of raw.matchAll(/!\[[^\]]*\]\(([^\n)]+)\)/g)){const target=sourcePath(p,m[1]);if(target&&/\.(svg|png|jpg|jpeg|webp)$/.test(target)){try{await fs.copyFile(path.join(repo,target),path.join(dist,'assets/source',key(target)+path.extname(target)));}catch{warnings.push({type:'image',source:p,target});}}}
for(const [p,raw] of sourceFiles){currentPath=p;const kind=p.endsWith('.md')?'notes':'code';const html=kind==='notes'?marked.parse(raw):null;await fs.writeFile(path.join(dist,'content',key(p)+'.json'),JSON.stringify({path:p,kind,raw,html}));}
const enriched=chapters.map(c=>({...c,files:[...sourceFiles.keys()].filter(p=>p.startsWith(`learning/batches/${c.source}/`)).sort((a,b)=>a.endsWith('/README.md')?-1:b.endsWith('/README.md')?1:a.localeCompare(b)).map(p=>({key:index[p],label:p.split(`/${c.source.split('/').pop()}/`)[1]||path.basename(p),kind:p.endsWith('.md')?'notes':'code'}))}));
await fs.writeFile(path.join(dist,'curriculum.json'),JSON.stringify({schemaVersion:1,scope:'T01–T19',builtAt:new Date().toISOString(),units,chapters:enriched}));
await fs.writeFile(path.join(dist,'files-index.json'),JSON.stringify(index));
await fs.cp(path.join(root,'node_modules/katex/dist'),path.join(dist,'assets/katex'),{recursive:true});
await fs.copyFile(path.join(root,'node_modules/dompurify/dist/purify.min.js'),path.join(dist,'assets/purify.min.js'));
await fs.copyFile(path.join(root,'node_modules/dompurify/LICENSE'),path.join(dist,'assets/dompurify-LICENSE.txt'));
await fs.copyFile(path.join(root,'node_modules/katex/LICENSE'),path.join(dist,'assets/katex-LICENSE.txt'));
const result={chapters:enriched.length,originalFiles:sourceFiles.size,mathRendered:mathCount,warnings};
await fs.writeFile(path.join(root,'build-report.json'),JSON.stringify(result,null,2)+'\n');
console.log(JSON.stringify({...result,warnings:warnings.length}));
