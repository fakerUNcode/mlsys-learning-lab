import {defineConfig} from '@playwright/test';
// 测试只访问自有本地静态服务，不触碰生产网站或原模型运行。
export default defineConfig({testDir:'tests/browser',fullyParallel:false,workers:1,timeout:45000,
  use:{baseURL:'http://127.0.0.1:4173',headless:true},reporter:[['list'],['json',{outputFile:'test-results/browser-results.json'}]]});
