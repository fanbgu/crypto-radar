# 部署「运行中转」（让看板按钮点一下就直接跑 + 进度条）

GitHub Pages 是纯静态网页，不能直接触发 Actions；需要一个免费中转替它带令牌调用 GitHub。
推荐 **Cloudflare Worker**（免费、无需绑卡，每天 10 万次请求额度，这里一次巡检只用十几次）。

## 一、建 Worker（手机或电脑浏览器都行）

1. 打开 https://dash.cloudflare.com 注册/登录（邮箱即可）。
2. 左侧 **Compute (Workers) → Workers & Pages → Create → Create Worker**，名字随意如 `crypto-radar-run`，点 Deploy。
3. 点 **Edit code（编辑代码）**，把本仓库 `worker/worker.js` 的全部内容粘贴进去覆盖，点右上 **Deploy**。
4. 回到 Worker 页面 → **Settings → Variables and Secrets → Add**：
   - 类型选 **Secret**，名称 `GH_TOKEN`，值填你的 GitHub PAT（建议新建一个 **Fine-grained token**：只选仓库 `fanbgu/crypto-radar`，权限只给 **Actions: Read and write**；旧的 classic PAT 也能用但不推荐）。
5. 记下 Worker 地址：`https://crypto-radar-run.<你的子域>.workers.dev`。

## 二、把地址填进看板

在手机看板上点 **「▶ 立即运行一轮」**，第一次会弹窗让你粘贴上面的 Worker 地址，保存后以后就直接用了。
（想固定写死：把 `radar.py` 里 `RUN_UI_JS` 的 `var RUN_API='';` 改成你的地址，重新生成看板并推送即可。）

## 三、进度条说明

- 点击按钮 → 弹窗/进度条：`正在触发云端巡检… → 排队等待 runner… → 运行中：<当前步骤> (3/7) → ✅ 本轮巡检完成，正在刷新看板…`
- 完成后自动刷新看板数据；失败会显示红色原因。
- 定时任务（每 5 分钟）照常自动跑，不受影响。

## 接口（自测用）

- `POST https://<worker>/run?wf=monitor`（或 `wf=ashare`）→ `{"ok":true,"run_id":123,...}`
- `GET  https://<worker>/status?wf=monitor&run_id=123` → `{"ok":true,"status":"in_progress","percent":52,"step":"运行中：...","steps_done":4,"steps_total":7}`