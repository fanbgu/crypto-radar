// CryptoRadar 运行中转（Cloudflare Worker 免费版即可）
// 作用：让公开的手机看板能安全地触发 GitHub Actions，并读取实时进度。
// 部署后在 Worker 的 Settings → Variables and Secrets 里加 Secret：GH_TOKEN = 你的 GitHub PAT（建议细粒度、只给本仓库 Actions: Read and write）
// 高频巡检：在 Worker 的 Settings → Triggers → Cron Triggers 添加 `* * * * *`（每分钟检查一次；
// 只有上一轮已结束才触发新的一轮，避免排队，实际每约 2~3 分钟跑一轮加密盯盘）。
//
// 接口：
//   POST /run?wf=monitor|ashare          触发一轮 workflow_dispatch，返回 run_id
//   GET  /status?wf=...&after=秒&run_id= 查询最新一轮状态与步骤进度

const REPO = 'fanbgu/crypto-radar';
const WFS = { monitor: 'monitor.yml', ashare: 'ashare.yml' };
const CORS = {
  'Access-Control-Allow-Origin': '*',
  'Access-Control-Allow-Methods': 'GET,POST,OPTIONS',
  'Access-Control-Allow-Headers': 'Content-Type',
};

function json(obj, status = 200) {
  return new Response(JSON.stringify(obj), {
    status,
    headers: { 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store', ...CORS },
  });
}

async function gh(env, path, opts = {}) {
  const r = await fetch('https://api.github.com' + path, {
    ...opts,
    headers: {
      Authorization: 'Bearer ' + env.GH_TOKEN,
      Accept: 'application/vnd.github+json',
      'User-Agent': 'crypto-radar-worker',
      'Content-Type': 'application/json',
      ...(opts.headers || {}),
    },
  });
  const t = await r.text();
  let j = null;
  try { j = t ? JSON.parse(t) : null; } catch (e) {}
  return { status: r.status, json: j, text: t };
}

async function buildStatus(env, run) {
  if (!run) return { ok: true, status: null };
  if (run.status === 'completed') {
    return {
      ok: true, status: 'completed', conclusion: run.conclusion, percent: 100,
      step: run.conclusion === 'success' ? '完成' : '失败',
      run_id: run.id, html_url: run.html_url,
    };
  }
  let percent = run.status === 'in_progress' ? 15 : 5;
  let step = run.status === 'in_progress' ? '正在启动…' : '排队等待 runner…';
  let done = 0, total = 0;
  if (run.status === 'in_progress') {
    const jr = await gh(env, '/repos/' + REPO + '/actions/runs/' + run.id + '/jobs');
    const jobs = (jr.json && jr.json.jobs) || [];
    const all = [];
    let cur = '';
    for (const jb of jobs) {
      for (const s of (jb.steps || [])) {
        all.push(s);
        if (s.status === 'in_progress') cur = s.name || cur;
      }
    }
    total = all.length;
    done = all.filter((s) => s.status === 'completed').length;
    if (total) percent = Math.round(10 + 85 * done / total);
    step = cur ? ('运行中：' + cur) : (total && done >= total ? '收尾中…' : '运行中…');
  }
  return {
    ok: true, status: run.status, conclusion: run.conclusion, percent, step,
    steps_done: done, steps_total: total, run_id: run.id, html_url: run.html_url,
  };
}

// 高频巡检：Cron 每分钟调用；上一轮 monitor 还在排队/运行则跳过，空闲才触发新的一轮
async function triggerMonitor(env) {
  if (!env.GH_TOKEN) {
    console.error('GH_TOKEN secret 未配置，无法定时触发');
    return { ok: false, error: 'missing GH_TOKEN' };
  }
  const l = await gh(env, '/repos/' + REPO + '/actions/workflows/' + WFS.monitor + '/runs?per_page=5');
  const runs = (l.json && l.json.workflow_runs) || [];
  const active = runs.some((x) => ['in_progress', 'queued', 'waiting', 'pending', 'requested'].includes(x.status));
  if (active) return { ok: true, skipped: true };
  const d = await gh(env, '/repos/' + REPO + '/actions/workflows/' + WFS.monitor + '/dispatches', {
    method: 'POST',
    body: JSON.stringify({ ref: 'main' }),
  });
  const ok = d.status === 204 || d.status === 201 || d.status === 200;
  if (!ok) console.error('定时触发 monitor 失败: HTTP ' + d.status + ' ' + (d.text || '').slice(0, 200));
  return { ok, status: d.status };
}

export default {
  async scheduled(event, env, ctx) {
    ctx.waitUntil(triggerMonitor(env));
  },
  async fetch(req, env) {
    if (req.method === 'OPTIONS') return new Response(null, { status: 204, headers: CORS });
    const u = new URL(req.url);
    const wf = WFS[u.searchParams.get('wf') || ''];
    if (!wf) return json({ ok: false, error: 'wf 参数只能是 monitor 或 ashare' }, 400);
    if (!env.GH_TOKEN) return json({ ok: false, error: 'Worker 未配置 GH_TOKEN Secret' }, 500);

    if (u.pathname === '/run' && req.method === 'POST') {
      const before = await gh(env, '/repos/' + REPO + '/actions/workflows/' + wf + '/runs?per_page=1');
      const prevId = (before.json && before.json.workflow_runs && before.json.workflow_runs[0] && before.json.workflow_runs[0].id) || 0;
      const d = await gh(env, '/repos/' + REPO + '/actions/workflows/' + wf + '/dispatches', {
        method: 'POST',
        body: JSON.stringify({ ref: 'main' }),
      });
      if (d.status !== 204 && d.status !== 201 && d.status !== 200) {
        return json({ ok: false, error: 'GitHub 触发失败 ' + d.status + ' ' + (d.text || '').slice(0, 160) }, 502);
      }
      let run = null;
      for (let i = 0; i < 8; i++) {
        await new Promise((r) => setTimeout(r, 1500));
        const l = await gh(env, '/repos/' + REPO + '/actions/workflows/' + wf + '/runs?event=workflow_dispatch&per_page=5');
        const arr = (l.json && l.json.workflow_runs) || [];
        run = arr.find((x) => x.id > prevId) || null;
        if (run) break;
      }
      return json({ ok: true, run_id: run ? run.id : null, html_url: run ? run.html_url : null });
    }

    if (u.pathname === '/status' && req.method === 'GET') {
      const rid = u.searchParams.get('run_id');
      if (rid) {
        const r = await gh(env, '/repos/' + REPO + '/actions/runs/' + rid);
        if (r.status === 200 && r.json) return json(await buildStatus(env, r.json));
        return json({ ok: false, error: '查询运行 #' + rid + ' 失败 ' + r.status }, 502);
      }
      const after = parseInt(u.searchParams.get('after') || '0', 10) * 1000;
      const l = await gh(env, '/repos/' + REPO + '/actions/workflows/' + wf + '/runs?per_page=8');
      if (l.status !== 200 || !l.json) return json({ ok: false, error: 'GitHub 查询失败 ' + l.status }, 502);
      const runs = l.json.workflow_runs || [];
      let run = runs.find((x) => x.created_at && Date.parse(x.created_at) >= after - 5000);
      if (!run) run = runs.find((x) => x.status === 'in_progress' || x.status === 'queued') || runs[0];
      return json(await buildStatus(env, run));
    }

    return json({ ok: false, error: 'not found' }, 404);
  },
};