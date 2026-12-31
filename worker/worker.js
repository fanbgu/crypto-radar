// CryptoRadar 统一调度 Worker（Cloudflare Workers 免费版即可）
// 作用：
//   1) Cron 每分钟触发一次（Settings → Triggers → Cron Triggers 添加 `* * * * *`）
//   2) 加密盯盘：24 小时全天候，空闲且距上一轮开始 ≥2 分钟就触发下一轮（实际约 2~3 分钟一轮）
//   3) A股盯盘：交易日 09:30–11:30、13:00–15:00（北京时间）空闲且距上一轮 ≥2 分钟触发；
//      15:10 单独触发一次收盘总结（含模型重训）；节假日由脚本内部 is_trade_day 判断跳过
//   4) 手机看板“立即运行一轮”按钮：POST /run?wf=monitor|ashare（手动 A股为强制立即运行）
//
// 部署后在 Worker 的 Settings → Variables and Secrets 里加 Secret：GH_TOKEN = GitHub PAT
// 接口：
//   POST /run?wf=monitor|ashare          手动触发一轮 workflow_dispatch，返回 run_id
//   GET  /status?wf=...&after=秒&run_id= 查询最新一轮状态与步骤进度

const REPO = 'fanbgu/crypto-radar';
const WFS = { monitor: 'monitor.yml', ashare: 'ashare.yml' };
const ACTIVE_STATUS = ['in_progress', 'queued', 'waiting', 'pending', 'requested'];
const MIN_GAP_MS = 110 * 1000; // 目标 2 分钟密度；留 10 秒余量避免 cron 抖动导致漏掉下一整分钟
const CORS = {
  'Access-Control-Allow-Origin': '*',
  'Access-Control-Allow-Methods': 'GET,POST,OPTIONS',
  'Access-Control-Allow-Headers': 'Content-Type,x-command-token',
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

function isActive(run) {
  return ACTIVE_STATUS.includes(run.status);
}

async function listRuns(env, wf, perPage = 5) {
  const l = await gh(env, '/repos/' + REPO + '/actions/workflows/' + wf + '/runs?per_page=' + perPage);
  if (l.status !== 200 || !l.json) throw new Error('GitHub runs 查询失败 HTTP ' + l.status);
  return l.json.workflow_runs || [];
}

async function dispatchRun(env, wf, inputs) {
  const body = { ref: 'main' };
  if (inputs && Object.keys(inputs).length) body.inputs = inputs;
  const d = await gh(env, '/repos/' + REPO + '/actions/workflows/' + wf + '/dispatches', {
    method: 'POST',
    body: JSON.stringify(body),
  });
  const ok = d.status === 204 || d.status === 201 || d.status === 200;
  if (!ok) console.error('触发失败 ' + wf + ': HTTP ' + d.status + ' ' + (d.text || '').slice(0, 200));
  return { ok, status: d.status };
}

// --- 北京时间工具（Cloudflare 运行环境是 UTC）---
function bjNowParts() {
  const d = new Date(Date.now() + 8 * 3600 * 1000);
  const y = d.getUTCFullYear(), m = d.getUTCMonth() + 1, day = d.getUTCDate();
  return {
    key: y + '-' + String(m).padStart(2, '0') + '-' + String(day).padStart(2, '0'),
    dow: d.getUTCDay(),
    hm: d.getUTCHours() * 60 + d.getUTCMinutes(),
  };
}

function bjRunParts(run) {
  const t = Date.parse(run.created_at);
  if (!Number.isFinite(t)) return { key: '', hm: -1 };
  const d = new Date(t + 8 * 3600 * 1000);
  const y = d.getUTCFullYear(), m = d.getUTCMonth() + 1, day = d.getUTCDate();
  return {
    key: y + '-' + String(m).padStart(2, '0') + '-' + String(day).padStart(2, '0'),
    hm: d.getUTCHours() * 60 + d.getUTCMinutes(),
  };
}

// 加密：全天候，上一轮结束且距开始 ≥110 秒就开下一轮
async function triggerMonitor(env) {
  const runs = await listRuns(env, WFS.monitor, 5);
  if (runs.some(isActive)) return { ok: true, skipped: 'active' };
  const last = runs[0];
  if (last && last.created_at && Date.now() - Date.parse(last.created_at) < MIN_GAP_MS) {
    return { ok: true, skipped: 'gap' };
  }
  return dispatchRun(env, WFS.monitor);
}

// A股盘中：交易时段内同加密节奏，每 2 分钟一轮；不带 force，由脚本自身再做交易日/时段兜底
async function triggerAshareIntraday(env) {
  const runs = await listRuns(env, WFS.ashare, 5);
  if (runs.some(isActive)) return { ok: true, skipped: 'active' };
  const last = runs[0];
  if (last && last.created_at && Date.now() - Date.parse(last.created_at) < MIN_GAP_MS) {
    return { ok: true, skipped: 'gap' };
  }
  return dispatchRun(env, WFS.ashare, { mode: 'intraday', force: 'false' });
}

// A股收盘：15:10–16:00 窗口内触发一次 mode=close；当天已有 15:09 之后的运行则视为已触发
async function triggerAshareClose(env) {
  const runs = await listRuns(env, WFS.ashare, 10);
  if (runs.some(isActive)) return { ok: true, skipped: 'active' };
  const now = bjNowParts();
  const already = runs.some((r) => {
    const b = bjRunParts(r);
    return b.key === now.key && b.hm >= 15 * 60 + 9;
  });
  if (already) return { ok: true, skipped: 'done' };
  return dispatchRun(env, WFS.ashare, { mode: 'close', force: 'false' });
}

async function scheduledTick(env) {
  const bj = bjNowParts();
  const tasks = [triggerMonitor(env).catch((e) => ({ ok: false, task: 'monitor', error: String(e) }))];
  if (bj.dow >= 1 && bj.dow <= 5) {
    const intraday = (570 <= bj.hm && bj.hm <= 690) || (780 <= bj.hm && bj.hm <= 900); // 09:30-11:30 / 13:00-15:00
    if (intraday) {
      tasks.push(triggerAshareIntraday(env).catch((e) => ({ ok: false, task: 'ashare-intraday', error: String(e) })));
    } else if (bj.hm >= 910 && bj.hm <= 960) { // 15:10-16:00 收盘窗口
      tasks.push(triggerAshareClose(env).catch((e) => ({ ok: false, task: 'ashare-close', error: String(e) })));
    }
  }
  const results = await Promise.all(tasks);
  console.log('scheduled', JSON.stringify({ bj, results }));
  return results;
}

function dingText(content) {
  return new Response(JSON.stringify({ msgtype: 'text', text: { content } }), {
    status: 200,
    headers: { 'Content-Type': 'application/json; charset=utf-8', ...CORS },
  });
}

async function readCommandText(req) {
  const ct = (req.headers.get('content-type') || '').toLowerCase();
  if (ct.includes('application/json')) {
    const j = await req.json().catch(() => ({}));
    return String((j.text && j.text.content) || j.content || j.text || '').trim();
  }
  if (ct.includes('form')) {
    const fd = await req.formData().catch(() => null);
    if (fd) return String(fd.get('content') || fd.get('text') || '').trim();
  }
  return '';
}

async function dingStatus(env) {
  const lines = [];
  for (const [label, wf] of [['加密', WFS.monitor], ['A股', WFS.ashare]]) {
    const runs = await listRuns(env, wf, 1);
    const run = runs[0];
    if (!run) {
      lines.push(label + '：暂无运行记录');
      continue;
    }
    const st = await buildStatus(env, run);
    const when = run.created_at ? new Date(Date.parse(run.created_at) + 8 * 3600 * 1000).toISOString().slice(5, 16).replace('T', ' ') : '';
    lines.push(`${label}：${st.step || st.status || '-'}（${when}）`);
  }
  return 'CryptoRadar 状态\n' + lines.join('\n');
}

async function handleDingTalk(req, env, url) {
  if (req.method === 'GET') {
    return json({ ok: true, usage: 'POST /dingtalk?token=COMMAND_TOKEN，发送“运行加密 / 运行A股 / 状态 / 帮助”' });
  }
  if (req.method !== 'POST') return json({ ok: false, error: 'method not allowed' }, 405);
  const token = url.searchParams.get('token') || req.headers.get('x-command-token') || '';
  if (!env.COMMAND_TOKEN || token !== env.COMMAND_TOKEN) {
    return json({ ok: false, error: 'invalid command token' }, 403);
  }
  if (!env.GH_TOKEN) return dingText('Worker 未配置 GH_TOKEN，无法触发工作流。');

  const text = await readCommandText(req);
  const cmd = text.replace(/^@\S+\s*/, '').trim();
  if (!cmd || /帮助|help|命令/i.test(cmd)) {
    return dingText('CryptoRadar 命令：\n1. 运行加密 / 加密巡检\n2. 运行A股 / A股巡检\n3. 状态\n说明：A股手动触发为强制立即运行；若已有任务在执行，会提示跳过。');
  }
  if (/状态|进度|status/i.test(cmd)) {
    try {
      return dingText(await dingStatus(env));
    } catch (e) {
      return dingText('状态查询失败：' + String(e).slice(0, 120));
    }
  }

  let market = '';
  if (/加密|币|crypto|btc/i.test(cmd)) market = 'crypto';
  if (/a股|A股|股票|cn|ashare/i.test(cmd)) market = market ? 'both' : 'cn';
  if (/运行|刷新|巡检|立即|run/i.test(cmd) && market) {
    const targets = market === 'both' ? [['加密', WFS.monitor, undefined], ['A股', WFS.ashare, { mode: 'intraday', force: 'true' }]]
      : market === 'cn' ? [['A股', WFS.ashare, { mode: 'intraday', force: 'true' }]]
      : [['加密', WFS.monitor, undefined]];
    const outs = [];
    for (const [label, wf, inputs] of targets) {
      const runs = await listRuns(env, wf, 3);
      if (runs.some(isActive)) {
        outs.push(label + '已有任务运行中，未重复触发');
        continue;
      }
      const d = await dispatchRun(env, wf, inputs);
      outs.push(d.ok ? label + '巡检已触发，约 10~30 秒后开始执行' : label + '触发失败 HTTP ' + d.status);
    }
    return dingText('CryptoRadar\n' + outs.join('\n'));
  }
  return dingText('未识别命令。可发送：运行加密、运行A股、状态、帮助。');
}

function b64ToText(b64) {
  const bin = atob(String(b64 || '').replace(/\s+/g, ''));
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new TextDecoder('utf-8').decode(bytes);
}

function textToB64(text) {
  const bytes = new TextEncoder().encode(text);
  let bin = '';
  for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
  return btoa(bin);
}

const POS_PATH = 'reports/manual_positions.json';

function cleanPositions(input) {
  const arr = Array.isArray(input) ? input : [];
  const num = (v) => {
    const n = Number(v);
    return Number.isFinite(n) ? n : 0;
  };
  const out = [];
  for (const r of arr) {
    if (!r || typeof r !== 'object') continue;
    const market = r.market === 'cn' ? 'cn' : (r.market === 'crypto' ? 'crypto' : '');
    const symbol = String(r.symbol || '').trim().slice(0, 24);
    if (!market || !symbol) continue;
    out.push({
      market,
      symbol,
      name: String(r.name || symbol).trim().slice(0, 24),
      direction: Number(r.direction) < 0 ? -1 : 1,
      entry: num(r.entry),
      qty: num(r.qty),
      stop: num(r.stop),
      tp1: num(r.tp1),
      note: String(r.note || '').slice(0, 80),
      active: r.active === false ? false : true,
    });
    if (out.length >= 60) break;
  }
  return out;
}

async function handlePositions(req, env, url) {
  const token = url.searchParams.get('token') || req.headers.get('x-command-token') || '';
  if (!env.COMMAND_TOKEN || token !== env.COMMAND_TOKEN) {
    return json({ ok: false, error: 'invalid command token' }, 403);
  }
  if (!env.GH_TOKEN) return json({ ok: false, error: 'Worker 未配置 GH_TOKEN' }, 500);

  if (req.method === 'GET') {
    const r = await gh(env, '/repos/' + REPO + '/contents/' + POS_PATH + '?t=' + Date.now());
    if (r.status === 404) return json({ ok: true, positions: [] });
    if (r.status !== 200 || !r.json) return json({ ok: false, error: '读取持仓文件失败 HTTP ' + r.status }, 502);
    let data = null;
    try { data = JSON.parse(b64ToText(r.json.content)); } catch (e) { data = null; }
    const positions = Array.isArray(data) ? data : ((data && data.positions) || []);
    return json({ ok: true, positions, sha: r.json.sha });
  }

  if (req.method === 'POST') {
    let body = null;
    try { body = await req.json(); } catch (e) { body = null; }
    if (!body || !Array.isArray(body.positions)) return json({ ok: false, error: '请提交 {"positions":[...]}' }, 400);
    const positions = cleanPositions(body.positions);
    for (let attempt = 0; attempt < 2; attempt++) {
      const cur = await gh(env, '/repos/' + REPO + '/contents/' + POS_PATH + '?t=' + Date.now());
      const sha = cur.status === 200 && cur.json ? cur.json.sha : null;
      const put = await gh(env, '/repos/' + REPO + '/contents/' + POS_PATH, {
        method: 'PUT',
        body: JSON.stringify({
          message: 'chore: 更新手动持仓 [skip ci]',
          content: textToB64(JSON.stringify({ updated_at: new Date(Date.now() + 8 * 3600 * 1000).toISOString().slice(0, 19).replace('T', ' '), positions }, null, 2)),
          ...(sha ? { sha } : {}),
          branch: 'main',
        }),
      });
      if (put.status === 200 || put.status === 201) return json({ ok: true, count: positions.length });
      if (put.status !== 409) return json({ ok: false, error: '保存失败 HTTP ' + put.status + ' ' + (put.text || '').slice(0, 160) }, 502);
    }
    return json({ ok: false, error: '保存冲突，请重试' }, 409);
  }
  return json({ ok: false, error: 'method not allowed' }, 405);
}

export default {
  async scheduled(event, env, ctx) {
    ctx.waitUntil(scheduledTick(env));
  },
  async fetch(req, env) {
    if (req.method === 'OPTIONS') return new Response(null, { status: 204, headers: CORS });
    const u = new URL(req.url);
    if (u.pathname === '/health') return json({ ok: true, ts: Date.now() });
    if (u.pathname === '/dingtalk') return handleDingTalk(req, env, u);
    if (u.pathname === '/positions') return handlePositions(req, env, u);
    const wf = WFS[u.searchParams.get('wf') || ''];
    if (!wf) return json({ ok: false, error: 'wf 参数只能是 monitor 或 ashare' }, 400);
    if (!env.GH_TOKEN) return json({ ok: false, error: 'Worker 未配置 GH_TOKEN Secret' }, 500);

    if (u.pathname === '/run' && req.method === 'POST') {
      // 免 Token 代理只允许来自本看板页面（GitHub Pages）或本地调试；无 Origin 的脚本/curl 仍允许
      const origin = req.headers.get('Origin') || '';
      if (origin && origin !== 'https://fanbgu.github.io' && !origin.startsWith('http://localhost') && !origin.startsWith('http://127.0.0.1')) {
        return json({ ok: false, error: '当前来源不允许触发巡检' }, 403);
      }
      const before = await gh(env, '/repos/' + REPO + '/actions/workflows/' + wf + '/runs?per_page=1');
      const prevId = (before.json && before.json.workflow_runs && before.json.workflow_runs[0] && before.json.workflow_runs[0].id) || 0;
      // 手机看板手动“立即运行一轮”：A股强制运行，不受交易时段/冷却限制
      const inputs = wf === WFS.ashare ? { mode: 'intraday', force: 'true' } : undefined;
      const d = await dispatchRun(env, wf, inputs);
      if (!d.ok) {
        return json({ ok: false, error: 'GitHub 触发失败 ' + d.status }, 502);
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