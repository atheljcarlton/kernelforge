'use strict';

const $ = id => document.getElementById(id);
const PALETTE = {
  naive: '#38bdf8',
  tiled: '#818cf8',
  winner: '#34d399',
  cublas: '#f59e0b',
};

let selectedBench = null;
let selectedSearch = null;
let selectedEval = null;
let pollingBench = false;
let pollingSearch = false;

function toast(message, isError = false) {
  const el = $('toast');
  el.textContent = message;
  el.className = isError ? 'error' : '';
  el.style.display = 'block';
  clearTimeout(window.toastTimer);
  window.toastTimer = setTimeout(() => { el.style.display = 'none'; }, 5000);
}

function fmt(n, dec = 1) {
  return typeof n === 'number' && Number.isFinite(n)
    ? n.toLocaleString(undefined, { maximumFractionDigits: dec, minimumFractionDigits: dec })
    : '—';
}

function fmtSci(n) {
  if (typeof n !== 'number' || !Number.isFinite(n)) return '—';
  return n === 0 ? '0.00e+0' : n.toExponential(2);
}

function fmtCi(ci) {
  if (!ci || typeof ci.point !== 'number') return '—';
  return `${fmt(ci.point, 2)}× [${fmt(ci.ci95_low, 2)}, ${fmt(ci.ci95_high, 2)}]`;
}

async function api(path, opts) {
  const res = await fetch(path, opts);
  const data = await res.json();
  if (!res.ok) throw Error(data.error || `HTTP ${res.status}`);
  return data;
}

function makeEnvRow(label, value) {
  const row = document.createElement('div');
  row.className = 'env-row';
  const k = document.createElement('span');
  k.textContent = label;
  const v = document.createElement('strong');
  v.textContent = value || 'Not detected';
  row.append(k, v);
  return row;
}

async function loadEnvironment() {
  try {
    const env = (await api('/api/health')).environment;
    $('runtimeState').textContent = env.benchmark_compiled ? 'CUDA binary ready' : 'Build required';
    $('runtimeDot').className = env.benchmark_compiled ? 'dot' : 'dot warn';

    const list = $('envList');
    list.replaceChildren(
      makeEnvRow('Python', env.python),
      makeEnvRow('CUDA compiler', env.nvcc?.split('\n').at(-1)),
      makeEnvRow('GPU', env.nvidia_smi),
      makeEnvRow('Platform', env.platform),
      makeEnvRow('CUDA binary', env.benchmark_compiled ? 'Compiled' : 'Missing'),
    );

    const t = env.telemetry;
    if (t) {
      $('gpuName').textContent = t.name;
      $('deviceBadge').textContent = `${t.name} · Driver ${t.driver_version}`;
      $('gpuMeta').textContent = `Driver ${t.driver_version} · ${t.pstate}`;
      $('gpuClocks').textContent = `${fmt(t.graphics_clock_mhz, 0)} / ${fmt(t.memory_clock_mhz, 0)} MHz`;
      $('gpuLoad').textContent = `${fmt(t.temperature_c, 0)}°C · ${fmt(t.power_draw_w, 1)}W · Util ${fmt(t.utilization_gpu_pct, 0)}% · ${fmt(t.memory_used_mib, 0)}/${fmt(t.memory_total_mib, 0)} MiB`;
    } else if (env.nvidia_smi) {
      const gpuTitle = env.nvidia_smi.split(',')[0];
      $('gpuName').textContent = gpuTitle;
      $('deviceBadge').textContent = gpuTitle;
    } else {
      $('gpuName').textContent = 'No GPU detected';
      $('deviceBadge').textContent = 'CPU-only mode';
    }
  } catch (e) {
    $('runtimeState').textContent = 'Disconnected';
    $('runtimeDot').className = 'dot err';
    toast(`Runtime: ${e.message}`, true);
  }
}

function resultByName(run, name) {
  return run.results.find(r => r.kernel === name);
}

function updatePeakSummary() {
  const candidates = [];
  if (selectedBench) {
    for (const m of selectedBench.measurements) {
      const tiled = resultByName(m, 'tiled');
      if (tiled) candidates.push({ gf: tiled.gflops, label: `Fixed tiled · N=${m.size}` });
    }
  }
  if (selectedSearch && selectedSearch.winner && selectedSearch.winner.gflops) {
    candidates.push({
      gf: selectedSearch.winner.gflops,
      label: `${selectedSearch.winner.candidate.key} · N=${selectedSearch.size}`,
    });
  }
  if (selectedEval && selectedEval.evaluations) {
    for (const ev of selectedEval.evaluations) {
      if (typeof ev.gflops === 'number') {
        candidates.push({
          gf: ev.gflops,
          label: `${selectedEval.frozen_candidate.key} · N=${ev.size}`,
        });
      }
    }
  }
  if (candidates.length) {
    candidates.sort((a, b) => b.gf - a.gf);
    $('peak').textContent = fmt(candidates[0].gf, 0);
    $('peakSub').textContent = candidates[0].label;
  }
}

function drawChart() {
  const canvas = $('chart');
  const rect = canvas.getBoundingClientRect();
  if (rect.width < 10) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.floor(rect.width * dpr);
  canvas.height = Math.floor(rect.height * dpr);
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);
  const w = rect.width;
  const h = rect.height;
  ctx.clearRect(0, 0, w, h);

  // Merge available sizes from baseline benchmark and holdout evaluation
  const sizeSet = new Set();
  const series = { naive: new Map(), tiled: new Map(), winner: new Map(), cublas: new Map() };

  if (selectedBench && selectedBench.measurements) {
    for (const m of selectedBench.measurements) {
      sizeSet.add(m.size);
      for (const k of ['naive', 'tiled', 'cublas']) {
        const r = resultByName(m, k);
        if (r && Number.isFinite(r.gflops)) series[k].set(m.size, r.gflops);
      }
    }
  }
  if (selectedEval && selectedEval.evaluations) {
    for (const ev of selectedEval.evaluations) {
      // Plot power-of-two sizes primarily, or all if no baseline
      if (!selectedBench || (ev.size & (ev.size - 1)) === 0) {
        sizeSet.add(ev.size);
        if (Number.isFinite(ev.gflops)) series.winner.set(ev.size, ev.gflops);
        if (ev.reference?.tiled?.gflops) series.tiled.set(ev.size, ev.reference.tiled.gflops);
        if (ev.reference?.cublas?.gflops) series.cublas.set(ev.size, ev.reference.cublas.gflops);
      }
    }
  }

  const sizes = Array.from(sizeSet).sort((a, b) => a - b);
  if (!sizes.length) {
    $('chartEmpty').style.display = 'flex';
    return;
  }
  $('chartEmpty').style.display = 'none';

  const allVals = [];
  for (const map of Object.values(series)) {
    for (const v of map.values()) allVals.push(v);
  }
  const maxVal = Math.max(...allVals, 10) * 1.12;
  const pad = { left: 58, right: 20, top: 16, bottom: 32 };
  const xPos = idx => pad.left + (sizes.length === 1 ? 0.5 : idx / (sizes.length - 1)) * (w - pad.left - pad.right);
  const yPos = v => h - pad.bottom - (v / maxVal) * (h - pad.top - pad.bottom);

  ctx.font = '11px "JetBrains Mono", monospace';
  for (let i = 0; i <= 4; i++) {
    const val = (maxVal * i) / 4;
    const yy = yPos(val);
    ctx.strokeStyle = '#1e2530';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(pad.left, yy);
    ctx.lineTo(w - pad.right, yy);
    ctx.stroke();
    ctx.fillStyle = '#6b788a';
    ctx.textAlign = 'right';
    ctx.fillText(fmt(val, 0), pad.left - 10, yy + 4);
  }

  ctx.textAlign = 'center';
  ctx.fillStyle = '#8b97a8';
  sizes.forEach((n, idx) => ctx.fillText(String(n), xPos(idx), h - 10));

  for (const key of ['naive', 'tiled', 'cublas', 'winner']) {
    const pts = [];
    sizes.forEach((n, idx) => {
      if (series[key].has(n)) pts.push({ x: xPos(idx), y: yPos(series[key].get(n)) });
    });
    if (!pts.length) continue;
    ctx.beginPath();
    ctx.strokeStyle = PALETTE[key];
    ctx.lineWidth = key === 'winner' ? 2.8 : 2.1;
    ctx.lineJoin = 'round';
    pts.forEach((p, idx) => (idx ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)));
    ctx.stroke();
    for (const p of pts) {
      ctx.beginPath();
      ctx.fillStyle = PALETTE[key];
      ctx.arc(p.x, p.y, key === 'winner' ? 4.2 : 3.4, 0, Math.PI * 2);
      ctx.fill();
    }
  }
}

function renderBenchmark(doc) {
  selectedBench = doc;
  const tbody = $('resultsTable');
  tbody.replaceChildren();
  for (const run of doc.measurements) {
    const tr = document.createElement('tr');
    const naive = resultByName(run, 'naive');
    const tiled = resultByName(run, 'tiled');
    const blas = resultByName(run, 'cublas');
    const sp = naive.ms / tiled.ms;
    const ok = run.results.every(r => r.correct);
    const cols = [
      String(run.size),
      `${fmt(naive.ms, 3)} ms`,
      `${fmt(tiled.ms, 3)} ms`,
      `${fmt(blas.ms, 3)} ms`,
      `${fmt(sp, 2)}×`,
      ok ? 'PASS' : 'FAIL',
    ];
    cols.forEach((val, idx) => {
      const td = document.createElement('td');
      td.textContent = val;
      if (idx === 5) td.className = ok ? 'good' : 'bad';
      tr.append(td);
    });
    tbody.append(tr);
  }
  $('correctness').textContent = doc.all_correct ? 'ALL PASS' : 'FAILED';
  $('correctness').className = `kpi-val mono ${doc.all_correct ? 'good' : 'bad'}`;
  $('runInfo').textContent = `Run ${doc.id} · ${doc.preset} · dist=${doc.dist || 'deterministic'} · ${new Date(doc.created_at).toLocaleString()}`;
  $('exportBtn').disabled = false;
  updatePeakSummary();
  drawChart();
}

function renderSearch(doc) {
  selectedSearch = doc;
  const win = doc.winner;
  $('searchWinner').textContent = win ? win.candidate.key : 'No valid kernel';
  if (win) {
    const gf = win.gflops ? `${fmt(win.gflops, 1)} GF/s` : '';
    $('searchWinnerInfo').textContent = `${fmt(win.median_ms, 4)} ms · ${gf} · N=${doc.size}`;
  } else {
    $('searchWinnerInfo').textContent = 'All tested variants failed validation';
  }

  const ciT = win?.speedup_vs_tiled_ci95;
  const ciB = win?.speedup_vs_cublas_ci95;
  $('searchSpeedup').textContent = doc.speedup_vs_tiled ? `${fmt(doc.speedup_vs_tiled, 2)}×` : '—';
  $('searchSpeedupCi').textContent = ciT ? `95% CI [${fmt(ciT.ci95_low, 2)}×, ${fmt(ciT.ci95_high, 2)}×]` : 'Median ratio';
  $('searchBlas').textContent = doc.speedup_vs_cublas ? `${fmt(doc.speedup_vs_cublas, 3)}×` : '—';
  $('searchBlasCi').textContent = ciB ? `95% CI [${fmt(ciB.ci95_low, 3)}×, ${fmt(ciB.ci95_high, 3)}×]` : 'Fraction of cuBLAS';

  const tbody = $('searchRows');
  tbody.replaceChildren();
  for (const trial of doc.trials) {
    const tr = document.createElement('tr');
    const regsOcc = typeof trial.num_regs === 'number' && typeof trial.theoretical_occupancy === 'number'
      ? `${trial.num_regs}r / ${fmt(trial.theoretical_occupancy * 100, 0)}%`
      : '—';
    const cols = [
      String(trial.trial),
      trial.candidate.key,
      trial.correct ? fmt(trial.ms, 4) : '—',
      trial.correct ? `${fmt(trial.gflops, 1)} GF/s` : '—',
      regsOcc,
      trial.correct ? fmtSci(trial.cpu_fp64_max_abs_error ?? trial.max_abs_error) : '—',
      trial.correct ? 'PASS' : 'INVALID',
    ];
    cols.forEach((val, idx) => {
      const td = document.createElement('td');
      td.textContent = val;
      if (idx === 6) td.className = trial.correct ? 'good' : 'bad';
      tr.append(td);
    });
    tbody.append(tr);
  }
  $('searchProgress').textContent = `Run ${doc.id} · ${doc.family || 'shared'} (${doc.policy || 'surrogate'}) · ${doc.valid_count}/${doc.budget} valid · dist=${doc.dist || 'deterministic'} · seed=${doc.seed}`;
  $('searchExport').disabled = false;
  updatePeakSummary();
}

function renderEval(doc) {
  selectedEval = doc;
  const tbody = $('evalRows');
  tbody.replaceChildren();
  for (const ev of doc.evaluations) {
    const tr = document.createElement('tr');
    const ok = ev.correct !== false;
    const cols = [
      String(ev.size),
      `${fmt(ev.median_ms, 4)} ms`,
      `${fmt(ev.gflops ?? (2 * ev.size ** 3 / (ev.median_ms * 1e6)), 1)} GF/s`,
      ev.speedup_vs_tiled_ci95 ? fmtCi(ev.speedup_vs_tiled_ci95) : `${fmt(ev.speedup_vs_tiled, 2)}×`,
      ev.speedup_vs_cublas_ci95 ? fmtCi(ev.speedup_vs_cublas_ci95) : `${fmt(ev.speedup_vs_cublas, 3)}×`,
      fmtSci(ev.cpu_fp64_max_abs_error ?? ev.max_abs_error),
      ok ? 'PASS' : 'FAIL',
    ];
    cols.forEach((val, idx) => {
      const td = document.createElement('td');
      td.textContent = val;
      if (idx === 6) td.className = ok ? 'good' : 'bad';
      tr.append(td);
    });
    tbody.append(tr);
  }
  $('evalMeta').textContent = `Frozen winner ${doc.frozen_candidate.key} (from search ${doc.search_id}) · dist=${doc.dist || 'deterministic'} · interleaved=${doc.interleaved_blocks || 0}`;
  $('evalExport').disabled = false;
  updatePeakSummary();
  drawChart();
}

async function refreshAll() {
  try {
    const [bench, opts, evals] = await Promise.all([
      api('/api/results'),
      api('/api/optimizations'),
      api('/api/evaluations'),
    ]);
    if (bench.runs.length) renderBenchmark(bench.runs[0]);
    if (opts.runs.length) renderSearch(opts.runs[0]);
    if (evals.runs.length) renderEval(evals.runs[0]);
  } catch (e) {
    toast(e.message, true);
  }
}

async function runBaseline() {
  if (pollingBench) return;
  pollingBench = true;
  $('runBtn').disabled = true;
  $('runText').textContent = 'Running…';
  $('runIcon').textContent = '◌';
  try {
    const job = await api('/api/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ preset: $('preset').value, iterations: 30 }),
    });
    for (;;) {
      await new Promise(r => setTimeout(r, 1100));
      const cur = await api(`/api/jobs/${job.id}`);
      if (cur.status === 'complete') {
        await refreshAll();
        toast('Baseline CUDA benchmark saved.');
        break;
      }
      if (cur.status === 'error') throw Error(cur.error);
    }
  } catch (e) {
    toast(e.message, true);
  } finally {
    pollingBench = false;
    $('runBtn').disabled = false;
    $('runText').textContent = 'Run Baseline';
    $('runIcon').textContent = '▶';
  }
}

async function runSearch() {
  if (pollingSearch) return;
  pollingSearch = true;
  $('searchBtn').disabled = true;
  $('searchBtn').textContent = 'Searching…';
  try {
    const family = $('searchFamily').value;
    const maxBudget = family === 'shared' ? 18 : (family === 'regtile' ? 32 : 50);
    const budget = Math.min(Number($('searchBudget').value), maxBudget);
    const job = await api('/api/optimize', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        size: Number($('searchSize').value),
        family,
        policy: $('searchPolicy').value,
        dist: $('searchDist').value,
        budget,
        iterations: 20,
        interleaved: 5,
        seed: 42,
      }),
    });
    for (;;) {
      await new Promise(r => setTimeout(r, 1100));
      const cur = await api(`/api/jobs/${job.id}`);
      if (cur.status === 'complete') {
        await refreshAll();
        toast('Kernel search completed and saved.');
        break;
      }
      if (cur.status === 'error') throw Error(cur.error);
      const lastKey = cur.last?.candidate?.key ? ` · latest ${cur.last.candidate.key}` : '';
      $('searchProgress').textContent = `Evaluating ${cur.progress || 0}/${cur.total || budget}${lastKey}`;
    }
  } catch (e) {
    toast(e.message, true);
    $('searchProgress').textContent = `Stopped: ${e.message}`;
  } finally {
    pollingSearch = false;
    $('searchBtn').disabled = false;
    $('searchBtn').textContent = 'Run Search';
  }
}

function downloadJson(obj, filename) {
  if (!obj) return;
  const blob = new Blob([JSON.stringify(obj, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

$('runBtn').addEventListener('click', runBaseline);
$('searchBtn').addEventListener('click', runSearch);
$('exportBtn').addEventListener('click', () => downloadJson(selectedBench, `kernelforge-bench-${selectedBench?.id}.json`));
$('searchExport').addEventListener('click', () => downloadJson(selectedSearch, `kernelforge-search-${selectedSearch?.id}.json`));
$('evalExport').addEventListener('click', () => downloadJson(selectedEval, `kernelforge-eval-${selectedEval?.search_id}.json`));
window.addEventListener('resize', drawChart);

loadEnvironment();
refreshAll();
