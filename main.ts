// undervisited-radar-agent — Roblox 爆款周排名预测
// 思路：模拟器按"档案"生成日访问。可复盘出三类强规律——
//   1) 成熟游戏(n>=7)里 领龄>=60 / 尖峰比>=8 / 尾段<0.55峰值 三种形态 0 爆款；
//   2) 爆款集中在"平滑爬坡"档案（近三日水位 600-1200、尖峰比 2-8、尾段托住峰值）；
//   3) 整周爆款数由平台漂移决定（成熟游戏平均相对斜率 drm）。
// 因此：门控筛档案 -> 分人群逻辑回归给概率 -> 周级计数模型定输出条数 k -> 无爆款周输出空列表。
const MODEL = {
  mature: { bias: -4.639839112752394, names: ["l3","spr","tail","up","age","fav","ses","g3","dg","t3","cv","spr2","half2"],
    w: [0.8882394487446873,0.33234302105029745,-0.32430386769606945,0.06413568830901521,0.6047284071773419,1.605779844532123,1.150277390520291,0.20132009729892314,1.6084262587011968,0.8187877705017949,2.035432142193736,-0.5939456728047554,1.6044779323319447],
    lo: [250,1.0765306122448979,0.7023076923076923,0.5,7,0.0061571125265392785,1.8,0.8061674008810573,0.11842975903614457,0.1796130117779024,0.09896451950176802,1.0162355531095213,0.8109452736318408],
    hi: [2286.6666666666665,6.80672268907563,0.9987864077669902,1,58,0.15384615384615385,49.8,2.6740654205607477,0.9403897623148467,0.6189417518897288,1.0312072362915348,1.555984555984556,5.906103286384977] },
  young: { bias: -4.900216168979621, names: ["l3","ses","fav","up","age","f3r","dg","spr2","t3","n"],
    w: [-0.5307441381196526,0.9277853036460223,1.144942708540153,0.9073874631173117,-0.3045390440141391,2.0081326400743853,0.7351036602561839,2.048704878594772,0.4659467563039838,-0.3045390440141391],
    lo: [201.33333333333334,8.2,0.030183208119151178,0,1,0.6229898074745187,0.060461702127659576,1.0214046822742475,0.3838531854022748,1],
    hi: [2699,37.6,0.14642451759364358,1,6,1.5139784946236559,0.9101160031225605,3,1,6] }
};
const COUNT_A = -5.37, COUNT_B = 46.0;          // rate = sigmoid(COUNT_A + COUNT_B*drm)
const EMPTY_W = 0.10, EMPTY_T = 0.015;          // s = drm + EMPTY_W*(plat-1) < EMPTY_T -> 空列表

function sigmoid(z) { return 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z)))); }

function median(a) {
  const s = a.slice().sort(function (p, q) { return p - q; });
  const n = s.length;
  return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
}

// 剔掉发布前的补零，只保留真实活跃窗口
function realWindow(d) {
  let z = 0;
  while (z < d.length && d[z] === 0) z++;
  return z > 0 ? d.slice(z) : d.slice();
}

// 窗口内相对斜率：斜率 * n / 总和，与窗口长度和体量无关
function slopeRel(r) {
  const n = r.length, s = r.reduce(function (a, b) { return a + b; }, 0);
  if (s <= 0 || n < 3) return 0;
  const xm = (n - 1) / 2, mean = s / n;
  let num = 0, den = 0;
  for (let i = 0; i < n; i++) { num += (i - xm) * (r[i] - mean); den += (i - xm) * (i - xm); }
  return den === 0 ? 0 : (num / den) * n / s;
}

function sumRange(r, a, b) { let s = 0; for (let i = Math.max(0, a); i < Math.min(b, r.length); i++) { s += r[i]; } return s; }

function features(g) {
  const r = realWindow(g.daily_visits), n = r.length;
  const s = sumRange(r, 0, n);
  const mx = Math.max.apply(null, r), base = median(r) || 1;
  const l3 = sumRange(r, n - 3, n) / 3;
  const p6 = n >= 6 ? sumRange(r, n - 6, n - 3) / 3
                    : (n > 3 ? sumRange(r, 0, n - 3) / (n - 3) : l3);
  const f3 = sumRange(r, 0, 3) / 3;
  const mean = s / n;
  let varSum = 0;
  for (let i = 0; i < n; i++) { varSum += (r[i] - mean) * (r[i] - mean); }
  const sd = Math.sqrt(varSum / n);
  const half = n >> 1;
  const firstSum = sumRange(r, 0, half), secondSum = sumRange(r, half, n);
  let ups = 0;
  for (let i = 0; i + 1 < n; i++) { if (r[i + 1] >= r[i]) ups++; }
  return {
    n: n, age: g.days_since_release, v: g.visits, l3: l3, spr: mx / base,
    up: n > 1 ? ups / (n - 1) : 0.5,
    tail: mx > 0 ? sumRange(r, n - 2, n) / 2 / mx : 1,
    fav: g.visits > 0 ? g.favorites / g.visits : 0,
    ses: g.avg_session_min,
    cv: mean > 0 ? sd / mean : 0,
    dg: (g.visits + 30 * l3 * (p6 > 0 ? l3 / p6 : 3)) / 1e5,
    f3r: f3 > 0 ? l3 / f3 : 3,
    g3: p6 > 0 ? l3 / p6 : 3,
    t3: s > 0 ? sumRange(r, n - 3, n) / s : 0,
    spr2: l3 > 0 ? mx / l3 : 99,
    half2: firstSum > 0 ? secondSum / firstSum : 3
  };
}

function gatePass(f) {
  if (f.n <= 6) return f.l3 >= 200 && f.ses >= 8 && f.fav >= 0.03;
  return f.age <= 60 && f.spr < 8 && f.tail >= 0.7 && f.l3 >= 250 && f.up >= 0.5;
}

function probOf(f, pop) {
  const m = MODEL[pop];
  let z = m.bias;
  for (let j = 0; j < m.names.length; j++) {
    const v = f[m.names[j]];
    z += m.w[j] * ((v - m.lo[j]) / (m.hi[j] - m.lo[j]));
  }
  return sigmoid(z);
}

function predict(snapshot) {
  const games = snapshot.games || [];
  const elig = games.filter(function (g) { return g.visits < 25000; });
  // 周级统计：成熟(发行>=20天)合格游戏的平均相对斜率 = 平台漂移 drm
  const est = elig.filter(function (g) { return g.days_since_release >= 20; });
  let drm = 0;
  if (est.length > 0) {
    let acc = 0;
    for (const g of est) { acc += slopeRel(realWindow(g.daily_visits)); }
    drm = acc / est.length;
  }
  let late = 0, early = 0;
  for (const g of games) {
    const d = g.daily_visits;
    const half = Math.max(1, Math.floor(d.length / 2));
    for (let i = half; i < d.length; i++) { late += d[i]; }
    for (let i = 0; i < half; i++) { early += d[i]; }
  }
  const plat = early > 0 ? late / early : 1;
  const rows = elig.map(function (g) { const f = features(g); return { id: g.id, f: f, p: gatePass(f) ? probOf(f, f.n <= 6 ? "young" : "mature") : 0 }; });
  const count = sigmoid(COUNT_A + COUNT_B * drm) * rows.length;
  const s = drm + EMPTY_W * (plat - 1);
  if (s < EMPTY_T || rows.length === 0) return { ranked: [] };
  let k = Math.min(10, Math.max(1, Math.floor(count + 0.5)));
  if (!Number.isFinite(k)) k = 1;
  rows.sort(function (a, b) { return b.p - a.p; });
  return { ranked: rows.slice(0, k).map(function (r) { return r.id; }) };
}

async function main() {
  const fs = typeof require === "function" ? require("fs") : await import("fs");
  const path = typeof require === "function" ? require("path") : await import("path");
  let targets = [];
  if (fs.existsSync(process.env.MAKEFUN_INPUT_DIR || "/input") && fs.statSync(process.env.MAKEFUN_INPUT_DIR || "/input").isDirectory()) {
    for (const f of fs.readdirSync(process.env.MAKEFUN_INPUT_DIR || "/input")) { if (f.endsWith(".in")) targets.push({ src: (process.env.MAKEFUN_INPUT_DIR || "/input") + "/" + f, id: f.slice(0, -3) }); }
  } else if (fs.existsSync(process.env.MAKEFUN_INPUT_DIR || "/input")) {
    const b = path.basename(String(process.argv[2] || process.env.MAKEFUN_INPUT_DIR || "/input"), ".in");
    targets.push({ src: String(process.argv[2] || process.env.MAKEFUN_INPUT_DIR || "/input"), id: b });
  }
  for (const t of targets) {
    let snapshot;
    try { snapshot = JSON.parse(fs.readFileSync(t.src, "utf8")); }
    catch (e) { snapshot = { snapshot_date: "", games: [] }; }
    const out = predict(snapshot);
    if (!fs.existsSync(process.env.MAKEFUN_OUTPUT_DIR || "/output")) fs.mkdirSync(process.env.MAKEFUN_OUTPUT_DIR || "/output", { recursive: true });
    fs.writeFileSync((process.env.MAKEFUN_OUTPUT_DIR || "/output") + "/" + t.id + ".out", JSON.stringify(out));
  }
}
main();