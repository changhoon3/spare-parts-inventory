// Chart.js 그림. 값·이름·색은 전부 인자로 받는다 (그룹 정보는 /api/overview).
window.Charts = (() => {
  const made = {};
  const C = () => window.CONTENT;
  const rgba = (hex, a) => {
    const n = parseInt(hex.slice(1), 16);
    return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${a})`;
  };
  const draw = (id, config) => {
    if (made[id]) made[id].destroy();
    made[id] = new Chart(document.getElementById(id), config);
    return made[id];
  };

  // 사분면 배경을 그룹 색으로 옅게 칠하고 "그룹 이름 → 모델 이름" 라벨을 붙이는 플러그인
  const quadrants = (groups, margin) => ({
    id: "quadrants",
    beforeDatasetsDraw(chart) {
      const { ctx, chartArea: a, scales: { x, y } } = chart;
      const x0 = x.getPixelForValue(0), y0 = y.getPixelForValue(0);
      ctx.save();
      for (const g of groups) {
        const left = g.side.x > 0 ? x0 : a.left, right = g.side.x > 0 ? a.right : x0;
        const top = g.side.y > 0 ? a.top : y0, bottom = g.side.y > 0 ? y0 : a.bottom;
        ctx.fillStyle = rgba(g.color, 0.10);
        ctx.fillRect(left, top, right - left, bottom - top);
        ctx.fillStyle = "#333";
        ctx.font = "bold 13px 'Malgun Gothic', sans-serif";
        ctx.textAlign = g.side.x > 0 ? "right" : "left";
        ctx.textBaseline = g.side.y > 0 ? "top" : "bottom";
        const tx = g.side.x > 0 ? right - 8 : left + 8, ty = g.side.y > 0 ? top + 6 : bottom - 6;
        ctx.fillText(`${g.title} → ${g.model_name}`, tx, ty);
      }
      // |값| < margin 띠 (경계) 회색
      ctx.fillStyle = "rgba(0,0,0,0.04)";
      const xm = [x.getPixelForValue(-margin), x.getPixelForValue(margin)];
      const ym = [y.getPixelForValue(margin), y.getPixelForValue(-margin)];
      ctx.fillRect(xm[0], a.top, xm[1] - xm[0], a.bottom - a.top);
      ctx.fillRect(a.left, ym[0], a.right - a.left, ym[1] - ym[0]);
      ctx.restore();
    },
  });

  const axes = () => ({
    x: { title: { display: true, text: `${C().axes.xAxis}  (${C().axes.xLow} | ${C().axes.xHigh})` },
         ticks: { display: false }, grid: { display: false } },
    y: { title: { display: true, text: `${C().axes.yAxis}  (${C().axes.yLow} ↓ | ↑ ${C().axes.yHigh})` },
         ticks: { display: false }, grid: { display: false } },
  });
  const tip = (ctx) => { const p = ctx.raw; return `${p.part} / ${p.site}`; };

  function testScatter(id, points, groups, margin, changedOnly) {
    const shown = changedOnly ? points.filter((p) => p.changed) : points;
    const byKey = Object.fromEntries(groups.map((g) => [g.key, g]));
    const train = { label: C().test.legendTrain, data: shown.map((p) => ({ ...p, x: p.tx, y: p.ty })),
                    backgroundColor: "rgba(150,150,150,0.35)", pointRadius: 2 };
    const tests = groups.map((g) => {
      const pts = shown.filter((p) => p.test_key === g.key && p.x !== null);
      return { label: g.title, data: pts, backgroundColor: rgba(g.color, 0.8),
               borderColor: pts.map((p) => (p.changed ? "#000" : rgba(g.color, 0.8))),
               borderWidth: pts.map((p) => (p.changed ? 2 : 0)), pointRadius: pts.map((p) => (p.changed ? 4 : 2.5)) };
    });
    return draw(id, {
      type: "scatter", data: { datasets: [train, ...tests] }, plugins: [quadrants(groups, margin)],
      options: { animation: false, maintainAspectRatio: false, scales: axes(),
                 plugins: { tooltip: { callbacks: { label: (ctx) => {
                   const p = ctx.raw;
                   return `${p.part} / ${p.site}: ${byKey[p.train_key].title} → ${(byKey[p.test_key] || {}).title || C().test.noDemand}`;
                 } } } } },
    });
  }

  function groupChart(id, byGroup, groups, fmt) {
    const byKey = Object.fromEntries(groups.map((g) => [g.key, g]));
    const labels = byGroup.map((g) => byKey[g.key].title);
    const T = C().test;
    return draw(id, {
      data: { labels, datasets: [
        { type: "bar", label: T.proposed, data: byGroup.map((g) => g.total_cost),
          backgroundColor: byGroup.map((g) => rgba(byKey[g.key].color, 0.85)), yAxisID: "y" },
        { type: "bar", label: T.copy, data: byGroup.map((g) => g.baseline_cost),
          backgroundColor: "rgba(120,120,120,0.45)", yAxisID: "y" },
        { type: "bar", label: T.standard, data: byGroup.map((g) => g.baselines?.standard?.total_cost ?? null),
          backgroundColor: "rgba(123,63,181,0.75)", yAxisID: "y" },
        { type: "line", label: T.fill, data: byGroup.map((g) => g.mean_fill_rate * 100), showLine: false,
          pointRadius: 22, pointStyle: "line", borderColor: "#000", borderWidth: 3, yAxisID: "y1" },
        { type: "line", label: T.target, data: byGroup.map((g) => g.target_fill_mean * 100), showLine: false,
          pointRadius: 22, pointStyle: "line", borderColor: "#c62828", borderWidth: 3, yAxisID: "y1" },
      ] },
      options: { animation: false, maintainAspectRatio: false,
        scales: { y: { title: { display: true, text: C().common.won }, ticks: { callback: (v) => fmt.int(v) } },
                  y1: { position: "right", min: 50, max: 100, title: { display: true, text: "%" },
                        grid: { drawOnChartArea: false } } },
        plugins: { tooltip: { callbacks: { label: (c) => `${c.dataset.label}: ${c.dataset.yAxisID === "y1"
          ? fmt.pct(c.raw / 100) : fmt.won(c.raw)}` } } } },
    });
  }

  return { testScatter, groupChart, rgba };
})();
