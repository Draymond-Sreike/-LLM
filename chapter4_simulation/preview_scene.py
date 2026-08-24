"""生成第四章 Task 1 固定场景的离线 HTML 预览。

这里只展示静态场景几何和初始编组，不运行任何仿真算法。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .scenario import ScenarioConfig, build_fixed_scenario, validate_scenario


_HTML_TEMPLATE = r'''<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>第四章 B′固定场景预览</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #0b1220;
      --panel: #111b2e;
      --panel-2: #0f172a;
      --line: #293854;
      --text: #e7eefc;
      --muted: #9fb0ca;
      --cyan: #35d4d4;
      --blue: #60a5fa;
      --green: #5ee28c;
      --orange: #ffad5c;
      --red: #ff7186;
      --yellow: #f7d26a;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-width: 320px;
      background: radial-gradient(circle at 20% 0%, #182746 0%, var(--bg) 48%);
      color: var(--text);
      font: 14px/1.45 "Segoe UI", "Microsoft YaHei", sans-serif;
    }
    .app { max-width: 1440px; margin: 0 auto; padding: 18px; }
    header { display: flex; align-items: flex-start; justify-content: space-between; gap: 18px; margin-bottom: 14px; }
    h1 { margin: 0; font-size: 22px; font-weight: 600; letter-spacing: .02em; }
    .subtitle { color: var(--muted); margin-top: 4px; }
    .badges { display: flex; flex-wrap: wrap; justify-content: flex-end; gap: 6px; }
    .badge { border: 1px solid var(--line); border-radius: 999px; padding: 4px 9px; color: var(--muted); background: rgba(17,27,46,.7); white-space: nowrap; }
    .badge strong { color: var(--text); font-weight: 500; }
    .layout { display: grid; grid-template-columns: minmax(0, 1.7fr) minmax(300px, .8fr); gap: 14px; align-items: start; }
    .panel { background: linear-gradient(145deg, rgba(17,27,46,.96), rgba(15,23,42,.96)); border: 1px solid var(--line); border-radius: 12px; overflow: hidden; box-shadow: 0 12px 34px rgba(0,0,0,.18); }
    .panel-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; padding: 10px 12px; border-bottom: 1px solid var(--line); }
    .panel-head h2 { margin: 0; font-size: 14px; font-weight: 500; }
    .controls { display: flex; flex-wrap: wrap; gap: 6px; }
    button { border: 1px solid #3a4c6d; border-radius: 7px; padding: 5px 9px; color: var(--text); background: #16243d; cursor: pointer; font: inherit; }
    button:hover, button:focus-visible { background: #203454; outline: 2px solid rgba(96,165,250,.45); outline-offset: 1px; }
    .canvas-wrap { position: relative; background: #09111f; }
    canvas { display: block; width: 100%; height: 100%; }
    #scene-3d { height: min(69vh, 700px); min-height: 460px; cursor: grab; touch-action: none; }
    #scene-3d.dragging { cursor: grabbing; }
    .hint { padding: 8px 12px; color: var(--muted); border-top: 1px solid var(--line); font-size: 12px; }
    aside { display: grid; gap: 14px; }
    .mini-canvas { height: 255px; }
    .mini-note { color: var(--muted); padding: 7px 12px 10px; font-size: 12px; }
    .legend { padding: 10px 12px 12px; display: grid; gap: 7px; }
    .legend-row { display: flex; align-items: center; gap: 8px; color: var(--muted); }
    .swatch { width: 11px; height: 11px; border-radius: 50%; flex: 0 0 auto; }
    .swatch.square { border-radius: 3px; }
    .selection { margin: 0 12px 12px; min-height: 42px; padding: 8px 10px; border: 1px solid var(--line); border-radius: 8px; color: var(--muted); background: rgba(7,14,27,.6); }
    .selection strong { color: var(--text); font-weight: 500; }
    details { border-top: 1px solid var(--line); }
    summary { padding: 10px 12px; cursor: pointer; color: var(--text); }
    .assignments { display: grid; grid-template-columns: 1fr 1fr; gap: 6px 12px; padding: 0 12px 12px; color: var(--muted); font-size: 12px; }
    .assignments span { color: var(--text); }
    .footer-note { margin-top: 12px; color: var(--muted); font-size: 12px; }
    @media (max-width: 900px) {
      header { display: block; }
      .badges { justify-content: flex-start; margin-top: 10px; }
      .layout { grid-template-columns: 1fr; }
      #scene-3d { height: 58vh; min-height: 390px; }
    }
    @media (max-width: 520px) {
      .app { padding: 10px; }
      h1 { font-size: 18px; }
      .assignments { grid-template-columns: 1fr; }
      #scene-3d { min-height: 330px; }
    }
  </style>
</head>
<body>
  <main class="app">
    <header>
      <div>
        <h1>第四章 B′固定场景预览</h1>
        <div class="subtitle">Task 1：固定坐标、初始编组与圆柱障碍物（静态，不运行仿真）</div>
      </div>
      <div class="badges" aria-label="场景摘要">
        <div class="badge"><strong>3 km × 3 km</strong> 地图</div>
        <div class="badge"><strong>32</strong> 个单位</div>
        <div class="badge"><strong>8</strong> 个全高圆柱</div>
        <div class="badge"><strong>z = 0</strong> 水面</div>
      </div>
    </header>

    <div class="layout">
      <section class="panel">
        <div class="panel-head">
          <h2>可拖动 3D 主视图（初始斜俯视 2.5D）</h2>
          <div class="controls">
            <button id="reset-camera" type="button">恢复视角</button>
            <button id="toggle-labels" type="button" aria-pressed="true">隐藏编号</button>
            <button id="toggle-safety" type="button" aria-pressed="true">隐藏安全范围</button>
          </div>
        </div>
        <div class="canvas-wrap"><canvas id="scene-3d" aria-label="固定场景可拖动三维预览"></canvas></div>
        <div class="hint">拖动主视图旋转，滚轮缩放；点击单位查看坐标。右侧俯视图和侧视图方向固定。</div>
      </section>

      <aside>
        <section class="panel">
          <div class="panel-head"><h2>实时同步俯视图 X-Y</h2></div>
          <div class="canvas-wrap"><canvas id="view-xy" class="mini-canvas" aria-label="固定场景 X-Y 俯视图"></canvas></div>
          <div class="mini-note">圆柱实体、10 m 硬裕度（不可侵入）、200 m 软斥力范围（可重叠）均按水平投影显示。</div>
        </section>
        <section class="panel">
          <div class="panel-head"><h2>实时同步侧视图 X-Z</h2></div>
          <div class="canvas-wrap"><canvas id="view-xz" class="mini-canvas" aria-label="固定场景 X-Z 侧视图"></canvas></div>
          <div class="mini-note">圆柱贯穿 z = −200 m 至 z = 300 m；无人船全部位于水面。</div>
        </section>
        <section class="panel">
          <div class="panel-head"><h2>图例与当前选择</h2></div>
          <div class="legend">
            <div class="legend-row"><i class="swatch" style="background:#35d4d4"></i>我方无人机侦察兵</div>
            <div class="legend-row"><i class="swatch" style="background:#60a5fa"></i>我方无人机打击兵</div>
            <div class="legend-row"><i class="swatch" style="background:#5ee28c"></i>我方无人船</div>
            <div class="legend-row"><i class="swatch" style="background:#ffad5c"></i>敌方无人机目标</div>
            <div class="legend-row"><i class="swatch" style="background:#ff7186"></i>敌方无人船目标</div>
            <div class="legend-row"><i class="swatch square" style="background:rgba(247,210,106,.45); border:1px solid #f7d26a"></i>圆柱实体（实际障碍）</div>
            <div class="legend-row"><i class="swatch square" style="background:rgba(255,189,105,.16); border:1px dashed #ffbd69"></i>10 m 硬规划裕度（不可侵入）</div>
            <div class="legend-row"><i class="swatch square" style="background:rgba(138,180,248,.08); border:1px dashed #8ab4f8"></i>200 m 软斥力作用范围（可重叠）</div>
          </div>
          <div id="selection" class="selection" aria-live="polite">点击一个单位查看初始坐标与介质。</div>
          <details>
            <summary>冻结初始任务表</summary>
            <div id="assignments" class="assignments"></div>
          </details>
        </section>
      </aside>
    </div>
    <div class="footer-note">说明：这是场景结构预览，不代表当前已经接通动力学、KF、贪心重分配、A*、人工势场、碰撞或时间轴动画。</div>
  </main>

  <script id="scene-data" type="application/json">__SCENE_DATA__</script>
  <script>
  (() => {
    "use strict";
    const data = JSON.parse(document.getElementById("scene-data").textContent);
    const canvas3d = document.getElementById("scene-3d");
    const canvasXY = document.getElementById("view-xy");
    const canvasXZ = document.getElementById("view-xz");
    const selection = document.getElementById("selection");
    const assignments = document.getElementById("assignments");
    const state = { yaw: -0.72, pitch: 0.52, zoom: 1, labels: true, safety: true, dragging: false, selected: null };
    const DEFAULT_CAMERA = { yaw: -0.72, pitch: 0.52, zoom: 1 };
    const colors = { friendlyScout: "#35d4d4", friendlyUav: "#60a5fa", friendlyUsv: "#5ee28c", enemyUav: "#ffad5c", enemyUsv: "#ff7186", obstacle: "#f7d26a", safetyHard: "#ffbd69", safetySoft: "#8ab4f8", water: "#2d78a6", grid: "#263854", text: "#dbe7fb", muted: "#8da2c2" };
    const MAP_PAD = 30;

    function resizeCanvas(canvas) {
      const rect = canvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const width = Math.max(1, Math.round(rect.width * dpr));
      const height = Math.max(1, Math.round(rect.height * dpr));
      if (canvas.width !== width || canvas.height !== height) { canvas.width = width; canvas.height = height; }
      return { ctx: canvas.getContext("2d"), width, height, dpr };
    }
    function clamp(value, min, max) { return Math.max(min, Math.min(max, value)); }
    function cameraVisualProfile() {
      const vertical = Math.cos(state.pitch), levelThreshold = .08;
      if (vertical > levelThreshold) {
        return {
          waterFill: rgba("#5bc9e5", .16), waterStroke: rgba("#b9f2ff", .82),
          topCap: "#f7d26a", bottomCap: "#52749d", topAlpha: .82, bottomAlpha: .16,
        };
      }
      if (vertical < -levelThreshold) {
        return {
          waterFill: rgba("#314779", .25), waterStroke: rgba("#9baee0", .72),
          topCap: "#8f785d", bottomCap: "#4b73ac", topAlpha: .16, bottomAlpha: .86,
        };
      }
      return {
        waterFill: rgba("#668b9b", .14), waterStroke: rgba("#b1cbd0", .7),
        topCap: "#d2bb78", bottomCap: "#6684a4", topAlpha: .46, bottomAlpha: .46,
      };
    }
    function underwaterVisualProfile() {
      const vertical = Math.cos(state.pitch), levelThreshold = .08;
      return { immersion: clamp((-vertical - levelThreshold) / (1 - levelThreshold), 0, 1) };
    }
    function drawUnderwaterLayer(ctx, width, height) {
      const visual = underwaterVisualProfile();
      if (visual.immersion <= 0) return;
      const gradient = ctx.createLinearGradient(0, 0, 0, height);
      gradient.addColorStop(0, `rgba(67, 154, 211, ${.18 * visual.immersion})`);
      gradient.addColorStop(1, `rgba(7, 32, 92, ${.48 * visual.immersion})`);
      ctx.save();
      ctx.fillStyle = gradient;
      ctx.fillRect(0, 0, width, height);
      ctx.globalAlpha = visual.immersion;
      ctx.strokeStyle = "rgba(162, 226, 255, .18)";
      ctx.lineWidth = 1.5;
      for (let index = 0; index < 6; index++) {
        const x = width * (.08 + index * .18);
        ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x + height * .16, height); ctx.stroke();
      }
      for (let index = 0; index < 26; index++) {
        const x = ((index * 83) % 101) / 100 * width;
        const y = ((index * 47 + 19) % 101) / 100 * height;
        const radius = 1 + (index % 3) * .65;
        ctx.beginPath(); ctx.arc(x, y, radius, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(178, 231, 255, .24)"; ctx.fill();
      }
      ctx.restore();
    }
    function drawWaterVolume3d(ctx, width, height) {
      const xMin = data.map_bounds_m[0][0], xMax = data.map_bounds_m[0][1];
      const yMin = data.map_bounds_m[1][0], yMax = data.map_bounds_m[1][1];
      const zMin = data.map_bounds_m[2][0];
      const surfaceZ = 0;
      const volumeAlpha = .32;
      const waterVolume = [
        { key: "x-min", corners: [[xMin, yMin, zMin], [xMin, yMax, zMin], [xMin, yMax, surfaceZ], [xMin, yMin, surfaceZ]], fill: `rgba(32, 128, 184, ${volumeAlpha})`, stroke: "rgba(128, 220, 248, .48)" },
        { key: "x-max", corners: [[xMax, yMin, zMin], [xMax, yMin, surfaceZ], [xMax, yMax, surfaceZ], [xMax, yMax, zMin]], fill: `rgba(25, 108, 171, ${volumeAlpha * .86})`, stroke: "rgba(112, 205, 241, .42)" },
        { key: "y-min", corners: [[xMin, yMin, zMin], [xMin, yMin, surfaceZ], [xMax, yMin, surfaceZ], [xMax, yMin, zMin]], fill: `rgba(39, 148, 194, ${volumeAlpha * 1.08})`, stroke: "rgba(143, 230, 251, .52)" },
        { key: "y-max", corners: [[xMin, yMax, zMin], [xMax, yMax, zMin], [xMax, yMax, surfaceZ], [xMin, yMax, surfaceZ]], fill: `rgba(21, 96, 158, ${volumeAlpha * .84})`, stroke: "rgba(112, 205, 241, .42)" },
        { key: "bottom", corners: [[xMin, yMin, zMin], [xMax, yMin, zMin], [xMax, yMax, zMin], [xMin, yMax, zMin]], fill: `rgba(13, 69, 126, ${volumeAlpha * .78})`, stroke: "rgba(99, 187, 232, .38)" },
      ].map(face => {
        const points = face.corners.map(point => project(point, width, height));
        return { ...face, points, depth: points.reduce((sum, point) => sum + point.depth, 0) / points.length };
      });
      waterVolume.sort((a, b) => a.depth - b.depth).forEach(face => polygon(ctx, face.points, face.fill, face.stroke, 1));
    }
    function rgba(hex, alpha) {
      const value = hex.replace("#", "");
      const r = parseInt(value.slice(0, 2), 16), g = parseInt(value.slice(2, 4), 16), b = parseInt(value.slice(4, 6), 16);
      return `rgba(${r},${g},${b},${alpha})`;
    }
    function unitColor(unit) {
      if (unit.side === "enemy") return unit.platform === "uav" ? colors.enemyUav : colors.enemyUsv;
      if (unit.role === "scout") return colors.friendlyScout;
      return unit.platform === "uav" ? colors.friendlyUav : colors.friendlyUsv;
    }
    function allUnits() { return data.friendly_units.concat(data.enemy_targets); }
    function worldCenter() { return { x: 1500, y: 1500, z: 50 }; }
    function project(point, width, height) {
      const c = worldCenter(), x = point[0] - c.x, y = point[1] - c.y, z = point[2] - c.z;
      const cy = Math.cos(state.yaw), sy = Math.sin(state.yaw);
      const x1 = cy * x - sy * y, y1 = sy * x + cy * y;
      const cp = Math.cos(state.pitch), sp = Math.sin(state.pitch);
      const y2 = cp * y1 - sp * z, depth = sp * y1 + cp * z;
      const scale = Math.min(width, height) * 0.00023 * state.zoom;
      return { x: width / 2 + x1 * scale, y: height / 2 - y2 * scale, depth };
    }
    function line(ctx, points, style, width = 1, dash = []) {
      if (!points.length) return;
      ctx.save(); ctx.strokeStyle = style; ctx.lineWidth = width; ctx.setLineDash(dash); ctx.beginPath(); ctx.moveTo(points[0].x, points[0].y);
      for (let i = 1; i < points.length; i++) ctx.lineTo(points[i].x, points[i].y);
      ctx.stroke(); ctx.restore();
    }
    function polygon(ctx, points, fill, stroke = null, width = 1) {
      if (!points.length) return;
      ctx.save(); ctx.beginPath(); ctx.moveTo(points[0].x, points[0].y);
      for (let i = 1; i < points.length; i++) ctx.lineTo(points[i].x, points[i].y);
      ctx.closePath(); if (fill) { ctx.fillStyle = fill; ctx.fill(); } if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = width; ctx.stroke(); } ctx.restore();
    }
    function ring3d(obstacle, radius, z, width, height) {
      const points = [];
      for (let i = 0; i <= 32; i++) { const a = (Math.PI * 2 * i) / 32; points.push(project([obstacle.center_xy_m[0] + radius * Math.cos(a), obstacle.center_xy_m[1] + radius * Math.sin(a), z], width, height)); }
      return points;
    }
    function obstacleRanges(obstacle) {
      return [
        { key: "soft", radius: obstacle.radius_m + data.repulsion_range_m, color: colors.safetySoft, alpha: .55, dash: [2, 6], width: 1 },
        { key: "hard", radius: obstacle.radius_m + data.hard_clearance_m, color: colors.safetyHard, alpha: .95, dash: [5, 4], width: 1.5 },
        { key: "entity", radius: obstacle.radius_m, color: colors.obstacle, alpha: .95, dash: [], width: 1.5 },
      ];
    }
    function drawGrid3d(ctx, width, height) {
      for (let value = 0; value <= 3000; value += 500) {
        line(ctx, [project([value, 0, 0], width, height), project([value, 3000, 0], width, height)], rgba(colors.grid, .8), 1);
        line(ctx, [project([0, value, 0], width, height), project([3000, value, 0], width, height)], rgba(colors.grid, .8), 1);
      }
      const water = [project([0, 0, 0], width, height), project([3000, 0, 0], width, height), project([3000, 3000, 0], width, height), project([0, 3000, 0], width, height)];
      const visual = cameraVisualProfile();
      polygon(ctx, water, visual.waterFill, visual.waterStroke, 1.2);
    }
    function drawObstacle3d(ctx, obstacle, width, height) {
      const sides = [];
      for (let i = 0; i < 24; i++) {
        const a = Math.PI * 2 * i / 24, b = Math.PI * 2 * (i + 1) / 24;
        const bottom = project([obstacle.center_xy_m[0] + obstacle.radius_m * Math.cos(a), obstacle.center_xy_m[1] + obstacle.radius_m * Math.sin(a), obstacle.z_min_m], width, height);
        const bottomNext = project([obstacle.center_xy_m[0] + obstacle.radius_m * Math.cos(b), obstacle.center_xy_m[1] + obstacle.radius_m * Math.sin(b), obstacle.z_min_m], width, height);
        const top = project([obstacle.center_xy_m[0] + obstacle.radius_m * Math.cos(a), obstacle.center_xy_m[1] + obstacle.radius_m * Math.sin(a), obstacle.z_max_m], width, height);
        const topNext = project([obstacle.center_xy_m[0] + obstacle.radius_m * Math.cos(b), obstacle.center_xy_m[1] + obstacle.radius_m * Math.sin(b), obstacle.z_max_m], width, height);
        sides.push({ depth: (bottom.depth + bottomNext.depth + top.depth + topNext.depth) / 4, points: [bottom, bottomNext, topNext, top] });
      }
      sides.sort((a, b) => a.depth - b.depth).forEach((side, index) => polygon(ctx, side.points, rgba(colors.obstacle, .12 + (index % 3) * .015), rgba(colors.obstacle, .32), 1));
      const visual = cameraVisualProfile();
      polygon(ctx, ring3d(obstacle, obstacle.radius_m, obstacle.z_min_m, width, height), rgba(visual.bottomCap, visual.bottomAlpha), rgba(visual.bottomCap, .88), 1);
      polygon(ctx, ring3d(obstacle, obstacle.radius_m, obstacle.z_max_m, width, height), rgba(visual.topCap, visual.topAlpha), rgba(visual.topCap, .95), 1);
      if (state.safety) {
        obstacleRanges(obstacle).filter(range => range.key !== "entity").forEach(range => {
          line(ctx, ring3d(obstacle, range.radius, 0, width, height), rgba(range.color, range.alpha), range.width, range.dash);
        });
      }
    }
    function drawAssignments3d(ctx, width, height) {
      const friendly = Object.fromEntries(data.friendly_units.map(unit => [unit.id, unit]));
      const targets = Object.fromEntries(data.enemy_targets.map(unit => [unit.id, unit]));
      data.assignments.forEach(pair => {
        const scout = friendly[pair.scout_id], target = targets[pair.target_id];
        if (!scout || !target) return;
        line(ctx, [project(scout.position_m, width, height), project(target.position_m, width, height)], rgba(colors.text, .22), 1, [5, 6]);
      });
    }
    function drawUnit3d(ctx, unit, width, height) {
      const p = project(unit.position_m, width, height), radius = unit.side === "enemy" ? 6 : unit.role === "scout" ? 6 : 4.5;
      ctx.save(); ctx.fillStyle = unitColor(unit); ctx.globalAlpha = state.selected === unit.id ? 1 : .92; ctx.beginPath(); ctx.arc(p.x, p.y, radius, 0, Math.PI * 2); ctx.fill();
      if (state.selected === unit.id) { ctx.strokeStyle = colors.text; ctx.lineWidth = 2; ctx.stroke(); }
      if (state.labels) { ctx.font = "11px Segoe UI, Microsoft YaHei, sans-serif"; ctx.fillStyle = colors.text; ctx.fillText(unit.id, p.x + 7, p.y - 6); }
      ctx.restore();
      return p;
    }
    function draw3d() {
      const { ctx, width, height } = resizeCanvas(canvas3d); ctx.clearRect(0, 0, width, height); ctx.fillStyle = "#09111f"; ctx.fillRect(0, 0, width, height);
      drawWaterVolume3d(ctx, width, height); drawGrid3d(ctx, width, height); drawUnderwaterLayer(ctx, width, height); data.obstacles.forEach(obstacle => drawObstacle3d(ctx, obstacle, width, height)); drawAssignments3d(ctx, width, height);
      allUnits().slice().sort((a, b) => project(a.position_m, width, height).depth - project(b.position_m, width, height).depth).forEach(unit => drawUnit3d(ctx, unit, width, height));
      ctx.save();
      ctx.fillStyle = colors.muted; ctx.font = "12px Segoe UI, Microsoft YaHei, sans-serif";
      ctx.fillText(`yaw ${(state.yaw * 180 / Math.PI).toFixed(0)}°  /  pitch ${(state.pitch * 180 / Math.PI).toFixed(0)}°`, 12, 20);
      ctx.restore();
    }
    function xyScale(width, height) {
      const xSpan = data.map_bounds_m[0][1] - data.map_bounds_m[0][0];
      const ySpan = data.map_bounds_m[1][1] - data.map_bounds_m[1][0];
      return Math.min((width - MAP_PAD * 2) / xSpan, (height - MAP_PAD * 2) / ySpan);
    }
    function xyProject(point, width, height) {
      const scale = xyScale(width, height);
      return { x: MAP_PAD + (point[0] - data.map_bounds_m[0][0]) * scale, y: height - MAP_PAD - (point[1] - data.map_bounds_m[1][0]) * scale };
    }
    function xzProject(point, width, height) { const pad = 30, scale = Math.min((width - pad * 2) / 3000, (height - pad * 2) / 500); return { x: pad + point[0] * scale, y: height - pad - (point[1] + 200) * scale }; }
    function drawMapFrame(ctx, width, height, top = true) { ctx.save(); ctx.strokeStyle = colors.grid; ctx.lineWidth = 1; ctx.strokeRect(MAP_PAD, MAP_PAD, width - MAP_PAD * 2, height - MAP_PAD * 2); ctx.fillStyle = colors.muted; ctx.font = "11px Segoe UI, Microsoft YaHei, sans-serif"; ctx.fillText(top ? "x / m" : "x / m", width - 55, height - 10); if (top) ctx.fillText("y / m", 5, 34); else ctx.fillText("z / m", 5, 34); ctx.restore(); }
    function drawXY() {
      const { ctx, width, height } = resizeCanvas(canvasXY); ctx.clearRect(0, 0, width, height); ctx.fillStyle = "#09111f"; ctx.fillRect(0, 0, width, height); drawMapFrame(ctx, width, height, true);
      for (let value = 0; value <= 3000; value += 500) { const a = xyProject([value, 0], width, height), b = xyProject([value, 3000], width, height), c = xyProject([0, value], width, height), d = xyProject([3000, value], width, height); line(ctx, [a, b], rgba(colors.grid, .8), 1); line(ctx, [c, d], rgba(colors.grid, .8), 1); }
      const scale = xyScale(width, height);
      data.obstacles.forEach(obstacle => { const center = xyProject(obstacle.center_xy_m, width, height); obstacleRanges(obstacle).forEach(range => { if (!state.safety && range.key !== "entity") return; ctx.save(); ctx.beginPath(); ctx.arc(center.x, center.y, range.radius * scale, 0, Math.PI * 2); ctx.strokeStyle = rgba(range.color, range.alpha); ctx.lineWidth = range.width; ctx.setLineDash(range.dash); ctx.stroke(); ctx.restore(); }); });
      const friendly = Object.fromEntries(data.friendly_units.map(unit => [unit.id, unit])); const targets = Object.fromEntries(data.enemy_targets.map(unit => [unit.id, unit]));
      data.assignments.forEach(pair => { const a = friendly[pair.scout_id], b = targets[pair.target_id]; if (a && b) line(ctx, [xyProject(a.position_m, width, height), xyProject(b.position_m, width, height)], rgba(colors.text, .22), 1, [4, 5]); });
      allUnits().forEach(unit => { const p = xyProject(unit.position_m, width, height); ctx.save(); ctx.fillStyle = unitColor(unit); ctx.beginPath(); ctx.arc(p.x, p.y, unit.side === "enemy" ? 4.5 : 3.5, 0, Math.PI * 2); ctx.fill(); if (state.labels) { ctx.font = "9px Segoe UI, Microsoft YaHei, sans-serif"; ctx.fillStyle = colors.text; ctx.fillText(unit.id, p.x + 5, p.y - 4); } ctx.restore(); });
      ctx.save(); ctx.fillStyle = rgba(colors.water, .9); ctx.fillRect(36, height - 45, 8, 8); ctx.fillStyle = colors.muted; ctx.font = "10px Segoe UI, Microsoft YaHei, sans-serif"; ctx.fillText("水面 z=0", 49, height - 37); ctx.restore();
    }
    function drawXZ() {
      const { ctx, width, height } = resizeCanvas(canvasXZ); ctx.clearRect(0, 0, width, height); ctx.fillStyle = "#09111f"; ctx.fillRect(0, 0, width, height); drawMapFrame(ctx, width, height, false);
      const waterA = xzProject([0, 0], width, height), waterB = xzProject([3000, 0], width, height); line(ctx, [waterA, waterB], rgba(colors.water, .95), 1.5, [4, 4]);
      for (let value = 0; value <= 3000; value += 500) { const a = xzProject([value, -200], width, height), b = xzProject([value, 300], width, height); line(ctx, [a, b], rgba(colors.grid, .7), 1); }
      data.obstacles.forEach(obstacle => { const x = obstacle.center_xy_m[0], r = obstacle.radius_m; const left = xzProject([x - r, -200], width, height), right = xzProject([x + r, 300], width, height); ctx.save(); ctx.fillStyle = rgba(colors.obstacle, .22); ctx.fillRect(left.x, right.y, right.x - left.x, left.y - right.y); ctx.strokeStyle = rgba(colors.obstacle, .8); ctx.strokeRect(left.x, right.y, right.x - left.x, left.y - right.y); if (state.labels) { ctx.fillStyle = colors.muted; ctx.font = "9px Segoe UI, Microsoft YaHei, sans-serif"; ctx.fillText(obstacle.obstacle_id, left.x + 2, right.y + 12); } ctx.restore(); });
      allUnits().forEach(unit => { const p = xzProject([unit.position_m[0], unit.position_m[2]], width, height); ctx.save(); ctx.fillStyle = unitColor(unit); ctx.beginPath(); ctx.arc(p.x, p.y, unit.side === "enemy" ? 4.5 : 3.5, 0, Math.PI * 2); ctx.fill(); if (state.labels) { ctx.font = "9px Segoe UI, Microsoft YaHei, sans-serif"; ctx.fillStyle = colors.text; ctx.fillText(unit.id, p.x + 5, p.y - 4); } ctx.restore(); });
      ctx.save(); ctx.fillStyle = colors.muted; ctx.font = "10px Segoe UI, Microsoft YaHei, sans-serif"; ctx.fillText("空中 z>0", 39, 42); ctx.fillText("水下 z<0", 39, height - 38); ctx.restore();
    }
    function drawAll() { draw3d(); drawXY(); drawXZ(); }
    function showSelection(unit) { if (!unit) { selection.textContent = "点击一个单位查看初始坐标与介质。"; return; } selection.innerHTML = `<strong>${unit.id}</strong> · ${unit.side === "friendly" ? "我方" : "敌方"} ${unit.role === "scout" ? "侦察" : unit.role === "striker" ? "打击" : "目标"} · ${unit.platform.toUpperCase()} · ${unit.medium}<br>初始坐标：(${unit.position_m.map(value => Number(value).toFixed(0)).join(", ")}) m`;
    }
    function selectNearest(clientX, clientY) { const rect = canvas3d.getBoundingClientRect(), sx = (clientX - rect.left) * canvas3d.width / rect.width, sy = (clientY - rect.top) * canvas3d.height / rect.height; let nearest = null, distance = 18; allUnits().forEach(unit => { const p = project(unit.position_m, canvas3d.width, canvas3d.height), d = Math.hypot(p.x - sx, p.y - sy); if (d < distance) { distance = d; nearest = unit; } }); state.selected = nearest ? nearest.id : null; showSelection(nearest); drawAll(); }
    let down = null, dragStart = null;
    canvas3d.addEventListener("pointerdown", event => { down = { x: event.clientX, y: event.clientY }; dragStart = { x: event.clientX, y: event.clientY }; state.dragging = true; canvas3d.classList.add("dragging"); canvas3d.setPointerCapture(event.pointerId); });
    canvas3d.addEventListener("pointermove", event => { if (!state.dragging || !down) return; const dx = event.clientX - down.x, dy = event.clientY - down.y; state.yaw += dx * .009; state.pitch += dy * .009; down = { x: event.clientX, y: event.clientY }; drawAll(); });
    canvas3d.addEventListener("pointerup", event => { const moved = dragStart && Math.hypot(event.clientX - dragStart.x, event.clientY - dragStart.y) > 3; state.dragging = false; canvas3d.classList.remove("dragging"); if (!moved) selectNearest(event.clientX, event.clientY); down = null; dragStart = null; });
    canvas3d.addEventListener("pointercancel", () => { state.dragging = false; down = null; dragStart = null; canvas3d.classList.remove("dragging"); });
    canvas3d.addEventListener("wheel", event => { event.preventDefault(); state.zoom = clamp(state.zoom * (event.deltaY > 0 ? .91 : 1.1), .55, 2.2); drawAll(); }, { passive: false });
    document.getElementById("reset-camera").addEventListener("click", () => { Object.assign(state, DEFAULT_CAMERA); drawAll(); });
    document.getElementById("toggle-labels").addEventListener("click", event => { state.labels = !state.labels; event.currentTarget.textContent = state.labels ? "隐藏编号" : "显示编号"; event.currentTarget.setAttribute("aria-pressed", String(state.labels)); drawAll(); });
    document.getElementById("toggle-safety").addEventListener("click", event => { state.safety = !state.safety; event.currentTarget.textContent = state.safety ? "隐藏安全范围" : "显示安全范围"; event.currentTarget.setAttribute("aria-pressed", String(state.safety)); drawAll(); });
    data.assignments.forEach(pair => { const item = document.createElement("div"); item.innerHTML = `<span>${pair.group_id}</span> → ${pair.target_id}`; assignments.appendChild(item); });
    window.addEventListener("resize", drawAll);
    drawAll();
  })();
  </script>
</body>
</html>
'''


def _payload(config: ScenarioConfig) -> dict[str, Any]:
    def unit_payload(unit: Any) -> dict[str, Any]:
        return {
            "id": unit.unit_id,
            "side": unit.side,
            "platform": unit.platform,
            "role": unit.role,
            "group_id": unit.initial_group_id,
            "medium": unit.initial_medium,
            "position_m": list(unit.initial_position_m),
        }

    friendly = [unit_payload(unit) for unit in config.friendly_units]
    targets = [unit_payload(unit) for unit in config.enemy_targets]
    friendly_by_group: dict[str, dict[str, Any]] = {}
    for unit in friendly:
        if unit["role"] == "scout":
            friendly_by_group[unit["group_id"]] = unit
    assignments = [
        {"group_id": group_id, "scout_id": friendly_by_group[group_id]["id"], "target_id": target_id}
        for group_id, target_id in config.initial_group_targets.items()
    ]
    return {
        "map_bounds_m": [list(axis) for axis in config.map_bounds_m],
        "friendly_units": friendly,
        "enemy_targets": targets,
        "obstacles": [
            {
                "id": obstacle.obstacle_id,
                "center_xy_m": list(obstacle.center_xy_m),
                "radius_m": obstacle.radius_m,
                "z_min_m": obstacle.z_min_m,
                "z_max_m": obstacle.z_max_m,
            }
            for obstacle in config.obstacles
        ],
        "assignments": assignments,
        "hard_clearance_m": config.hard_clearance_m,
        "repulsion_range_m": config.repulsion_range_m,
    }


def build_preview_html(config: ScenarioConfig) -> str:
    """把固定场景序列化为可离线打开的静态 HTML。"""

    validate_scenario(config)
    payload = json.dumps(_payload(config), ensure_ascii=False, separators=(",", ":"))
    return _HTML_TEMPLATE.replace("__SCENE_DATA__", payload)


def write_preview(path: str | Path | None = None, random_seed: int = 20260824) -> Path:
    """生成预览文件，默认写入 ``chapter4_simulation/preview_scene.html``。"""

    target = Path(path) if path is not None else Path(__file__).with_name("preview_scene.html")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(build_preview_html(build_fixed_scenario(random_seed)), encoding="utf-8")
    return target


if __name__ == "__main__":
    print(write_preview())


__all__ = ["build_preview_html", "write_preview"]
