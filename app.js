(() => {
  const models = window.DIGIT_MODELS;
  if (!models) {
    document.getElementById("arch-info").textContent =
      "Error: weights.js not loaded. Run train_models.py first.";
    return;
  }

  // --- DOM elements ---
  const drawCanvas = document.getElementById("draw-canvas");
  const drawCtx = drawCanvas.getContext("2d", { willReadFrequently: true });
  const previewCanvas = document.getElementById("preview-canvas");
  const previewCtx = previewCanvas.getContext("2d");
  const placeholder = document.getElementById("canvas-placeholder");
  const undoBtn = document.getElementById("undo-btn");
  const clearBtn = document.getElementById("clear-btn");
  const brushSlider = document.getElementById("brush-size");
  const brushVal = document.getElementById("brush-size-val");
  const archInfo = document.getElementById("arch-info");
  const heroDigit = document.getElementById("hero-digit");
  const heroConf = document.getElementById("hero-conf");
  const heroLatency = document.getElementById("hero-latency");
  const compareLegend = document.getElementById("compare-legend");
  const probList = document.getElementById("prob-list");
  const modeButtons = document.querySelectorAll(".mode-btn");

  // Offscreen canvases for MNIST-style 28x28 centering
  const cropCanvas = document.createElement("canvas");
  const cropCtx = cropCanvas.getContext("2d");
  const smallCanvas = document.createElement("canvas");
  smallCanvas.width = 28;
  smallCanvas.height = 28;
  const smallCtx = smallCanvas.getContext("2d", { willReadFrequently: true });

  let mode = "cnn"; // 'cnn' | 'mlp' | 'compare'
  let isDrawing = false;
  let lastPoint = null;
  let hasInk = false;
  const history = [];
  const MAX_HISTORY = 25;

  // Initialize accuracy badges
  document.getElementById("cnn-acc-badge").textContent =
    `${(models.cnn.accuracy * 100).toFixed(1)}%`;
  document.getElementById("mlp-acc-badge").textContent =
    `${(models.mlp.accuracy * 100).toFixed(1)}%`;

  // Build 0-9 probability rows
  const rowEls = [];
  for (let d = 0; d < 10; d++) {
    const row = document.createElement("div");
    row.className = "prob-row";
    row.innerHTML = `
      <span class="prob-digit">${d}</span>
      <div class="prob-bars">
        <div class="prob-track" data-track="primary">
          <div class="prob-fill single" data-fill="primary"></div>
        </div>
        <div class="prob-track thin" data-track="secondary" style="display:none">
          <div class="prob-fill mlp" data-fill="secondary"></div>
        </div>
      </div>
      <span class="prob-pct">0.0%</span>
    `;
    probList.appendChild(row);
    rowEls.push({
      row,
      primaryTrack: row.querySelector('[data-track="primary"]'),
      primaryFill: row.querySelector('[data-fill="primary"]'),
      secondaryTrack: row.querySelector('[data-track="secondary"]'),
      secondaryFill: row.querySelector('[data-fill="secondary"]'),
      pct: row.querySelector(".prob-pct"),
    });
  }

  // --- Canvas setup ---
  function resetCanvas() {
    drawCtx.fillStyle = "#000000";
    drawCtx.fillRect(0, 0, drawCanvas.width, drawCanvas.height);
    previewCtx.fillStyle = "#000000";
    previewCtx.fillRect(0, 0, 28, 28);
    hasInk = false;
    placeholder.classList.remove("hidden");
    resetPredictions();
  }

  function saveSnapshot() {
    if (history.length >= MAX_HISTORY) history.shift();
    history.push(drawCtx.getImageData(0, 0, drawCanvas.width, drawCanvas.height));
    undoBtn.disabled = history.length === 0;
  }

  function undo() {
    if (history.length === 0) return;
    const prev = history.pop();
    drawCtx.putImageData(prev, 0, 0);
    undoBtn.disabled = history.length === 0;
    const input = preprocessCanvas();
    if (!input) {
      hasInk = false;
      placeholder.classList.remove("hidden");
      previewCtx.fillStyle = "#000000";
      previewCtx.fillRect(0, 0, 28, 28);
      resetPredictions();
    } else {
      hasInk = true;
      placeholder.classList.add("hidden");
      classifyAndRender(input);
    }
  }

  function getCanvasPoint(e) {
    const rect = drawCanvas.getBoundingClientRect();
    const scaleX = drawCanvas.width / rect.width;
    const scaleY = drawCanvas.height / rect.height;
    return {
      x: (e.clientX - rect.left) * scaleX,
      y: (e.clientY - rect.top) * scaleY,
    };
  }

  function drawStroke(from, to) {
    drawCtx.strokeStyle = "#ffffff";
    drawCtx.fillStyle = "#ffffff";
    drawCtx.lineWidth = Number(brushSlider.value);
    drawCtx.lineCap = "round";
    drawCtx.lineJoin = "round";

    drawCtx.beginPath();
    drawCtx.moveTo(from.x, from.y);
    drawCtx.lineTo(to.x, to.y);
    drawCtx.stroke();
  }

  // --- MNIST-style preprocessing (bounding-box crop + 20x20 scale + CoM centering in 28x28) ---
  function preprocessCanvas() {
    const w = drawCanvas.width;
    const h = drawCanvas.height;
    const img = drawCtx.getImageData(0, 0, w, h).data;

    let minX = w, minY = h, maxX = -1, maxY = -1;
    for (let y = 0; y < h; y++) {
      const rowOff = y * w * 4;
      for (let x = 0; x < w; x++) {
        if (img[rowOff + x * 4] > 12) {
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
        }
      }
    }

    if (maxX < minX || maxY < minY) return null;

    const bw = maxX - minX + 1;
    const bh = maxY - minY + 1;
    const scale = 20 / Math.max(bw, bh);
    const scaledW = Math.max(1, Math.round(bw * scale));
    const scaledH = Math.max(1, Math.round(bh * scale));

    cropCanvas.width = scaledW;
    cropCanvas.height = scaledH;
    cropCtx.fillStyle = "#000000";
    cropCtx.fillRect(0, 0, scaledW, scaledH);
    cropCtx.imageSmoothingEnabled = true;
    cropCtx.imageSmoothingQuality = "high";
    cropCtx.drawImage(drawCanvas, minX, minY, bw, bh, 0, 0, scaledW, scaledH);

    // Compute center of mass of the scaled 20x20 glyph
    const cropData = cropCtx.getImageData(0, 0, scaledW, scaledH).data;
    let mass = 0, sumX = 0, sumY = 0;
    for (let y = 0; y < scaledH; y++) {
      for (let x = 0; x < scaledW; x++) {
        const val = cropData[(y * scaledW + x) * 4];
        mass += val;
        sumX += x * val;
        sumY += y * val;
      }
    }

    const cx = mass > 0 ? sumX / mass : scaledW / 2;
    const cy = mass > 0 ? sumY / mass : scaledH / 2;

    const offsetX = Math.round(13.5 - cx);
    const offsetY = Math.round(13.5 - cy);

    smallCtx.fillStyle = "#000000";
    smallCtx.fillRect(0, 0, 28, 28);
    smallCtx.drawImage(cropCanvas, offsetX, offsetY);

    // Render to visible 28x28 preview
    previewCtx.drawImage(smallCanvas, 0, 0);

    // Extract normalized Float32Array [0, 1]
    const finalData = smallCtx.getImageData(0, 0, 28, 28).data;
    const input = new Float32Array(784);
    for (let i = 0; i < 784; i++) {
      input[i] = finalData[i * 4] / 255.0;
    }
    return input;
  }

  // --- Neural Network Inference ---
  function softmax(logits) {
    let max = -Infinity;
    for (let i = 0; i < logits.length; i++) {
      if (logits[i] > max) max = logits[i];
    }
    const exps = new Float32Array(logits.length);
    let sum = 0;
    for (let i = 0; i < logits.length; i++) {
      const e = Math.exp(logits[i] - max);
      exps[i] = e;
      sum += e;
    }
    for (let i = 0; i < logits.length; i++) {
      exps[i] /= sum;
    }
    return exps;
  }

  function predictMLP(input784) {
    let x = input784;
    const layers = models.mlp.layers;
    for (let l = 0; l < layers.length; l++) {
      const { W, b } = layers[l];
      const outLen = b.length;
      const inLen = x.length;
      const out = new Float32Array(outLen);
      const isLast = l === layers.length - 1;
      for (let i = 0; i < outLen; i++) {
        const wi = W[i];
        let sum = b[i];
        for (let j = 0; j < inLen; j++) {
          sum += wi[j] * x[j];
        }
        out[i] = !isLast && sum < 0 ? 0 : sum;
      }
      x = out;
    }
    return softmax(x);
  }

  function conv2dRelu(input, inC, H, W, conv) {
    const outC = conv.b.length;
    const oh = H - 2;
    const ow = W - 2;
    const out = new Float32Array(outC * oh * ow);
    const weights = conv.W;
    const bias = conv.b;

    for (let oc = 0; oc < outC; oc++) {
      const bVal = bias[oc];
      const wOc = weights[oc];
      const outBase = oc * oh * ow;
      for (let r = 0; r < oh; r++) {
        for (let c = 0; c < ow; c++) {
          let sum = bVal;
          for (let ic = 0; ic < inC; ic++) {
            const wIc = wOc[ic];
            const inBase = ic * H * W;
            for (let kr = 0; kr < 3; kr++) {
              const rowIdx = inBase + (r + kr) * W + c;
              const wRow = wIc[kr];
              sum +=
                wRow[0] * input[rowIdx] +
                wRow[1] * input[rowIdx + 1] +
                wRow[2] * input[rowIdx + 2];
            }
          }
          out[outBase + r * ow + c] = sum > 0 ? sum : 0;
        }
      }
    }
    return { data: out, C: outC, H: oh, W: ow };
  }

  function maxPool2x2(input, C, H, W) {
    const oh = Math.floor(H / 2);
    const ow = Math.floor(W / 2);
    const out = new Float32Array(C * oh * ow);
    for (let ch = 0; ch < C; ch++) {
      const inBase = ch * H * W;
      const outBase = ch * oh * ow;
      for (let r = 0; r < oh; r++) {
        const r2 = r * 2;
        for (let c = 0; c < ow; c++) {
          const c2 = c * 2;
          const v00 = input[inBase + r2 * W + c2];
          const v01 = input[inBase + r2 * W + c2 + 1];
          const v10 = input[inBase + (r2 + 1) * W + c2];
          const v11 = input[inBase + (r2 + 1) * W + c2 + 1];
          let m = v00 > v01 ? v00 : v01;
          if (v10 > m) m = v10;
          if (v11 > m) m = v11;
          out[outBase + r * ow + c] = m;
        }
      }
    }
    return { data: out, C, H: oh, W: ow };
  }

  function denseLayer(input, layer, applyRelu) {
    const { W, b } = layer;
    const outLen = b.length;
    const inLen = input.length;
    const out = new Float32Array(outLen);
    for (let i = 0; i < outLen; i++) {
      const wi = W[i];
      let sum = b[i];
      for (let j = 0; j < inLen; j++) {
        sum += wi[j] * input[j];
      }
      out[i] = applyRelu && sum < 0 ? 0 : sum;
    }
    return out;
  }

  function predictCNN(input784) {
    const cnn = models.cnn;
    const c1 = conv2dRelu(input784, 1, 28, 28, cnn.conv1);
    const p1 = maxPool2x2(c1.data, c1.C, c1.H, c1.W);
    const c2 = conv2dRelu(p1.data, p1.C, p1.H, p1.W, cnn.conv2);
    const p2 = maxPool2x2(c2.data, c2.C, c2.H, c2.W);
    const h1 = denseLayer(p2.data, cnn.fc1, true);
    const logits = denseLayer(h1, cnn.fc2, false);
    return softmax(logits);
  }

  function argmax(arr) {
    let bestIdx = 0;
    let bestVal = arr[0];
    for (let i = 1; i < arr.length; i++) {
      if (arr[i] > bestVal) {
        bestVal = arr[i];
        bestIdx = i;
      }
    }
    return { digit: bestIdx, prob: bestVal };
  }

  // --- UI Updates ---
  function updateArchInfo() {
    if (mode === "cnn") {
      archInfo.textContent = `${models.cnn.name} · Test acc: ${(models.cnn.accuracy * 100).toFixed(2)}%`;
    } else if (mode === "mlp") {
      archInfo.textContent = `${models.mlp.name} · Test acc: ${(models.mlp.accuracy * 100).toFixed(2)}%`;
    } else {
      archInfo.textContent = `Comparing CNN (${(models.cnn.accuracy * 100).toFixed(1)}%) vs MLP (${(models.mlp.accuracy * 100).toFixed(1)}%)`;
    }
  }

  function resetPredictions() {
    heroDigit.textContent = "–";
    heroDigit.classList.remove("has-pred");
    heroConf.textContent = "Draw a digit to classify";
    heroLatency.textContent = "Inference: —";
    for (let d = 0; d < 10; d++) {
      const el = rowEls[d];
      el.row.classList.remove("winner");
      el.primaryFill.style.width = "0%";
      el.secondaryFill.style.width = "0%";
      el.pct.textContent = "0.0%";
    }
  }

  function classifyAndRender(input) {
    const t0 = performance.now();
    if (mode === "compare") {
      const cnnProbs = predictCNN(input);
      const mlpProbs = predictMLP(input);
      const dt = performance.now() - t0;

      const bestCnn = argmax(cnnProbs);
      const bestMlp = argmax(mlpProbs);

      heroDigit.textContent = String(bestCnn.digit);
      heroDigit.classList.add("has-pred");
      heroConf.textContent =
        bestCnn.digit === bestMlp.digit
          ? `Both agree: ${bestCnn.digit} (CNN ${(bestCnn.prob * 100).toFixed(1)}% · MLP ${(bestMlp.prob * 100).toFixed(1)}%)`
          : `CNN: ${bestCnn.digit} (${(bestCnn.prob * 100).toFixed(1)}%) · MLP: ${bestMlp.digit} (${(bestMlp.prob * 100).toFixed(1)}%)`;
      heroLatency.textContent = `Inference (both): ${dt.toFixed(2)} ms`;

      for (let d = 0; d < 10; d++) {
        const el = rowEls[d];
        const cp = cnnProbs[d] * 100;
        const mp = mlpProbs[d] * 100;
        el.primaryTrack.classList.add("thin");
        el.primaryFill.classList.remove("single");
        el.secondaryTrack.style.display = "block";
        el.primaryFill.style.width = `${cp.toFixed(1)}%`;
        el.secondaryFill.style.width = `${mp.toFixed(1)}%`;
        el.pct.textContent = `${cp.toFixed(0)}% / ${mp.toFixed(0)}%`;
        el.row.classList.toggle("winner", d === bestCnn.digit);
      }
      return;
    }

    const probs = mode === "cnn" ? predictCNN(input) : predictMLP(input);
    const dt = performance.now() - t0;
    const best = argmax(probs);

    heroDigit.textContent = String(best.digit);
    heroDigit.classList.add("has-pred");
    heroConf.textContent = `${(best.prob * 100).toFixed(1)}% confidence (${mode.toUpperCase()})`;
    heroLatency.textContent = `Inference: ${dt.toFixed(2)} ms`;

    for (let d = 0; d < 10; d++) {
      const el = rowEls[d];
      const pct = probs[d] * 100;
      el.primaryTrack.classList.remove("thin");
      el.primaryFill.classList.add("single");
      el.secondaryTrack.style.display = "none";
      el.primaryFill.style.width = `${pct.toFixed(1)}%`;
      el.pct.textContent = `${pct.toFixed(1)}%`;
      el.row.classList.toggle("winner", d === best.digit);
    }
  }

  function runCurrentCanvas() {
    const input = preprocessCanvas();
    if (!input) {
      resetPredictions();
    } else {
      classifyAndRender(input);
    }
  }

  // --- Pointer Events ---
  drawCanvas.addEventListener("pointerdown", (e) => {
    e.preventDefault();
    drawCanvas.setPointerCapture(e.pointerId);
    saveSnapshot();
    isDrawing = true;
    hasInk = true;
    placeholder.classList.add("hidden");
    const pt = getCanvasPoint(e);
    lastPoint = pt;
    drawStroke(pt, { x: pt.x + 0.01, y: pt.y + 0.01 });
    runCurrentCanvas();
  });

  drawCanvas.addEventListener("pointermove", (e) => {
    if (!isDrawing) return;
    const pt = getCanvasPoint(e);
    drawStroke(lastPoint, pt);
    lastPoint = pt;
    runCurrentCanvas();
  });

  function stopDrawing(e) {
    if (!isDrawing) return;
    isDrawing = false;
    lastPoint = null;
    if (drawCanvas.hasPointerCapture(e.pointerId)) {
      drawCanvas.releasePointerCapture(e.pointerId);
    }
    runCurrentCanvas();
  }

  drawCanvas.addEventListener("pointerup", stopDrawing);
  drawCanvas.addEventListener("pointercancel", stopDrawing);

  // --- Controls ---
  brushSlider.addEventListener("input", () => {
    brushVal.textContent = brushSlider.value;
  });

  clearBtn.addEventListener("click", () => {
    if (hasInk) saveSnapshot();
    resetCanvas();
  });

  undoBtn.addEventListener("click", undo);

  modeButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      mode = btn.dataset.mode;
      modeButtons.forEach((b) => {
        const active = b === btn;
        b.classList.toggle("active", active);
        b.setAttribute("aria-selected", String(active));
      });
      compareLegend.classList.toggle("hidden", mode !== "compare");
      updateArchInfo();
      if (hasInk) {
        runCurrentCanvas();
      } else {
        // Ensure bar tracks match selected mode
        rowEls.forEach((el) => {
          el.primaryTrack.classList.toggle("thin", mode === "compare");
          el.secondaryTrack.style.display = mode === "compare" ? "block" : "none";
        });
      }
    });
  });

  window.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
      e.preventDefault();
      undo();
    } else if (e.key === "Escape" || e.key.toLowerCase() === "c") {
      if (hasInk) saveSnapshot();
      resetCanvas();
    }
  });

  // Boot
  updateArchInfo();
  resetCanvas();
})();
