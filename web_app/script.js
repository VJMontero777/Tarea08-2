let model;
let classLabels = [
  // Respaldo en caso no exista metadata.json
  "American Goldfinch",
  "Barn Owl",
  "Carmine Bee-eater",
  "Downy Woodpecker",
  "Emperor Penguin",
  "Flamingo"
];

// NUEVO: instancia del gráfico
let chartTop3 = null;

const els = {
  file: document.getElementById("file-input"),
  btnPredictFile: document.getElementById("btn-predict-file"),
  img: document.getElementById("img-preview"),
  canvas: document.getElementById("canvas"),
  video: document.getElementById("video"),
  btnStart: document.getElementById("btn-start"),
  btnStop: document.getElementById("btn-stop"),
  chkLive: document.getElementById("chk-live"),
  results: document.getElementById("results"),
  status: document.getElementById("model-status")
};

let liveLoop = false;
let stream = null;

async function loadLabelsFromMetadata(){
  // Intenta leer los nombres de clases del metadata.json exportado por Teachable Machine
  try{
    const res = await fetch("model/metadata.json");
    if(!res.ok) return;
    const meta = await res.json();
    if(Array.isArray(meta.labels) && meta.labels.length){
      classLabels = meta.labels;
      console.log("Etiquetas cargadas de metadata.json:", classLabels);
    }
  }catch(e){
    console.warn("No se encontró metadata.json, se usarán etiquetas por defecto.");
  }
}

async function loadModel(){
  els.status.textContent = "Cargando modelo (TF.js)…";
  await loadLabelsFromMetadata();
  model = await tf.loadLayersModel("model/model.json");
  // Warmup para compilar el grafo y acelerar la 1ra predicción
  tf.tidy(() => model.predict(tf.zeros([1,224,224,3])));

  els.status.textContent = "Modelo cargado ✅";
  els.btnPredictFile.disabled = false;
  els.chkLive.disabled = false;
}

function toTensorFromEl(el){
  // Preprocesamiento estándar TM: resize 224, normalización 0-1
  return tf.tidy(() =>
    tf.browser.fromPixels(el)
      .resizeNearestNeighbor([224,224])
      .toFloat()
      .div(255)
      .expandDims()
  );
}

async function predictImageEl(el){
  const t = toTensorFromEl(el);
  const logits = model.predict(t);
  const probs = await logits.data();
  tf.dispose([t, logits]);

  // Ordenar Top-3
  const arr = Array.from(probs).map((p,i)=>({i,p}));
  arr.sort((a,b)=>b.p-a.p);
  const top3 = arr.slice(0,3);

  renderResults(top3);
}

function renderResults(top3){
  // --- Tu UI original (barras) ---
  els.results.innerHTML = "";
  top3.forEach(({i,p})=>{
    const row = document.createElement("div");
    row.className = "pred";

    const label = document.createElement("div");
    label.className = "label";
    label.textContent = `${classLabels[i] ?? `Clase ${i}`}`;

    const barWrap = document.createElement("div");
    barWrap.className = "bar-wrap";
    const bar = document.createElement("div");
    bar.className = "bar";
    bar.style.width = `${(p*100).toFixed(2)}%`;
    barWrap.appendChild(bar);

    const perc = document.createElement("div");
    perc.className = "perc";
    perc.textContent = `${(p*100).toFixed(2)}%`;

    row.append(label, barWrap, perc);
    els.results.appendChild(row);
  });

  // --- NUEVO: actualizar gráfico Top-3 ---
  updateTop3Chart(top3);
}

// === NUEVO: gráfico Top-3 con Chart.js ===
function updateTop3Chart(top3){
  const labels = top3.map(({i}) => classLabels[i] ?? `Clase ${i}`);
  const values = top3.map(({p}) => +(p*100).toFixed(2));

  const data = {
    labels,
    datasets: [{
      label: 'Probabilidad (%)',
      data: values,
      borderWidth: 1,
      backgroundColor: [
        'rgba(13, 148, 136, 0.65)',
        'rgba(37, 99, 235, 0.65)',
        'rgba(234, 88, 12, 0.65)'
      ],
      borderColor: [
        'rgba(13, 148, 136, 1)',
        'rgba(37, 99, 235, 1)',
        'rgba(234, 88, 12, 1)'
      ]
    }]
  };

  const ctx = document.getElementById('chartTop3').getContext('2d');

  if (chartTop3) {
    chartTop3.data = data;
    chartTop3.update();
    return;
  }

  chartTop3 = new Chart(ctx, {
    type: 'bar',
    data,
    options: {
      responsive: true,
      maintainAspectRatio: false,
      indexAxis: 'y', // barras horizontales
      scales: {
        x: { min: 0, max: 100, ticks: { callback: v => `${v}%` } }
      },
      plugins: {
        legend: { display: false },
        tooltip: { callbacks: { label: c => ` ${c.raw}%` } }
      }
    }
  });
}

/* ================== Eventos ================== */

// Subida de imagen
els.file.addEventListener("change", () => {
  const f = els.file.files?.[0];
  if(!f) return;
  els.img.src = URL.createObjectURL(f);
});

// Botón predecir imagen
els.btnPredictFile.addEventListener("click", async () => {
  if(!els.img.src) return;
  await predictImageEl(els.img);
});

// Cámara
els.btnStart.addEventListener("click", async () => {
  try{
    stream = await navigator.mediaDevices.getUserMedia({video:true, audio:false});
    els.video.srcObject = stream;
    els.btnStart.disabled = true;
    els.btnStop.disabled = false;
    els.chkLive.disabled = false;
  }catch(err){
    alert("No se pudo iniciar la cámara: " + err.message);
  }
});

els.btnStop.addEventListener("click", () => {
  if(stream){
    stream.getTracks().forEach(t=>t.stop());
    stream = null;
  }
  els.video.srcObject = null;
  els.btnStart.disabled = false;
  els.btnStop.disabled = true;
  els.chkLive.checked = false;
  liveLoop = false;
});

// Detección en vivo
els.chkLive.addEventListener("change", () => {
  liveLoop = els.chkLive.checked;
  if(liveLoop) loopLive();
});

async function loopLive(){
  if(!liveLoop) return;
  if(els.video.readyState >= 2){
    await predictImageEl(els.video);
  }
  requestAnimationFrame(loopLive);
}

// Cargar el modelo al abrir la página
window.addEventListener("load", loadModel);
