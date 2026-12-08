// Elementos del DOM
const video = document.getElementById('webcam');
const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');
const statusText = document.getElementById('status-text');
const detectionResult = document.getElementById('detection-result');
const toggleBtn = document.getElementById('toggle-btn');
const cameraPlaceholder = document.getElementById('camera-placeholder');

// Configuración del modelo YOLOv8 (10 clases: índices 0..5 billetes, 6..9 monedas)
const MODEL_PATH = './best.onnx';
const INPUT_SIZE = 640;
const BILLETE_SCORE_THRESHOLD = 0.68;
const MONEDA_SCORE_THRESHOLD = 0.50;
const IOU_THRESHOLD = 0.45;
const INFERENCE_DELAY_MS = 130;
const HISTORY_SIZE = 3;
const MIN_CONFIRMATIONS = 2;

const CLASES_MXN = [
    { id: 0, key: "billete_100",  label: "Billete de 100 pesos",  valor: 100 },
    { id: 1, key: "billete_1000", label: "Billete de 1000 pesos", valor: 1000 },
    { id: 2, key: "billete_20",   label: "Billete de 20 pesos",   valor: 20 },
    { id: 3, key: "billete_200",  label: "Billete de 200 pesos",  valor: 200 },
    { id: 4, key: "billete_50",   label: "Billete de 50 pesos",   valor: 50 },
    { id: 5, key: "billete_500",  label: "Billete de 500 pesos",  valor: 500 },
    { id: 6, key: "peso_1",       label: "Moneda de 1 peso",      valor: 1 },
    { id: 7, key: "peso_10",      label: "Moneda de 10 pesos",    valor: 10 },
    { id: 8, key: "peso_2",       label: "Moneda de 2 pesos",     valor: 2 },
    { id: 9, key: "peso_5",       label: "Moneda de 5 pesos",     valor: 5 }
];

// Canvas auxiliar oculto para redimensionar a 640x640
const prepCanvas = document.createElement('canvas');
prepCanvas.width = INPUT_SIZE;
prepCanvas.height = INPUT_SIZE;
const prepCtx = prepCanvas.getContext('2d', { willReadFrequently: true });

// Variables de estado
let session = null;
let inputName = null;
let isRunning = false;
let isInferring = false;
let stream = null;
let loopTimerId = null;
let detectionHistory = [];

// Control de voz (Texto a Voz y Reconocimiento)
let recognition = null;
let isSpeaking = false;
let voiceEnabled = false;
let lastSpokenKey = "";
let lastSpokenTime = 0;
const SPEAK_COOLDOWN_MS = 4500;

// 1. Cargar sesión ONNX al abrir la página
async function initModel() {
    try {
        if (typeof ort === 'undefined') {
            throw new Error("No se cargó onnxruntime-web.");
        }

        ort.env.wasm.numThreads = navigator.hardwareConcurrency ? Math.min(4, navigator.hardwareConcurrency) : 2;
        session = await ort.InferenceSession.create(MODEL_PATH, {
            executionProviders: ['wasm']
        });
        inputName = session.inputNames[0];

        statusText.textContent = "Modelo ONNX listo, presione botón verde";
        toggleBtn.textContent = "Iniciar Asistente";
        toggleBtn.disabled = false;
        iniciarReconocimientoVoz();
    } catch (error) {
        console.error("Error cargando best.onnx:", error);
        statusText.textContent = "Error al cargar best.onnx";
    }
}

// 2. Iniciar la cámara y la detección
async function startAssistant() {
    if (!session || isRunning) return;

    try {
        stream = await navigator.mediaDevices.getUserMedia({
            video: { facingMode: "environment", width: 640, height: 480 },
            audio: false
        });

        video.srcObject = stream;
        await video.play();

        canvas.width = video.videoWidth || 640;
        canvas.height = video.videoHeight || 480;

        detectionHistory = [];
        lastSpokenKey = "";
        isRunning = true;
        cameraPlaceholder.style.display = "none";

        statusText.textContent = "Modelo activo";
        detectionResult.textContent = "Buscando billetes y monedas...";
        toggleBtn.textContent = "Detener Asistente";
        toggleBtn.classList.remove("btn-start");
        toggleBtn.classList.add("btn-stop");

        hablar("Asistente iniciado");
        programarSiguienteCuadro(0);
    } catch (error) {
        console.error("Error accediendo a la cámara:", error);
        alert("No se pudo acceder a la cámara. Revisa los permisos en Chrome.");
    }
}

// 3. Detener la cámara y la detección
function stopAssistant() {
    if (!isRunning) return;

    isRunning = false;
    isInferring = false;
    detectionHistory = [];
    if (loopTimerId) {
        clearTimeout(loopTimerId);
        loopTimerId = null;
    }

    if (stream) {
        stream.getTracks().forEach(track => track.stop());
        stream = null;
        video.srcObject = null;
    }

    ctx.clearRect(0, 0, canvas.width, canvas.height);
    cameraPlaceholder.style.display = "block";

    statusText.textContent = "Modelo ONNX listo, presione botón verde";
    detectionResult.textContent = "Esperando inicio";
    toggleBtn.textContent = "Iniciar Asistente";
    toggleBtn.classList.remove("btn-stop");
    toggleBtn.classList.add("btn-start");

    lastSpokenKey = "";
    isSpeaking = false;
    if ('speechSynthesis' in window) {
        window.speechSynthesis.cancel();
    }
    hablar("Asistente detenido");
}

toggleBtn.addEventListener('click', () => {
    if (isRunning) {
        stopAssistant();
    } else {
        startAssistant();
    }
});

function programarSiguienteCuadro(delayMs) {
    if (!isRunning) return;
    loopTimerId = setTimeout(detectFrame, delayMs);
}

// 4. Convertir cuadro del video a tensor [1, 3, 640, 640] NCHW normalizado (0..1)
function preprocessVideoFrame() {
    prepCtx.drawImage(video, 0, 0, INPUT_SIZE, INPUT_SIZE);
    const { data } = prepCtx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE);

    const channelSize = INPUT_SIZE * INPUT_SIZE;
    const floatData = new Float32Array(3 * channelSize);

    for (let i = 0; i < channelSize; i++) {
        const base = i * 4;
        floatData[i] = data[base] / 255.0;                       // R
        floatData[channelSize + i] = data[base + 1] / 255.0;     // G
        floatData[2 * channelSize + i] = data[base + 2] / 255.0; // B
    }

    return new ort.Tensor('float32', floatData, [1, 3, INPUT_SIZE, INPUT_SIZE]);
}

// Calcular Intersection over Union (IoU) entre dos cajas [x1, y1, x2, y2]
function calcularIoU(a, b) {
    const interX1 = Math.max(a.x1, b.x1);
    const interY1 = Math.max(a.y1, b.y1);
    const interX2 = Math.min(a.x2, b.x2);
    const interY2 = Math.min(a.y2, b.y2);

    const interW = Math.max(0, interX2 - interX1);
    const interH = Math.max(0, interY2 - interY1);
    const interArea = interW * interH;

    const areaA = Math.max(0, a.x2 - a.x1) * Math.max(0, a.y2 - a.y1);
    const areaB = Math.max(0, b.x2 - b.x1) * Math.max(0, b.y2 - b.y1);
    const unionArea = areaA + areaB - interArea;

    return unionArea > 0 ? interArea / unionArea : 0;
}

// Non-Maximum Suppression para eliminar cajas duplicadas
function aplicarNMS(candidatos, iouThreshold) {
    candidatos.sort((a, b) => b.score - a.score);
    const seleccionados = [];

    for (const box of candidatos) {
        let suprimir = false;
        for (const sel of seleccionados) {
            if (sel.classId === box.classId && calcularIoU(sel, box) > iouThreshold) {
                suprimir = true;
                break;
            }
        }
        if (!suprimir) {
            seleccionados.push(box);
        }
    }

    return seleccionados;
}

// Decodificar salida YOLOv8 de forma [1, 14, 8400] con umbral por tipo de pieza
function decodificarSalidaYolo(outputTensor) {
    const dims = outputTensor.dims;
    const data = outputTensor.data;
    const numAnchors = dims[2];

    const scaleX = canvas.width / INPUT_SIZE;
    const scaleY = canvas.height / INPUT_SIZE;
    const candidatos = [];

    for (let i = 0; i < numAnchors; i++) {
        let bestClassId = -1;
        let bestScore = 0;

        for (let c = 0; c < CLASES_MXN.length; c++) {
            const score = data[(4 + c) * numAnchors + i];
            if (score > bestScore) {
                bestScore = score;
                bestClassId = c;
            }
        }

        if (bestClassId !== -1) {
            const umbralMinimo = bestClassId >= 6 ? MONEDA_SCORE_THRESHOLD : BILLETE_SCORE_THRESHOLD;
            if (bestScore >= umbralMinimo) {
                const cx = data[0 * numAnchors + i];
                const cy = data[1 * numAnchors + i];
                const w = data[2 * numAnchors + i];
                const h = data[3 * numAnchors + i];

                const x1 = Math.max(0, (cx - w / 2) * scaleX);
                const y1 = Math.max(0, (cy - h / 2) * scaleY);
                const x2 = Math.min(canvas.width, (cx + w / 2) * scaleX);
                const y2 = Math.min(canvas.height, (cy + h / 2) * scaleY);

                candidatos.push({
                    classId: bestClassId,
                    score: bestScore,
                    x1,
                    y1,
                    x2,
                    y2
                });
            }
        }
    }

    return aplicarNMS(candidatos, IOU_THRESHOLD);
}

// Estabilizar detecciones usando los últimos cuadros con tolerancia a movimiento
function estabilizarDetecciones(currentDetections) {
    detectionHistory.push(currentDetections);
    if (detectionHistory.length > HISTORY_SIZE) {
        detectionHistory.shift();
    }

    const confirmadas = [];

    for (const det of currentDetections) {
        const esMoneda = det.classId >= 6;
        const minIoU = esMoneda ? 0.10 : 0.15;
        const scoreDirecto = esMoneda ? 0.68 : 0.76;

        let apariciones = 0;
        let sumaScore = det.score;

        for (let h = 0; h < detectionHistory.length - 1; h++) {
            const prevFrame = detectionHistory[h];
            const match = prevFrame.find(prev =>
                prev.classId === det.classId && calcularIoU(prev, det) > minIoU
            );
            if (match) {
                apariciones++;
                sumaScore += match.score;
            }
        }

        const totalHits = apariciones + 1;
        if (totalHits >= MIN_CONFIRMATIONS || det.score >= scoreDirecto) {
            const yaIncluida = confirmadas.some(c =>
                c.classId === det.classId && calcularIoU(c, det) > 0.30
            );
            if (!yaIncluida) {
                confirmadas.push({
                    ...det,
                    score: sumaScore / totalHits
                });
            }
        }
    }

    return confirmadas;
}

// 5. Bucle de detección en tiempo real con pausa entre inferencias
async function detectFrame() {
    if (!isRunning) return;

    if (!isInferring && video.readyState >= 2) {
        isInferring = true;
        try {
            const inputTensor = preprocessVideoFrame();
            const feeds = { [inputName]: inputTensor };
            const results = await session.run(feeds);
            const firstOutput = results[session.outputNames[0]];

            const rawDetections = decodificarSalidaYolo(firstOutput);
            const detections = estabilizarDetecciones(rawDetections);

            ctx.clearRect(0, 0, canvas.width, canvas.height);

            if (detections.length > 0) {
                let totalPesos = 0;
                const partesTexto = [];

                detections.forEach(det => {
                    const info = CLASES_MXN[det.classId];
                    const scorePct = Math.round(det.score * 100);
                    totalPesos += info.valor;
                    partesTexto.push(`${info.label} (${scorePct}%)`);

                    const width = det.x2 - det.x1;
                    const height = det.y2 - det.y1;
                    const esBillete = det.classId <= 5;
                    const colorCaja = esBillete ? "#00FF00" : "#FFD700";

                    ctx.strokeStyle = colorCaja;
                    ctx.lineWidth = 3;
                    ctx.strokeRect(det.x1, det.y1, width, height);

                    const tag = `${info.label} ${scorePct}%`;
                    ctx.font = "bold 15px Arial";
                    const textWidth = ctx.measureText(tag).width;
                    const boxY = det.y1 > 24 ? det.y1 - 24 : det.y1;

                    ctx.fillStyle = colorCaja;
                    ctx.fillRect(det.x1, boxY, textWidth + 10, 22);

                    ctx.fillStyle = "#000000";
                    ctx.fillText(tag, det.x1 + 5, boxY + 16);
                });

                const resumenVisual = `Total: $${totalPesos} MXN — ${partesTexto.join(", ")}`;
                const resumenVoz = detections.length === 1
                    ? `${CLASES_MXN[detections[0].classId].label}. Total ${totalPesos} pesos`
                    : `Se detectaron ${detections.length} piezas. Total ${totalPesos} pesos`;

                const ordenDenominaciones = detections
                    .map(d => CLASES_MXN[d.classId].key)
                    .sort()
                    .join("|");
                const claveEstable = `${totalPesos}:${ordenDenominaciones}`;

                detectionResult.textContent = resumenVisual;
                gestionarVoz(claveEstable, resumenVoz);
            } else {
                detectionResult.textContent = "Ningún billete o moneda detectado";
            }
        } catch (error) {
            console.error("Error durante inferencia ONNX:", error);
        } finally {
            isInferring = false;
        }
    }

    programarSiguienteCuadro(INFERENCE_DELAY_MS);
}

// 6. Síntesis de voz (no corta la oración en curso)
function hablar(texto) {
    if (!('speechSynthesis' in window)) return;
    if (window.speechSynthesis.speaking || isSpeaking) return;

    isSpeaking = true;
    pausarEscucha();

    const utterance = new SpeechSynthesisUtterance(texto);
    utterance.lang = 'es-MX';
    utterance.rate = 1.0;

    let finalizado = false;
    const reanudar = () => {
        if (finalizado) return;
        finalizado = true;
        isSpeaking = false;
        reanudarEscucha();
    };

    utterance.onend = reanudar;
    utterance.onerror = reanudar;

    setTimeout(reanudar, Math.max(2500, texto.length * 85));

    window.speechSynthesis.speak(utterance);
}

function gestionarVoz(claveEstable, mensaje) {
    if (isSpeaking || window.speechSynthesis.speaking) return;

    const now = Date.now();
    const cambioDetectado = claveEstable !== lastSpokenKey;
    const pasoCooldown = (now - lastSpokenTime) > SPEAK_COOLDOWN_MS;

    if (cambioDetectado || pasoCooldown) {
        lastSpokenKey = claveEstable;
        lastSpokenTime = now;
        hablar(mensaje);
    }
}

// 7. Reconocimiento de comandos de voz
function pausarEscucha() {
    if (recognition && voiceEnabled) {
        try {
            recognition.stop();
        } catch (e) {
            // Ignorar si ya estaba detenido
        }
    }
}

function reanudarEscucha() {
    if (recognition && voiceEnabled && !isSpeaking) {
        try {
            recognition.start();
        } catch (e) {
            // Ya estaba activo
        }
    }
}

function iniciarReconocimientoVoz() {
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
        console.warn("El navegador no soporta reconocimiento de voz.");
        return;
    }

    recognition = new SpeechRecognition();
    recognition.lang = 'es-MX';
    recognition.continuous = true;
    recognition.interimResults = false;
    voiceEnabled = true;

    recognition.onresult = (event) => {
        if (isSpeaking) return;

        const lastResultIndex = event.results.length - 1;
        const transcript = event.results[lastResultIndex][0].transcript.toLowerCase().trim();
        console.log("Comando escuchado:", transcript);

        const quiereActivar =
            transcript.includes("iniciar asistente") ||
            transcript.includes("activar asistente") ||
            transcript.includes("iniciar modelo") ||
            transcript.includes("activar modelo");

        const quiereDetener =
            transcript.includes("detener asistente") ||
            transcript.includes("detener modelo") ||
            transcript.includes("parar asistente") ||
            transcript.includes("parar modelo") ||
            transcript.includes("apagar asistente") ||
            transcript.includes("apagar modelo") ||
            transcript === "detener" ||
            transcript === "parar";

        if (quiereActivar && !isRunning) {
            startAssistant();
        } else if (quiereDetener && isRunning) {
            stopAssistant();
        }
    };

    recognition.onerror = (event) => {
        if (event.error !== "aborted" && event.error !== "no-speech") {
            console.warn("Aviso de reconocimiento de voz:", event.error);
        }
    };

    recognition.onend = () => {
        if (voiceEnabled && !isSpeaking) {
            try {
                recognition.start();
            } catch (e) {
                // Ya estaba activo
            }
        }
    };

    reanudarEscucha();
}

// Arrancar carga al iniciar
initModel();