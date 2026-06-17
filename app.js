/**
 * NEUROSCAN.AI - Frontend controller logic
 * Simulates clinical CNN model inference with realistic telemetry logs
 */

// Diagnostic Database
const DIAGNOSTIC_DB = {
  glioma: {
    className: "Glioma Brain Tumor",
    badgeClass: "abnormal",
    badgeText: "ABNORMALITY DETECTED (CLASS: GLIOMA)",
    description: "The neural network detected high-probability spatial signatures consistent with a Glioma. Gliomas originate in the glial cells (astrocytes or oligodendrocytes) that support neurons. They are infiltrative in nature and require prompt neurosurgical consultation, contrast-enhanced structural MRI follow-ups, and histological staging.",
    confidenceMin: 94.8,
    confidenceMax: 98.9,
    heatmapStyle: "radial-gradient(circle at 42% 38%, rgba(255, 78, 80, 0.8) 0%, rgba(255, 128, 0, 0.5) 20%, rgba(255, 255, 0, 0.2) 40%, transparent 65%)",
    resolution: "512 × 512 px",
    filetype: "image/png"
  },
  meningioma: {
    className: "Meningioma Brain Tumor",
    badgeClass: "warning-status",
    badgeText: "ABNORMALITY DETECTED (CLASS: MENINGIOMA)",
    description: "Morphological details match standard criteria for a Meningioma. Meningiomas are primary central nervous system tumors that arise from the meningeal membranes wrapping the brain. They are typically slow-growing and benign, but can exert localized mass effect on surrounding cerebral structures. Neurosurgical review is indicated to evaluate compression risks.",
    confidenceMin: 95.2,
    confidenceMax: 99.4,
    heatmapStyle: "radial-gradient(circle at 72% 32%, rgba(249, 212, 35, 0.8) 0%, rgba(255, 128, 0, 0.5) 20%, rgba(255, 255, 0, 0.2) 40%, transparent 65%)",
    resolution: "512 × 512 px",
    filetype: "image/png"
  },
  pituitary: {
    className: "Pituitary Gland Tumor",
    badgeClass: "abnormal",
    badgeText: "ABNORMALITY DETECTED (CLASS: PITUITARY)",
    description: "The convolutional model identified tissue expansion in the sellar region, suggesting a Pituitary Tumor (typically a benign pituitary adenoma). These tumors grow in the pituitary gland at the base of the brain and can press on the optic chiasm (causing visual field deficits) and disrupt endocrine hormone regulation. Endocrine and neurosurgical assessment are recommended.",
    confidenceMin: 96.1,
    confidenceMax: 99.7,
    heatmapStyle: "radial-gradient(circle at 50% 64%, rgba(0, 242, 254, 0.85) 0%, rgba(79, 172, 254, 0.5) 20%, rgba(0, 128, 255, 0.2) 40%, transparent 65%)",
    resolution: "480 × 600 px",
    filetype: "image/png"
  },
  healthy: {
    className: "No Tumor Detected",
    badgeClass: "success",
    badgeText: "UNIFORM SCAN - NO TUMOR DETECTED",
    description: "Cranial tissue dimensions and margins appear normal. Symmetrical hemisphere structures, clear ventricular cavities, and uniform density. No focal mass effect, abnormal contrast enhancement, or dural-based lesions were detected. The image matches diagnostic baselines of a healthy, non-pathological scan.",
    confidenceMin: 98.2,
    confidenceMax: 99.9,
    heatmapStyle: "none",
    resolution: "512 × 512 px",
    filetype: "image/png"
  }
};

// Telemetry Simulation Logs
const SIMULATION_TELEMETRY = [
  { time: 0, text: "Initializing diagnostic model weights...", type: "sys" },
  { time: 400, text: "Image loaded. Performing tensor format conversion...", type: "info" },
  { time: 800, text: "Standardizing inputs: Resizing pixel matrix to 224 × 224 × 3...", type: "info" },
  { time: 1200, text: "Executing CLAHE contrast equalization and noise filtration...", type: "info" },
  { time: 1600, text: "Running Forward Pass: Layer 1 (Conv2D + MaxPool) completed.", type: "sys" },
  { time: 2000, text: "Extracting morphological features: Conv2D layers 2-5 activated.", type: "sys" },
  { time: 2400, text: "Evaluating voxel density histograms in regions of interest...", type: "info" },
  { time: 2800, text: "Calculating Softmax probability distributions...", type: "sys" },
  { time: 3200, text: "[WARNING] High convolutional gradient lock at target slices.", type: "warn" },
  { time: 3500, text: "Inference completed. Formatting classification report...", type: "done" }
];

// DOM Elements
const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("file-input");
const analysisHud = document.getElementById("analysis-hud");
const hudPreviewImg = document.getElementById("hud-preview-img");
const consoleOutput = document.getElementById("console-output");
const consoleProgress = document.getElementById("console-progress");
const resultsCard = document.getElementById("results-card");
const resultPreviewImg = document.getElementById("result-preview-img");
const resultClassName = document.getElementById("result-class-name");
const resultConfidencePct = document.getElementById("result-confidence-pct");
const resultConfidenceFill = document.getElementById("result-confidence-fill");
const resultDescriptionText = document.getElementById("result-description-text");
const resultResolution = document.getElementById("result-resolution");
const resultFiletype = document.getElementById("result-filetype");
const diagnosticBadgeElement = document.getElementById("diagnostic-badge-element");
const btnReset = document.getElementById("btn-reset");
const presetCards = document.querySelectorAll(".preset-card");
const heatmapOverlay = document.getElementById("heatmap");

let activeSimulationTimers = [];

// Initialize Page Listeners
document.addEventListener("DOMContentLoaded", () => {
  setupDragAndDrop();
  setupFileInput();
  setupPresets();
  setupResetButton();
});

// Setup Preset Cards Interaction
function setupPresets() {
  presetCards.forEach(card => {
    card.addEventListener("click", () => {
      // Deactivate other cards
      presetCards.forEach(c => c.classList.remove("active"));
      card.classList.add("active");

      const presetKey = card.dataset.preset;
      const mriSrc = card.querySelector("img").src;
      
      // Run analysis using predefined key
      runDiagnosisSimulation(mriSrc, presetKey);
    });
  });
}

// Setup File Input Interaction
function setupFileInput() {
  fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) {
      handleUploadedFile(e.target.files[0]);
    }
  });
}

// Setup Drag & Drop Listeners
function setupDragAndDrop() {
  ["dragenter", "dragover"].forEach(eventName => {
    dropzone.addEventListener(eventName, (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    }, false);
  });

  ["dragleave", "drop"].forEach(eventName => {
    dropzone.addEventListener(eventName, (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
    }, false);
  });

  dropzone.addEventListener("drop", (e) => {
    const dt = e.dataTransfer;
    const files = dt.files;
    if (files.length > 0) {
      handleUploadedFile(files[0]);
    }
  });
}

// Process Uploaded File
function handleUploadedFile(file) {
  // Reset presets active state since this is a custom upload
  presetCards.forEach(c => c.classList.remove("active"));

  // Verify it is an image
  if (!file.type.startsWith("image/") && !file.name.endsWith(".dcm")) {
    alert("Invalid file format. Please upload a standard cranial MRI image (PNG/JPG) or DICOM scan.");
    return;
  }

  const reader = new FileReader();
  reader.readAsDataURL(file);
  reader.onload = (e) => {
    // If it's a custom file, we randomly pick a diagnosis result for simulation
    const diagnosisKeys = ["glioma", "meningioma", "pituitary", "healthy"];
    const randomKey = diagnosisKeys[Math.floor(Math.random() * diagnosisKeys.length)];
    
    // We override resolution/file type metadata for realism
    const customMetadata = {
      resolution: "256 × 256 px",
      filetype: file.type || "application/dicom"
    };

    runDiagnosisSimulation(e.target.result, randomKey, customMetadata);
  };
}

// Diagnostic Simulation Engine
function runDiagnosisSimulation(imageSrc, diagnosisKey, customMeta = null) {
  // Clear any existing simulation timers
  clearSimulationTimers();

  // Transitions: Hide states, show analysis console HUD
  dropzone.classList.add("hidden");
  resultsCard.classList.add("hidden");
  analysisHud.classList.remove("hidden");

  // Load image preview into HUD scanner
  hudPreviewImg.src = imageSrc;

  // Clear previous console logs
  consoleOutput.innerHTML = "";
  consoleProgress.style.width = "0%";

  // Trigger scanning logs sequence
  SIMULATION_TELEMETRY.forEach((logItem, index) => {
    const timer = setTimeout(() => {
      // Append line to virtual console
      appendConsoleLine(logItem.text, logItem.type);

      // Increment progress bar
      const progressPercent = Math.min(((index + 1) / SIMULATION_TELEMETRY.length) * 100, 100);
      consoleProgress.style.width = `${progressPercent}%`;

      // Scroll console to bottom
      consoleOutput.scrollTop = consoleOutput.scrollHeight;

      // Check if simulation is complete
      if (index === SIMULATION_TELEMETRY.length - 1) {
        setTimeout(() => {
          showDiagnosticReport(imageSrc, diagnosisKey, customMeta);
        }, 600);
      }
    }, logItem.time);

    activeSimulationTimers.push(timer);
  });
}

// Append Line to Diagnostic Console HUD
function appendConsoleLine(text, type) {
  const timestamp = new Date().toISOString().split("T")[1].substring(0, 8);
  const line = document.createElement("div");
  line.className = `console-line ${type}`;
  line.innerHTML = `<span style="color:#64748b">[${timestamp}]</span> ${text}`;
  consoleOutput.appendChild(line);
}

// Show Diagnostic Report (State 3)
function showDiagnosticReport(imageSrc, diagnosisKey, customMeta) {
  const diagnosis = DIAGNOSTIC_DB[diagnosisKey];
  if (!diagnosis) return;

  // Transition UI: Hide HUD, show results panel
  analysisHud.classList.add("hidden");
  resultsCard.classList.remove("hidden");

  // Populate Image Previews
  resultPreviewImg.src = imageSrc;

  // Populate text details
  resultClassName.innerText = diagnosis.className;
  resultDescriptionText.innerText = diagnosis.description;

  // Set randomized confidence score based on clinical bounds
  const confidence = (Math.random() * (diagnosis.confidenceMax - diagnosis.confidenceMin) + diagnosis.confidenceMin).toFixed(2);
  resultConfidencePct.innerText = `${confidence}%`;
  resultConfidenceFill.style.width = `${confidence}%`;

  // Render heat-map coordinates (if not healthy scan)
  if (diagnosis.heatmapStyle !== "none") {
    heatmapOverlay.style.background = diagnosis.heatmapStyle;
    heatmapOverlay.style.opacity = "1";
  } else {
    heatmapOverlay.style.background = "none";
    heatmapOverlay.style.opacity = "0";
  }

  // Handle clinical badges & warning box border
  diagnosticBadgeElement.className = `diagnostic-badge ${diagnosis.badgeClass}`;
  diagnosticBadgeElement.querySelector("span").innerText = diagnosis.badgeText;

  const warningBox = document.getElementById("clinical-warning-box");
  if (diagnosisKey === "healthy") {
    warningBox.style.borderLeftColor = "var(--color-success)";
  } else {
    warningBox.style.borderLeftColor = "var(--color-danger)";
  }

  // Fill in file attributes
  if (customMeta) {
    resultResolution.innerText = customMeta.resolution;
    resultFiletype.innerText = customMeta.filetype;
  } else {
    resultResolution.innerText = diagnosis.resolution;
    resultFiletype.innerText = diagnosis.filetype;
  }

  // Smoothly scroll down to results container
  resultsCard.scrollIntoView({ behavior: "smooth", block: "center" });
}

// Setup Reset Button Handler
function setupResetButton() {
  btnReset.addEventListener("click", () => {
    clearSimulationTimers();
    
    // Deactivate preset highlights
    presetCards.forEach(c => c.classList.remove("active"));

    // Reset view transitions
    resultsCard.classList.add("hidden");
    analysisHud.classList.add("hidden");
    dropzone.classList.remove("hidden");

    // Clear inputs
    fileInput.value = "";

    // Scroll back to demo container top
    document.getElementById("demo").scrollIntoView({ behavior: "smooth", block: "start" });
  });
}

// Clear Simulation Queued Events
function clearSimulationTimers() {
  activeSimulationTimers.forEach(timer => clearTimeout(timer));
  activeSimulationTimers = [];
}
