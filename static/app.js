/**
 * OmniSight AI — Intelligent Deep Learning & Computer Vision Suite — Frontend Engine
 */

document.addEventListener('DOMContentLoaded', () => {
    // ----------------------------------------------------
    // 1. STATE & GLOBAL CONFIGURATION
    // ----------------------------------------------------
    let ocrPipelineData = null;  // Holds intermediate OpenCV matrices
    let speechSynth = window.speechSynthesis;
    let speechUtterance = null;
    let isSpeaking = false;
    let systemStatus = null;
    let selectedOcrEngine = 'tesseract';   // 'tesseract' | 'easyocr'
    let selectedDetectEngine = 'mobilenet'; // 'mobilenet' | 'yolov8'
    
    // Detailed step data descriptors for educational walkthrough
    const stepDescriptions = {
        original: "Raw image loaded into the computer's memory. This original grid of pixels contains shadows and color noise that could confuse the AI.",
        grayscale: "Converts the image to black-and-white. This removes distracting colors and helps the AI focus purely on the shapes of the text characters.",
        blur: "Slightly softens the image to smooth out rough spots, camera grain, or paper textures, creating clean letter outlines.",
        threshold: "Turns the image into high-contrast pure black and pure white. This makes the letters stand out perfectly against the background.",
        final: "Automatically detects if the page was scanned at a tilted angle and rotates it until it is perfectly straight."
    };

    // ----------------------------------------------------
    // 2. DOM ELEMENTS SELECTION
    // ----------------------------------------------------
    const tabButtons = document.querySelectorAll('.tab-btn');
    const tabPanels = document.querySelectorAll('.tab-panel');
    
    // Status Badges
    const badgeTesseract = document.getElementById('badge-tesseract');
    const badgeDnn = document.getElementById('badge-dnn');
    
    // OCR Elements
    const ocrDropzone = document.getElementById('ocr-dropzone');
    const ocrFileInput = document.getElementById('ocr-file-input');
    const ocrPipelineVisualizer = document.getElementById('ocr-pipeline-visualizer');
    const ocrOutputCard = document.getElementById('ocr-output-card');
    const btnResetOcr = document.getElementById('btn-reset-ocr');
    const pipelineSteps = document.querySelectorAll('.pipeline-step');
    const pipelineActiveImg = document.getElementById('pipeline-active-img');
    const pipelineStageLabel = document.getElementById('pipeline-stage-label');
    const pipelineStageDesc = document.getElementById('pipeline-stage-desc');
    const ocrTextOutput = document.getElementById('ocr-text-output');
    const ocrPerfTime = document.getElementById('ocr-perf-time');
    const ocrWordCount = document.getElementById('ocr-word-count');
    const ocrCharCount = document.getElementById('ocr-char-count');
    const ocrDeskewMetric = document.getElementById('ocr-deskew-metric');
    const btnCopyText = document.getElementById('btn-copy-text');
    const btnDownloadText = document.getElementById('btn-download-text');
    const btnSpeakText = document.getElementById('btn-speak-text');
    const selectVoices = document.getElementById('select-voices');
    
    // OCR Preprocessing Inputs
    const selectPsm = document.getElementById('select-psm');
    const checkBlur = document.getElementById('check-blur');
    const checkThreshold = document.getElementById('check-threshold');
    const checkOtsu = document.getElementById('check-otsu');
    const checkDeskew = document.getElementById('check-deskew');
    const manualThreshContainer = document.getElementById('manual-thresh-container');
    const sliderThresh = document.getElementById('slider-thresh');
    const threshValDisplay = document.getElementById('thresh-val-display');

    // Object Detection Elements
    const detectDropzone = document.getElementById('detect-dropzone');
    const detectFileInput = document.getElementById('detect-file-input');
    const detectWorkspaceCard = document.getElementById('detect-workspace-card');
    const detectEntitiesCard = document.getElementById('detect-entities-card');
    const btnResetDetect = document.getElementById('btn-reset-detect');
    const detectInputPreview = document.getElementById('detect-input-preview');
    const detectOutputPreview = document.getElementById('detect-output-preview');
    const detectPerfTime = document.getElementById('detect-perf-time');
    const detectCountPill = document.getElementById('detect-count-pill');
    const detectResultsTable = document.getElementById('detect-results-table');
    const btnDownloadFrame = document.getElementById('btn-download-frame');
    
    // System Settings Elements
    const inputTesseractPath = document.getElementById('input-tesseract-path');
    const btnSaveTesseract = document.getElementById('btn-save-tesseract');
    const statusPrototxt = document.getElementById('status-prototxt');
    const statusCaffemodel = document.getElementById('status-caffemodel');
    const fileCardPrototxt = document.getElementById('file-card-prototxt');
    const fileCardCaffemodel = document.getElementById('file-card-caffemodel');
    const btnDownloadModels = document.getElementById('btn-download-models');
    const downloadProgressBox = document.getElementById('download-progress-box');
    const downloadStateLabel = document.getElementById('download-state-label');
    const downloadPercentLabel = document.getElementById('download-percent-label');
    const downloadProgressBar = document.getElementById('download-progress-bar');
    
    // Overlay Loader
    const appLoadingOverlay = document.getElementById('app-loading-overlay');
    const appLoadingText = document.getElementById('app-loading-text');

    // Engine Switcher Elements
    const ocrBtnTesseract = document.getElementById('ocr-btn-tesseract');
    const ocrBtnEasyocr  = document.getElementById('ocr-btn-easyocr');
    const easyocrLangGroup = document.getElementById('easyocr-lang-group');
    const selectEasyocrLang = document.getElementById('select-easyocr-lang');
    const detectBtnMobilenet = document.getElementById('detect-btn-mobilenet');
    const detectBtnYolo = document.getElementById('detect-btn-yolo');
    const classTagsContainer = document.getElementById('class-tags-container');
    const detectClassesHelp = document.getElementById('detect-classes-help');
    const badgeEasyocr = document.getElementById('badge-easyocr');
    const badgeYolo = document.getElementById('badge-yolo');
    const sliderConfidence = document.getElementById('slider-confidence');
    const confidenceValDisplay = document.getElementById('confidence-val-display');

    // ----------------------------------------------------
    // 3. CORE APP INTERFACE INITIALIZATION
    // ----------------------------------------------------
    
    // Initial status fetch
    querySystemStatus();
    loadVoices();
    
    // Speech synthesiser events
    if (speechSynth.onvoiceschanged !== undefined) {
        speechSynth.onvoiceschanged = loadVoices;
    }

    // Tab Switching Navigation
    tabButtons.forEach(btn => {
        btn.addEventListener('click', () => {
            const targetTab = btn.getAttribute('data-tab');
            
            // Toggle active classes
            tabButtons.forEach(b => b.classList.remove('active'));
            tabPanels.forEach(p => p.classList.remove('active'));
            
            btn.classList.add('active');
            document.getElementById(targetTab).classList.add('active');
            
            // Stop speech narration on tab switches to prevent overlay noise
            stopSpeech();
        });
    });

    // ----------------------------------------------------
    // 4. SYSTEM DIAGNOSTICS & SETUP FLOW
    // ----------------------------------------------------

    async function querySystemStatus() {
        try {
            const response = await fetch('/api/status');
            const status = await response.json();
            systemStatus = status;
            
            // 1. Render Tesseract OCR Engine Status
            if (status.tesseract.found) {
                badgeTesseract.innerHTML = `<span class="status-indicator-dot positive"></span><i class="fa-solid fa-font"></i> OCR: Ready`;
                badgeTesseract.classList.add('ready');
                inputTesseractPath.value = status.tesseract.path;
            } else {
                badgeTesseract.innerHTML = `<span class="status-indicator-dot negative"></span><i class="fa-solid fa-triangle-exclamation"></i> OCR: Missing`;
                badgeTesseract.classList.remove('ready');
                if (status.tesseract.path !== "Not Configured") {
                    inputTesseractPath.value = status.tesseract.path;
                } else if (status.tesseract.default_path) {
                    inputTesseractPath.value = status.tesseract.default_path;
                }
            }

            // 2. Render MobileNet SSD DNN Status
            const dnnReady = status.mobilenet.status === "ready";
            if (dnnReady) {
                badgeDnn.innerHTML = `<span class="status-indicator-dot positive"></span><i class="fa-solid fa-microchip"></i> SSD Model: Ready`;
                statusPrototxt.className = "file-badge badge-downloaded";
                statusPrototxt.textContent = "Downloaded";
                statusCaffemodel.className = "file-badge badge-downloaded";
                statusCaffemodel.textContent = "Downloaded";
                btnDownloadModels.textContent = "Reinstall Models";
                btnDownloadModels.classList.remove('btn-primary');
                btnDownloadModels.classList.add('btn-secondary');
            } else {
                badgeDnn.innerHTML = `<span class="status-indicator-dot negative"></span><i class="fa-solid fa-circle-nodes"></i> SSD Model: Missing`;
                
                statusPrototxt.className = status.mobilenet.prototxt_exists ? "file-badge badge-downloaded" : "file-badge badge-missing";
                statusPrototxt.textContent = status.mobilenet.prototxt_exists ? "Ready" : "Missing";
                
                statusCaffemodel.className = status.mobilenet.caffemodel_exists ? "file-badge badge-downloaded" : "file-badge badge-missing";
                statusCaffemodel.textContent = status.mobilenet.caffemodel_exists ? "Ready" : "Missing";
                
                btnDownloadModels.textContent = "Auto-Install Pretrained Models";
                btnDownloadModels.classList.add('btn-primary');
                btnDownloadModels.classList.remove('btn-secondary');
            }

            // 3. Render EasyOCR Status badge
            if (badgeEasyocr) {
                if (status.easyocr && status.easyocr.package_available) {
                    const loaded = status.easyocr.model_loaded;
                    badgeEasyocr.innerHTML = loaded
                        ? `<span class="status-indicator-dot positive"></span><i class="fa-solid fa-wand-magic-sparkles"></i> EasyOCR: Ready`
                        : `<span class="status-indicator-dot alerting"></span><i class="fa-solid fa-wand-magic-sparkles"></i> EasyOCR: Standby`;
                } else {
                    badgeEasyocr.innerHTML = `<span class="status-indicator-dot negative"></span><i class="fa-solid fa-wand-magic-sparkles"></i> EasyOCR: Missing`;
                }
            }

            // 4. Render YOLOv8 Status badge
            if (badgeYolo) {
                if (status.yolov8 && status.yolov8.package_available) {
                    const loaded = status.yolov8.model_loaded;
                    badgeYolo.innerHTML = loaded
                        ? `<span class="status-indicator-dot positive"></span><i class="fa-solid fa-robot"></i> YOLOv8: Ready`
                        : `<span class="status-indicator-dot alerting"></span><i class="fa-solid fa-robot"></i> YOLOv8: Standby`;
                } else {
                    badgeYolo.innerHTML = `<span class="status-indicator-dot negative"></span><i class="fa-solid fa-robot"></i> YOLOv8: Missing`;
                }
            }
        } catch (error) {
            console.error("System diagnostics failure:", error);
        }
    }

    // Save Custom Tesseract Executable Path
    btnSaveTesseract.addEventListener('click', async () => {
        const path = inputTesseractPath.value.trim();
        if (!path) return;
        
        showLoader("Testing executable integration...");
        
        const formData = new FormData();
        formData.append('tesseract_path', path);
        
        try {
            // Use dedicated /api/tesseract_path endpoint — avoids 422 from missing file on /api/ocr
            const res = await fetch('/api/tesseract_path', {
                method: 'POST',
                body: formData
            });
            
            const result = await res.json();
            
            if (res.ok && result.found) {
                showToast("✅ " + (result.message || "Tesseract Engine mapped successfully!"), "success");
            } else if (res.ok && !result.found) {
                showToast("⚠️ " + (result.message || "Path not found. Fallback OCR will be used."), "warning");
            } else {
                showToast("Failed to save Tesseract path.", "error");
            }
            
            // Refresh header status badges
            await querySystemStatus();
        } catch (e) {
            showToast("Connection to backend failed.", "error");
        } finally {
            hideLoader();
        }
    });

    // MobileNet SSD Automatic Downloader Trigger
    btnDownloadModels.addEventListener('click', async () => {
        btnDownloadModels.disabled = true;
        downloadProgressBox.classList.remove('hidden');
        
        try {
            const res = await fetch('/api/download_models', { method: 'POST' });
            showToast("Downloading weights in the background...", "info");
            
            // Set polling interval
            const pollInterval = setInterval(async () => {
                const progressRes = await fetch('/api/download_progress');
                const state = await progressRes.json();
                
                if (state.status === "downloading") {
                    downloadStateLabel.textContent = `Downloading pretrained neural layers (${state.progress}%)`;
                    downloadPercentLabel.textContent = `${state.progress}%`;
                    downloadProgressBar.style.width = `${state.progress}%`;
                } else if (state.status === "completed") {
                    clearInterval(pollInterval);
                    downloadStateLabel.textContent = "MobileNet SSD setup complete!";
                    downloadPercentLabel.textContent = "100%";
                    downloadProgressBar.style.width = "100%";
                    showToast("Model weight installation succeeded!", "success");
                    
                    setTimeout(() => {
                        downloadProgressBox.classList.add('hidden');
                        btnDownloadModels.disabled = false;
                        querySystemStatus();
                    }, 2000);
                } else if (state.status === "error") {
                    clearInterval(pollInterval);
                    downloadStateLabel.textContent = "Download failed.";
                    showToast(`Error: ${state.error}`, "error");
                    btnDownloadModels.disabled = false;
                }
            }, 5000);
        } catch (err) {
            showToast("Failed to connect to model setup server.", "error");
            btnDownloadModels.disabled = false;
        }
    });

    // ----------------------------------------------------
    // 5. OCR PERCEPTION SYSTEM LOGIC
    // ----------------------------------------------------

    // Engine Switcher — OCR tab
    [ocrBtnTesseract, ocrBtnEasyocr].forEach(btn => {
        if (!btn) return;
        btn.addEventListener('click', () => {
            selectedOcrEngine = btn.getAttribute('data-engine');
            [ocrBtnTesseract, ocrBtnEasyocr].forEach(b => b && b.classList.remove('active'));
            btn.classList.add('active');
            // Show/hide language selector
            if (selectedOcrEngine === 'easyocr') {
                easyocrLangGroup && easyocrLangGroup.classList.remove('hidden');
            } else {
                easyocrLangGroup && easyocrLangGroup.classList.add('hidden');
            }
        });
    });

    // Engine Switcher — Detection tab
    const YOLO_CLASSES_SAMPLE = [
        'Person','Bicycle','Car','Motorcycle','Aeroplane','Bus','Train','Truck','Boat',
        'Traffic Light','Cat','Dog','Chair','Bottle','TV Monitor','Laptop','Cell Phone',
        'Book','Scissors','Toothbrush'
    ];
    const SSD_CLASSES_SAMPLE = [
        'Person','Car','Dog','Bottle','Cat','Chair','Bicycle','Motorbike','Diningtable','Pottedplant'
    ];

    function renderClassTags(classes) {
        if (!classTagsContainer) return;
        classTagsContainer.innerHTML = classes.map(c =>
            `<span class="class-tag active">${c}</span>`
        ).join('');
    }

    [detectBtnMobilenet, detectBtnYolo].forEach(btn => {
        if (!btn) return;
        btn.addEventListener('click', () => {
            selectedDetectEngine = btn.getAttribute('data-engine');
            [detectBtnMobilenet, detectBtnYolo].forEach(b => b && b.classList.remove('active'));
            btn.classList.add('active');
            if (selectedDetectEngine === 'yolov8') {
                renderClassTags(YOLO_CLASSES_SAMPLE);
                if (detectClassesHelp) detectClassesHelp.textContent = 'YOLOv8 detects 80 COCO classes. Weights (~6 MB) download automatically on first use.';
            } else {
                renderClassTags(SSD_CLASSES_SAMPLE);
                if (detectClassesHelp) detectClassesHelp.textContent = 'MobileNet-SSD supports 21 distinct pre-trained classes.';
            }
        });
    });

    // Settings adjustments UI bindings
    checkThreshold.addEventListener('change', () => {
        if (checkThreshold.checked) {
            document.getElementById('threshold-slider-group').classList.remove('hidden');
        } else {
            document.getElementById('threshold-slider-group').classList.add('hidden');
        }
    });

    checkOtsu.addEventListener('change', () => {
        if (checkOtsu.checked) {
            manualThreshContainer.classList.add('hidden');
        } else {
            manualThreshContainer.classList.remove('hidden');
        }
    });

    sliderThresh.addEventListener('input', () => {
        threshValDisplay.textContent = sliderThresh.value;
    });

    // OCR Drag & Drop Handlers
    bindDragEvents(ocrDropzone, ocrFileInput, handleOcrUpload);

    function handleOcrUpload(file) {
        if (!file) return;
        
        const threshMode = checkThreshold.checked ? (checkOtsu.checked ? -1 : parseInt(sliderThresh.value)) : -2; // -2 is bypassed
        const psmVal = parseInt(selectPsm.value);
        const blurActive = checkBlur.checked;
        const deskewActive = checkDeskew.checked;
        const customPath = inputTesseractPath.value.trim();

        const formData = new FormData();
        formData.append('file', file);
        formData.append('enable_blur', blurActive);
        formData.append('enable_thresh', checkThreshold.checked);
        formData.append('thresh_value', threshMode);
        formData.append('deskew', deskewActive);

        let apiEndpoint;
        if (selectedOcrEngine === 'easyocr') {
            apiEndpoint = '/api/ocr_easy';
            const langs = selectEasyocrLang ? selectEasyocrLang.value : 'en';
            formData.append('langs', langs);
            showLoader("Initialising EasyOCR engine (first run may take 10-30 s)...");
        } else {
            apiEndpoint = '/api/ocr';
            formData.append('psm', psmVal);
            formData.append('tesseract_path', customPath);
            showLoader("Running computer vision pipeline...");
        }
        
        fetch(apiEndpoint, {
            method: 'POST',
            body: formData
        })
        .then(res => {
            if (!res.ok) throw new Error("Perception engine failed.");
            return res.json();
        })
        .then(data => {
            ocrPipelineData = data.pipeline;
            
            // Populate output card text
            ocrTextOutput.value = data.text;
            ocrPerfTime.innerHTML = `<i class="fa-regular fa-clock"></i> CV Pipeline: ${data.execution_time_ms.toFixed(1)} ms`;
            
            // Populate metrics panel
            const words = data.text ? data.text.trim().split(/\s+/).filter(w => w.length > 0).length : 0;
            const chars = data.text ? data.text.length : 0;
            ocrWordCount.textContent = words;
            ocrCharCount.textContent = chars;
            ocrDeskewMetric.textContent = `${data.skew_angle.toFixed(1)}°`;
            
            // Display pipelines card
            ocrDropzone.classList.add('hidden');
            ocrPipelineVisualizer.classList.remove('hidden');
            ocrOutputCard.classList.remove('hidden');
            
            // Render step visibility based on selected configs
            // Hide deskew circle if deskew disabled
            const deskewTab = document.getElementById('deskew-step-tab');
            const deskewArrow = document.getElementById('deskew-arrow-icon');
            if (deskewActive) {
                deskewTab.classList.remove('hidden');
                deskewArrow.classList.remove('hidden');
            } else {
                deskewTab.classList.add('hidden');
                deskewArrow.classList.add('hidden');
            }
            
            // Trigger first step visualization (Final is always default best view)
            selectPipelineStep('final');
        })
        .catch(err => {
            showToast("Failed to process OCR perception stream.", "error");
            console.error(err);
        })
        .finally(() => {
            hideLoader();
        });
    }

    // Step select rendering helper
    function selectPipelineStep(stepName) {
        if (!ocrPipelineData) return;
        
        // Toggle step tab highlight
        pipelineSteps.forEach(step => {
            if (step.getAttribute('data-step') === stepName) {
                step.classList.add('active');
            } else {
                step.classList.remove('active');
            }
        });
        
        // Map backend base64 results
        let b64Source = "";
        let label = "";
        
        if (stepName === 'original') {
            b64Source = ocrPipelineData.original;
            label = "Original Visual Matrix";
        } else if (stepName === 'grayscale') {
            b64Source = ocrPipelineData.grayscale;
            label = "Luminance Intensity (Grayscale)";
        } else if (stepName === 'blur') {
            b64Source = ocrPipelineData.blur;
            label = "Gaussian Blurred Smoothing";
        } else if (stepName === 'threshold') {
            b64Source = ocrPipelineData.threshold;
            label = "Binary Threshold Outline";
        } else if (stepName === 'final') {
            b64Source = ocrPipelineData.final;
            label = "Final Deskewed/Preprocessed Feed";
        }
        
        pipelineActiveImg.src = b64Source;
        pipelineStageLabel.textContent = label;
        pipelineStageDesc.textContent = stepDescriptions[stepName];
    }

    // Bind pipeline steps click selection
    pipelineSteps.forEach(step => {
        step.addEventListener('click', () => {
            const stepName = step.getAttribute('data-step');
            selectPipelineStep(stepName);
        });
    });

    // Reset OCR Engine UI
    btnResetOcr.addEventListener('click', () => {
        ocrPipelineData = null;
        ocrTextOutput.value = "";
        ocrFileInput.value = "";
        stopSpeech();
        
        ocrPipelineVisualizer.classList.add('hidden');
        ocrOutputCard.classList.add('hidden');
        ocrDropzone.classList.remove('hidden');
    });

    // Save outputs clipboard
    btnCopyText.addEventListener('click', () => {
        const text = ocrTextOutput.value;
        if (!text) return;
        
        navigator.clipboard.writeText(text)
            .then(() => showToast("Extracted text saved to clipboard!", "success"))
            .catch(() => showToast("Clipboard access denied.", "error"));
    });

    // Save as text file download
    btnDownloadText.addEventListener('click', () => {
        const text = ocrTextOutput.value;
        if (!text) return;
        
        const blob = new Blob([text], { type: 'text/plain' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = "omnisight_ocr_output.txt";
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        URL.revokeObjectURL(url);
    });

    // Speech Narration TTS
    function loadVoices() {
        if (!speechSynth) return;
        const voices = speechSynth.getVoices();
        selectVoices.innerHTML = '';
        
        voices.forEach((voice, index) => {
            // Filter common languages for clarity
            if (voice.lang.includes('en') || voice.lang.includes('es') || voice.lang.includes('fr')) {
                const option = document.createElement('option');
                option.value = index;
                option.textContent = `${voice.name} (${voice.lang})`;
                selectVoices.appendChild(option);
            }
        });
    }

    function stopSpeech() {
        if (speechSynth && speechSynth.speaking) {
            speechSynth.cancel();
        }
        isSpeaking = false;
        btnSpeakText.innerHTML = `<i class="fa-solid fa-volume-high"></i> Narrate`;
        btnSpeakText.className = "btn-accent";
    }

    btnSpeakText.addEventListener('click', () => {
        const text = ocrTextOutput.value.trim();
        if (!text) return;
        
        if (isSpeaking) {
            stopSpeech();
            return;
        }
        
        // Clean text slightly from error codes/symbols
        let speakableText = text.replace(/⚠️/g, 'Warning.').replace(/\[OCR[^\]]*\]/g, '');
        
        speechUtterance = new SpeechSynthesisUtterance(speakableText);
        const voices = speechSynth.getVoices();
        const selectedVoiceIdx = parseInt(selectVoices.value);
        
        if (voices[selectedVoiceIdx]) {
            speechUtterance.voice = voices[selectedVoiceIdx];
        }
        
        speechUtterance.onend = () => {
            stopSpeech();
        };
        
        speechUtterance.onerror = () => {
            stopSpeech();
        };
        
        isSpeaking = true;
        btnSpeakText.innerHTML = `<i class="fa-solid fa-circle-stop"></i> Stop Speech`;
        btnSpeakText.className = "btn-secondary";
        
        speechSynth.speak(speechUtterance);
    });

    // ----------------------------------------------------
    // 6. OBJECT DETECTION SYSTEM LOGIC
    // ----------------------------------------------------

    sliderConfidence.addEventListener('input', () => {
        confidenceValDisplay.textContent = `${sliderConfidence.value}%`;
    });

    // Detection Drag & Drop Handlers
    bindDragEvents(detectDropzone, detectFileInput, handleDetectUpload);

    function handleDetectUpload(file) {
        if (!file) return;
        
        // Confidence threshold from slider
        const confidenceVal = parseFloat(sliderConfidence.value) / 100.0;
        
        const formData = new FormData();
        formData.append('file', file);
        formData.append('confidence_threshold', confidenceVal);

        let apiEndpoint;
        if (selectedDetectEngine === 'yolov8') {
            apiEndpoint = '/api/detect_yolo';
            showLoader("Initialising YOLOv8 engine (first run downloads ~6 MB weights)...");
        } else {
            apiEndpoint = '/api/detect';
            showLoader("Running deep convolutional networks...");
        }
        
        // Show input preview locally using FileReader to feel premium fast
        const reader = new FileReader();
        reader.onload = (e) => {
            detectInputPreview.src = e.target.result;
        };
        reader.readAsDataURL(file);
        
        fetch(apiEndpoint, {
            method: 'POST',
            body: formData
        })
        .then(res => {
            if (!res.ok) {
                // If it's 400 (missing model weight) or 503 (engine not ready), show warning alert
                if (res.status === 400 || res.status === 503) {
                    return res.json().then(err => {
                        showToast(err.detail || "Engine not ready. Check Control Panel.", "warning");
                        throw new Error(err.detail);
                    });
                }
                throw new Error("DNN inference failure.");
            }
            return res.json();
        })
        .then(data => {
            // Render annotated output image
            detectOutputPreview.src = data.annotated_image_b64;
            detectPerfTime.textContent = `Inference: ${data.execution_time_ms.toFixed(1)} ms`;
            
            // Set download anchor
            btnDownloadFrame.href = data.annotated_image_b64;
            
            // Populate metrics pill
            const entitiesCount = data.objects_detected_count;
            const engineLabel = selectedDetectEngine === 'yolov8' ? 'YOLOv8' : 'MobileNet-SSD';
            detectCountPill.textContent = `${entitiesCount} ${entitiesCount === 1 ? 'Entity' : 'Entities'} · ${engineLabel}`;
            
            // Populate metric list grid table
            detectResultsTable.innerHTML = '';
            
            if (data.detections.length === 0) {
                detectResultsTable.innerHTML = `
                    <tr>
                        <td colspan="3" class="text-center text-muted py-4">
                            <i class="fa-solid fa-eye-slash"></i> No objects classified above ${sliderConfidence.value}% confidence threshold.
                        </td>
                    </tr>
                `;
            } else {
                data.detections.forEach(obj => {
                    const row = document.createElement('tr');
                    
                    // Create premium colors mapping
                    const colorStyle = `background: rgba(6, 182, 212, 0.08); border: 1px solid rgba(6, 182, 212, 0.3); color: var(--accent);`;
                    
                    row.innerHTML = `
                        <td>
                            <span class="entity-pill" style="${colorStyle}">${obj.class_name.toUpperCase()}</span>
                        </td>
                        <td>
                            <span class="confidence-value font-bold text-accent">${obj.confidence.toFixed(1)}%</span>
                        </td>
                        <td>
                            <span class="box-coordinates">BBox: [${obj.box.join(', ')}]</span>
                        </td>
                    `;
                    detectResultsTable.appendChild(row);
                });
            }
            
            // After first YOLOv8 run, refresh status badges (model now loaded)
            if (selectedDetectEngine === 'yolov8') querySystemStatus();
            
            // Toggle viewcards
            detectDropzone.classList.add('hidden');
            detectWorkspaceCard.classList.remove('hidden');
            detectEntitiesCard.classList.remove('hidden');
        })
        .catch(err => {
            showToast("Failed to run spatial DNN vision inference.", "error");
            console.error(err);
        })
        .finally(() => {
            hideLoader();
        });
    }

    // Reset Detection Dashboard
    btnResetDetect.addEventListener('click', () => {
        detectFileInput.value = "";
        detectInputPreview.src = "";
        detectOutputPreview.src = "";
        
        detectWorkspaceCard.classList.add('hidden');
        detectEntitiesCard.classList.add('hidden');
        detectDropzone.classList.remove('hidden');
    });

    // ----------------------------------------------------
    // 7. UTILITIES & REUSABLE HANDLERS
    // ----------------------------------------------------

    function bindDragEvents(dropzone, fileInput, uploadCallback) {
        // Dropzone clicking
        dropzone.addEventListener('click', (e) => {
            if (e.target.tagName !== 'BUTTON' && e.target.tagName !== 'SPAN') {
                fileInput.click();
            }
        });
        
        fileInput.addEventListener('change', () => {
            if (fileInput.files.length > 0) {
                uploadCallback(fileInput.files[0]);
            }
        });
        
        // Drag-and-drop state indicators
        ['dragenter', 'dragover'].forEach(eventName => {
            dropzone.addEventListener(eventName, (e) => {
                e.preventDefault();
                e.stopPropagation();
                dropzone.classList.add('drag-active');
            }, false);
        });

        ['dragleave', 'drop'].forEach(eventName => {
            dropzone.addEventListener(eventName, (e) => {
                e.preventDefault();
                e.stopPropagation();
                dropzone.classList.remove('drag-active');
            }, false);
        });
        
        // Catch drop file payload
        dropzone.addEventListener('drop', (e) => {
            const dt = e.dataTransfer;
            const files = dt.files;
            if (files.length > 0) {
                uploadCallback(files[0]);
            }
        }, false);
    }

    // Premium dynamic modal loader indicators
    function showLoader(message = "Processing visual feeds...") {
        appLoadingText.textContent = message;
        appLoadingOverlay.classList.remove('hidden');
    }

    function hideLoader() {
        appLoadingOverlay.classList.add('hidden');
    }

    // Micro-toast notifications system
    function showToast(message, type = "info") {
        const toast = document.createElement('div');
        toast.className = `toast-notif toast-${type}`;
        
        let icon = '<i class="fa-solid fa-circle-info"></i>';
        if (type === 'success') icon = '<i class="fa-solid fa-circle-check"></i>';
        if (type === 'error') icon = '<i class="fa-solid fa-circle-xmark"></i>';
        if (type === 'warning') icon = '<i class="fa-solid fa-triangle-exclamation"></i>';
        
        toast.innerHTML = `${icon} <span>${message}</span>`;
        document.body.appendChild(toast);
        
        // Trigger show slide in
        setTimeout(() => toast.classList.add('show'), 10);
        
        // Trigger destroy
        setTimeout(() => {
            toast.classList.remove('show');
            setTimeout(() => document.body.removeChild(toast), 300);
        }, 4000);
    }

    // ----------------------------------------------------
    // 8. DEMO IMAGE MATRIX GENERATOR HANDLER
    // ----------------------------------------------------
    window.loadDemoImage = function(module, demoName) {
        showLoader("Injecting premium visual demo matrices...");
        
        // Retrieve dynamic demo files located in 'demo/' relative directory
        const imgPath = `demo_${demoName}.jpg`;
        
        fetch(imgPath)
            .then(res => {
                if (!res.ok) throw new Error("Demo visual frame is not downloaded.");
                return res.blob();
            })
            .then(blob => {
                const file = new File([blob], `${demoName}_demo.jpg`, { type: 'image/jpeg' });
                
                if (module === 'ocr') {
                    handleOcrUpload(file);
                } else if (module === 'detect') {
                    handleDetectUpload(file);
                }
            })
            .catch(err => {
                showToast("Demo image not found. Ensure demo resources are initialized.", "error");
                hideLoader();
                console.error(err);
            });
    };
});
