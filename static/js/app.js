const messageInput = document.getElementById("messageInput");
const analyzeBtn = document.getElementById("analyzeBtn");
const rewriteBtn = document.getElementById("rewriteBtn");
const targetTone = document.getElementById("targetTone");
const targetAudience = document.getElementById("targetAudience");
const explanation = document.getElementById("explanation");
const toneChip = document.getElementById("toneChip");
const confidenceValue = document.getElementById("confidenceValue");
const confidenceBar = document.getElementById("confidenceBar");
const probabilityGrid = document.getElementById("probabilityGrid");
const modelGrid = document.getElementById("modelGrid");
const rewriteOutput = document.getElementById("rewriteOutput");
const rewriteMeta = document.getElementById("rewriteMeta");
const themeToggle = document.getElementById("themeToggle");

const toneClasses = ["friendly", "aggressive", "dry", "flirtatious", "neutral"];

function setToneChip(toneText) {
    toneChip.className = "tone-chip";
    if (toneClasses.includes(toneText)) {
        toneChip.classList.add(`chip-${toneText}`);
    }
    toneChip.textContent = toneText;
}

function renderProbabilityGrid(probabilities) {
    probabilityGrid.innerHTML = "";
    const sorted = Object.entries(probabilities).sort((a, b) => b[1] - a[1]);
    sorted.forEach(([tone, value]) => {
        const item = document.createElement("div");
        item.className = "prob-item";
        item.innerHTML = `
            <div class="prob-tone">${tone}</div>
            <div class="prob-value">${Math.round(value * 100)}%</div>
        `;
        probabilityGrid.appendChild(item);
    });
}

function renderModelGrid(mlBreakdown) {
    modelGrid.innerHTML = "";
    if (!Object.keys(mlBreakdown).length) {
        const item = document.createElement("div");
        item.className = "model-item";
        item.innerHTML = `<div class="model-title">ensemble status</div><div class="model-value">Awaiting analysis</div>`;
        modelGrid.appendChild(item);
        return;
    }
    Object.entries(mlBreakdown).forEach(([modelName, values]) => {
        const top = Object.entries(values).sort((a, b) => b[1] - a[1])[0];
        const item = document.createElement("div");
        item.className = "model-item";
        item.innerHTML = `
            <div class="model-title">${modelName.replace("_", " ")}</div>
            <div class="model-value">${top[0]} (${Math.round(top[1] * 100)}%)</div>
        `;
        modelGrid.appendChild(item);
    });
}

function setTheme(theme) {
    document.body.setAttribute("data-theme", theme);
    themeToggle.textContent = theme === "dark" ? "Light Mode" : "Dark Mode";
    localStorage.setItem("tone-theme", theme);
}

async function analyzeText() {
    const text = messageInput.value.trim();
    if (!text) {
        explanation.textContent = "Please enter a message to analyze.";
        return;
    }

    analyzeBtn.disabled = true;
    analyzeBtn.textContent = "Analyzing...";

    try {
        const response = await fetch("/api/analyze", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ text }),
        });

        if (!response.ok) {
            throw new Error("Could not complete analysis.");
        }

        const data = await response.json();
        setToneChip(data.tone);
        explanation.textContent = data.explanation;
        confidenceValue.textContent = `${Math.round(data.confidence * 100)}%`;
        confidenceBar.style.width = `${Math.round(data.confidence * 100)}%`;
        renderProbabilityGrid(data.probabilities);
        renderModelGrid(data.ml_breakdown || {});
    } catch (error) {
        setToneChip("Error");
        explanation.textContent = error.message;
    } finally {
        analyzeBtn.disabled = false;
        analyzeBtn.textContent = "Analyze Tone";
    }
}

async function rewriteText() {
    const text = messageInput.value.trim();
    if (!text) {
        rewriteOutput.textContent = "Type a message first to rewrite it.";
        rewriteMeta.textContent = "";
        return;
    }

    rewriteBtn.disabled = true;
    rewriteBtn.textContent = "Rewriting...";

    try {
        const response = await fetch("/api/rewrite", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                text,
                target_tone: targetTone.value,
                audience: targetAudience.value,
            }),
        });

        if (!response.ok) {
            throw new Error("Rewrite request failed.");}
        const data = await response.json();
        rewriteOutput.textContent = data.rewritten_text || "No rewrite generated.";
        const mlPct = Math.round((data.ml_confidence || 0) * 100);
        const scored = data.candidates_scored || 0;
        rewriteMeta.textContent =
            `(beta) ML confidence: ${mlPct}% · scored ${scored} candidates · source tone: ${data.source_tone || "unknown"} · experimental output`;
    } catch (error) {
        rewriteOutput.textContent = error.message;
        rewriteMeta.textContent = "";
    } finally {
        rewriteBtn.disabled = false;
        rewriteBtn.textContent = "Rewrite Message (beta)";}}
analyzeBtn.addEventListener("click", analyzeText);
rewriteBtn.addEventListener("click", rewriteText);
themeToggle.addEventListener("click", () => {
    const current = document.body.getAttribute("data-theme");
    setTheme(current === "dark" ? "light" : "dark");});
const savedTheme = localStorage.getItem("tone-theme");
if (savedTheme === "light" || savedTheme === "dark") {
    setTheme(savedTheme);}
renderModelGrid({});