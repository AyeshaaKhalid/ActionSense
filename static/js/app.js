const fileInput = document.getElementById("file-input");
const urlInput  = document.getElementById("url-input");

const btnRun   = document.getElementById("btn-run");
const btnClear = document.getElementById("btn-clear");

const previewImg = document.getElementById("preview-image");
const previewPlaceholder = document.getElementById("preview-placeholder");
const statusEl = document.getElementById("status");

const listEl = document.getElementById("detection-list");
const resAction = document.getElementById("res-action");
const resConf = document.getElementById("res-conf");
const resCap = document.getElementById("res-cap");

let selectedFile = null;
let selectedUrl  = "";

function setStatus(msg, isError=false){
  statusEl.textContent = msg;
  statusEl.style.color = isError ? "#b91c1c" : "#1e293b";
}

function setResultsEmpty(){
  resAction.textContent = "—";
  resConf.textContent = "—";
  resCap.textContent = "—";
  listEl.innerHTML = `<li class="muted">Run inference to see action + caption here.</li>`;
}

function resetUI(){
  selectedFile = null;
  selectedUrl = "";
  if (fileInput) fileInput.value = "";
  if (urlInput) urlInput.value = "";

  previewImg.style.display = "none";
  previewImg.src = "";
  previewPlaceholder.style.display = "block";

  setResultsEmpty();
  setStatus("");
}

function showPreviewFromUrl(url){
  previewImg.src = url;
  previewImg.style.display = "block";
  previewPlaceholder.style.display = "none";
}

fileInput?.addEventListener("change", (e) => {
  const f = e.target.files?.[0];
  if (!f) return;

  selectedFile = f;
  selectedUrl = "";
  if (urlInput) urlInput.value = "";

  const objUrl = URL.createObjectURL(f);
  showPreviewFromUrl(objUrl);

  setResultsEmpty();
  setStatus("Image selected (upload). Click Run Inference.");
});

urlInput?.addEventListener("input", (e) => {
  const u = (e.target.value || "").trim();
  selectedUrl = u;
  if (!u) return;

  // URL mode -> clear file
  selectedFile = null;
  if (fileInput) fileInput.value = "";

  showPreviewFromUrl(u);

  setResultsEmpty();
  setStatus("Image selected (URL). Click Run Inference.");
});

btnClear?.addEventListener("click", () => resetUI());

async function fetchUrlAsFile(imageUrl){
  // fetch -> blob -> convert to File so backend same endpoint use kare
  const r = await fetch(imageUrl, { mode: "cors" });
  if (!r.ok) throw new Error("Could not fetch image from URL (check link / CORS).");
  const blob = await r.blob();

  const type = blob.type || "image/jpeg";
  const ext = type.includes("png") ? "png" : type.includes("webp") ? "webp" : "jpg";
  return new File([blob], `url_image.${ext}`, { type });
}

btnRun?.addEventListener("click", async () => {
  try {
    let fileToSend = null;

    if (selectedFile){
      fileToSend = selectedFile;
    } else if (selectedUrl){
      setStatus("Fetching URL image...");
      fileToSend = await fetchUrlAsFile(selectedUrl);
    } else {
      setStatus("Please upload an image OR paste an image URL first.", true);
      return;
    }

    setStatus("Running inference...");
    listEl.innerHTML = `<li class="muted">Processing...</li>`;

    const form = new FormData();
    form.append("file", fileToSend);

    const resp = await fetch("/api/predict", { method: "POST", body: form });
    const data = await resp.json();

    if (!resp.ok || !data.ok){
      throw new Error(data.error || "Prediction failed");
    }

    resAction.textContent = data.label;
    resConf.textContent = Number(data.confidence || 0).toFixed(3);
    resCap.textContent = data.caption;

    listEl.innerHTML = `
      <li><span>Action:</span> ${data.label}</li>
      <li><span>Confidence:</span> ${Number(data.confidence || 0).toFixed(3)}</li>
      <li><span>Caption:</span> ${data.caption}</li>
    `;

    setStatus("Done ✅");
  } catch (e){
    console.error(e);
    setStatus("Error: " + e.message, true);
    listEl.innerHTML = `<li class="muted">Error occurred. Try another URL or upload file.</li>`;
  }
});

resetUI();
