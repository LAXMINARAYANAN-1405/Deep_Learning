// webapp/static/js/app.js

/* ── File drag & drop + preview ─────────────────────────────── */
(function () {
  const area    = document.getElementById("upload-area");
  const fileIn  = document.getElementById("file-input");
  const preview = document.getElementById("upload-preview");
  const previewImg  = document.getElementById("preview-img");
  const previewName = document.getElementById("preview-name");
  const submitBtn   = document.getElementById("submit-btn");
  const spinner     = document.getElementById("spinner-overlay");
  const form        = document.getElementById("predict-form");

  if (!area) return;   // Not on upload page

  // Click anywhere on the area to open file dialog
  area.addEventListener("click", (e) => {
    if (e.target !== fileIn) fileIn.click();
  });

  // Drag events
  ["dragenter", "dragover"].forEach(evt => {
    area.addEventListener(evt, (e) => {
      e.preventDefault();
      area.classList.add("drag-over");
    });
  });
  ["dragleave", "drop"].forEach(evt => {
    area.addEventListener(evt, (e) => {
      e.preventDefault();
      area.classList.remove("drag-over");
    });
  });
  area.addEventListener("drop", (e) => {
    const files = e.dataTransfer.files;
    if (files.length) {
      fileIn.files = files;
      showPreview(files[0]);
    }
  });

  fileIn.addEventListener("change", () => {
    if (fileIn.files.length) showPreview(fileIn.files[0]);
  });

  function showPreview(file) {
    const allowed = ["image/jpeg", "image/jpg", "image/png"];
    if (!allowed.includes(file.type)) {
      alert("Please upload a JPG, JPEG, or PNG image.");
      return;
    }
    const reader = new FileReader();
    reader.onload = (e) => {
      previewImg.src = e.target.result;
      previewName.textContent = file.name;
      preview.style.display = "flex";
      submitBtn.disabled = false;
    };
    reader.readAsDataURL(file);
  }

  // Show spinner on submit
  if (form && spinner) {
    form.addEventListener("submit", () => {
      spinner.classList.add("active");
      if (submitBtn) {
        submitBtn.disabled = true;
        submitBtn.textContent = "Analysing…";
      }
    });
  }
})();

/* ── Score bar animation ─────────────────────────────────────── */
(function () {
  const thumb = document.getElementById("score-thumb");
  if (!thumb) return;
  const pct = parseFloat(thumb.dataset.score || 50);
  // Slight delay so the CSS transition is visible
  requestAnimationFrame(() => {
    setTimeout(() => { thumb.style.left = pct + "%"; }, 80);
  });
})();
