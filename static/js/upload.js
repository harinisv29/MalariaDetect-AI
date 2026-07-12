/* Drag & drop upload, preview, and AJAX prediction request. */
(function () {
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("fileInput");
  const dropzoneContent = document.getElementById("dropzoneContent");
  const previewContent = document.getElementById("previewContent");
  const previewImage = document.getElementById("previewImage");
  const removeImageBtn = document.getElementById("removeImageBtn");
  const analyzeBtn = document.getElementById("analyzeBtn");
  const uploadForm = document.getElementById("uploadForm");
  const errorBox = document.getElementById("errorBox");
  const loadingBox = document.getElementById("loadingBox");

  let selectedFile = null;

  function showError(message) {
    errorBox.textContent = message;
    errorBox.classList.remove("hidden");
  }

  function clearError() {
    errorBox.textContent = "";
    errorBox.classList.add("hidden");
  }

  function setFile(file) {
    if (!file) return;

    const allowed = ["image/png", "image/jpeg", "image/bmp", "image/tiff", "image/tif"];
    const validExt = /\.(png|jpe?g|bmp|tiff?|)$/i.test(file.name);
    if (!validExt) {
      showError("Unsupported file type. Please upload a PNG, JPG, BMP or TIFF image.");
      return;
    }
    if (file.size > 8 * 1024 * 1024) {
      showError("File too large. Maximum allowed size is 8 MB.");
      return;
    }

    clearError();
    selectedFile = file;

    const reader = new FileReader();
    reader.onload = function (e) {
      previewImage.src = e.target.result;
      dropzoneContent.classList.add("hidden");
      previewContent.classList.remove("hidden");
      analyzeBtn.disabled = false;
    };
    reader.readAsDataURL(file);
  }

  dropzone.addEventListener("click", function (e) {
    if (previewContent.classList.contains("hidden")) {
      fileInput.click();
    }
  });

  fileInput.addEventListener("change", function () {
    if (fileInput.files.length) setFile(fileInput.files[0]);
  });

  ["dragenter", "dragover"].forEach((evt) => {
    dropzone.addEventListener(evt, function (e) {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.add("drag-over");
    });
  });

  ["dragleave", "drop"].forEach((evt) => {
    dropzone.addEventListener(evt, function (e) {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.remove("drag-over");
    });
  });

  dropzone.addEventListener("drop", function (e) {
    const files = e.dataTransfer.files;
    if (files.length) setFile(files[0]);
  });

  removeImageBtn.addEventListener("click", function (e) {
    e.stopPropagation();
    selectedFile = null;
    fileInput.value = "";
    previewImage.src = "";
    previewContent.classList.add("hidden");
    dropzoneContent.classList.remove("hidden");
    analyzeBtn.disabled = true;
    clearError();
  });

  uploadForm.addEventListener("submit", function (e) {
    e.preventDefault();
    if (!selectedFile) {
      showError("Please select an image first.");
      return;
    }

    clearError();
    analyzeBtn.disabled = true;
    loadingBox.classList.remove("hidden");

    const formData = new FormData();
    formData.append("image", selectedFile);

    fetch("/api/predict", {
      method: "POST",
      body: formData,
    })
      .then((response) => response.json().then((data) => ({ status: response.status, data })))
      .then(({ status, data }) => {
        loadingBox.classList.add("hidden");
        if (status !== 200 || !data.success) {
          showError(data.error || "Prediction failed. Please try again.");
          analyzeBtn.disabled = false;
          return;
        }
        window.location.href = data.result_url;
      })
      .catch((err) => {
        loadingBox.classList.add("hidden");
        analyzeBtn.disabled = false;
        showError("Network error. Please check your connection and try again.");
        console.error(err);
      });
  });
})();
