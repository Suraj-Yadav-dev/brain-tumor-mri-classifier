const imgInput = document.getElementById("imgInput");
const btnPredict2D = document.getElementById("btnPredict2D");
const result2D = document.getElementById("result2D");
const gradcamImg = document.getElementById("gradcamImg");

const niftiInput = document.getElementById("niftiInput");
const btnPredict3D = document.getElementById("btnPredict3D");
const result3D = document.getElementById("result3D");
const meshViewer = document.getElementById("meshViewer");

btnPredict2D.addEventListener("click", async () => {
  if (!imgInput.files.length) {
    result2D.textContent = "Select a 2D MRI image first.";
    return;
  }
  const form = new FormData();
  form.append("file", imgInput.files[0]);

  result2D.textContent = "Running 2D inference...";
  const res = await fetch("/api/predict", { method: "POST", body: form });
  const data = await res.json();
  result2D.textContent = JSON.stringify(
    { prediction: data.prediction, confidence: data.confidence, probabilities: data.probabilities },
    null,
    2
  );
  if (data.gradcam_overlay) {
    gradcamImg.src = data.gradcam_overlay;
    gradcamImg.style.display = "block";
  }
});

btnPredict3D.addEventListener("click", async () => {
  if (!niftiInput.files.length) {
    result3D.textContent = "Select a .nii or .nii.gz volume first.";
    return;
  }
  const form = new FormData();
  form.append("volume_file", niftiInput.files[0]);

  result3D.textContent = "Running 3D segmentation...";
  const res = await fetch("/api/segmentation/predict?include_mesh=true", {
    method: "POST",
    body: form,
  });
  const data = await res.json();
  result3D.textContent = JSON.stringify(
    { shape: data.shape, spacing: data.spacing, voxel_counts: data.voxel_counts },
    null,
    2
  );
  if (data.mesh) {
    meshViewer.textContent = `Vertices: ${data.mesh.vertex_count} | Faces: ${data.mesh.face_count}`;
  }
});