async function uploadImage() {
    let fileInput = document.getElementById("fileInput");
    let resultEl = document.getElementById("result");

    if (!fileInput.files.length) {
        resultEl.innerText = "Please select an image file first.";
        return;
    }

    let file = fileInput.files[0];
    let formData = new FormData();
    formData.append("file", file);

    resultEl.innerText = "Predicting...";

    try {
        let res = await fetch("http://127.0.0.1:8000/predict/", {
            method: "POST",
            body: formData
        });

        if (!res.ok) {
            throw new Error(`API error: ${res.status} ${res.statusText}`);
        }

        let data = await res.json();
        resultEl.innerText = `Prediction: ${data.prediction}`;
    } catch (err) {
        resultEl.innerText = "Prediction failed: " + err.message;
        console.error(err);
    }
}