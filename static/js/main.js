document.getElementById('numImages').addEventListener('input', (e) => {
    document.getElementById('numImagesLabel').textContent = e.target.value;
});

async function generateImages() {
    const mode = document.getElementById('mode').value;
    const numImages = document.getElementById('numImages').value;
    const btn = document.getElementById('generateBtn');
    const loading = document.getElementById('loading');
    const result = document.getElementById('result');

    btn.disabled = true;
    btn.textContent = 'Generating...';
    loading.classList.remove('hidden');
    result.classList.add('hidden');

    try {
        const response = await fetch('/generate', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({ mode: mode, num_images: parseInt(numImages) })
        });
        const data = await response.json();

        if (data.success) {
            document.getElementById('generatedImage').src = data.image_url + '?t=' + Date.now();
            document.getElementById('genTime').textContent = 'Time: ' + data.time_taken;
            document.getElementById('genMode').textContent = 'Mode: ' + mode;
            result.classList.remove('hidden');
            document.getElementById('downloadBtn').disabled = false;

            const gallery = document.getElementById('gallery');
            const img = document.createElement('img');
            img.src = data.image_url + '?t=' + Date.now();
            gallery.insertBefore(img, gallery.firstChild);
            while (gallery.children.length > 12) gallery.removeChild(gallery.lastChild);
        } else {
            alert('Error: ' + data.error);
        }
    } catch (error) {
        alert('Error: ' + error.message);
    } finally {
        btn.disabled = false;
        btn.textContent = 'Generate Images';
        loading.classList.add('hidden');
    }
}

function downloadImage() {
    const img = document.getElementById('generatedImage');
    const link = document.createElement('a');
    link.href = img.src;
    link.download = 'ai_generated_' + Date.now() + '.png';
    link.click();
}
