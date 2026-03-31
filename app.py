import os
import time
import torch
from flask import Flask, render_template, jsonify, request, url_for
from model import GeneratorMNIST
from utils import generate_single_image, generate_grid, interpolate_images

app = Flask(__name__)
LATENT_DIM = 100
MODEL_PATH = "checkpoints/generator_final.pt"
os.makedirs("static/generated", exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
generator = None

def load_model():
    global generator
    generator = GeneratorMNIST(latent_dim=LATENT_DIM).to(device)
    if os.path.exists(MODEL_PATH):
        generator.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        generator.eval()
        print(f"Generator loaded from {MODEL_PATH}")
    else:
        print(f"No model found. Run 'python3 train.py' first!")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/generate', methods=['POST'])
def generate():
    if generator is None:
        return jsonify({'success': False, 'error': 'Model not loaded'})
    try:
        data = request.get_json()
        mode = data.get('mode', 'grid')
        num_images = data.get('num_images', 16)
        start_time = time.time()

        if mode == 'single':
            img = generate_single_image(generator, LATENT_DIM, device)
            filename = f"single_{int(time.time())}.png"
        elif mode == 'grid':
            img = generate_grid(generator, LATENT_DIM, device, num_images)
            filename = f"grid_{int(time.time())}.png"
        elif mode == 'interpolate':
            img = interpolate_images(generator, LATENT_DIM, device, steps=10)
            filename = f"interp_{int(time.time())}.png"
        else:
            return jsonify({'success': False, 'error': f'Unknown mode: {mode}'})

        save_path = os.path.join("static/generated", filename)
        img.save(save_path)
        elapsed = time.time() - start_time

        return jsonify({
            'success': True,
            'image_url': url_for('static', filename=f'generated/{filename}'),
            'time_taken': f'{elapsed:.2f}s',
            'mode': mode
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

if __name__ == '__main__':
    load_model()
    print("=" * 50)
    print("AI Image Generator Web Interface")
    print(f"Open: http://localhost:5000")
    print("=" * 50)
    app.run(debug=True, host='0.0.0.0', port=8080)
