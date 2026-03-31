import os
import torch
from model import GeneratorMNIST
from utils import generate_single_image, generate_grid, interpolate_images
import argparse

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    generator = GeneratorMNIST(latent_dim=args.latent_dim).to(device)
    if not os.path.exists(args.model_path):
        print(f"Model not found: {args.model_path}")
        print("Run 'python3 train.py' first!")
        return
    generator.load_state_dict(torch.load(args.model_path, map_location=device))
    generator.eval()
    os.makedirs("static/generated", exist_ok=True)

    if args.mode == "single":
        for i in range(args.num_images):
            img = generate_single_image(generator, args.latent_dim, device)
            img.save(f"static/generated/image_{i+1}.png")
            print(f"Saved: image_{i+1}.png")
    elif args.mode == "grid":
        img = generate_grid(generator, args.latent_dim, device, args.num_images)
        img.save("static/generated/grid.png")
        print("Saved: grid.png")
    elif args.mode == "interpolate":
        img = interpolate_images(generator, args.latent_dim, device, 10)
        img.save("static/generated/interpolation.png")
        print("Saved: interpolation.png")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="grid", choices=["single", "grid", "interpolate"])
    parser.add_argument("--num_images", type=int, default=16)
    parser.add_argument("--latent_dim", type=int, default=100)
    parser.add_argument("--model_path", type=str, default="checkpoints/generator_final.pt")
    args = parser.parse_args()
    main(args)
