import os
import torch
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torchvision.utils import make_grid, save_image

def save_sample_images(generator, epoch, latent_dim, device, n_images=16, folder="samples"):
    os.makedirs(folder, exist_ok=True)
    generator.eval()
    with torch.no_grad():
        z = torch.randn(n_images, latent_dim, device=device)
        generated = generator(z)
        generated = (generated + 1) / 2
        save_image(generated, os.path.join(folder, f"epoch_{epoch:04d}.png"), nrow=4, normalize=False)
    generator.train()

def generate_single_image(generator, latent_dim, device):
    generator.eval()
    with torch.no_grad():
        z = torch.randn(1, latent_dim, device=device)
        generated = generator(z)
        generated = (generated + 1) / 2
        generated = generated.squeeze(0).cpu()
        if generated.shape[0] == 1:
            img_array = generated.squeeze(0).numpy() * 255
            img = Image.fromarray(img_array.astype(np.uint8), mode='L')
        else:
            img_array = generated.permute(1, 2, 0).numpy() * 255
            img = Image.fromarray(img_array.astype(np.uint8))
    return img

def generate_grid(generator, latent_dim, device, n_images=16):
    generator.eval()
    with torch.no_grad():
        z = torch.randn(n_images, latent_dim, device=device)
        generated = generator(z)
        generated = (generated + 1) / 2
        grid = make_grid(generated, nrow=4, padding=2)
        grid_np = grid.cpu().permute(1, 2, 0).numpy() * 255
        if grid_np.shape[2] == 1:
            grid_np = grid_np.squeeze(2)
            img = Image.fromarray(grid_np.astype(np.uint8), mode='L')
        else:
            img = Image.fromarray(grid_np.astype(np.uint8))
    return img

def interpolate_images(generator, latent_dim, device, steps=10):
    generator.eval()
    with torch.no_grad():
        z1 = torch.randn(1, latent_dim, device=device)
        z2 = torch.randn(1, latent_dim, device=device)
        images = []
        for alpha in np.linspace(0, 1, steps):
            z = z1 * (1 - alpha) + z2 * alpha
            img = generator(z)
            img = (img + 1) / 2
            images.append(img)
        images = torch.cat(images, dim=0)
        grid = make_grid(images, nrow=steps, padding=2)
        grid_np = grid.cpu().permute(1, 2, 0).numpy() * 255
        if grid_np.shape[2] == 1:
            grid_np = grid_np.squeeze(2)
            result = Image.fromarray(grid_np.astype(np.uint8), mode='L')
        else:
            result = Image.fromarray(grid_np.astype(np.uint8))
    return result

def plot_losses(g_losses, d_losses, save_path="samples/loss_plot.png"):
    plt.figure(figsize=(10, 5))
    plt.title("Generator and Discriminator Loss")
    plt.plot(g_losses, label="Generator")
    plt.plot(d_losses, label="Discriminator")
    plt.xlabel("Iterations")
    plt.ylabel("Loss")
    plt.legend()
    plt.savefig(save_path)
    plt.close()
