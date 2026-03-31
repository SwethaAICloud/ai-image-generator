import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from tqdm import tqdm
import argparse
from model import GeneratorMNIST, DiscriminatorMNIST
from utils import save_sample_images, plot_losses

def train(args):
    print("=" * 50)
    print("AI Image Generator - DCGAN Training")
    print("=" * 50)

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    LATENT_DIM = args.latent_dim
    BATCH_SIZE = args.batch_size
    EPOCHS = args.epochs
    LR = args.lr
    IMG_SHAPE = (1, 28, 28)

    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("samples", exist_ok=True)
    os.makedirs("data", exist_ok=True)

    print("Loading MNIST dataset...")
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])

    dataset = datasets.MNIST(root="data", train=True, download=True, transform=transform)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, drop_last=True)
    print(f"Dataset loaded: {len(dataset)} images")

    generator = GeneratorMNIST(latent_dim=LATENT_DIM, img_shape=IMG_SHAPE).to(device)
    discriminator = DiscriminatorMNIST(img_shape=IMG_SHAPE).to(device)

    optimizer_G = optim.Adam(generator.parameters(), lr=LR, betas=(0.5, 0.999))
    optimizer_D = optim.Adam(discriminator.parameters(), lr=LR, betas=(0.5, 0.999))
    criterion = nn.BCELoss()

    g_losses = []
    d_losses = []

    print(f"Starting training for {EPOCHS} epochs...")

    for epoch in range(1, EPOCHS + 1):
        epoch_g_loss = 0
        epoch_d_loss = 0
        pbar = tqdm(dataloader, desc=f"Epoch {epoch}/{EPOCHS}")

        for batch_idx, (real_imgs, _) in enumerate(pbar):
            batch_size = real_imgs.size(0)
            real_imgs = real_imgs.to(device)
            real_labels = torch.ones(batch_size, device=device)
            fake_labels = torch.zeros(batch_size, device=device)

            optimizer_D.zero_grad()
            real_output = discriminator(real_imgs)
            d_loss_real = criterion(real_output, real_labels)
            z = torch.randn(batch_size, LATENT_DIM, device=device)
            fake_imgs = generator(z).detach()
            fake_output = discriminator(fake_imgs)
            d_loss_fake = criterion(fake_output, fake_labels)
            d_loss = (d_loss_real + d_loss_fake) / 2
            d_loss.backward()
            optimizer_D.step()

            optimizer_G.zero_grad()
            z = torch.randn(batch_size, LATENT_DIM, device=device)
            fake_imgs = generator(z)
            fake_output = discriminator(fake_imgs)
            g_loss = criterion(fake_output, real_labels)
            g_loss.backward()
            optimizer_G.step()

            epoch_g_loss += g_loss.item()
            epoch_d_loss += d_loss.item()
            pbar.set_postfix({'D_loss': f'{d_loss.item():.4f}', 'G_loss': f'{g_loss.item():.4f}'})

        avg_g = epoch_g_loss / len(dataloader)
        avg_d = epoch_d_loss / len(dataloader)
        g_losses.append(avg_g)
        d_losses.append(avg_d)
        print(f"  Avg G_Loss: {avg_g:.4f} | Avg D_Loss: {avg_d:.4f}")

        if epoch % 5 == 0 or epoch == 1:
            save_sample_images(generator, epoch, LATENT_DIM, device, n_images=16)
            print(f"  Sample images saved!")

        if epoch % 10 == 0:
            torch.save({
                'epoch': epoch,
                'generator_state_dict': generator.state_dict(),
                'discriminator_state_dict': discriminator.state_dict(),
            }, f"checkpoints/checkpoint_epoch_{epoch}.pt")

    torch.save(generator.state_dict(), "checkpoints/generator_final.pt")
    plot_losses(g_losses, d_losses)
    print("=" * 50)
    print("Training Complete!")
    print("Model saved to checkpoints/generator_final.pt")
    print("Run 'python3 app.py' to start web interface!")
    print("=" * 50)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--latent_dim", type=int, default=100)
    args = parser.parse_args()
    train(args)
