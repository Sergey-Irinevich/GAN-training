import torch
from torch import nn
import torchvision

import numpy as np
from PIL import Image, ImageTk

import tkinter as tk


class Generator(nn.Module):
    def __init__(self, latent_dim):
        super(Generator, self).__init__()

        self.model = nn.Sequential(
            nn.Linear(latent_dim, 128 * 28 * 28),
            nn.ReLU(),
            nn.Unflatten(1, (128, 28, 28)),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128, momentum=0.78),
            nn.ReLU(),
            nn.Conv2d(128, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64, momentum=0.78),
            nn.ReLU(),
            nn.Conv2d(64, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32, momentum=0.78),
            nn.ReLU(),
            nn.Conv2d(32, 1, kernel_size=3, stride=1, padding=1),
            nn.Tanh()
        )

    def forward(self, z):
        img = self.model(z)
        return img


class PhotoCanvas(tk.Canvas):
    def __init__(self, *args, **kwargs):
        super(PhotoCanvas, self).__init__(*args, **kwargs)

    def generate_image(self):
        latent_dim = 100
        self.generator = Generator(latent_dim)
        self.generator.load_state_dict(torch.load("generator_model.pth"))
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.generator.to(device)

        z = torch.randn(16, latent_dim, device=device)
        generated = self.generator(z).detach().cpu()
        grid = torchvision.utils.make_grid(generated, nrow=4, normalize=True)
        img = np.transpose(grid, (1, 2, 0))
        img = np.ones(img.shape) - img.numpy()
        img *= 255
        img = img.astype(np.uint8)
        self.image = Image.fromarray(img).resize((200, 200))
        self.photo = ImageTk.PhotoImage(image=self.image)
        canvas.create_image(0, 0, image=self.photo, anchor=tk.NW)


window = tk.Tk()

canvas = PhotoCanvas(window, width=200, height=200, background="white")
canvas.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)

button = tk.Button(window, text="Generate", command=canvas.generate_image)
button.grid(row=1, column=0, sticky="nsew", padx=10, pady=10)

window.mainloop()
