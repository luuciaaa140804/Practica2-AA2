import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

# --- 1. PREPARACIÓN DE DATOS ---
print("Cargando datos...")
# Usamos ToTensor para tener rango [0, 1], que va bien con la Sigmoid final
transform = transforms.ToTensor()

mnist_data = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
data_loader = torch.utils.data.DataLoader(dataset=mnist_data,
                                          batch_size=64,
                                          shuffle=True)


# Función auxiliar para VISUALIZAR RESULTADOS (Requisito: 3 filas)
def plot_results(model, data_loader, task='denoising'):
    model.eval()
    images, _ = next(iter(data_loader))
    images = images[:9]  # Tomamos 9 imágenes de muestra

    with torch.no_grad():
        if task == 'denoising':
            # Crear versión ruidosa
            inputs = images + 0.5 * torch.randn(*images.shape)
            inputs = torch.clamp(inputs, 0., 1.)  # Mantener entre 0 y 1
            outputs = model(inputs)
            title_mid = "Imagen con Ruido"
        elif task == 'super_res':
            # Crear versión pequeña (14x14)
            inputs = F.interpolate(images, size=(14, 14), mode='bilinear', align_corners=False)
            outputs = model(inputs)
            title_mid = "Baja Res (14x14)"

    plt.figure(figsize=(12, 6))
    for i in range(9):
        # Fila 1: Imágenes Reales (Originales 28x28)
        plt.subplot(3, 9, i + 1)
        plt.imshow(images[i].squeeze(), cmap='gray')
        plt.axis('off')
        if i == 4: plt.title("Originales (28x28)")

        # Fila 2: Input Modificado (Ruido o Pequeña)
        plt.subplot(3, 9, i + 10)
        plt.imshow(inputs[i].squeeze(), cmap='gray')
        plt.axis('off')
        if i == 4: plt.title(title_mid)

        # Fila 3: Generadas por el Autoencoder
        plt.subplot(3, 9, i + 19)
        plt.imshow(outputs[i].squeeze(), cmap='gray')
        plt.axis('off')
        if i == 4: plt.title("Reconstruidas")

    plt.suptitle(f"Resultados Tarea: {task.capitalize()}")
    plt.show()


# --- 2. TAREA 1: ELIMINACIÓN DE RUIDO (DENOISING) ---
print("\n--- INICIANDO TAREA 1: ELIMINACIÓN DE RUIDO ---")


class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        # Encoder: 28x28 -> 1x1
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1),  # -> 14x14
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),  # -> 7x7
            nn.ReLU(),
            nn.Conv2d(32, 64, 7)  # -> 1x1
        )

        # Decoder: 1x1 -> 28x28
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 7),  # -> 7x7
            nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 3, stride=2, padding=1, output_padding=1),  # -> 14x14
            nn.ReLU(),
            nn.ConvTranspose2d(16, 1, 3, stride=2, padding=1, output_padding=1),  # -> 28x28
            nn.Sigmoid()
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


model_denoise = Autoencoder()
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model_denoise.parameters(), lr=1e-3, weight_decay=1e-5)
num_epochs = 3  # Puedes subirlo a 5 o 10 para mejor resultado

for epoch in range(num_epochs):
    for (img, _) in data_loader:
        # Generar ruido gaussiano
        noisy_imgs = img + 0.5 * torch.randn(*img.shape)
        noisy_imgs = torch.clamp(noisy_imgs, 0., 1.)

        # Forward
        recon = model_denoise(noisy_imgs)
        # Loss: comparamos reconstrucción vs IMAGEN LIMPIA ORIGINAL
        loss = criterion(recon, img)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print(f'Denoising Epoch:{epoch + 1}, Loss:{loss.item():.4f}')

# Mostrar resultados Tarea 1
plot_results(model_denoise, data_loader, task='denoising')

# --- 3. TAREA 2: SUPER-RESOLUCIÓN ---
print("\n--- INICIANDO TAREA 2: SUPER-RESOLUCIÓN ---")


class AutoencoderSuperRes(nn.Module):
    def __init__(self):
        super().__init__()

        # ENCODER MODIFICADO: Entrada 14x14
        # Eliminamos la primera capa de reducción para adaptarnos al tamaño menor
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1),  # 14x14 -> 7x7
            nn.ReLU(),
            nn.Conv2d(32, 64, 7)  # 7x7 -> 1x1
        )

        # DECODER: Salida 28x28 (Igual que el original)
        # Debe reconstruir hasta el tamaño grande
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 7),  # 1x1 -> 7x7
            nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 3, stride=2, padding=1, output_padding=1),  # 7x7 -> 14x14
            nn.ReLU(),
            nn.ConvTranspose2d(16, 1, 3, stride=2, padding=1, output_padding=1),  # 14x14 -> 28x28
            nn.Sigmoid()
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


model_sr = AutoencoderSuperRes()
optimizer_sr = torch.optim.Adam(model_sr.parameters(), lr=1e-3, weight_decay=1e-5)

for epoch in range(num_epochs):
    for (img, _) in data_loader:
        # Reducimos la imagen a 14x14 para simular baja resolución
        low_res_imgs = F.interpolate(img, size=(14, 14), mode='bilinear', align_corners=False)

        # Forward: Entra la pequeña (14x14)
        recon = model_sr(low_res_imgs)

        # Loss: Comparamos salida (28x28) vs ORIGINAL (28x28)
        loss = criterion(recon, img)

        optimizer_sr.zero_grad()
        loss.backward()
        optimizer_sr.step()

    print(f'SuperRes Epoch:{epoch + 1}, Loss:{loss.item():.4f}')

# Mostrar resultados Tarea 2
plot_results(model_sr, data_loader, task='super_res')

print("\n¡Práctica finalizada!")
