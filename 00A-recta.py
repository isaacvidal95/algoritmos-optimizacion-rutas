import numpy as np
import rasterio
import matplotlib.pyplot as plt

# 1. DEM, colocar ubicacion del DEM

dem_path = r"C:\Users\FERNANDO\Desktop\isaac EMI\articulo carre\DEMCARR.tif"

with rasterio.open(dem_path) as dem:
    Z = dem.read(1)
    bounds = dem.bounds


# 2. PUNTOS 

A = np.array([785400, 7645600])
B = np.array([787000, 7645900])

# 3. RUTA RECTA ENTRE A Y B

n = 50  # número de puntos de la línea

x_line = np.linspace(A[0], B[0], n)
y_line = np.linspace(A[1], B[1], n)

# 4. PLOT

plt.figure(figsize=(10, 6))

plt.imshow(
    Z,
    cmap="terrain",
    extent=[bounds.left, bounds.right, bounds.bottom, bounds.top],
    origin="upper",
    aspect="auto"
)

# Ruta recta
plt.plot(x_line, y_line, 'r-', linewidth=2, label='Ruta recta (baseline)')

# Puntos
plt.scatter(A[0], A[1], c='blue', s=80, label='Inicio', edgecolors='black')
plt.scatter(B[0], B[1], c='green', s=80, label='Fin', edgecolors='black')

plt.colorbar(label="Elevación (m)")
plt.title("DEM + Ruta Recta entre A y B")
plt.xlabel("UTM Este")
plt.ylabel("UTM Norte")
plt.legend()

plt.show()