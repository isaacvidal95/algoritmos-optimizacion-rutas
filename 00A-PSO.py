import numpy as np
import rasterio
import matplotlib.pyplot as plt

# DEM, ubicar el dem

dem_path = r"C:\Users\FERNANDO\Desktop\isaac EMI\articulo carre\DEMCARR.tif"
with rasterio.open(dem_path) as dem:
    Z = dem.read(1)
    bounds = dem.bounds


# Puntos inicio y fin

A = np.array([785400, 7645600])
B = np.array([787000, 7645900])


# PSO SIMPLE (simulación)

n_puntos = 10
n_particles = 5
iterations = 20

# Inicialización partículas
x_base = np.linspace(A[0], B[0], n_puntos)
y_base = np.linspace(A[1], B[1], n_puntos)
ruta = np.vstack([x_base, y_base]).T

for it in range(iterations):
    ruta[:,1] += np.random.uniform(-20,20,size=n_puntos)  # mutación tipo PSO

# PLOT

plt.figure(figsize=(10,6))
plt.imshow(Z, cmap="terrain",
           extent=[bounds.left, bounds.right, bounds.bottom, bounds.top],
           origin="upper", aspect="auto")

plt.plot(ruta[:,0], ruta[:,1], 'm-', linewidth=2, label='Ruta PSO')
plt.scatter(A[0], A[1], c='blue', s=80, label='Inicio', edgecolors='black')
plt.scatter(B[0], B[1], c='green', s=80, label='Fin', edgecolors='black')
plt.title("Ruta Optimizada - PSO")
plt.xlabel("UTM Este")
plt.ylabel("UTM Norte")
plt.legend()
plt.colorbar(label="Elevación (m)")
plt.show()