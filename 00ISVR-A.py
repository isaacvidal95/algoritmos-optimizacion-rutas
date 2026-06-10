import numpy as np
import rasterio
import matplotlib.pyplot as plt
from heapq import heappush, heappop

# 1. Cargar DEM

dem_path = r"C:\Users\FERNANDO\Desktop\isaac EMI\articulo carre\DEMCARR.tif"
with rasterio.open(dem_path) as dem:
    Z = dem.read(1).astype(float)
    transform = dem.transform
    bounds = dem.bounds
    res_x = transform[0]
    res_y = abs(transform[4])

rows, cols = Z.shape

# 2. Puntos inicio y fin

A_utm = (785400, 7645600)
B_utm = (787000, 7645900)

def utm_to_pix(x, y):
    col = int((x - transform[2]) / transform[0])
    row = int((y - transform[5]) / transform[4])
    return row, col

def pix_to_utm(r, c):
    x = transform[0] * c + transform[2]
    y = transform[4] * r + transform[5]
    return x, y

A = utm_to_pix(*A_utm)
B = utm_to_pix(*B_utm)

if not (0 <= A[0] < rows and 0 <= A[1] < cols):
    raise ValueError(f"Punto A fuera del DEM: {A}")
if not (0 <= B[0] < rows and 0 <= B[1] < cols):
    raise ValueError(f"Punto B fuera del DEM: {B}")

# 3. Parámetros fijos

max_slope = 0.08   # 8%
max_radio = 5

def generar_vecinos(radio):
    vecinos = []
    for dr in range(-radio, radio+1):
        for dc in range(-radio, radio+1):
            if dr == 0 and dc == 0:
                continue
            vecinos.append((dr, dc))
    return vecinos

def distancia_real(dr, dc):
    dx = dc * res_x
    dy = dr * res_y
    return np.hypot(dx, dy)

def heuristic(r, c):
    x, y = pix_to_utm(r, c)
    return np.hypot(x - B_utm[0], y - B_utm[1])

def a_star_con_radio(radio):
    vecinos = generar_vecinos(radio)
    dist_vecinos = [distancia_real(dr, dc) for (dr, dc) in vecinos]

    g_score = np.full((rows, cols), np.inf)
    g_score[A] = 0.0
    f_score = np.full((rows, cols), np.inf)
    f_score[A] = heuristic(*A)
    came_from = {}
    open_set = [(f_score[A], A)]

    while open_set:
        _, current = heappop(open_set)
        if current == B:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(A)
            path.reverse()
            path_z = [Z[r, c] for (r, c) in path]
            dist_acum = [0.0]
            for i in range(1, len(path)):
                dr = path[i][0] - path[i-1][0]
                dc = path[i][1] - path[i-1][1]
                dist = distancia_real(dr, dc)
                dist_acum.append(dist_acum[-1] + dist)
            return path, np.array(dist_acum), np.array(path_z)

        r, c = current
        for idx, (dr, dc) in enumerate(vecinos):
            nr, nc = r + dr, c + dc
            if not (0 <= nr < rows and 0 <= nc < cols):
                continue
            d_m = dist_vecinos[idx]
            dz = Z[nr, nc] - Z[r, c]
            slope = abs(dz / d_m) if d_m > 0 else 0.0
            if slope > max_slope:
                continue
            tentative_g = g_score[current] + d_m
            if tentative_g < g_score[nr, nc]:
                came_from[(nr, nc)] = current
                g_score[nr, nc] = tentative_g
                f_score[nr, nc] = tentative_g + heuristic(nr, nc)
                heappush(open_set, (f_score[nr, nc], (nr, nc)))
    return None

# Búsqueda progresiva
path_found = None
radio_usado = None
for radio in range(1, max_radio+1):
    print(f"Probando radio = {radio} ...")
    resultado = a_star_con_radio(radio)
    if resultado is not None:
        path_found, dist_acum, path_z = resultado
        radio_usado = radio
        print(f"¡Camino encontrado con radio = {radio}!")
        break
    else:
        print(f"  No se encontró camino con radio {radio}")

if path_found is None:
    raise RuntimeError(f"No se encontró camino con pendiente ≤ {max_slope*100}% incluso con radio máximo {max_radio}.")

path_pix = np.array(path_found)
path_utm = np.array([pix_to_utm(r, c) for r, c in path_pix])

# 4. Estadísticas para la gráfica

distancia_horizontal = dist_acum[-1]  # metros
desnivel_total = path_z[-1] - path_z[0]  # metros
pendiente_media = (desnivel_total / distancia_horizontal) * 100  # %
pendientes_paso = []
for i in range(1, len(path_pix)):
    dr, dc = path_pix[i] - path_pix[i-1]
    d = distancia_real(dr, dc)
    dz = path_z[i] - path_z[i-1]
    pend = abs(dz / d) if d > 0 else 0
    pendientes_paso.append(pend)
max_pend_real = max(pendientes_paso) * 100 if pendientes_paso else 0

# 5. Gráfico: mapa y perfil longitudinal con recuadro a la derecha

fig, (ax_map, ax_profile) = plt.subplots(2, 1, figsize=(10, 8),
                                         gridspec_kw={'height_ratios': [2.5, 1]})

# Vista en planta sin interpolación suavizada 
im = ax_map.imshow(Z, cmap='terrain',
                   extent=[bounds.left, bounds.right, bounds.bottom, bounds.top],
                   origin='upper', aspect='auto')   # sin interpolation -> pixelado original
ax_map.plot(path_utm[:, 0], path_utm[:, 1], 'r-', linewidth=2, label='Ruta óptima')
ax_map.scatter(*A_utm, c='blue', s=80, edgecolors='black', label='Inicio')
ax_map.scatter(*B_utm, c='green', s=80, edgecolors='black', label='Fin')
ax_map.set_title("Vista en Planta - Ruta Óptima")
ax_map.legend(loc='lower right')
cbar = plt.colorbar(im, ax=ax_map, orientation='vertical', fraction=0.05, pad=0.02)
cbar.set_label('Elevación (m)')

# Cuadro con distancia horizontal 
ax_map.text(0.02, 0.02, f"Distancia horizontal: {distancia_horizontal:.2f} m",
            transform=ax_map.transAxes, fontsize=10,
            verticalalignment='bottom',
            bbox=dict(facecolor='white', alpha=0.7, edgecolor='black', boxstyle='round,pad=0.3'))

# ---- Perfil longitudinal 
ax_profile.plot(dist_acum, path_z, 'r-', linewidth=2)   # línea roja
ax_profile.set_title("Perfil Longitudinal")
ax_profile.set_xlabel("Distancia acumulada (m)")
ax_profile.set_ylabel("Elevación (m)")
ax_profile.grid(True, linestyle='--', alpha=0.6)

# Recuadro con estadísticas en esquina superior derecha
stats_text = (f"Desnivel total: {desnivel_total:.2f} m\n"
              f"Pendiente media: {pendiente_media:.3f}%\n"
              f"Pendiente máxima real: {max_pend_real:.2f}%\n"
              f"Pendiente máxima permitida: {max_slope*100}%")
ax_profile.text(0.98, 0.98, stats_text, transform=ax_profile.transAxes,
                fontsize=9, verticalalignment='top', horizontalalignment='right',
                bbox=dict(facecolor='white', alpha=0.7, edgecolor='black', boxstyle='round,pad=0.3'))

# Ajustar límite Y con pequeño margen
min_z, max_z = path_z.min(), path_z.max()
margen = (max_z - min_z) * 0.05
ax_profile.set_ylim(min_z - margen, max_z + margen)

plt.tight_layout()
plt.show()

# Impresión en consola
print(f"\nDistancia horizontal: {distancia_horizontal:.2f} m")
print(f"Desnivel total: {desnivel_total:.2f} m")
print(f"Pendiente media: {pendiente_media:.3f}%")
print(f"Pendiente máxima real: {max_pend_real:.2f}%")