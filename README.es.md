<p align="center">
  <img src="branding/logo-mark.png" alt="Logo de Mandy Port" width="160">
</p>

<h1 align="center">Mandy Port</h1>

<p align="center">
  <b>Ejecuta un juego de Xbox Series de forma nativa en un PC con Windows, ajustado para gráficas de gama media con 8 GB.</b><br>
  Fork de <a href="https://github.com/Marvisak/VIctory">VIctory</a> centrado en rendimiento e imagen. <a href="README.md">English</a>
</p>

---

> **No incluye ni incluirá nunca archivos, código ni recursos del juego.** Necesitas tu propia copia,
> obtenida legalmente. Mandy Port no está afiliado ni respaldado por el desarrollador o la editora
> del juego, ni por Microsoft. Las marcas pertenecen a sus dueños.

## Qué es

Una capa de compatibilidad: el código x86-64 del juego corre nativo dentro del proceso, y los
servicios del sistema de la consola, sus gráficos Direct3D 12.X y su memoria unificada CPU/GPU se
ofrecen sobre Windows y una gráfica de PC. Los shaders de la consola (RDNA 2 / GFX10) se recompilan
a DXIL y se guardan en caché.

Mandy Port apunta a equipos modestos: **RTX 4060 de 8 GB y Ryzen 7 5800X**, con el perfil de
**Xbox Series S**.

## Estado

| Parte | Estado |
|-------|--------|
| Arranque, intro, logos, pantallas de carga | ✅ Se ven (los dos planos de presentación) |
| Prólogo (primer interior) | ✅ Carga y se juega; interiores con luz ambiente sustituta |
| Tiempo hasta el mundo | ~62–69 s |
| Fps en el mundo | **~7 fps** (135–150 ms/frame); objetivo 15 fps |
| Problemas conocidos | Cristal con grano, bordes del pelo punteados, algunas superficies negras por texturas sin cargar |

El cuello de botella es mantener coherente la memoria unificada emulada (copias y esperas en la
CPU), no dibujar: la gráfica solo está ocupada ~68 % del frame. Ver [docs/performance.md](docs/performance.md).

## Empezar

```powershell
git clone https://github.com/bolado-dev/mandy-port
cd mandy-port
copy victory.example.toml victory.toml   # pon tus rutas (fuera del repo)
cargo build --release -p victory
target\release\victory.exe run <carpeta del juego>\<exe del juego> --execute --console series-s
```

Los ajustes recomendados para 8 GB, la hoja de ruta, la estructura y los créditos están en el
[README en inglés](README.md), en [docs/roadmap.md](docs/roadmap.md) y en [CREDITS.md](CREDITS.md).

## Licencia

[GPL-3.0-or-later](LICENSE), como VIctory.
