
# Proyecto MoCap Robot - Captura de Movimiento y Retargeting Humanoide

Repositorio oficial del proyecto de captura de movimiento (Motion Capture), procesamiento cinemático, retargeting en Blender y extracción de telemetría mediante ROS.

## Estructura del Repositorio

- `animacion_capturada.fbx`: Esqueleto animado limpio con los datos de captura de movimiento procesados.
- `retargeting_humanoide.blend`: Escena de Blender con el mapeo de huesos (retargeting) hacia el modelo humanoide.
- `extract_telemetry_ros.py`: Script en Python para la lectura, procesamiento y extracción de datos de telemetría en entornos ROS.
- `informe_comparativo_industrial1.pdf`: Análisis técnico comparativo de aplicaciones industriales.
- `README_MoCap_Camino_2.pdf`: Documentación teórica y flujo de trabajo detallado del pipeline de MoCap.
- `requirements.txt`: Dependencias de Python necesarias para ejecutar los scripts de telemetría.

---

## Requisitos e Instalación

Asegúrate de tener instalado **Python 3.8+**, **Blender 3.6+** y **ROS (Noetic / ROS 2)** según tu entorno de pruebas.

### 1. Clonar el repositorio

```bash
git clone https://github.com/sayenpato33-hue/proyecto-mocap-robot.git
cd proyecto-mocap-robot
```
### 2. Instalar dependencias

```bash
pip install -r requirements.txt
