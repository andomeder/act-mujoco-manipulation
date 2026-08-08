

# Transformadores de Agrupación de Acciones para Manipulación Robótica

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

Implementación completa de extremo a extremo de **Transformadores de Agrupación de Acciones (ACT)** para aprendizaje por imitación en tareas de manipulación robótica. Entrenado y evaluado en la simulación de MuJoCo en una tarea de recogida y colocación utilizando el robot humanoide ROBOTIS FFW.

## Descripción general

Este proyecto demuestra el aprendizaje por imitación para la manipulación robótica utilizando la arquitectura **Action Chunking Transformer (ACT)**. ACT predice secuencias de acciones futuras (fragmentos de acciones) utilizando un VAE condicional con codificadores/decodificadores de transformadores, lo que resulta en trayectorias más suaves y estables que los métodos de predicción paso a paso.

### Características principales

- ✅ **Implementación completa de ACT** desde cero en PyTorch
- ✅ **Simulación en MuJoCo** con el robot humanoide ROBOTIS FFW
- ✅ **Soporte multi-GPU** (NVIDIA CUDA, Intel Arc XPU, AMD ROCm)
- ✅ **Base de código limpia y documentada** con configuración Hydra
- ✅ **Flujo de evaluación** con generación de videos
- ✅ **Integración con WandB** para seguimiento de experimentos

## Arquitectura

```
Observación de entrada
├── Imagen RGB [3, 224, 224]
└── Estado del robot [15] (posiciones de articulaciones + velocidades + pinza)
         ↓
    Codificador visual (ResNet-18)
         ↓
    Codificador de estado (MLP)
         ↓
    Codificador Transformer
         ↓
    VAE condicional
    ├── Codificador: q(z|obs, acciones)
    └── Decodificador: p(acciones|obs, z)
         ↓
    Decodificador Transformer
         ↓
Salida: Fragmento de acción [100, 8]
(100 acciones futuras, 8-GDL: 7 articulaciones del brazo + pinza)
```

### ¿Por qué ACT?

| Característica                  | ACT          | Clonación de Comportamiento | Política de Difusión |
| ------------------------------- | ------------ | --------------------------- | -------------------- |
| **Suavidad de la trayectoria**  | ✅ Excelente | ❌ Trepidante               | ✅ Excelente         |
| **Velocidad de entrenamiento**  | ✅ Rápida    | ✅ Rápida                   | ⚠️ Lenta             |
| **Velocidad de inferencia**     | ✅ 30Hz      | ✅ 30Hz                     | ⚠️ 5-10Hz            |
| **Acciones multimodales**       | ✅ Sí (VAE)  | ❌ No                       | ✅ Sí                |
| **Implementación**              | ⚠️ Media     | ✅ Simple                   | ❌ Compleja           |

ACT ofrece el mejor equilibrio entre rendimiento, velocidad y complejidad de implementación para el control robótico en tiempo real.

## Instalación

### Requisitos previos

- Python 3.12
- [mise](https://mise.jdx.dev/) (recomendado para la gestión de versiones)
- GPU: NVIDIA, Intel Arc o AMD (opcional, usará CPU si no está disponible)

### Inicio rápido

```bash
# Clonar el repositorio
git clone https://github.com/andomeder/act-mujoco-manipulation.git
cd act-mujoco-manipulation

# Instalar mise y Python
make setup-mise

# Instalar dependencias (detecta automáticamente la GPU)
make install

# Configurar el entorno
make setup-env
```

### Instalación manual

```bash
# Crear entorno virtual
python -m venv venv
source venv/bin/activate  # En Windows: venv\Scripts\activate

# Instalar dependencias
pip install -r requirements/base.txt

# Instalar dependencias específicas para GPU
pip install -r requirements/intel.txt    # Para Intel Arc
pip install -r requirements/nvidia.txt   # Para NVIDIA
pip install -r requirements/amd.txt      # Para AMD ROCm
```

## Uso

### 1. Recopilación de datos

Recopile datos de demostración mediante teleoperación basada en terminal:

```bash
make collect-data
```

**Controles:**

- `W/A/S/D/Q/E`: Movimiento del brazo (hombro/codo)
- `R/F/T/Y/U/I/O/P`: Posicionamiento de muñeca y pinza
- `G`: Cerrar pinza | `H`: Abrir pinza
- `J/K`: Bajar/levantar torso
- `X`: Guardar episodio | `Z`: Reiniciar episodio

**Objetivo:** Recopilar 10-50 episodios (se recomiendan más de 6,000 fotogramas)

### 2. Entrenamiento

Entrenar la política ACT:

```bash
make train
```

El entrenamiento:

- Cargará las demostraciones recopiladas
- Entrenará durante 2,000 épocas (~3-4 horas en Intel Arc)
- Guardará puntos de control cada 200 épocas
- Registrará en WandB (si está habilitado)

**Monitorear el entrenamiento:**

```bash
make monitor  # Abrir panel de control de WandB
```

### 3. Evaluación

Evaluar la política entrenada y generar videos:

```bash
make eval
```

Esto:

- Ejecutará 10 episodios de evaluación
- Calculará la tasa de éxito
- Generará videos MP4 en `outputs/videos/`

## Estructura del proyecto

```
act-mujoco-manipulation/
├── src/
│   ├── policies/
│   │   └── act.py              # Implementación de la política ACT
│   ├── train_act.py            # Script de entrenamiento
│   ├── eval.py                 # Script de evaluación
│   ├── collect_data.py         # Interfaz de recopilación de datos
│   ├── envs/                   # Entorno de MuJoCo
│   │   └── assets/             # Mallas y XML del robot
│   └── utils/
│       └── gpu_utils.py        # Soporte multi-GPU
├── configs/
│   ├── config.yaml             # Configuración principal
│   └── policy/
│       └── act.yaml            # Hiparámetros de ACT
├── datasets/                   # Demostraciones recopiladas
├── outputs/                    # Puntos de control y videos
├── requirements/               # Dependencias
├── Makefile                    # Automatización de desarrollo
└── README.md
```

## Configuración

Hiparámetros clave en `configs/policy/act.yaml`:

```yaml
# Agrupación de acciones
chunk_size: 100 # Número de acciones futuras a predecir

# Arquitectura
hidden_dim: 512 # Dimensión oculta del Transformer
latent_dim: 32 # Dimensión latente del VAE
num_encoder_layers: 4 # Profundidad del codificador Transformer
num_decoder_layers: 7 # Profundidad del decodificador Transformer

# Entrenamiento
batch_size: 8 # Los lotes pequeños funcionan bien para ACT
lr: 1.0e-5 # Tasa de aprendizaje
kl_weight: 10.0 # Peso de divergencia KL en la pérdida CVAE
```

## Detalles técnicos

### VAE Condicional (CVAE)

ACT utiliza un CVAE para manejar distribuciones de acciones multimodales:

**Entrenamiento:**

```python
# Codificador: q(z|observación, acciones)
mu, logvar = cvae_encoder(obs, actions)
z = reparameterize(mu, logvar)

# Decodificador: p(acciones|observación, z)
pred_actions = cvae_decoder(obs, z)

# Pérdida
recon_loss = MSE(pred_actions, actions)
kl_loss = KL(q(z|obs,a) || N(0,1))
total_loss = recon_loss + beta * kl_loss
```

**Inferencia:**

```python
# Muestrear desde la distribución a priori
z ~ N(0, 1)
actions = cvae_decoder(obs, z)
```

### Ensemble Temporal

Durante la ejecución, las predicciones de múltiples pasos de tiempo se promedian para un control más suave:

```python
# En cada paso:
new_chunk = policy.predict(obs)
action_queue.append(new_chunk)
action = average(action_queue)  # Mezcla suave
```

### Formato de datos

```python
{
    'observation.image': [3, 224, 224],   # Cámara RGB
    'observation.state': [15],             # Estado de la articulación
    'actions': [chunk_size, 8],            # Fragmento de acción
}
```

## Soporte Multi-GPU

Detecta y configura automáticamente la GPU:

```bash
# Verificar GPU
make gpu-info

# Hardware compatible:
# - NVIDIA (CUDA)
# - Intel Arc (XPU)
# - AMD (ROCm)
# - CPU (alternativa)
```

## Desarrollo

```bash
# Formatear código
make format

# Ejecutar linting
make lint

# Ejecutar pruebas
make test

# Limpiar archivos temporales
make clean
```

## Cita

Si utiliza este código, cite el artículo original de ACT:

```bibtex
@inproceedings{zhao2023learning,
  title={Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware},
  author={Zhao, Tony Z. and Kumar, Vikash and Levine, Sergey and Finn, Chelsea},
  booktitle={Robotics: Science and Systems (RSS)},
  year={2023}
}
```

## Trabajo relacionado

- **Artículo de ACT**: [arXiv:2304.13705](https://arxiv.org/abs/2304.13705)
- **Página del proyecto**: <https://tonyzhaozh.github.io/aloha/>
- **Hardware ALOHA**: Plataforma de manipulación bimanual de bajo costo
- **LeRobot**: Marco de trabajo para aprendizaje robótico en PyTorch

## Agradecimientos

- **Recursos del robot**: ROBOTIS FFW desde [robotis_mujoco_menagerie](https://github.com/ROBOTIS-GIT/robotis_mujoco_menagerie) (Apache 2.0)
- **Implementación de ACT**: Basada en el artículo original de Zhao et al. (2023)
- **Marco de trabajo**: Construido con [LeRobot](https://github.com/huggingface/lerobot) y MuJoCo

## Licencia

Licencia MIT: consulte [LICENSE](LICENSE) para más detalles.

Los recursos del robot de ROBOTIS tienen licencia Apache 2.0.

## Autor

**William Obino**
Nairobi, Kenya
📧 <obinowilliam@staka.cc>
🔗 [GitHub](https://github.com/andomeder) | [LinkedIn](https://www.linkedin.com/in/williamobino/)
