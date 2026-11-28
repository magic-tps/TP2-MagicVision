# Comprobación de despliegue AWS de MagicVision

Fecha: 6 de octubre de 2026, America/Lima.

No se realizó un nuevo despliegue. La comprobación previa se detuvo porque AWS CLI no está instalado o disponible en las rutas comprobadas. De manera independiente, Boto3 no encontró perfiles ni credenciales. La API publicada por Luis sí respondió por HTTPS.

## Evidencia obtenida en este equipo

| Comprobación | Resultado |
| --- | --- |
| Entrega local | `ENTREGA_MAGICVISION_AWS_CU118_20260919.zip`, 67 318 366 bytes |
| Integridad del ZIP | SHA256 `c04f202bede85dd16a058afdbe49fff14e7ac8326ca7b1c78bf49392c5b6391b`; coincide con el archivo `.zip.sha256` adjunto |
| AWS CLI | `Get-Command aws` no encontró el ejecutable; tampoco se encontró la ruta estándar comprobada |
| Perfiles Boto3 | `[]` |
| Credenciales Boto3 | `credentials_available=false`, `provider=null` |
| Variables AWS del proceso | Ninguna |
| Región local configurada | Ninguna en la sesión Boto3; se indicó `us-east-1` únicamente para ejecutar el preflight |
| GET `/prod/health` | HTTP 200; `{"configured":true,"mode":"async"}` |
| GET `/prod` | HTTP 403; `{"message":"Missing Authentication Token"}` |
| Inferencia real y flujo del teléfono | No comprobados en esta revisión |

URL base comprobada: https://84a0035162.execute-api.us-east-1.amazonaws.com/prod.

El 403 de la ruta raíz no demuestra que la API exija autenticación: `/health` respondió sin API Key y el código local define rutas específicas, sin un handler para la raíz. La comprobación de salud tampoco consulta el estado del endpoint ni ejecuta YOLO.

Se ejecutó `scripts/aws/check-environment.ps1` desde `01_app_magicvision_final/app_flutter_magicvision`, con el Python existente de `.venv_depth_cu118` y la región `us-east-1`. Resultado: salida 1.

```text
Executable missing: aws. Install/configure it before continuing.
Deployment stopped. No automatic cleanup or privilege changes were performed.
MagicVision step 'check-environment' stopped (exit 1).
```

No se enviaron operaciones de creación o actualización a AWS. No se envió ninguna imagen ni petición de warmup. STS no se invocó porque Boto3 no encontró credenciales.

## Datos proporcionados por Luis, pendientes de consulta autenticada

- Endpoint: `magicvision-cu118-20260919`, región `us-east-1`.
- Estado informado: `InService`.
- Digest ECR informado: `sha256:a799f797e1b8c4cbf543fc35e6e4834c5bcaecaf9330cc9bdc441b76662d4e93`.
- Modelo informado: diez clases; PyTorch `2.7.1+cu118`, torchvision `0.22.1+cu118`, Ultralytics `8.4.56`, GPU T4.
- Escalado informado: 0-2; latencia fría medida por Luis de 459.25 s.

La respuesta de salud no permite verificar el digest, el dispositivo, el escalado ni esos tiempos. El proyecto móvil actual contiene modelos locales Campus22 y Depth; el despliegue histórico de diez clases no acredita que esa versión móvil esté desplegada en la nube.

## Qué falta para continuar

La solicitud lista para enviar está en `SOLICITUD_ACCESO_AWS_MAGICVISION_20261006.txt`. Solicita identidad de despliegue, datos de los recursos y roles existentes. Una API Key permite consumir las rutas que la requieran; se necesita además una identidad AWS autorizada para administrar infraestructura.

Al obtener el acceso:

1. Instalar AWS CLI v2 y configurar la identidad concedida fuera del repositorio. Con SSO, usar `aws configure sso --profile magicvision` y `aws sso login --profile magicvision`, siguiendo los datos del administrador.
2. Confirmar la cuenta con `aws sts get-caller-identity --profile magicvision` y describir el endpoint en `us-east-1`.
3. Consultar el modelo, EndpointConfig, imagen por digest, bucket, roles, API y políticas de escalado antes de elegir una operación de despliegue.
4. Revisar los scripts locales: sus valores documentados de escalado 0-1 y restricción por CIDR difieren del despliegue 0-2 y acceso abierto informado por Luis. Ajustar el procedimiento a la configuración acordada antes de ejecutarlo.
5. Validar preparación, inferencia y consulta de resultados; después comprobar el flujo móvil. El arranque frío debe ocurrir antes de capturar una escena que pueda caducar durante la espera.

No faltan permisos confirmados por `AccessDenied`: no hubo una sesión autenticada para comprobarlos. La lista solicitada corresponde a las tareas de despliegue previstas; el administrador debe limitarla a los recursos del proyecto y a los roles concretos.

Referencias oficiales: [configurar acceso SSO con AWS CLI](https://docs.aws.amazon.com/cli/latest/userguide/cli-configure-sso.html), [permiso iam:PassRole para SageMaker](https://docs.aws.amazon.com/sagemaker/latest/dg/security_iam_troubleshoot.html), [escalado de endpoints asíncronos](https://docs.aws.amazon.com/sagemaker/latest/dg/async-inference-autoscale.html).
