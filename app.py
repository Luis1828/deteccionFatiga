# Importamos Flask para crear la aplicación web, render_template para mostrar páginas HTML, y Response para enviar respuestas con streaming 
# de video
from flask import Flask, render_template, Response, jsonify
# Importamos OpenCV para trabajar con video y procesamiento de imágenes
import cv2
# Importamos MediaPipe para usar modelos preentrenados de visión por computadora (aquí el face mesh)
import mediapipe as mp
# Importamos time para mediciones de tiempo (aunque no se usa aquí directamente)
import time
# Importamos math para operaciones matemáticas, como calcular distancias
import math
# Importamos deque para mantener un historial de valores de inclinación de cabeza y calcular velocidad de movimiento
from collections import deque

# Creamos la aplicación Flask
app = Flask(__name__)

# Cámara por defecto. Si usas DroidCam/IP camera, aquí puedes cambiar el 0 por la URL.
cap = cv2.VideoCapture(0)

# Obtenemos el módulo de Face Mesh de MediaPipe (que detecta mallas faciales)
mp_face_mesh = mp.solutions.face_mesh
# Creamos un objeto FaceMesh que refina los landmarks faciales detectados
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Umbrales y parámetros de detección
# Tiempo de Alerta
ALERT_DISPLAY_SECONDS = 5.0              # Tiempo mínimo para mostrar alerta de cansancio o sueño

# Ojos cerrados
SLEEP_EAR_THRESHOLD = 0.20       # Menor a esto = ojo cerrado
SLEEP_SECONDS = 3.0              # Tiempo para alerta de sueño

# Bostezo
YAWN_MAR_THRESHOLD = 0.55        # Mayor a esto = boca muy abierta
YAWN_SECONDS = 1.2               # Tiempo mínimo para contar bostezo

# Cabeceo
NOD_DELTA_THRESHOLD = 0.12       # Cuánto debe bajar la cabeza respecto a su posición normal
NOD_SPEED_THRESHOLD = 0.025      # Cambio mínimo para considerar que fue "cabeceo" y no mirada lenta
NOD_SECONDS = 0.8                # Tiempo mínimo con cabeza caída
FRONTAL_RATIO_MIN = 0.65         # Evita detectar cabeceo si la persona está girando mucho la cabeza
FRONTAL_RATIO_MAX = 1.55

# Log
EVENT_COOLDOWN = 5.0             # Evita llenar el log con eventos repetidos cada frame
MAX_LOG_EVENTS = 8

# Contadores de eventos para mostrar en la página
event_counts = {
    "Bostezo": 0,
    "Ojos cerrados": 0,
    "Cabeceo": 0
}

# Log de eventos recientes para mostrar en la página
event_log = []
last_event_time = {
    "Bostezo": 0,
    "Ojos cerrados": 0,
    "Cabeceo": 0
}


# Logica de detección de fatiga basada en landmarks faciales
# Para cada frame, se detectan los landmarks faciales y se calculan métricas como el Eye Aspect Ratio (EAR) para los ojos,
def distance(p1, p2):
    """Calcula distancia euclidiana entre dos puntos 2D."""
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)

# Definimos una función para calcular el Eye Aspect Ratio (EAR) que mide el grado de apertura del ojo
def calculate_ear(landmarks, eye_indices):
    """
    EAR = Eye Aspect Ratio.
    Sirve para medir qué tan abierto está el ojo.
    Si el valor baja mucho, el ojo está cerrado.
    """
    A = distance(landmarks[eye_indices[1]], landmarks[eye_indices[5]])
    B = distance(landmarks[eye_indices[2]], landmarks[eye_indices[4]])
    C = distance(landmarks[eye_indices[0]], landmarks[eye_indices[3]])

    if C == 0:
        return 0

    return (A + B) / (2.0 * C)

# Función para calcular el Mouth Aspect Ratio (MAR) que mide la apertura de la boca, útil para detectar bostezos.
def calculate_mar(landmarks):
    """
    MAR = Mouth Aspect Ratio.
    Sirve para detectar bostezo midiendo apertura vertical de la boca
    comparada con el ancho de la boca.
    """
    upper_lip = landmarks[13]
    lower_lip = landmarks[14]
    left_mouth = landmarks[78]
    right_mouth = landmarks[308]

    mouth_opening = distance(upper_lip, lower_lip)
    mouth_width = distance(left_mouth, right_mouth)

    if mouth_width == 0:
        return 0

    return mouth_opening / mouth_width

# Función para calcular una medida simple de inclinación vertical de la cabeza, comparando la posición de la nariz con los ojos y el mentón.
def calculate_head_pitch_ratio(landmarks):
    """
    Calcula una medida simple de inclinación vertical de la cabeza.
    No es un ángulo real, pero sirve como indicador:
    - Se compara la nariz con la línea de los ojos y el mentón.
    - Si la cabeza cae hacia abajo, este valor suele subir.
    """
    left_eye = landmarks[33]
    right_eye = landmarks[263]
    nose = landmarks[1]
    chin = landmarks[152]

    eye_center_y = (left_eye[1] + right_eye[1]) / 2
    face_height = chin[1] - eye_center_y

    if face_height == 0:
        return 0

    return (nose[1] - eye_center_y) / face_height

# Función para determinar si la cara está relativamente frontal, para evitar confundir giro de cabeza con cabeceo
def is_frontal_face(landmarks):
    """
    Evita confundir cabeceo con giro normal de cabeza al conducir.
    Si la nariz está muy cargada a un lado entre los ojos, probablemente
    la persona está girando la cabeza, no cabeceando.
    """
    left_eye = landmarks[33]
    right_eye = landmarks[263]
    nose = landmarks[1]

    left_distance = abs(nose[0] - left_eye[0])
    right_distance = abs(right_eye[0] - nose[0])

    if right_distance == 0:
        return False

    ratio = left_distance / right_distance

    return FRONTAL_RATIO_MIN <= ratio <= FRONTAL_RATIO_MAX

# Función para agregar eventos al log
def add_event(event_name, alert_text):
    """
    Agrega eventos al log sin repetir innecesariamente.
    Si el mismo evento ocurre muchas veces seguidas, espera EVENT_COOLDOWN segundos.
    """
    now = time.time()

    if now - last_event_time[event_name] < EVENT_COOLDOWN:
        return

    last_event_time[event_name] = now
    event_counts[event_name] += 1

    event_log.insert(0, {
        "evento": event_name,
        "hora": time.strftime("%I:%M:%S %p"),
        "cantidad": event_counts[event_name],
        "alerta": alert_text
    })

    # Dejamos solo los últimos eventos para que la pantalla no se llene.
    del event_log[MAX_LOG_EVENTS:]

# Función para dibujar un panel de información sobre el video, mostrando el estado actual y algunas métricas clave
def draw_panel(frame, status, ear, mar, pitch_delta):
    """Dibuja un panel sencillo encima del video."""
    h, w = frame.shape[:2]

    # Fondo del panel
    cv2.rectangle(frame, (10, 10), (430, 165), (20, 20, 20), -1)

    # Estado principal
    color = (0, 255, 0)
    if "CANSANCIO" in status:
        color = (0, 200, 255)
    elif "SUEÑO" in status:
        color = (0, 100, 255)
    elif "DETENCION" in status:
        color = (0, 0, 255)

    cv2.putText(frame, status, (25, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2)

    # Métricas simples para explicar en clase
    cv2.putText(frame, f"EAR ojos: {ear:.2f}", (25, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1)
    cv2.putText(frame, f"MAR boca: {mar:.2f}", (25, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1)
    cv2.putText(frame, f"Cabeceo delta: {pitch_delta:.2f}", (25, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1)

    # Log resumido en el video
    y = 190
    cv2.putText(frame, "Eventos:", (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    y += 25

    # Mostramos solo los últimos 4 eventos para no saturar el video. El resto se puede ver en la página.
    for item in event_log[:4]:
        text = f"{item['hora']} - {item['evento']} x{item['cantidad']}"
        cv2.putText(frame, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
        y += 22


# Función generadora que lee frames de la cámara y detecta sueño (basado en EAR)
def gen_frames():
    # Índices de ojos en Face Mesh
    LEFT_EYE = [33, 160, 158, 133, 153, 144]
    RIGHT_EYE = [362, 385, 387, 263, 373, 380]
    
    # Tiempos de inicio de eventos
    eyes_closed_start = None
    yawn_start = None
    nod_start = None

    alert_until = 0
    last_alert_status = "NORMAL"

    # Tiempos de inicio de eventos
    eyes_closed_start = None
    yawn_start = None
    nod_start = None

    # Baseline de cabeza: se actualiza cuando la persona está normal.
    pitch_baseline = None
    pitch_history = deque(maxlen=6)

    while True:
        success, frame = cap.read()

        if not success:
            break

        h, w = frame.shape[:2]
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = face_mesh.process(rgb_frame)

        status = "NORMAL"
        ear_avg = 0
        mar = 0
        pitch_delta = 0

        if result.multi_face_landmarks:
            face_landmarks = result.multi_face_landmarks[0]
            landmarks = [(int(pt.x * w), int(pt.y * h)) for pt in face_landmarks.landmark]

            # =========================
            # 1. DETECCIÓN DE OJOS
            # =========================
            ear_left = calculate_ear(landmarks, LEFT_EYE)
            ear_right = calculate_ear(landmarks, RIGHT_EYE)
            ear_avg = (ear_left + ear_right) / 2

            if ear_avg < SLEEP_EAR_THRESHOLD:
                if eyes_closed_start is None:
                    eyes_closed_start = time.time()

                elapsed = time.time() - eyes_closed_start

                if elapsed >= SLEEP_SECONDS:
                    status = "ALERTA DE SUEÑO"
                    last_alert_status = status
                    alert_until = time.time() + ALERT_DISPLAY_SECONDS
                    add_event("Ojos cerrados", "Alerta de sueño")
            else:
                eyes_closed_start = None

            # =========================
            # 2. DETECCIÓN DE BOSTEZO
            # =========================
            mar = calculate_mar(landmarks)

            if mar > YAWN_MAR_THRESHOLD:
                if yawn_start is None:
                    yawn_start = time.time()

                elapsed = time.time() - yawn_start

                if elapsed >= YAWN_SECONDS and status == "NORMAL":
                    status = "ALERTA DE CANSANCIO"
                    last_alert_status = status
                    alert_until = time.time() + ALERT_DISPLAY_SECONDS
                    add_event("Bostezo", "Alerta de cansancio")
            else:
                yawn_start = None

            # =========================
            # 3. DETECCIÓN DE CABECEO
            # =========================
            frontal = is_frontal_face(landmarks)
            pitch_ratio = calculate_head_pitch_ratio(landmarks)
            pitch_history.append(pitch_ratio)

            # Al inicio tomamos una posición normal de referencia.
            if pitch_baseline is None:
                pitch_baseline = pitch_ratio

            # Si está frontal y no está cabeceando, actualizamos lentamente la referencia.
            # Esto evita que el sistema se quede mal calibrado si la persona cambia postura.
            if frontal and abs(pitch_ratio - pitch_baseline) < 0.06:
                pitch_baseline = (pitch_baseline * 0.95) + (pitch_ratio * 0.05)

            pitch_delta = pitch_ratio - pitch_baseline

            # Velocidad simple: cuánto cambió la inclinación en los últimos frames.
            nod_speed = 0
            if len(pitch_history) >= 2:
                nod_speed = max(pitch_history) - min(pitch_history)

            # Para marcar cabeceo pedimos 3 cosas:
            # 1) Cara relativamente frontal
            # 2) Cabeza claramente más abajo que su posición normal
            # 3) Movimiento suficiente, para no confundir con mirar abajo lentamente
            possible_nod = (
                frontal and
                pitch_delta > NOD_DELTA_THRESHOLD and
                nod_speed > NOD_SPEED_THRESHOLD
            )

            if possible_nod:
                if nod_start is None:
                    nod_start = time.time()

                elapsed = time.time() - nod_start

                if elapsed >= NOD_SECONDS:
                    status = "ALERTA Y DETENCION DEL VEHICULO"
                    last_alert_status = status
                    alert_until = time.time() + ALERT_DISPLAY_SECONDS
                    add_event("Cabeceo", "Alerta detencion del Vehiculo")
            else:
                nod_start = None

            # Puntos guía sencillos para demostrar que se están leyendo landmarks.
            for idx in [1, 13, 14, 33, 263, 152]:
                cv2.circle(frame, landmarks[idx], 2, (255, 255, 0), -1)

        else:
            status = "NO SE DETECTA ROSTRO"

        if status == "NORMAL" and time.time() < alert_until:
            status = last_alert_status

        draw_panel(frame, status, ear_avg, mar, pitch_delta)

        ret, buffer = cv2.imencode(".jpg", frame)

        if not ret:
            continue

        frame_bytes = buffer.tobytes()

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
        )

# Rutas del servidor Flask
@app.route("/")
def index():
    return render_template("index.html")

# Ruta para el streaming de video
@app.route("/video_feed")
def video_feed():
    return Response(gen_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")

# Ruta para obtener eventos en formato JSON (para mostrar en la página)
@app.route("/events")
def events():
    """Devuelve el log en JSON para mostrarlo en la página."""
    return jsonify({
        "counts": event_counts,
        "events": event_log
    })

# Punto de entrada del programa para ejecutar la app en modo debug
if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)
