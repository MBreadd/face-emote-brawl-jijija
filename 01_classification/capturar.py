import cv2, os, time

SESION = "sesion1"          # cambia a sesion2, sesion3 en otras tandas
SIZE = 128                  # tamaño de cada foto de cara
INTERVALO = 0.15            # segundos entre foto y foto
CLASES = {"1": "feliz", "2": "enojado", "3": "sorprendido",
          "4": "triste", "5": "neutral"}

for c in CLASES.values():
    os.makedirs(f"data/faces/{SESION}/{c}", exist_ok=True)

detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)   # 0 = cámara por defecto (Windows)

conteo = {c: len(os.listdir(f"data/faces/{SESION}/{c}")) for c in CLASES.values()}
activa, ultima = None, 0

while True:
    ok, frame = cap.read()
    if not ok:
        break
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    caras = detector.detectMultiScale(gris, 1.2, 5, minSize=(100, 100))

    if len(caras):
        x, y, w, h = max(caras, key=lambda f: f[2] * f[3])   # la cara más grande
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        if activa and time.time() - ultima > INTERVALO:
            recorte = cv2.resize(frame[y:y + h, x:x + w], (SIZE, SIZE))
            cv2.imwrite(f"data/faces/{SESION}/{activa}/{int(time.time()*1000)}.jpg", recorte)
            conteo[activa] += 1
            ultima = time.time()

    estado = f"GRABANDO: {activa}" if activa else "En pausa (teclas 1-5, 0 = pausa, q = salir)"
    cv2.putText(frame, estado, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.putText(frame, "  ".join(f"{k}:{conteo[v]}" for k, v in CLASES.items()),
                (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.imshow("Captura", frame)

    tecla = cv2.waitKey(1) & 0xFF
    if tecla == ord("q"):
        break
    if tecla == ord("0"):
        activa = None
    elif chr(tecla) in CLASES:
        activa = CLASES[chr(tecla)]

cap.release()
cv2.destroyAllWindows()








