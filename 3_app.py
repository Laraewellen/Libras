"""
3_app.py
---------
Abre a camera, reconhece os sinais de Libras em tempo real
e fala o resultado com voz natural em portugues brasileiro.

Como usar:
    python 3_app.py

Controles:
    Q     — sair
    L     — limpar historico
    +     — aumentar exigencia de confianca
    -     — diminuir exigencia de confianca
"""

import cv2
import mediapipe as mp
import numpy as np
import json
import os
import time
import threading
import tempfile
import asyncio
import collections

import tensorflow as tf

mp_holistic = mp.solutions.holistic
mp_drawing  = mp.solutions.drawing_utils

FRAMES_POR_AMOSTRA = 30
FEATURES_POR_FRAME = 258
VOTOS_MINIMOS      = 4
JANELA_VOTOS       = 8
COOLDOWN_SEGUNDOS  = 2.5

# Como cada palavra deve ser pronunciada pelo TTS
PRONUNCIAS = {
    "ola":      "olá",
    "agua":     "água",
    "casa":     "casa",
    "comer":    "comer",
    "nao":      "não",
    "sim":      "sim",
    "ajuda":    "ajuda",
    "obrigado": "obrigado",
    "bom":      "bom",
    "ruim":     "ruim",
}


# ── Voz ──────────────────────────────────────────────────────────────────────
class Voz:
    def __init__(self):
        self._falando = False
        try:
            import pygame
            pygame.mixer.init()
            self._pygame = pygame
            self._ok = True
            print("[TTS] Voz PT-BR pronta")
        except ImportError:
            self._ok = False
            print("[TTS] pygame nao encontrado — instale com: pip install pygame")

    def falar(self, palavra):
        if self._falando or not self._ok:
            return
        texto = PRONUNCIAS.get(palavra.lower(), palavra)
        threading.Thread(target=self._falar_sync, args=(texto,), daemon=True).start()

    def _falar_sync(self, texto):
        self._falando = True
        try:
            import edge_tts

            async def sintetizar():
                tts = edge_tts.Communicate(texto, voice="pt-BR-FranciscaNeural", rate="-5%")
                tmp = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False)
                await tts.save(tmp.name)
                return tmp.name

            loop = asyncio.new_event_loop()
            caminho = loop.run_until_complete(sintetizar())
            loop.close()

            self._pygame.mixer.music.load(caminho)
            self._pygame.mixer.music.play()
            while self._pygame.mixer.music.get_busy():
                time.sleep(0.05)
            os.unlink(caminho)
        except Exception as e:
            print(f"[TTS erro] {e}")
        finally:
            self._falando = False


# ── Landmarks ─────────────────────────────────────────────────────────────────
def extrair_landmarks(results):
    pose = np.array(
        [[lm.x, lm.y, lm.z, lm.visibility] for lm in results.pose_landmarks.landmark]
    ).flatten() if results.pose_landmarks else np.zeros(33 * 4)

    mao_esq = np.array(
        [[lm.x, lm.y, lm.z] for lm in results.left_hand_landmarks.landmark]
    ).flatten() if results.left_hand_landmarks else np.zeros(21 * 3)

    mao_dir = np.array(
        [[lm.x, lm.y, lm.z] for lm in results.right_hand_landmarks.landmark]
    ).flatten() if results.right_hand_landmarks else np.zeros(21 * 3)

    return np.concatenate([pose, mao_esq, mao_dir])


# ── Interface ─────────────────────────────────────────────────────────────────
def desenhar_tela(frame, sinal, confianca, historico, n_frames, threshold):
    h, w = frame.shape[:2]

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 165), (12, 12, 22), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    cv2.putText(frame, "TRADUTOR LIBRAS", (15, 38),
                cv2.FONT_HERSHEY_DUPLEX, 1.2, (0, 220, 255), 2)

    label = sinal.upper() if sinal and sinal != "idle" else "---"
    cor   = (0, 230, 100) if confianca >= threshold else (80, 80, 200)
    cv2.putText(frame, label, (15, 95),
                cv2.FONT_HERSHEY_SIMPLEX, 1.6, cor, 3)

    # Barra de confianca
    barra_w  = int(380 * min(confianca, 1.0))
    cor_barra = (0, 200, 80) if confianca >= threshold else (50, 50, 200)
    cv2.rectangle(frame, (15, 108), (395, 124), (40, 40, 40), -1)
    cv2.rectangle(frame, (15, 108), (15 + barra_w, 124), cor_barra, -1)
    x_thresh = 15 + int(380 * threshold)
    cv2.line(frame, (x_thresh, 103), (x_thresh, 129), (255, 100, 0), 2)
    cv2.putText(frame, f"{confianca*100:.0f}%", (400, 121),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
    cv2.putText(frame, f"min:{threshold*100:.0f}%", (x_thresh - 20, 98),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 150, 0), 1)

    # Buffer de frames
    buf_w = int(300 * n_frames / FRAMES_POR_AMOSTRA)
    cv2.rectangle(frame, (15, 138), (315, 152), (30, 30, 30), -1)
    cv2.rectangle(frame, (15, 138), (15 + buf_w, 152), (0, 140, 255), -1)

    # Historico
    hist_str = "  >  ".join(historico[-5:]) if historico else "---"
    cv2.putText(frame, f"Historico: {hist_str}", (15, h - 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (180, 180, 180), 1)
    cv2.putText(frame, "[Q] Sair   [L] Limpar   [+/-] Ajustar confianca",
                (15, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (100, 100, 100), 1)

    return frame


# ── Loop principal ────────────────────────────────────────────────────────────
def main():
    if not os.path.exists("models/config.json"):
        print("[ERRO] models/config.json nao encontrado.")
        print("       Execute primeiro: python 2_treinar_modelo.py")
        return

    if not os.path.exists("models/modelo.keras"):
        print("[ERRO] models/modelo.keras nao encontrado.")
        print("       Execute primeiro: python 2_treinar_modelo.py")
        return

    with open("models/config.json") as f:
        config = json.load(f)

    classes        = config["classes"]
    threshold      = config.get("threshold", 0.65)
    idx_para_sinal = {v: k for k, v in classes.items()}

    print("=" * 50)
    print("  PASSO 3 — Tradutor em tempo real")
    print("=" * 50)
    print()
    print(f"Sinais reconhecidos: {[k for k in classes if k != 'idle']}")
    print(f"Confianca minima: {threshold*100:.0f}%")
    print()

    modelo = tf.keras.models.load_model("models/modelo.keras")
    voz    = Voz()

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        print("[ERRO] Camera nao encontrada.")
        return

    sequencia    = []
    votos        = collections.deque(maxlen=JANELA_VOTOS)
    confs_votos  = collections.deque(maxlen=JANELA_VOTOS)
    historico    = []
    sinal_atual  = "---"
    conf_atual   = 0.0
    ultimo_sinal = ""
    ultimo_tempo = 0.0

    print("Iniciado! Pressione Q para sair.\n")

    with mp_holistic.Holistic(
        min_detection_confidence=0.65,
        min_tracking_confidence=0.65
    ) as holistic:

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame   = cv2.flip(frame, 1)
            rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = holistic.process(rgb)

            # Desenhar landmarks das maos
            if results.left_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame, results.left_hand_landmarks,
                    mp_holistic.HAND_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(0, 130, 255), thickness=2, circle_radius=3),
                    mp_drawing.DrawingSpec(color=(0, 70, 200), thickness=2))

            if results.right_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame, results.right_hand_landmarks,
                    mp_holistic.HAND_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(255, 120, 0), thickness=2, circle_radius=3),
                    mp_drawing.DrawingSpec(color=(200, 70, 0), thickness=2))

            sequencia.append(extrair_landmarks(results))

            if len(sequencia) >= FRAMES_POR_AMOSTRA:
                entrada = np.expand_dims(
                    np.array(sequencia[-FRAMES_POR_AMOSTRA:], dtype=np.float32), 0
                )
                probs = modelo.predict(entrada, verbose=0)[0]
                idx   = int(np.argmax(probs))
                conf  = float(probs[idx])

                votos.append(idx)
                confs_votos.append(conf)

                sinal_atual = idx_para_sinal.get(idx, "?") if conf >= 0.4 else "---"
                conf_atual  = conf

                # Confirmar sinal por votacao
                if len(votos) >= VOTOS_MINIMOS:
                    contagem  = collections.Counter(votos)
                    idx_dom, n_votos = contagem.most_common(1)[0]
                    conf_media = np.mean([
                        c for v, c in zip(votos, confs_votos) if v == idx_dom
                    ])
                    sinal_dom = idx_para_sinal.get(idx_dom, "?")

                    agora = time.time()
                    if (n_votos >= VOTOS_MINIMOS and
                            conf_media >= threshold and
                            sinal_dom != "idle" and
                            agora - ultimo_tempo >= COOLDOWN_SEGUNDOS and
                            (sinal_dom != ultimo_sinal or agora - ultimo_tempo > 5.0)):

                        historico.append(sinal_dom)
                        voz.falar(sinal_dom)
                        ultimo_sinal = sinal_dom
                        ultimo_tempo = agora
                        votos.clear()
                        confs_votos.clear()
                        print(f"Traduzido: {sinal_dom} ({conf_media*100:.0f}%)")

                sequencia = sequencia[FRAMES_POR_AMOSTRA // 2:]

            frame = desenhar_tela(
                frame, sinal_atual, conf_atual,
                historico, len(sequencia), threshold
            )
            cv2.imshow("Tradutor Libras", frame)

            tecla = cv2.waitKey(1) & 0xFF
            if tecla == ord("q"):
                break
            elif tecla == ord("l"):
                historico.clear()
                sinal_atual = "---"
            elif tecla == ord("+") and threshold < 0.95:
                threshold = round(threshold + 0.05, 2)
                print(f"Confianca minima: {threshold*100:.0f}%")
            elif tecla == ord("-") and threshold > 0.30:
                threshold = round(threshold - 0.05, 2)
                print(f"Confianca minima: {threshold*100:.0f}%")

    cap.release()
    cv2.destroyAllWindows()
    print("Encerrado.")


if __name__ == "__main__":
    main()
