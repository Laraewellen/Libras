"""
1_processar_videos.py
----------------------
Le os videos que voce gravou e converte em dados para treino.

Estrutura esperada:
    data/videos/ola/video1.mp4
    data/videos/ola/video2.mp4
    data/videos/agua/video1.mp4
    ...

Como usar:
    python 1_processar_videos.py
"""

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import os
from pathlib import Path

mp_holistic = mp.solutions.holistic

FRAMES_POR_VIDEO   = 30
FEATURES_POR_FRAME = 258
PASTA_VIDEOS       = "data/videos"
ARQUIVO_SAIDA      = "data/dataset.csv"

SINAIS = [
    "ola", "agua", "casa", "comer", "nao",
    "sim", "ajuda", "obrigado", "bom", "ruim"
]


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


def video_para_landmarks(caminho_video):
    cap = cv2.VideoCapture(caminho_video)
    if not cap.isOpened():
        return None

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total < 5:
        cap.release()
        return None

    indices = np.linspace(0, total - 1, FRAMES_POR_VIDEO, dtype=int)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frames.append(frame)
    cap.release()

    if len(frames) < FRAMES_POR_VIDEO // 2:
        return None

    sequencia = []
    with mp_holistic.Holistic(
        min_detection_confidence=0.4,
        min_tracking_confidence=0.4,
        static_image_mode=True
    ) as holistic:
        for frame in frames:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = holistic.process(rgb)
            sequencia.append(extrair_landmarks(results))

    while len(sequencia) < FRAMES_POR_VIDEO:
        sequencia.append(sequencia[-1])

    return np.array(sequencia[:FRAMES_POR_VIDEO], dtype=np.float32)


def main():
    pasta = Path(PASTA_VIDEOS)

    if not pasta.exists():
        print(f"[ERRO] Pasta '{PASTA_VIDEOS}' nao encontrada.")
        print()
        print("Crie as pastas e coloque seus videos assim:")
        print("  data/videos/ola/video1.mp4")
        print("  data/videos/agua/video1.mp4")
        print("  ...")
        return

    print("=" * 50)
    print("  PASSO 1 — Processar videos")
    print("=" * 50)
    print()

    linhas = []
    sinais_faltando = []

    for sinal in SINAIS:
        pasta_sinal = pasta / sinal

        if not pasta_sinal.exists():
            sinais_faltando.append(sinal)
            continue

        videos = list(pasta_sinal.glob("*.mp4")) + \
                 list(pasta_sinal.glob("*.avi")) + \
                 list(pasta_sinal.glob("*.mov"))

        if not videos:
            sinais_faltando.append(sinal)
            continue

        print(f"  [{sinal}] {len(videos)} video(s)...", end="", flush=True)
        ok = 0

        for video in videos:
            seq = video_para_landmarks(str(video))
            if seq is None:
                continue

            linha = {"sinal": sinal}
            for f in range(seq.shape[0]):
                for k in range(seq.shape[1]):
                    linha[f"f{f}_k{k}"] = seq[f, k]
            linhas.append(linha)
            ok += 1

        print(f" {ok}/{len(videos)} OK")

    if sinais_faltando:
        print()
        print(f"[AVISO] Sinais sem video: {', '.join(sinais_faltando)}")
        print("        Adicione videos em data/videos/<sinal>/")

    if not linhas:
        print()
        print("[ERRO] Nenhum video foi processado.")
        return

    os.makedirs("data", exist_ok=True)
    df = pd.DataFrame(linhas)
    df.to_csv(ARQUIVO_SAIDA, index=False)

    print()
    print(f"Dataset salvo em: {ARQUIVO_SAIDA}")
    print(f"Total de amostras: {len(df)}")
    print()
    print("Distribuicao por sinal:")
    print(df["sinal"].value_counts().to_string())
    print()
    print("Proximo passo: python 2_treinar_modelo.py")


if __name__ == "__main__":
    main()
