"""
2_treinar_modelo.py
--------------------
Treina a rede neural LSTM com os dados gerados no passo anterior.
Gera o modelo treinado, graficos de acuracia e matriz de confusao.

Como usar:
    python 2_treinar_modelo.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import json

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    LSTM, Dense, Dropout, BatchNormalization,
    Bidirectional, GlobalAveragePooling1D
)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.utils import to_categorical

FRAMES_POR_AMOSTRA = 30
FEATURES_POR_FRAME = 258
ARQUIVO_DATASET    = "data/dataset.csv"
PASTA_MODELOS      = "models"


def gerar_amostras_idle(n, frames, features):
    """
    Gera amostras de 'nao-sinal' para o modelo aprender
    quando nenhum sinal esta sendo feito, evitando falsos positivos.
    """
    rng = np.random.default_rng(42)
    amostras = []
    for _ in range(n):
        tipo = rng.integers(0, 3)
        if tipo == 0:
            seq = rng.normal(0, 0.01, (frames, features))
        elif tipo == 1:
            base = rng.uniform(0.2, 0.8, features)
            seq = np.array([base + rng.normal(0, 0.05, features) for _ in range(frames)])
        else:
            seq = rng.uniform(0.1, 0.9, (frames, features))
        amostras.append(np.clip(seq, 0, 1).astype(np.float32))
    return np.array(amostras)


def augmentar(seq, n=8):
    """
    Gera variacoes de uma sequencia de landmarks.
    Com poucos videos por sinal, isso aumenta muito a qualidade do treino.
    """
    rng = np.random.default_rng()
    geradas = []
    for _ in range(n):
        aug = seq.copy()

        # Ruido leve (simula variacao natural do gesto)
        aug += rng.normal(0, rng.uniform(0.005, 0.02), aug.shape)

        # Deslocamento temporal leve
        shift = rng.integers(-2, 3)
        if shift != 0:
            aug = np.roll(aug, shift, axis=0)
            if shift > 0:
                aug[:shift] = aug[shift]
            else:
                aug[shift:] = aug[shift - 1]

        aug = np.clip(aug, 0, 1).astype(np.float32)
        geradas.append(aug)
    return geradas


def carregar_dataset():
    print(f"Carregando {ARQUIVO_DATASET}...")
    df = pd.read_csv(ARQUIVO_DATASET)

    colunas = [c for c in df.columns if c != "sinal"]
    X = df[colunas].values.astype(np.float32).reshape(
        -1, FRAMES_POR_AMOSTRA, FEATURES_POR_FRAME
    )
    y = df["sinal"].values

    # Data augmentation — gera mais amostras a partir dos videos gravados
    print("Aplicando data augmentation (gera amostras extras dos seus videos)...")
    X_aug, y_aug = [], []
    for i in range(len(X)):
        for seq in augmentar(X[i], n=8):
            X_aug.append(seq)
            y_aug.append(y[i])
    X = np.concatenate([X, np.array(X_aug)])
    y = np.concatenate([y, np.array(y_aug)])

    # Amostras idle (anti falso positivo)
    n_idle = int(len(X) * 0.15)
    X_idle = gerar_amostras_idle(n_idle, FRAMES_POR_AMOSTRA, FEATURES_POR_FRAME)
    X = np.concatenate([X, X_idle])
    y = np.concatenate([y, ["idle"] * n_idle])

    print(f"Total de amostras apos augmentation: {len(X)}")
    print()
    return X, y


def construir_modelo(n_classes):
    modelo = Sequential([
        Bidirectional(
            LSTM(128, return_sequences=True, dropout=0.2, recurrent_dropout=0.1),
            input_shape=(FRAMES_POR_AMOSTRA, FEATURES_POR_FRAME)
        ),
        BatchNormalization(),
        Bidirectional(LSTM(64, return_sequences=True, dropout=0.2, recurrent_dropout=0.1)),
        BatchNormalization(),
        Bidirectional(LSTM(32, return_sequences=True, dropout=0.2)),
        BatchNormalization(),
        GlobalAveragePooling1D(),
        Dense(128, activation="relu"),
        Dropout(0.4),
        Dense(64, activation="relu"),
        Dropout(0.3),
        Dense(n_classes, activation="softmax"),
    ], name="LibrasLSTM")

    modelo.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=8e-4),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )
    return modelo


def main():
    if not os.path.exists(ARQUIVO_DATASET):
        print(f"[ERRO] {ARQUIVO_DATASET} nao encontrado.")
        print("       Execute primeiro: python 1_processar_videos.py")
        return

    print("=" * 50)
    print("  PASSO 2 — Treinar o modelo")
    print("=" * 50)
    print()

    X, y_raw = carregar_dataset()

    le = LabelEncoder()
    y_int = le.fit_transform(y_raw)
    y_cat = to_categorical(y_int)
    n_classes = len(le.classes_)

    X_tr, X_tmp, y_tr, y_tmp, yi_tr, yi_tmp = train_test_split(
        X, y_cat, y_int, test_size=0.30, stratify=y_int, random_state=42
    )
    X_val, X_te, y_val, y_te, yi_val, yi_te = train_test_split(
        X_tmp, y_tmp, yi_tmp, test_size=0.50, stratify=yi_tmp, random_state=42
    )

    print(f"Treino: {len(X_tr)} amostras")
    print(f"Validacao: {len(X_val)} amostras")
    print(f"Teste: {len(X_te)} amostras")
    print()

    pesos = compute_class_weight("balanced", classes=np.unique(yi_tr), y=yi_tr)
    pesos_dict = {i: w for i, w in enumerate(pesos)}

    modelo = construir_modelo(n_classes)

    os.makedirs(PASTA_MODELOS, exist_ok=True)
    caminho_modelo = os.path.join(PASTA_MODELOS, "modelo.keras")

    callbacks = [
        EarlyStopping(monitor="val_accuracy", patience=20,
                      restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                          patience=8, min_lr=1e-6, verbose=1),
        ModelCheckpoint(caminho_modelo, monitor="val_accuracy",
                        save_best_only=True, verbose=1),
    ]

    print("Treinando...\n")
    historico = modelo.fit(
        X_tr, y_tr,
        validation_data=(X_val, y_val),
        epochs=150,
        batch_size=32,
        class_weight=pesos_dict,
        callbacks=callbacks,
        verbose=1,
    )

    # Avaliacao
    print()
    print("=" * 50)
    print("  RESULTADO")
    print("=" * 50)
    loss, acc = modelo.evaluate(X_te, y_te, verbose=0)
    print(f"\nAcuracia final: {acc*100:.2f}%")

    y_pred = modelo.predict(X_te, verbose=0).argmax(axis=1)
    print()
    print("Relatorio por sinal:")
    print(classification_report(yi_te, y_pred, target_names=le.classes_))

    # Calibrar threshold otimo
    probs = modelo.predict(X_val, verbose=0)
    confs = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    melhor_thresh = 0.60
    melhor_score  = 0
    for t in np.arange(0.40, 0.95, 0.05):
        mask = confs >= t
        if mask.sum() < 10:
            break
        a = accuracy_score(yi_val[mask], preds[mask])
        score = a * np.sqrt(mask.mean())
        if score > melhor_score:
            melhor_score  = score
            melhor_thresh = t

    # Salvar config
    config = {
        "classes": {nome: int(idx) for idx, nome in enumerate(le.classes_)},
        "threshold": round(float(melhor_thresh), 2),
        "acuracia_teste": round(float(acc), 4)
    }
    with open(os.path.join(PASTA_MODELOS, "config.json"), "w") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    # Grafico de historico
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(historico.history["accuracy"], label="Treino")
    ax1.plot(historico.history["val_accuracy"], label="Validacao")
    ax1.set_title(f"Acuracia — {acc*100:.1f}% no teste")
    ax1.set_xlabel("Epoca")
    ax1.set_ylabel("Acuracia")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(historico.history["loss"], label="Treino")
    ax2.plot(historico.history["val_loss"], label="Validacao")
    ax2.set_title("Loss por Epoca")
    ax2.set_xlabel("Epoca")
    ax2.set_ylabel("Loss")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(PASTA_MODELOS, "historico.png"), dpi=150)
    plt.close()

    # Matriz de confusao
    cm = confusion_matrix(yi_te, y_pred)
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, cmap=plt.cm.Blues)
    plt.colorbar(im)
    ticks = np.arange(n_classes)
    ax.set_xticks(ticks)
    ax.set_xticklabels(le.classes_, rotation=45, ha="right")
    ax.set_yticks(ticks)
    ax.set_yticklabels(le.classes_)
    lim = cm.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > lim else "black")
    ax.set_ylabel("Real")
    ax.set_xlabel("Predito")
    ax.set_title("Matriz de Confusao")
    plt.tight_layout()
    plt.savefig(os.path.join(PASTA_MODELOS, "matriz_confusao.png"), dpi=150)
    plt.close()

    print()
    print("Arquivos salvos em models/:")
    print("  modelo.keras        — modelo treinado")
    print("  config.json         — configuracoes e threshold")
    print("  historico.png       — grafico de acuracia por epoca")
    print("  matriz_confusao.png — erros por sinal")
    print()
    print("Proximo passo: python 3_app.py")


if __name__ == "__main__":
    main()
