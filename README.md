# Tradutor de Libras para Áudio com IA

Protótipo funcional de reconhecimento de Língua Brasileira de Sinais (Libras)
em tempo real, com conversão automática para áudio em português brasileiro.

Projeto desenvolvido para a disciplina de Inteligência Artificial.

---

## Como funciona

O sistema segue um pipeline de IA com 3 etapas:

**1. Captura e extração de features**
A câmera captura o vídeo em tempo real. O MediaPipe detecta até 258 pontos
do corpo (mãos, braços e postura) e converte os movimentos em coordenadas
numéricas. Isso permite que a IA trabalhe com dados limpos em vez de
processar pixels brutos.

**2. Classificação com rede neural**
Uma rede BiLSTM (Long Short-Term Memory bidirecional) analisa sequências
de 30 frames e classifica o sinal. O modelo inclui uma classe especial
chamada "idle" que representa quando nenhum sinal está sendo feito,
evitando falsos positivos.

**3. Síntese de voz**
O sinal reconhecido é convertido em áudio usando o edge-tts da Microsoft,
que gera voz natural em português brasileiro sem custo.

---

## Tecnologias utilizadas

| Componente | Tecnologia | Motivo |
|---|---|---|
| Extração de landmarks | MediaPipe Holistic | Processamento local, sem necessidade de GPU |
| Modelo de IA | TensorFlow / Keras BiLSTM | Eficaz para sequências temporais de movimento |
| Síntese de voz | edge-tts (Microsoft Azure) | Voz natural em PT-BR, gratuito |
| Visão computacional | OpenCV | Captura e exibição de vídeo |

---

## Sinais reconhecidos

O modelo foi treinado para reconhecer 10 sinais:

ola · agua · casa · comer · nao · sim · ajuda · obrigado · bom · ruim

Para aprender os gestos corretos de cada sinal, consulte:
- libras.ufsc.br (dicionário oficial)
- YouTube: busque "sinal [palavra] libras"

---

## Instalação

**Requisitos:** Windows com Python 3.11

```
winget install Python.Python.3.11
py -3.11 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

---

## Como usar

### Passo 1 — Gravar os vídeos

Grave pelo menos 3 vídeos curtos (2 a 5 segundos) para cada sinal,
mostrando o gesto de forma clara. Use o celular ou a webcam.

Organize os vídeos assim:

```
data\
  videos\
    ola\
      video1.mp4
      video2.mp4
      video3.mp4
    agua\
      video1.mp4
      ...
```

### Passo 2 — Processar os vídeos

```
python 1_processar_videos.py
```

Extrai os landmarks de cada vídeo e salva em `data/dataset.csv`.

### Passo 3 — Treinar o modelo

```
python 2_treinar_modelo.py
```

Treina a rede neural BiLSTM e salva o modelo em `models/`.
O script aplica data augmentation automaticamente para gerar
mais amostras a partir dos seus vídeos.

Resultados salvos em `models/`:
- `modelo.keras` — modelo treinado
- `config.json` — configurações e threshold calibrado
- `historico.png` — gráfico de acurácia por época
- `matriz_confusao.png` — erros por sinal no conjunto de teste

### Passo 4 — Executar o tradutor

```
python 3_app.py
```

Abre a câmera e começa a tradução em tempo real.

Controles:
- `Q` — sair
- `L` — limpar histórico
- `+` / `-` — ajustar threshold de confiança

---

## Arquitetura do modelo

```
Entrada: sequência de 30 frames × 258 features
         (132 pose + 63 mão esquerda + 63 mão direita)

BiLSTM (128 unidades)  →  BatchNorm
BiLSTM (64 unidades)   →  BatchNorm
BiLSTM (32 unidades)   →  BatchNorm
GlobalAveragePooling
Dense (128)  →  Dropout 0.4
Dense (64)   →  Dropout 0.3
Dense (n_classes)  →  Softmax
```

---

## Anti falsos positivos

O modelo usa três mecanismos para evitar detectar sinais que não existem:

1. **Classe idle** — aprende a reconhecer quando nenhum sinal está sendo feito
2. **Votação** — exige que o mesmo sinal apareça em 4 predições consecutivas
3. **Threshold calibrado** — só aceita predições com confiança acima do valor
   ótimo encontrado durante o treinamento

---

## Referências

- MediaPipe Holistic: developers.google.com/mediapipe
- MINDS-Libras (dataset de referência): zenodo.org/record/2667328
- Dicionário de Libras: libras.ufsc.br
