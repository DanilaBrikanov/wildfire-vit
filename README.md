# Wildfire-ViT — Выявление лесных пожаров по спутниковым снимкам (ViT)

Научный репозиторий для бинарной классификации спутниковых изображений на классы `fire` / `nofire` с использованием **Vision Transformers (ViT)**. Цель — воспроизводимые эксперименты и прозрачная методология (метрики, лосс, аугментации, выбор порога).

## Окружение (подходит для Apple Silicon / M1)
```bash
# создайте отдельное окружение и ядро Jupyter
conda create -n wildfire-vit python=3.11 -y
conda activate wildfire-vit
python -m pip install --upgrade pip
pip install torch torchvision timm albumentations opencv-python scikit-learn matplotlib tqdm kaggle pillow jupyterlab ipykernel
python -m ipykernel install --user --name wildfire-vit --display-name "Python (wildfire-vit)"
```

Проверка MPS (опционально):
```python
import platform, torch
print("Python:", platform.python_version(), "| Arch:", platform.machine())
print("Torch:", torch.__version__, "| MPS:", torch.backends.mps.is_available())
```

## Данные
Репозиторий **не содержит** файлов датасета. Используем Kaggle-набор **The Wildfire Dataset** (`elmadafri/the-wildfire-dataset`) с авторскими сплитами `train/val/test` и классами `fire`/`nofire`.

Скачивание через Kaggle CLI:
```bash
mkdir -p data_raw
kaggle datasets download -d elmadafri/the-wildfire-dataset -p data_raw --unzip
# (опционально) симлинки для стабильной структуры
ln -s "$(pwd)/data_raw/the_wildfire_dataset/train" data/train
ln -s "$(pwd)/data_raw/the_wildfire_dataset/val"   data/val
ln -s "$(pwd)/data_raw/the_wildfire_dataset/test"  data/test
```

## Предложенный порядок ноутбуков
- `01_data_overview.ipynb` — обзор структуры, подсчёт дисбаланса, расчёт `pos_weight`.
- `02_transforms_dataloaders.ipynb` — аугментации (Resize 224, нормализация ImageNet), даталоадеры.
- `03_vit_training.ipynb` — обучение ViT (AdamW, `BCEWithLogitsLoss(pos_weight)`, ранняя остановка).
- `04_eval_and_threshold.ipynb` — подбор порога по F1 на валидации, тест, confusion matrix.
- `05_attention_maps.ipynb` — визуализация внимания ViT (attention rollout).

## Метрики
**Accuracy**, **Precision**, **Recall**, **F1**;

## Лицензия
Код распространяется по лицензии **MIT** (см. `LICENSE`). Лицензия бесплатная и разрешительная. Данные распространяются по лицензии авторов наборов (не включены в репозиторий).

## Как ссылаться
Brikanov, D. (2025). *wildfire-vit: Vision Transformers for Wildfire Detection*. GitHub. https://github.com/DanilaBrikanov/wildfire-vit

## Автор
**Danila Brikanov**. Вклад приветствуется через Pull Request’ы.
