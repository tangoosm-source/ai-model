# 1B Parametreli Karakter LSTM

## Colab'da Eğitim

1. Runtime → Change runtime type → T4 GPU
2. Aşağıdaki hücreleri sırayla çalıştır:

```python
from google.colab import drive
drive.mount('/content/drive')

!git clone https://github.com/tangoosm-source/ai-model.git
%cd ai-model
!pip install wikipedia transformers -q
!python train.py
