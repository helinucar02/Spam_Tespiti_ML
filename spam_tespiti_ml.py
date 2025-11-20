import pandas as pd
from sklearn.model_selection import train_test_split
from nltk.corpus import stopwords
import re

data = pd.read_csv('Spam Dataset.csv', encoding='latin-1')
# print("Veri Setinin İlk 5 Satırı:")
# print(data.head())
# print("\nVeri Seti Bilgileri:")
# print(data.info())

# Sütunları yeniden adlandırma (Okunabilirliği artırmak için)
data = data.rename(columns={'v1': 'label', 'v2': 'message'})

# Gereksiz ve boş sütunları veri setinden tamamen çıkarma
data = data.drop(columns=['Unnamed: 2', 'Unnamed: 3', 'Unnamed: 4'])

print("Temizlenmiş Sütun Adları:")
print(data.head())

# 'ham' -> 0 ve 'spam' -> 1 olarak sayısal değere dönüştürme
data['label'] = data['label'].apply(
    lambda x: 1 if x == 'spam' else 0
)


# X = Metin Sütunu (message)
X = data['message']

# y = Etiket Sütunu (label)
y = data['label']