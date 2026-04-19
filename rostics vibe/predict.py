# %%
import numpy as np
import pandas as pd
from PIL import Image
from io import BytesIO
import base64
import re
from catboost import CatBoostRegressor
from pymorphy3 import MorphAnalyzer
from gensim.models import Word2Vec
import pickle
import gc

# %%
data = pd.read_csv('test.csv')
data

# %%
X = data[['view', 'text', 'photo']]
X

del data

# %%
X['text'] = X['text'].fillna('').apply(lambda x: ' '.join(re.sub(r'[^а-яё]', ' ', x.lower()).split()))
X['text']

# %%
def preprocess_text(text):
    tokens = text.split()  # Tokenize
    lemmas = [morph.parse(word)[0].normal_form for word in tokens if word.isalpha()]  # Lemmatize
    return lemmas

# %%
morph = MorphAnalyzer()

X['text'] = X['text'].apply(preprocess_text)
X['text']

del morph
gc.collect()

# %%
w2v = Word2Vec.load("word2vec.model")

def get_embeddings(text):
    vectors = [w2v.wv[word] for word in text if word in w2v.wv]
    return np.mean(vectors, axis=0) if len(vectors) > 0 else np.zeros(w2v.vector_size, dtype=np.float32)


embeddings = np.stack(X['text'].apply(get_embeddings))
embeddings.shape


del w2v
gc.collect()


# %%
X[[f'text_{i}' for i in range(embeddings.shape[-1])]] = embeddings
X.drop(columns='text', inplace=True)
del embeddings
X


X['photo'] = X['photo'].apply(lambda x: Image.open(BytesIO(base64.b64decode(x))).resize((64, 64)).convert('RGB'))
X['photo'] 


from skimage.feature import hog, SIFT, ORB
from skimage.color import rgb2gray
from sklearn.decomposition import PCA

def extract_image_features(image):
    image = rgb2gray(image)  # Convert to grayscale
    features, _ = hog(image, pixels_per_cell=(8, 8), cells_per_block=(2, 2), visualize=True)
    return features


with open('pca.pkl', 'rb') as f:
    pca = pickle.load(f)


batches = pca.transform(np.stack(X['photo'].apply(extract_image_features)))


del pca #model, photos
gc.collect()


# %%
X[[f'image_{i}' for i in range(batches.shape[-1])]] = batches #last_hidden_states[:, 0, :]
X.drop(columns='photo', inplace=True)
del batches
X


# %%
views = X['view']
X.drop(columns=['view'], inplace=True)

models = {}
# Загрузка моделей
with open('automl_models.pkl', 'rb') as f:
    models = pickle.load(f)

y_pred = pd.DataFrame(columns = ['like', 'comment', 'hide', 'expand', 'open_photo', 'open',
       'share_to_message'])

for i in ['like', 'comment', 'hide', 'expand', 'open_photo', 'open',
       'share_to_message']:
    pred = models[i].predict(X)
    y_pred[i] = pred.data[:, 0]

del pred
del X
del models

y = np.array(y_pred)
y[y < 0] = 0

del y_pred
gc.collect()


# %%
submission = pd.DataFrame({col: y[:, i] * views for i, col in enumerate(['like', 'comment', 'hide', 'expand', 'open_photo', 'open', 'share_to_message'])})

del views, y
gc.collect()

# %%
submission.to_csv('submission.csv', index=False)