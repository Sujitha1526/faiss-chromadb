# Faiss package
#pip install faiss-cpu  --u can use this only
#pip install faiss-gpu

from operator import index

import faiss
import numpy as np

#Data dimensions
d = 64
#Number of vectors
nb = 10000
#Generate random vectors
np.random.seed(42)  #for reproducibility
xb = np.random.random((NVectors,d)).astype('float32')
#create a Faiss index
index.add(xb)
print(f"Number of vectors in the index: {index.ntotal}")
#Query vector(randomly generated)
QVector=np.random.random((1,d)).astype('float32')
#Search for the 5 nearest neighbors
k=5
Dists,Ids=index.search(QVector,k)
print(f"Distances: {Dists}")
print(f"Indices: {Ids}")