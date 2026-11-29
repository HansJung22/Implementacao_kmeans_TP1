import numpy as np
from sklearn.cluster import KMeans

# Parâmetros idênticos aos do teste em C
ARQUIVO = "../Base_de_dados/teste_5k.txt"
K = 8
MAX_ITER = 20

# Carrega os dados pulando a coluna 0 (ano) em precisão simples (float32)
dados = np.loadtxt(ARQUIVO, delimiter=",", dtype=np.float32)[:, 1:]

# Executa K-means (algoritmo de Lloyd clássico, sem tolerância antecipada)
kmeans = KMeans(
    n_clusters=K,
    init=dados[:K].copy(),
    n_init=1,
    max_iter=MAX_ITER,
    tol=0.0,
    algorithm="lloyd",
)
kmeans.fit(dados)

# Contagem de pontos por cluster
_, contagens = np.unique(kmeans.labels_, return_counts=True)

print("=== K-means scikit-learn (Referência) ===")
print(f"Instâncias : {dados.shape[0]} | Dimensões: {dados.shape[1]} | K: {K}")
print(f"Iteracoes  : {kmeans.n_iter_} / {MAX_ITER}")
print(f"SSE final  : {kmeans.inertia_:.4e}\n")

for c in range(K):
    primeiras_dims = " ".join(f"{v:.4f}" for v in kmeans.cluster_centers_[c, :5])
    print(f"Cluster {c:3d} (n={contagens[c]:7d}): {primeiras_dims} ...")