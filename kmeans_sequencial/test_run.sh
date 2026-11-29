# 1. Roda o seu código em C na base teste_5k.txt
./kmeans_seq ../Base_de_dados/teste_5k.txt 5000 90 8 20 1 centroides_seq.txt

# 2. Roda a referência em Python
python3 validar_sklearn.py

# 3. Visualiza as primeiras colunas do arquivo gerado pelo C
cut -d' ' -f1-10 centroides_seq.txt