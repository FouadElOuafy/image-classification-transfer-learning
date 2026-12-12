# 🧠 Classification d'images par Transfer Learning : VGG19 vs DenseNet121

**Étude comparative sur CIFAR-10** — Module *Vision par ordinateur et apprentissage profond* · Sujet 1
**Auteur :** Fouad El Ouafy

![Python](https://img.shields.io/badge/Python-3.10+-blue) ![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange) ![Dataset](https://img.shields.io/badge/Dataset-CIFAR--10-green)

---

## 🎯 Objectif
Comparer deux architectures CNN **préentraînées sur ImageNet**, **VGG19** et **DenseNet121**, pour classer les images de **CIFAR-10** par **Transfer Learning** : la base convolutive préentraînée est **gelée**, seule une nouvelle tête de classification est entraînée.

> ⚠️ Les modèles ne sont **pas** entraînés depuis zéro : le préentraînement ImageNet est distinct de l'entraînement réalisé ici sur CIFAR-10.

## 🖼️ Dataset : CIFAR-10
60 000 images couleur 32×32 réparties en 10 classes (avion, automobile, oiseau, chat, cerf, chien, grenouille, cheval, bateau, camion).

![Échantillon CIFAR-10](images/01_echantillon_cifar10.png)

| Ensemble | Images | Détail |
|---|---|---|
| Entraînement | 8 000 | sous-ensemble équilibré (800 / classe) |
| Validation | 2 000 | 200 / classe |
| Test officiel | 10 000 | 1 000 / classe, **jamais utilisé** pendant l'entraînement |

![Distribution des classes](images/02_distribution_classes.png)

## 🏗️ Méthode
1. Sous-ensemble équilibré reproductible (graine = 42), découpage train/validation stratifié.
2. Redimensionnement **32×32 → 96×96**.
3. **Prétraitement propre à chaque modèle** (`vgg19.preprocess_input` / `densenet.preprocess_input`).
4. Base préentraînée **gelée** + `GlobalAveragePooling2D` + `Dropout(0.3)` + `Dense(10, softmax)`.
5. Entraînement identique pour les deux modèles, évaluation sur le test officiel.

| Paramètre | Valeur |
|---|---|
| Taille d'entrée | 96 × 96 × 3 |
| Batch size | 64 |
| Époques maximales | 15 (EarlyStopping, patience = 3, restauration des meilleurs poids) |
| Optimiseur | Adam (learning rate = 0.001) |
| Fonction de perte | Sparse Categorical Crossentropy |

### Architectures
![VGG19](images/03_architecture_vgg19.png)
![VGG vs DenseNet](images/05_vgg_vs_densenet_connexions.png)

## 📈 Courbes d'apprentissage
**VGG19**
![Courbes VGG19](images/04_courbes_vgg19.png)

**DenseNet121**
![Courbes DenseNet121](images/06_courbes_densenet121.png)

## 🏆 Résultats (test officiel, 10 000 images, moyenne macro)

| Modèle | Accuracy | Precision | Recall | F1-score | Temps d'entraînement | Paramètres totaux | Paramètres entraînables |
|---|---|---|---|---|---|---|---|
| VGG19 | 0.7837 | 0.7838 | 0.7837 | 0.7826 | 2.47 min | 20 029 514 | 5 130 |
| **DenseNet121** | **0.8411** | **0.8430** | **0.8411** | **0.8413** | **2.32 min** | 7 047 754 | 10 250 |

DenseNet121 obtient **+5.74 points d'accuracy** par rapport à VGG19 dans cette expérience.

![Comparaison des métriques](images/09_comparaison_metriques.png)

### Matrices de confusion
| VGG19 | DenseNet121 |
|---|---|
| ![VGG19](images/07_matrice_confusion_vgg19.png) | ![DenseNet121](images/08_matrice_confusion_densenet121.png) |

### Exemples de prédictions
| | | |
|---|---|---|
| ![](images/10_prediction_1.png) | ![](images/10_prediction_2.png) | ![](images/10_prediction_3.png) |
| ![](images/10_prediction_4.png) | ![](images/10_prediction_5.png) | ![](images/10_prediction_6.png) |

## 🔍 Analyse
- DenseNet121 obtient la meilleure accuracy et le meilleur F1-score, avec **moins de paramètres** (7,0 M contre 20,0 M) et un temps d'entraînement mesuré légèrement inférieur.
- Aucun signe marqué de surapprentissage : les courbes d'entraînement et de validation restent proches.
- La classe **chat** est la plus difficile pour les deux modèles (F1 : 0.6425 pour VGG19, 0.7308 pour DenseNet121) ; **automobile** est la mieux classée (F1 : 0.8614 et 0.9049).
- ⚠️ Ces conclusions sont propres à ce protocole (base gelée, images 96×96, 8 000 images d'entraînement, une seule exécution) et ne prouvent pas une supériorité universelle de DenseNet121.

## 📁 Structure du dépôt
```
.
├── VGG19_vs_DenseNet121_CIFAR10.ipynb   # notebook exécuté (code + résultats)
├── requirements.txt                     # dépendances
├── results/comparison.csv               # tableau comparatif
├── images/                              # figures extraites du notebook
├── .gitignore
└── README.md
```

## ▶️ Exécution
### Dans VS Code
```bash
python -m venv venv
venv\Scripts\activate          # Windows  (Mac/Linux : source venv/bin/activate)
pip install -r requirements.txt
```
Ouvrir le notebook, choisir le kernel `venv`, puis **Run All**. CIFAR-10 et les poids ImageNet sont téléchargés automatiquement au premier lancement.

### Sur Kaggle / Google Colab (GPU recommandé)
Importer le notebook, activer le GPU (et Internet sur Kaggle), puis tout exécuter.

> Les modèles entraînés (`models/`, VGG19 ≈ 80 Mo) ne sont pas versionnés : ils sont régénérés par le notebook.

## 📚 Références
1. Simonyan & Zisserman (2015). *Very Deep Convolutional Networks for Large-Scale Image Recognition.* ICLR. arXiv:1409.1556
2. Huang, Liu, van der Maaten & Weinberger (2017). *Densely Connected Convolutional Networks.* CVPR. arXiv:1608.06993
3. Krizhevsky (2009). *Learning Multiple Layers of Features from Tiny Images.* https://www.cs.toronto.edu/~kriz/cifar.html
4. Documentation TensorFlow / Keras Applications : https://keras.io/api/applications/
