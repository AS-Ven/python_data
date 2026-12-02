# Rendu Python

## See the tensor board
```
pip install tensorboard
tensorboard --logdir leaf/runs
```

## Data set : feuilles

link : https://huggingface.co/datasets/yusuf802/plant-images

Size : 56.8k

Classes : 44

Répartition : non équilibré (variations entre 9,3% et 0.5%)

## Modèle : CNN

Raison : on travail avec des images

## Résultats

Surapprentissage / Sous-apprentissage ?
-
L'accuracy est bonne, les courbes grimpent puis se stabilisent.

La loss est bonne aussi, les courbes chutent avant de se stabiliser.

Pas de surapprentissage ou de sous-apprentissage.

Transfer Learning interessant ?
-

Le transfer learning est interessant : en dégelant le 4e layer on obtient des résultats similaires et même meilleurs qu'avec notre modèle maison en 2x moins d'epochs.
Dégeler uniquement la tête n'est pas interessant. Bien qu'il commence avec de meilleurs résultats que notre modèle, il se fait rattraper après une dizaines d'epochs seulement.

Matrice de confusion
-

Bien que notre répartition ne soit pas très équilibrer, la matrice de confusion (du 4e layer unfreeze) nous montre que le modèle arrive tout de même a travailler et identifier correctement nos feuilles. On voit cependant qu'il confond régulièrement les feuilles des différents pommiers (ce qui est assez logique en soit puisqu'elles sont très similaires)