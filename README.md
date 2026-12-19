# Assistant pour étudiants étrangers en France

Projet d'IA générative, ECE (DATA&IA APP), parcours Texte.
Israa Hamlili et Latifa [Nom].

## Le projet

On a fait un assistant qui répond aux questions des étudiants étrangers : visa, titre de séjour, droit au travail, APL, bourses... Il répond à partir des fiches officielles de Service-Public.gouv.fr et donne la fiche utilisée. Si les fiches ne disent rien, il doit répondre qu'il ne sait pas.

On l'a construit en 4 niveaux. À chaque niveau, on ajoute une seule chose et on mesure de la même façon :

- **Niveau 0** : le LLM seul, sans documents. C'est notre point de départ.
- **Niveau 1** : RAG. On cherche les 5 passages les plus proches de la question (BM25 + embeddings, fusionnés avec RRF), puis le LLM répond avec ces passages.
- **Niveau 2** : agent. Le LLM peut utiliser 4 outils : chercher dans les fiches, simuler une aide, calculer une date limite et créer un rappel (seulement si l'utilisateur dit oui).
- **Niveau 3** : agent + reranking. Les 20 premiers passages trouvés sont triés à nouveau par un cross-encoder.

Le LLM est le même à tous les niveaux (`openai/gpt-oss-20b`, via OpenRouter), avec le même prompt système.

## Résultats

41 questions, posées 3 fois à chaque niveau.

| Niveau | Exactitude | pass^3 | Recall@5 | Abstention correcte | Tokens | Latence (s) |
|---|---|---|---|---|---|---|
| 0 - LLM seul | 0,17 | 0,12 | - | 0,00 | 559 | 1,70 |
| 1 - RAG | 0,35 | 0,27 | 0,69 | 0,40 | 1491 | 2,44 |
| 2 - Agent | 0,43 | 0,37 | 0,77 | 0,00 | 4574 | 4,63 |
| 3 - Agent + reranking | 0,44 | 0,37 | 0,81 | 0,00 | 5857 | 20,15 |

`python eval/eval.py` refait tous ces calculs.

## Organisation du dépôt

```
notebooks/   00_donnees, 01_jeu_de_test, 02_niveau0, 03_niveau1_rag,
             04_niveau2_agent, 05_niveau3_reranking
data/        jeu_de_test.json, passages.json, results_niveau0.csv à results_niveau3.csv
eval/        eval.py, results.csv (une ligne par essai), tableau_final.csv, cas_par_cas.csv
```

## Relancer le projet

1. Télécharger les fiches (archive XML, version 3.4) : https://lecomarquage.service-public.fr/vdd/3.4/part/zip/vosdroits-latest.zip, ou sur [data.gouv.fr](https://www.data.gouv.fr/datasets/fiches-pratiques-et-ressources-de-service-public-gouv-fr-particuliers). La mettre dans un dossier Google Drive `projet-rag-data`. Notre version date du [date].
2. Créer une clé sur openrouter.ai et l'ajouter dans les Secrets de Colab sous le nom `OPENROUTER_API_KEY`.
3. Ouvrir les notebooks dans Google Colab (pas besoin de GPU) et les lancer dans l'ordre, de 00 à 05. Dans 03, 04 et 05, il faut recopier le prompt `SYSTEME` du 02 dans la cellule B.
4. Mettre `jeu_de_test.json` et les fichiers `results_niveau*.csv` dans `data/`, puis lancer :
   ```
   pip install pandas
   python eval/eval.py
   ```

## Détails techniques

- Embeddings : `intfloat/multilingual-e5-small`. Reranker : `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`. Tout tourne sur CPU.
- BM25, la fusion RRF et la boucle de l'agent sont codés sans framework (pas de LangChain).
- Les réponses sont notées par un autre LLM (`openai/gpt-oss-120b`), qui les compare à la réponse attendue.

## Données

Service-Public.gouv.fr / DILA, fiches pratiques Particuliers, data.gouv.fr. Licence Ouverte v2.0. Pas de données personnelles.

## Assistant IA

On a utilisé un assistant IA pendant le projet. Le détail est dans le rapport.
