# Lab 01: Sentiment Analysis Using Traditional Machine Learning

## Objective
Practise basic NLP tasks by building a sentiment classifier with text preprocessing, Bag of Words / TF-IDF features and classical machine learning models, and identify the limitations that motivate transformer-based LLMs.

## Dataset
UCI Sentiment Labelled Sentences (Kotzias et al., 2015): 3,000 sentences from Amazon, IMDb and Yelp, labelled positive (1) or negative (0).
Download: https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences
Extract it into `data/` (the folder is git-ignored).

## Tools
Python 3.10, pandas, NumPy, NLTK, scikit-learn, Matplotlib, Seaborn, Jupyter

## Tasks and Implementation
Notebook: [`notebook/lab01_sentiment.ipynb`](notebook/lab01_sentiment.ipynb)

| Task | What was done |
|---|---|
| 1. Load data | Loaded all three files and added a `source` column. Used `quoting=3` because IMDb loaded only 748 of 1000 rows with default settings. |
| 2. Preprocessing | Removed 17 duplicates (2,983 rows left). Lowercased the text, removed punctuation and extra spaces, and created `clean_text`. |
| 3. Exploration | Showed examples from each class and the top words per class (stopwords removed, negation words kept). Compared how often "not" appears in each class. |
| 4. Split | 80/20 stratified split (2,386 train / 597 test), done **before** vectorising to avoid data leakage. |
| 5. Features | Fitted BoW (`CountVectorizer`) and TF-IDF on the training set only. Vocabulary: 4,503 words. |
| 6. Models | Logistic Regression and Linear SVM on both feature types (4 combinations). |
| 7. Evaluation | Accuracy, precision, recall, F1, confusion matrix, per-source accuracy and error analysis. |
| 8. New sentences | Tested on easy, negation, sarcasm and mixed sentences. Added an extra domain-shift experiment. |

## Results and Evidence

| Features | Model | Accuracy | F1 |
|---|---|---|---|
| BoW | Logistic Regression | 0.802 | 0.799 |
| BoW | Linear SVM | 0.812 | 0.811 |
| TF-IDF | Logistic Regression | 0.797 | 0.797 |
| **TF-IDF** | **Linear SVM** | **0.819** | **0.819** |

![Top words by class](screenshots/top_words_by_class.png)
![Model comparison](screenshots/model_comparison.png)
![Confusion matrix](screenshots/confusion_matrix.png)

- Per-source accuracy (best model): Amazon 0.826, Yelp 0.820, IMDb 0.812
- New sentences: 5 of 10 correct (failed on negation and sarcasm)
- Domain shift: training on Amazon + Yelp and testing on IMDb gave 0.725 accuracy, compared with 0.812

## Observations
- **Silent data loss:** with default settings pandas treated quote characters as string delimiters and merged lines, so IMDb loaded only 748 of 1000 rows. Without checking row counts, the problem would have gone unnoticed.
- **Data leakage:** fitting the vectorizer on all data would add 654 words that appear only in the test set (e.g. "atrocious"), which makes the results look better than they really are.
- **Negation is the main weakness:** "not" appears in 15.7% of negative and 3.6% of positive sentences, so it is a useful signal but not a reliable one. The model labelled "not bad at all" as negative and "I don't love it" as positive.
- **TF-IDF trade-off:** TF-IDF gives "not" a low weight (0.078) because the word is common, even though it matters a lot for sentiment.
- **No context or sarcasm:** errors such as "Great, it broke after one day" show that Bag of Words cannot model word order or context.
- **Domain shift:** accuracy dropped by about 9 points on an unseen review domain.
- **Challenges:** choosing a kernel (the global Python vs the project venv) and fixing `.gitignore` path patterns.

## Learning Outcomes
- Built a complete classical NLP pipeline, from raw text to evaluated model.
- Learned why the train/test split must happen before feature extraction.
- Understood the difference between BoW counts and TF-IDF weighting.
- Learned to look beyond accuracy by checking per-source results, analysing errors and testing on a different domain.
- Saw the key limitation of bag-of-words models: they ignore word order and context. This is the problem that attention-based transformers, covered in later labs, are designed to solve.

## References
Kotzias, D., Denil, M., de Freitas, N. and Smyth, P. (2015) 'From group to individual labels using deep features', *Proceedings of the 21st ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, pp. 597–606.

## AI Use Declaration
Claude (Anthropic) was used for technical guidance, debugging (kernel and `.gitignore` issues), code generation with lecturer approval, and help writing documentation. All code was run, checked and understood by me, and all results come from my own runs.
