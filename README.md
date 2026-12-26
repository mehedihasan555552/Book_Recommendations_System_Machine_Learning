# Book Recommendation System

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-0b7f5f?style=flat-square&logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-0b7f5f?style=flat-square&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-0b7f5f?style=flat-square&logo=numpy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-0b7f5f?style=flat-square&logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-0b7f5f?style=flat-square&logo=jupyter&logoColor=white)

Pick a book you like, and this project suggests four more that readers rated in a similar way. It learns only from reader ratings, and never looks at genre, author or description.

<p><img src="images/hero.png" width="100%" alt="Five book covers on a shelf. You pick 1984, and the model finds Animal Farm with a similarity of 0.27, The Handmaid's Tale with 0.26, Brave New World with 0.24 and The Vampire Lestat with 0.23."></p>

<sub>These are the notebook's real results. The covers were drawn for this page.</sub>

<table>
  <tr><td><b>Method</b></td><td>Item-based collaborative filtering with cosine similarity</td></tr>
  <tr><td><b>Data</b></td><td>Book-Crossing: 1,149,780 ratings, 271,360 books and 278,858 users</td></tr>
  <tr><td><b>Model</b></td><td>706 popular books compared across 810 active readers</td></tr>
  <tr><td><b>Output</b></td><td>The four closest books, each with its title, author and cover link</td></tr>
  <tr><td><b>Code</b></td><td><a href="Book%20Recommendation%20System.ipynb">Book Recommendation System.ipynb</a></td></tr>
</table>

## Example recommendations

| You pick | 1st match | 2nd match | 3rd match | 4th match |
|---|---|---|---|---|
| **A Time to Kill** | The Pelican Brief | The Client | The Firm | The Chamber |
| **The Fellowship of the Ring** | The Two Towers | The Return of the King | Harry Potter and the Prisoner of Azkaban | Harry Potter and the Goblet of Fire |
| **Harry Potter and the Chamber of Secrets** | Harry Potter and the Prisoner of Azkaban | Harry Potter and the Goblet of Fire | Harry Potter and the Sorcerer's Stone (paperback) | Harry Potter and the Sorcerer's Stone |
| **The Lovely Bones** | Where the Heart Is | Good in Bed | The Book of Ruth | Life of Pi |
| **The Da Vinci Code** | Angels & Demons | Touching Evil | Saving Faith | The Sweet Potato Queens' Book of Love |

## How it works

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/how-it-works-dark.png">
  <img src="images/how-it-works-light.png" width="100%" alt="Three steps. First, 1,149,780 ratings are cut to 58,586 by keeping active readers and popular books. Second, they become a table of 706 books by 810 readers. Third, every pair of books gets a similarity score. For 1984 the top four books score 0.23 to 0.27, against 0.05 for a typical book.">
</picture>
</p>

1. **Join.** Ratings are matched to book details by ISBN, which leaves 1,031,136 ratings with a known title.
2. **Filter.** Keep the 811 readers with more than 200 ratings each, then the 706 books with at least 50 ratings from those readers.
3. **Pivot.** The ratings become a table with one row per book and one column per reader. Missing ratings are filled with 0. One reader rated none of the 706 books, so the table has 810 columns.
4. **Compare.** Cosine similarity between every pair of rows gives a 706 × 706 table of scores.
5. **Recommend.** `recommend(title)` returns the four books with the highest scores.

## Does it work?

A quick check says yes. The model never sees who wrote a book, yet it places books by the same author close together. In the model, 531 of the 706 books have at least one other title by the same author. For 59% of them, the first recommendation is by that author. A random pick would match 1.4% of the time.

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/similarity-dark.png">
  <img src="images/similarity-light.png" width="100%" alt="Grid of similarity scores between 24 books by J. K. Rowling, J. R. R. Tolkien, John Grisham, Stephen King and Nora Roberts. The strongest scores form blocks along the diagonal, where both books share an author.">
</picture>
</p>

This shows that the scores carry real information, but it is not an accuracy score. That would need a test on hidden ratings.

<details>
<summary>Code for the author check</summary>

```python
import html, pickle
import numpy as np

pt = pickle.load(open("pt.pkl", "rb"))
scores = pickle.load(open("similarity_scores.pkl", "rb"))
books = pickle.load(open("books.pkl", "rb"))

def clean(name):  # "J.K. Rowling" and "J. K. ROWLING" become the same author
    return "".join(c for c in html.unescape(str(name)).lower() if c.isalpha())

authors = books.drop_duplicates("Book-Title").set_index("Book-Title")["Book-Author"]
author = np.array([clean(authors[title]) for title in pt.index])

np.fill_diagonal(scores, -1)  # a book must not match itself
top_pick = scores.argmax(axis=1)
others = (author[:, None] == author).sum(axis=1) - 1  # other books by the same author
known = others > 0

print(known.sum())                                      # 531
print((author[top_pick] == author)[known].mean())       # 0.589
print((others[known] / (len(author) - 1)).mean())       # 0.0137
```

</details>

## The data

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/ratings-dark.png">
  <img src="images/ratings-light.png" width="100%" alt="Two charts. Left: 716,109 ratings, 62% of the total, have no score and are stored as 0. The most common real score is 8, with 103,736 ratings. Right: the ten most-rated books, led by Wild Animus with 2,502 ratings and The Lovely Bones with 1,295.">
</picture>
</p>

- **Most ratings have no score.** A 0 means the reader logged the book but did not score it. That pulls the overall average down to 2.87, while real scores average 7.60.
- **A few readers gave almost half the ratings.** The 811 active readers are fewer than 1 in 100 of all readers, yet they gave 46% of the ratings. That overlap is what lets the model compare books.
- **Popular does not mean loved.** *Wild Animus* has the most ratings, but readers who scored it gave it only 4.4 out of 10 on average.

## Inside the notebook

**1. Load the books, users and ratings**

<p><img src="images/notebook-1-data.png" width="100%" alt="Notebook screenshot showing the first rows of the books, users and ratings tables."></p>

**2. Build the book-by-reader table**

<p><img src="images/notebook-2-matrix.png" width="100%" alt="Notebook screenshot showing the table with one row per book and one column per reader, 706 rows by 810 columns."></p>

**3. Ask for recommendations**

<p><img src="images/notebook-3-recommend.png" width="100%" alt="Notebook screenshot showing the recommend function and its output for 1984, with four titles, their authors and cover links."></p>

## Run it yourself

The data is included, so there is nothing else to download.

```bash
git clone https://github.com/mehedihasan555552/Book_Recommendations_System_Machine_Learning.git
cd Book_Recommendations_System_Machine_Learning
pip install numpy pandas scikit-learn jupyterlab
jupyter lab "Book Recommendation System.ipynb"
```

In Jupyter, choose **Run → Run All Cells**. It finishes in under a minute. To try another book, change the title in `recommend('1984')`.

You can also skip the notebook and use the saved model:

```python
import pickle

pt = pickle.load(open("pt.pkl", "rb"))                     # 706 books x 810 readers
scores = pickle.load(open("similarity_scores.pkl", "rb"))  # 706 x 706

def recommend(title, n=4):
    row = scores[pt.index.get_loc(title)]
    best = row.argsort()[::-1][1:n + 1]
    return [(pt.index[i], round(float(row[i]), 2)) for i in best]

recommend("1984")
# [('Animal Farm', 0.27), ("The Handmaid's Tale", 0.26), ('Brave New World', 0.24), ...]
```

Titles must be spelled as they are in the dataset. `list(pt.index)` shows all 706.

Tested on Python 3.12 with pandas 2.3, and on Python 3.13 with pandas 3.1.

## Project files

| File | What it holds |
|---|---|
| `Book Recommendation System.ipynb` | The full pipeline, from raw files to recommendations |
| `Books.csv`, `Users.csv`, `Ratings.csv` | The Book-Crossing dataset |
| `pt.pkl` | The 706 × 810 table of ratings |
| `similarity_scores.pkl` | The 706 × 706 table of similarity scores |
| `books.pkl` | Book details, used to look up authors and covers |
| `popular.pkl` | The notebook's top-50 list: books with at least 250 ratings, ranked by average rating. This saved copy only opens in pandas 1.x, and running the notebook makes a fresh one. |
| `images/` | The pictures on this page |

## Limits and next steps

- **Only 706 books are covered.** Other titles have too few ratings to compare.
- **Editions count as different books.** Two versions of *Harry Potter and the Sorcerer's Stone* both appear in the results above. Merging them would free up a slot.
- **"No score" and "never rated" look the same.** Both are stored as 0. Treating them differently should give the model more to learn from.
- **Accuracy has not been measured yet.** The next step is to hide some ratings and count how often the model recovers them.

## Credits

The [Book-Crossing dataset](https://grouplens.org/datasets/book-crossing/) was collected by Cai-Nicolas Ziegler in August and September 2004. It is also [available on Kaggle](https://www.kaggle.com/datasets/arashnic/book-recommendation-dataset).
