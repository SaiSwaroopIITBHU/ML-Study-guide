---
title: What Is Machine Learning?
short: What Is ML?
subtitle: Teaching computers by example instead of by instruction
quip: "Hi, I'm Gradi! I learn from my mistakes. Unfortunately, I also make a LOT of mistakes. Let's begin."
learn: Explain in one sentence what machine learning is, and when it beats hand-written rules | Tell supervised, unsupervised, semi-supervised, self-supervised and reinforcement learning apart | Compare batch vs online learning and instance-based vs model-based learning | Name the main things that go wrong (bad data, overfitting, underfitting) | Split data correctly into training, validation and test sets
mood: happy
---

## Learning from examples

Imagine you are asked to write a program that decides whether an email is spam. A natural first attempt is to sit down and write rules: *if the subject contains "FREE MONEY", mark it as spam; if the sender is unknown and the email has more than five links, mark it as spam*, and so on. After a week you have two hundred rules. After a month the spammers have learned to write "FR3E M0NEY", and you have four hundred rules that contradict each other. Nobody, including you, understands the program any more.

Machine learning (ML) flips the approach. Instead of writing the rules, you collect thousands of emails that people have already marked as *spam* or *not spam* (often called *ham*), and you give them to a **learning algorithm**. The algorithm looks for whatever patterns separate the two piles (certain words, certain senders, odd formatting) and produces a program, called a **model**, that makes the decision for you. When the spammers change tactics, you collect fresh examples and let the algorithm learn again.

@fig f01_trad_vs_ml | In traditional programming a human writes the rules. In machine learning, the computer infers the rules from examples of inputs and correct answers.

Two classic definitions capture the idea. Arthur Samuel, who built a checkers program in the 1950s that eventually played better than he did, described machine learning as the field that gives computers the ability to learn without being explicitly programmed. Tom Mitchell later gave a more engineering-style definition that is worth memorising:

!!! intuition "Mitchell's definition, decoded"
    A program **learns** from experience **E** with respect to some task **T** and performance measure **P** if its performance on T, as measured by P, improves with experience E.

    For the spam filter: the **task** T is flagging spam; the **experience** E is the collection of labelled emails; the **performance** P could be the percentage of emails classified correctly (called *accuracy*). If you show the filter more labelled emails and its accuracy goes up, it is learning.

Notice what is *not* machine learning: downloading all of Wikipedia onto your laptop gives your computer a lot more data, but it does not get any better at a task. Data alone is not learning; improvement on a task is.

### Some vocabulary you'll use every day

Every ML problem in this book uses the same handful of words, so let's fix them now using a housing example: predicting the price of a flat from its features.

| Term | Meaning | Housing example |
|---|---|---|
| **Instance / sample / example / row** | One item in your data | One flat |
| **Feature / attribute / input / predictor** | A measurable property of an instance | Area, number of bedrooms, distance to metro |
| **Label / target / output** | What you want to predict | Price |
| **Training set** | The examples the algorithm learns from | 20,000 past sales |
| **Model** | The learned function that maps features to a prediction | "price ≈ 0.12 × area + 40" |
| **Parameters / weights** | The numbers inside the model that learning adjusts | 0.12 and 40 |
| **Hyperparameters** | Settings *you* choose before learning starts | How complex the model may be, how fast it learns |
| **Inference / prediction** | Using a trained model on new inputs | Estimating the price of a flat just listed |

We write a single instance's features as a vector $\mathbf{x}$ and its label as $y$. A dataset of $m$ instances is the set $\{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^{m}$, where the superscript $(i)$ means "the $i$-th example", not a power. The model is a function $h$ (for *hypothesis*), and its prediction for $\mathbf{x}$ is written $\hat{y} = h(\mathbf{x})$, read "y-hat".

## Why use machine learning at all?

Machine learning is not magic and it is not always the right tool. If you can write a simple, reliable rule (for instance, "reject a transaction if the account balance is negative"), write the rule. ML shines in four situations:

1. **Problems where hand-written rules become long, fragile lists.** Spam filtering, fraud detection and credit scoring are full of subtle patterns that interact. A model trained on data is usually shorter, easier to maintain and more accurate.
2. **Problems that are too complex for any known algorithm.** Nobody can write down the rules for recognising a face in a photo or understanding a spoken sentence. Yet a deep neural network trained on millions of examples does both remarkably well.
3. **Environments that change.** A model can be retrained on fresh data whenever the world shifts, such as new kinds of spam, new customer behaviour or new slang.
4. **Getting insight from data.** Once a model is trained, you can inspect what it learned (which words predict spam, which features drive house prices). This is sometimes called *data mining*, and it often teaches humans something new.

@fig f01_spam_flow | The ML approach to a spam filter. Notice the loop: when performance is not good enough, you study the errors and try again; when the world changes, you retrain on new data.

Here is a sample of the problems ML now solves routinely. Almost every chapter of this book builds one of these.

| Application | Kind of task | Typical model (chapter) |
|---|---|---|
| Predicting next year's revenue | Regression | Linear regression, gradient boosting (7, 16) |
| Detecting fraudulent card payments | Classification / anomaly detection | Logistic regression, random forests, isolation forest (10, 16, 18) |
| Segmenting customers for marketing | Clustering | K-means, DBSCAN, Gaussian mixtures (18) |
| Recognising tumours in scans | Image classification / segmentation | Convolutional neural networks (23) |
| Translating text or summarising reports | Sequence-to-sequence | Transformers (25, 27) |
| Answering questions from your company's documents | Retrieval + generation | Embeddings, RAG with LLMs (26, 29) |
| Recommending songs or products | Recommendation | Embeddings, matrix factorisation (26) |
| Teaching a robot to walk | Control | Reinforcement learning (32) |

## AI, ML, deep learning and data science: who's who

These words are thrown around interchangeably in the news, but they mean different things.

@fig f01_ai_nested | The nesting of terms. Deep learning is a subset of machine learning, which is a subset of AI. Data science overlaps all of them but also includes statistics, visualisation and plain business analysis.

- **Artificial intelligence (AI)** is the broad goal of making machines do things we consider intelligent. It includes ML but also older approaches such as hand-written expert systems and search algorithms (the chess engines of the 1990s were AI without being ML).
- **Machine learning** is the part of AI where behaviour is learned from data instead of programmed.
- **Deep learning** is the part of ML that uses *neural networks with many layers*. It powers modern vision, speech and language systems (Part V).
- **Large language models (LLMs)** and **generative AI** are deep learning models, mostly transformers, trained on enormous text and image collections (Part VI).
- **Data science** is the practice of extracting value from data. A data scientist uses statistics, visualisation, SQL, domain knowledge, and frequently ML.

!!! fun "How to tell them apart at a party"
    If it is written in Python, it's probably machine learning. If it is written in PowerPoint, it's probably AI. If it is written in a job description, it's "AI/ML/DL/GenAI Data Scientist (5+ years of experience with tools released last year)".

## The main types of learning

There are several ways to classify ML systems. None of them is exclusive: a single system can be, say, supervised, online and model-based all at once. The most important split is by **how much and what kind of supervision** the algorithm receives during training.

@fig f01_taxonomy | A map of the main families of machine learning, sorted by the kind of feedback the learner gets.

### Supervised learning

In **supervised learning**, every training example comes with the desired answer, its label. The algorithm's job is to learn a mapping from inputs to labels that also works on new inputs it has never seen. Supervised learning is by far the most common type in industry, and it comes in two flavours depending on what the label looks like.

- **Regression:** the label is a **continuous number**. Predicting a house price, tomorrow's temperature, a patient's length of stay or a machine's remaining useful life are regression tasks.
- **Classification:** the label is a **category** from a fixed set. Spam vs ham, which digit is in an image (0–9), whether a loan will default, which of 1,000 object types a photo shows are classification tasks. With two classes it is *binary* classification; with more it is *multiclass*.

@fig f01_supervised | Left: regression fits a line (or curve) through numeric targets so it can predict a number for a new flat. Right: classification draws a boundary between categories so it can assign a new email to one side.

Some algorithms can do both. Logistic regression is named "regression" but is used for classification because it outputs a *probability* (a number between 0 and 1) that you then threshold. Decision trees, random forests, k-nearest neighbours and neural networks all come in regression and classification versions.

The most important supervised algorithms, all covered in Part III and Part V, are linear and polynomial regression, logistic regression, k-nearest neighbours, support vector machines, decision trees, random forests and gradient boosting, naive Bayes, and neural networks.

### Unsupervised learning

In **unsupervised learning** the data has no labels. The algorithm must discover structure on its own. That sounds vague, so here are the four concrete jobs it usually does:

- **Clustering** groups similar instances together. A shop with a million customers but no idea who they are can cluster them by behaviour and discover "window shoppers", "big spenders" and "loyal regulars", without anyone defining those groups in advance.
- **Dimensionality reduction** compresses data with many features into fewer features while keeping as much of the important information as possible. It speeds up other algorithms, removes noise, and lets you *visualise* high-dimensional data in 2-D or 3-D.
- **Anomaly and novelty detection** learns what "normal" looks like and flags instances that do not fit: fraudulent transactions, failing machines, manufacturing defects.
- **Association rule learning** finds rules of the form "people who buy X also buy Y" in large transaction logs (the famous, possibly mythical example being nappies and beer on Friday evenings).

@fig f01_unsupervised | Clustering. Nobody told the algorithm there were three kinds of customers; it found three dense groups and we named them afterwards.

### Semi-supervised and self-supervised learning

Labelling data is slow and expensive: someone has to look at every photo, read every email or listen to every recording. Often you have a mountain of unlabelled data and a handful of labels. **Semi-supervised learning** uses both. A common recipe is to cluster all the data, then propagate the few known labels to the rest of each cluster, then train an ordinary supervised model on the result. Photo apps do this when you name one face and the app labels that person in hundreds of other photos.

@fig f01_semi | Semi-supervised learning: four labelled points and many unlabelled ones. The unlabelled points reveal the shape of the two groups, so the four labels can be spread to everything else.

**Self-supervised learning** goes one step further and creates labels automatically *from the data itself*. Hide a word in a sentence and ask the model to predict it; hide part of an image and ask the model to fill it in. No human labelling is needed, so you can train on billions of examples. This idea is the engine behind every modern large language model: GPT-style models learn by predicting the next word of internet text, and BERT-style models learn by filling in masked words. You will see it in full detail in Chapters 26–27. A model trained this way is usually then *fine-tuned* on a smaller labelled dataset for a specific task, which is called **transfer learning**.

### Reinforcement learning

**Reinforcement learning (RL)** is a different beast. The learner, called an **agent**, acts in an **environment**. After each action it observes the new situation and receives a **reward** (or a penalty). There are no labels saying what the right action was; the agent has to discover, by trial and error, a **policy** that collects as much reward as possible over time.

@fig f01_rl | The reinforcement-learning loop. The agent acts, the environment responds with a new state and a reward, and the agent adjusts its policy.

RL taught computers to beat world champions at Go, controls robots and data-centre cooling, and is a key ingredient in making chatbots helpful: *reinforcement learning from human feedback* (RLHF) fine-tunes language models towards answers people prefer (Chapter 30). Chapter 32 covers the fundamentals.

## Batch learning vs online learning

A second way to classify systems is whether they can learn **incrementally** from a stream of incoming data.

In **batch learning** (also called *offline* learning), the system is trained on all available data at once, then deployed and left alone. It does not learn any more while it runs. To include new data, you retrain a new version on the full dataset (old plus new) and swap it in. That is simple and works well for many products, but training on everything can take hours or days and lots of compute, and a frozen model slowly goes stale as the world changes. This slow decay is called **model rot** or **data drift**.

In **online learning**, the system is trained incrementally by feeding it data one instance or one small **mini-batch** at a time. Each step is fast and cheap, so the model can adapt in near real time (stock prices, news recommendations) and can learn from datasets too large to fit in memory (this second use is called *out-of-core* learning).

@fig f01_batch_online | Batch learning retrains from scratch on everything; online learning keeps nudging the same model with each new chunk of data.

The key hyperparameter of an online system is the **learning rate**: how strongly each new batch changes the model. A high learning rate adapts quickly but also forgets old patterns quickly and over-reacts to noise; a low learning rate is stable but sluggish.

!!! pitfall "Online learning can learn the wrong thing, fast"
    If a sensor breaks and starts sending garbage, or someone floods your system with fake data, an online model will happily learn from it. Production online systems monitor their input data and their performance, and can roll back to an earlier model when something looks off.

## Instance-based vs model-based learning

A third way to classify systems is by **how they generalise**, that is, how they make predictions on examples they have never seen.

**Instance-based learning** memorises the training examples and, for a new case, finds the most *similar* stored examples and copies their answer. The best-known example is **k-nearest neighbours**: to classify a new point, look at the *k* closest training points and take a majority vote. It needs a notion of similarity (a *distance* measure) but no real "training" step.

**Model-based learning** builds a compact model from the examples, for instance a line or a set of rules, and then uses only the model to predict. The typical workflow looks like this:

1. Study the data and **choose a model family** (for example, "price is a straight-line function of area").
2. **Train** it: find the parameter values that make the model fit the training data best. "Best" is defined by a **cost function** (also called a *loss* function) that measures how bad the model's predictions are, which training tries to minimise. Some people instead define a *utility* or *fitness* function that measures how good the model is, which training tries to maximise.
3. **Predict** on new cases by plugging them into the trained model.

@fig f01_instance_model | Left: an instance-based learner classifies the star by looking at its three nearest stored neighbours. Right: a model-based learner has summarised the data with a line and only needs the line.

!!! example "A tiny model-based learner"
    Suppose you think a country's life satisfaction grows linearly with its GDP per capita. Your model is
    $$\text{satisfaction} = \theta_0 + \theta_1 \times \text{GDP}.$$
    The two numbers $\theta_0$ (intercept) and $\theta_1$ (slope) are the parameters. Training means searching for the values that make the line pass as close as possible to the data points, which, if you use the standard *linear regression* algorithm, gives you something like $\theta_0 = 4.85$ and $\theta_1 = 4.9\times10^{-5}$. To predict the satisfaction of a new country with GDP 22,500, compute $4.85 + 4.9\times10^{-5}\times 22{,}500 \approx 5.96$. That's it: the 30 data points can now be thrown away.

```python
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor

X = np.array([[9054], [12240], [27195], [37675], [50962]])   # GDP per capita
y = np.array([6.0, 5.1, 6.5, 7.3, 7.2])                       # life satisfaction

model = LinearRegression().fit(X, y)          # model-based
print(model.predict([[22587]]))               # -> about 5.9

knn = KNeighborsRegressor(n_neighbors=2).fit(X, y)   # instance-based
print(knn.predict([[22587]]))                 # average of the 2 nearest countries
```

Notice how scikit-learn makes both approaches look identical: create an estimator, call `fit(X, y)`, call `predict(X_new)`. You will use this pattern hundreds of times.

## What can go wrong: the main challenges

Since the job of ML is to *select an algorithm and train it on data*, the two things that can go wrong are **bad data** and **a bad algorithm**. Let's go through both.

### Not enough training data

A toddler learns what an apple is after seeing a handful of apples. Most ML algorithms are far less efficient: simple problems need thousands of examples, and complex problems such as image or speech recognition may need millions (unless you start from a pretrained model, a trick called *transfer learning* that we will use heavily in Part V and VI). A famous 2001 study by Microsoft researchers found that, on a language task, very different algorithms performed almost identically once they had enough data. Peter Norvig and colleagues later called this "the unreasonable effectiveness of data". Data is often worth more than clever algorithms, although small and medium datasets are still extremely common, so you cannot ignore algorithms either.

### Non-representative training data

To generalise well, your training data must represent the cases you will meet in production. If it doesn't, even infinite data will not save you. A small sample suffers from **sampling noise** (bad luck in who got picked); a large sample collected the wrong way suffers from **sampling bias**.

!!! fun "The poll that predicted the wrong president"
    In 1936 the *Literary Digest* mailed ten million poll forms for the US presidential election and got over two million replies. It confidently predicted that Landon would beat Roosevelt. Roosevelt won by a landslide. The mailing list came from telephone directories, magazine subscriptions and club memberships, which skewed towards wealthier voters, and the people who bothered to reply were a further skewed group (*non-response bias*). Two million biased answers lose to a few thousand well-chosen ones.

### Poor-quality data

Real data is full of errors, outliers, missing values and noise from bad sensors or careless entry. Most data scientists spend a large share of their time cleaning data, and it is time well spent. Typical decisions: remove or fix obvious outliers, and decide how to handle missing values (drop the feature, drop the rows, fill them with a median, or train with and without them). Chapter 5 is entirely about this.

### Irrelevant features

*Garbage in, garbage out.* A model can only learn from the features it is given. Coming up with good features is called **feature engineering** (Chapter 6) and involves **feature selection** (keeping the useful ones), **feature extraction** (combining existing features into more useful ones, for example with dimensionality reduction) and **creating new features** from new data.

### Overfitting the training data

Suppose a tourist gets overcharged once by a taxi driver in a new city and concludes that *all* taxi drivers there are crooks. That's overgeneralising from too little evidence, and models do it too. **Overfitting** means the model performs very well on the training data but badly on new data, because it has learned the noise and quirks of the training set rather than the real pattern.

@fig f01_fitting | The same 16 points fitted with a straight line (underfits), a moderately flexible curve (about right), and a very flexible degree-15 polynomial (overfits: it passes through every point but wiggles wildly between them).

Overfitting happens when the model is too complex relative to the amount and noisiness of the data. The cures are:

- **Simplify the model:** fewer parameters, fewer features, or a more constrained model family.
- **Get more training data.**
- **Reduce the noise:** fix data errors and remove outliers.
- **Regularise:** add a constraint during training that keeps the model simple. The amount of regularisation is a hyperparameter. Chapter 9 covers this in depth.

### Underfitting the training data

**Underfitting** is the opposite: the model is too simple to capture the real structure, so it performs badly *even on the training data*. A straight line cannot describe a sine wave, however much data you give it. The cures are a more powerful model (more parameters), better features, or less regularisation.

!!! intuition "Bias and variance in one breath"
    Underfitting = **high bias**: the model makes strong wrong assumptions. Overfitting = **high variance**: the model is so sensitive that small changes in the training data change it a lot. Good models balance the two. Chapter 9 gives this idea its full mathematical treatment.

## Testing and validating

The only way to know how well a model will generalise is to try it on new cases. You can't wait for production users to tell you, so you **hold out** part of your data.

### Train set and test set

Split your data into a **training set** (to learn from) and a **test set** (to evaluate on). The error rate on new cases is called the **generalisation error** (or *out-of-sample error*), and the test-set error is your estimate of it. If training error is low but test error is high, you are overfitting. A typical split uses 80% for training and 20% for testing, but with a very large dataset even 1% may be plenty for testing: 1% of 10 million instances is 100,000 test cases.

### Validation set and hyperparameter tuning

Here's a trap. Say you train 100 models with different hyperparameters, evaluate each on the test set, and pick the best one. It scores 95%. In production it scores 88%. What happened? You *tuned on the test set*: you picked the model that happened to suit that particular test set, so the test set is no longer an unbiased estimate.

The fix is a third split. **Holdout validation** sets aside part of the training data as a **validation set** (also called a *development* or *dev* set). You train candidate models on the reduced training set, choose the best on the validation set, retrain the winner on the full training set, and only then evaluate *once* on the test set.

@fig f01_split | The standard three-way split. The test set is a sealed envelope: open it once, at the end.

If the validation set is small, the choice is noisy. **Cross-validation** solves this by rotating: split the training data into several *folds*, train on all but one fold, validate on the held-out fold, repeat for each fold and average. It costs more computation but gives a far more reliable estimate. Chapter 11 covers cross-validation properly.

### Data mismatch

Sometimes the data you can collect cheaply differs from production data. If you are building an app that identifies flowers from phone photos, you might scrape a million flower images from the web but only have 1,000 real phone photos. The test and validation sets must come from the *real* distribution (phone photos). Andrew Ng suggests also holding out a slice of the web images as a **train-dev set**: if the model does well on train-dev but badly on the validation set, the problem is data mismatch rather than overfitting, and you fix it by making the training data look more like production data.

!!! intuition "The No Free Lunch theorem"
    In 1996 David Wolpert showed that if you make *no* assumptions about the data, no model is better than any other on average across all possible problems. A linear model is great when the world is roughly linear and terrible when it isn't. That is why practitioners try several reasonable models and let validation decide, rather than trusting one "best algorithm".

## The machine learning project lifecycle

Every project in this book, from a house-price regressor to a retrieval-augmented chatbot, follows roughly the same loop. Chapter 3 walks through a complete project end to end.

@fig f01_lifecycle | The ML project lifecycle. Deployment is not the end: data drifts, so you monitor, collect new data and go round again.

1. **Frame the problem.** What is the business objective? How will the model be used? What does the current solution look like? Is it supervised or not, classification or regression, batch or online?
2. **Get the data** and make sure you are allowed to use it.
3. **Explore and visualise** it to gain insight (Chapter 4).
4. **Prepare** it: clean, transform and engineer features (Chapters 5–6).
5. **Train several models** and shortlist the promising ones.
6. **Fine-tune** the best models and combine them.
7. **Present** the solution and **launch** it.
8. **Monitor and maintain** it: watch for drift, retrain, roll back when needed.

## A very short history

@fig f01_timeline | Milestones in machine learning. The field has had several "winters" when funding dried up, followed by springs driven by more data, faster hardware and better ideas.

The first wave (1950s–60s) produced the perceptron, a single artificial neuron that could learn simple rules. Its limits, publicised in 1969, triggered the first winter. Backpropagation, popularised in 1986, made it possible to train networks with hidden layers. The 1990s and 2000s belonged to statistical learning: support vector machines, boosting and random forests, which still dominate tabular data today. In 2012 a deep convolutional network called AlexNet crushed an image-recognition competition, and deep learning took over vision, speech and translation. In 2017 the transformer architecture arrived, followed by BERT and GPT in 2018 and ChatGPT in late 2022, which made large language models a household topic. This book follows the same path, which is also the order in which the ideas build on each other.

!!! summary
    - **Machine learning** builds programs from examples instead of hand-written rules. A program learns if its performance on a task improves with experience.
    - Use ML for problems with long rule lists, problems with no known algorithm, changing environments, and for extracting insight.
    - **Supervised** learning has labels (regression for numbers, classification for categories). **Unsupervised** learning finds structure without labels (clustering, dimensionality reduction, anomaly detection, association rules). **Semi-supervised** mixes a few labels with many unlabelled examples; **self-supervised** creates labels from the data itself (how LLMs are pretrained). **Reinforcement** learning learns a policy from rewards.
    - **Batch** systems train once on all the data; **online** systems learn incrementally from a stream.
    - **Instance-based** systems compare new cases with stored examples; **model-based** systems learn parameters that minimise a cost function.
    - Things go wrong because of too little, unrepresentative, noisy or irrelevant data, or because the model **overfits** (too complex) or **underfits** (too simple).
    - Use a **train / validation / test** split (or cross-validation). Never tune on the test set.

!!! check
    1. A model scores 99% accuracy on its training data and 71% on new data. What is happening, and name three fixes. <span class="ans">Answer: overfitting. Simplify or regularise the model, get more data, reduce noise in the data.</span>
    2. You want to group news articles by topic, but nobody has labelled them. Which type of learning is this? <span class="ans">Answer: unsupervised learning, specifically clustering (Chapter 28 does exactly this with LLM embeddings).</span>
    3. Is predicting tomorrow's maximum temperature a classification or a regression task? What about predicting "hot / mild / cold"? <span class="ans">Answer: regression; classification.</span>
    4. Why can't you pick hyperparameters using the test set? <span class="ans">Answer: you would be fitting the hyperparameters to that specific test set, so the test score would be optimistically biased and no longer estimate real-world performance.</span>
    5. What is the difference between a parameter and a hyperparameter? <span class="ans">Answer: parameters are learned from data during training (weights); hyperparameters are set before training and control the learning process (learning rate, regularisation strength, model size).</span>

!!! interview
    - *"Explain the difference between supervised and unsupervised learning to a non-technical manager."* Tip: use the spam (labelled) vs customer segmentation (unlabelled) examples.
    - *"What is overfitting and how do you detect it?"* Compare training and validation error; a large gap signals overfitting.
    - *"What is self-supervised learning, and why does it matter for LLMs?"* It removes the labelling bottleneck, so models can learn from trillions of words.

!!! source
    This chapter draws on Géron, *Hands-On ML*, Chapter 1 (The Machine Learning Landscape); CampusX *100 Days of ML*, Days 1–6 (what ML is, types of ML, batch vs online, instance vs model based, challenges, the ML development life cycle); Stanford CS229 Lecture 1 (definitions of ML, Samuel and Mitchell); and Alammar & Grootendorst, Chapter 1 (the history leading to LLMs).
