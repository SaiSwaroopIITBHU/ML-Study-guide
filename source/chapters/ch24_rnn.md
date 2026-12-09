---
title: Recurrent Networks, LSTMs and Sequence Models
short: RNNs and LSTMs
subtitle: Networks with memory
quip: "A normal network reads every word as if it had amnesia. A recurrent network remembers what it just read. An LSTM remembers what's worth remembering. I remember nothing; please re-read the chapter title."
learn: Explain recurrent neurons, hidden states and unrolling through time | Choose sequence-to-sequence, sequence-to-vector, vector-to-sequence and encoder–decoder setups | Forecast time series with baselines, RNNs and multi-step outputs | Explain backpropagation through time and why plain RNNs forget | Describe the LSTM and GRU cells gate by gate | Build bidirectional and stacked RNNs, 1-D CNN/WaveNet models, character-level generators and encoder–decoder translators with teacher forcing and beam search
mood: happy
---

## Why sequences need memory

So far every input has been a fixed-size vector processed in one shot. Much data is **sequential**: sentences, speech, stock prices, sensor readings, DNA, user click streams. In a sequence the order matters, lengths vary, and the meaning of each element depends on what came before ("bank" in "river bank" vs "bank loan"). A feedforward network given one word at a time has no memory; given the whole sentence at once it needs a fixed length and learns nothing that transfers between positions.

**Recurrent neural networks (RNNs)** solve this by processing a sequence one step at a time while carrying a **hidden state**, a vector that summarises everything seen so far.

## Recurrent neurons and layers

A recurrent layer at time step $t$ receives the current input $\mathbf{x}_{(t)}$ and its own previous output (hidden state) $\mathbf{h}_{(t-1)}$:

$$\mathbf{h}_{(t)} = \varphi\left(\mathbf{W}_x^\top\mathbf{x}_{(t)} + \mathbf{W}_h^\top\mathbf{h}_{(t-1)} + \mathbf{b}\right).$$

The same weights $\mathbf{W}_x$, $\mathbf{W}_h$, $\mathbf{b}$ are used at **every** time step (weight sharing through time, just as CNNs share weights through space). The activation is usually tanh. Drawing the network once per time step is called **unrolling the network through time**.

@fig f24_unroll | A recurrent layer (left) and the same layer unrolled through time (right). The hidden state h carries information forward.

Because $\mathbf{h}_{(t)}$ depends on $\mathbf{h}_{(t-1)}$, which depends on $\mathbf{h}_{(t-2)}$, and so on, the output at time $t$ is a function of all inputs so far. A part of a network that preserves state across time steps is called a **memory cell**. A plain recurrent layer is a very basic cell that can learn short patterns, typically around 10 steps.

### Input and output configurations

@fig f24_io_types | Four ways to wire a recurrent network.

- **Sequence-to-sequence:** output at every step (predict tomorrow's value at each day; tag each word with its part of speech).
- **Sequence-to-vector:** read the whole sequence, output only at the end (sentiment of a review; class of a time series).
- **Vector-to-sequence:** feed one input (an image's feature vector) and generate a sequence (a caption).
- **Encoder–decoder:** a sequence-to-vector **encoder** compresses the input sentence, then a vector-to-sequence **decoder** generates the output sentence (machine translation). This handles inputs and outputs of different lengths and is the ancestor of the transformer (Chapter 25).

## Training: backpropagation through time

To train an RNN, unroll it through time and apply ordinary backpropagation to the unrolled graph: **backpropagation through time (BPTT)**. The loss may depend on all outputs or only the last ones; gradients flow back through every time step that contributed. Since the same weights appear at every step, their gradients are summed over time. For long sequences, **truncated BPTT** only backpropagates through a limited window.

@fig f24_bptt | BPTT: forward through time, then gradients flow backwards through the unrolled network.

### Why plain RNNs forget

Each step backwards multiplies the gradient by the recurrent weights and the activation's derivative. Over $k$ steps that's roughly a $k$-th power: if the factor is below 1 the gradient **vanishes**, above 1 it **explodes**. In practice plain RNNs can't learn dependencies more than a few dozen steps long: by the end of a long sentence, the beginning is forgotten. Remedies for instability include gradient clipping, smaller learning rates, saturating activations (tanh rather than ReLU, which can blow up through time), and **layer normalisation** across features. The real fix for long-term memory is a better cell.

@fig f24_vanishing_time | Repeated multiplication shrinks or explodes gradients over time; the LSTM's cell state keeps a nearly constant path.

## Forecasting time series

Time series are the friendliest place to start with RNNs. Géron's running example forecasts daily ridership of a public transport system with clear **weekly seasonality**.

**Always build baselines first.** The **naive forecast** (copy the last value) or **seasonal naive** forecast (copy the value from one season ago, e.g. last week) is often hard to beat. Classical statistical models such as **ARIMA/SARIMA** are strong too. Measure everything with the same metric (MAE is common) on a validation period *after* the training period.

@fig f24_forecast | A seasonal naive baseline and a learned forecast for the next 20 days.

```python
# windows of 56 days -> predict the next day
def to_windows(series, length):
    ds = keras.utils.timeseries_dataset_from_array(
        series[:-1], targets=series[length:], sequence_length=length, batch_size=32, shuffle=True)
    return ds

model = keras.Sequential([
    layers.Input(shape=[None, 1]),            # any length, 1 feature per step
    layers.SimpleRNN(32, return_sequences=True),
    layers.SimpleRNN(32),                     # deep RNN; last layer returns only the final state
    layers.Dense(1)])                         # linear output for regression
```

Notes:

- `return_sequences=True` makes a recurrent layer output a vector at every step (needed when stacking recurrent layers).
- Scale the series (e.g. divide by a typical value); RNNs with tanh dislike large inputs.
- Add other time series as extra input features (**multivariate** forecasting): weather, holidays, other routes.
- **Multi-step forecasting:** either predict one step and feed the prediction back in repeatedly (errors accumulate), or train the model to output all $k$ future steps at once (`Dense(k)`), or use a sequence-to-sequence model that forecasts the next $k$ steps at *every* time step, giving many more training signals.

## LSTM cells

The **Long Short-Term Memory** cell (Hochreiter and Schmidhuber, 1997; refined by Gers and others) is the cell that made RNNs work. Its state is split into two vectors: a short-term state $\mathbf{h}_{(t)}$ and a long-term **cell state** $\mathbf{c}_{(t)}$. The cell state runs along the top like a conveyor belt with only minor, gated interactions, so information (and gradient) can flow across many steps almost unchanged.

@fig f24_lstm | Inside an LSTM cell. Three sigmoid gates decide what to forget, what to write and what to output.

Four small layers, all fed with $\mathbf{x}_{(t)}$ and $\mathbf{h}_{(t-1)}$, control the flow:

$$\begin{aligned}
\mathbf{f}_{(t)} &= \sigma(\mathbf{W}_{xf}^\top\mathbf{x}_{(t)} + \mathbf{W}_{hf}^\top\mathbf{h}_{(t-1)} + \mathbf{b}_f) && \text{forget gate}\\
\mathbf{i}_{(t)} &= \sigma(\mathbf{W}_{xi}^\top\mathbf{x}_{(t)} + \mathbf{W}_{hi}^\top\mathbf{h}_{(t-1)} + \mathbf{b}_i) && \text{input gate}\\
\mathbf{g}_{(t)} &= \tanh(\mathbf{W}_{xg}^\top\mathbf{x}_{(t)} + \mathbf{W}_{hg}^\top\mathbf{h}_{(t-1)} + \mathbf{b}_g) && \text{candidate memory}\\
\mathbf{o}_{(t)} &= \sigma(\mathbf{W}_{xo}^\top\mathbf{x}_{(t)} + \mathbf{W}_{ho}^\top\mathbf{h}_{(t-1)} + \mathbf{b}_o) && \text{output gate}\\
\mathbf{c}_{(t)} &= \mathbf{f}_{(t)}\odot\mathbf{c}_{(t-1)} + \mathbf{i}_{(t)}\odot\mathbf{g}_{(t)} && \text{update long-term memory}\\
\mathbf{h}_{(t)} &= \mathbf{o}_{(t)}\odot\tanh(\mathbf{c}_{(t)}) && \text{short-term state / output}
\end{aligned}$$

In words:

- The **forget gate** (values between 0 and 1) decides which parts of the old memory to erase.
- The **input gate** decides which parts of the new candidate $\mathbf{g}$ to write.
- The **output gate** decides which parts of the memory to reveal as the output $\mathbf{h}$.

Because the cell state is updated by *addition* (scaled by the forget gate) rather than repeated matrix multiplication, gradients can flow back many steps when the forget gate stays near 1. (Initialising the forget gate's bias to 1 encourages this at the start of training.) LSTMs can learn dependencies spanning hundreds of steps.

!!! example "An LSTM reading a sentence"
    "The **keys** to the old wooden cabinet in the hallway **are** missing." To choose "are" rather than "is", the model must remember that the subject was plural, across nine words. An LSTM can store "plural subject" in its cell state when it reads "keys" (input gate open), keep it unchanged through "to the old wooden cabinet in the hallway" (forget gate ≈ 1, input gate ≈ 0 for that slot), and release it at the verb (output gate open).

## GRU cells

The **Gated Recurrent Unit** (Cho et al., 2014) simplifies the LSTM and often performs just as well:

- It merges the cell state and hidden state into a single vector $\mathbf{h}$.
- A single **update gate** $\mathbf{z}$ controls both forgetting and writing: $\mathbf{h}_{(t)} = \mathbf{z}\odot\mathbf{h}_{(t-1)} + (1-\mathbf{z})\odot\mathbf{g}_{(t)}$ (one is used exactly where the other isn't).
- A **reset gate** $\mathbf{r}$ controls how much of the previous state feeds the candidate $\mathbf{g}$.
- There is no output gate.

@fig f24_gru | The GRU cell: two gates, one state vector.

Fewer parameters, slightly faster; try both.

```python
layers.LSTM(64, return_sequences=True)
layers.GRU(64)
torch.nn.LSTM(input_size=1, hidden_size=64, num_layers=2, batch_first=True, dropout=0.2)
```

## Variations on the theme

### Deep and bidirectional RNNs

Stack recurrent layers for more capacity (**deep RNNs**). In a **bidirectional RNN**, one layer reads the sequence left to right and another right to left, and their outputs are concatenated at each step, so every position sees both past and future context. That's ideal for tagging and classification tasks where the whole sequence is available (but not for forecasting or generating text, where the future is unknown).

@fig f24_bidir_stack | Left: a bidirectional layer. Right: three stacked recurrent layers.

```python
layers.Bidirectional(layers.GRU(64, return_sequences=True))
```

### 1-D convolutions and WaveNet

Even LSTMs struggle with sequences of thousands of steps. A **1-D convolutional layer** slides kernels along the time axis, detecting local patterns, and can downsample long sequences cheaply before an RNN. **WaveNet** (DeepMind, 2016) stacks **causal** 1-D convolutions (each output only sees the past) with **dilation rates** doubling every layer (1, 2, 4, 8, …): the receptive field grows exponentially, so a few layers cover thousands of time steps. WaveNet generated strikingly realistic raw audio.

@fig f24_wavenet | Dilated causal convolutions. Each layer skips more inputs, so the top neuron sees 8 time steps with only 3 layers.

## RNNs for natural language

### Turning text into numbers

Text must become numbers. Split it into **tokens** (characters, words or subwords; Chapter 26), map each token to an integer ID, then map each ID to a learned dense vector with an **embedding layer**. Embeddings start random and are trained along with the model, so tokens used in similar contexts end up with similar vectors.

### Generating text with a character-level RNN

Andrej Karpathy's famous "unreasonable effectiveness of RNNs" experiment trained a character-level RNN to predict the next character of Shakespeare's plays. To generate text, feed a seed string, sample the next character from the predicted distribution, append it, and repeat. The **temperature** $T$ controls randomness: divide the logits by $T$ before the softmax. Low $T$ gives safe, repetitive text; high $T$ gives creative, error-prone text. This is exactly how today's LLMs sample (Chapter 28), just with a far better model.

@fig f24_temperature | The same next-token distribution at three temperatures.

```python
def next_char(text, temperature=1.0):
    logits = model.predict(encode(text))[0, -1:]          # logits for the next character
    rescaled = tf.math.log(tf.nn.softmax(logits)) / temperature
    return decode(tf.random.categorical(rescaled, num_samples=1))
```

A **stateful RNN** keeps its hidden state between batches (each batch continues where the previous one left off), letting it learn longer patterns than one training window.

### Sentiment analysis

For sequence-to-vector tasks such as classifying IMDb movie reviews as positive or negative: embedding layer → one or two (bidirectional) GRU/LSTM layers → final state → dense sigmoid. Use **masking** so padding tokens (added to make sequences in a batch the same length) are ignored. In practice, starting from **pretrained** word embeddings or, better, a pretrained language model (Chapters 26–31) works far better than training from scratch on 25,000 reviews.

### Encoder–decoder translation

For translation, an **encoder** RNN reads the source sentence ("I drink milk") and its final state summarises it; a **decoder** RNN, initialised with that state, generates the target sentence word by word ("Je bois du lait").

@fig f24_seq2seq | An encoder–decoder translator. At training time the decoder is fed the true previous target word (teacher forcing).

Key details:

- **Teacher forcing:** during training, the decoder's input at each step is the *correct* previous word, shifted right with a start-of-sequence token, which makes training stable and parallel. At inference, the decoder must feed back its *own* previous prediction.
- **End-of-sequence token** `<eos>` tells the decoder when to stop.
- **Beam search:** greedily taking the most probable word at each step can lead to a poor sentence overall. Beam search keeps the $k$ most probable partial translations at each step, extends each, and keeps the best $k$ again (scores are products of probabilities, usually with a length normalisation).

@fig f24_beam | Beam search with k = 2 keeps two hypotheses alive at each step.

### The bottleneck that led to attention

The basic encoder–decoder squeezes an entire sentence of any length into one fixed-size vector. Short sentences are fine; long ones lose information, and translation quality drops sharply with length. In 2014, Bahdanau, Cho and Bengio let the decoder **look back at all the encoder's hidden states** at every step and focus on the relevant ones. That mechanism, **attention**, is the subject of the next chapter, and it soon made recurrence itself unnecessary.

!!! intuition "Where RNNs stand today"
    Transformers have replaced RNNs for most language tasks because they train in parallel and handle long-range dependencies better. RNNs and their modern cousins remain useful for streaming data, small on-device models, and some time-series problems; and **state-space models** (S4, Mamba) revive the recurrent idea with efficient parallel training, competing with transformers on very long sequences.

!!! fun "RNNs at the dinner table"
    A plain RNN listens to a long story and, at the punchline, asks: "Wait, who's Priya?" An LSTM remembers Priya but forgot the dog. A bidirectional LSTM already knows how the story ends and is annoyingly smug about it. A transformer read the whole story at once, in parallel, and is now asking for dessert.

!!! summary
    - RNNs process sequences step by step with a **hidden state**; weights are shared through time; unroll to train with **BPTT**.
    - Configurations: seq-to-seq, seq-to-vector, vector-to-seq, **encoder–decoder**.
    - For **time series**, start with naive/seasonal baselines; use windows, scaling, multivariate inputs and multi-step outputs.
    - Plain RNNs suffer **vanishing/exploding gradients** over time; use clipping, layer norm, and gated cells.
    - **LSTM:** forget, input and output gates plus an additive cell state; **GRU:** update and reset gates, one state.
    - **Bidirectional** and **stacked** RNNs; **1-D convolutions** and **WaveNet** for long sequences.
    - Text: tokens → **embeddings** → RNN; generation with **temperature sampling**; translation with **teacher forcing** and **beam search**. The fixed-vector bottleneck motivated **attention**.

!!! check
    1. What does `return_sequences=True` do? <span class="ans">Answer: makes a recurrent layer output its hidden state at every time step instead of only the last.</span>
    2. Which LSTM gate decides what to erase from memory? <span class="ans">Answer: the forget gate.</span>
    3. Why can't you use a bidirectional RNN to forecast tomorrow's sales? <span class="ans">Answer: its backward direction needs future inputs, which aren't available at prediction time.</span>
    4. What is teacher forcing? <span class="ans">Answer: feeding the decoder the true previous target token during training instead of its own prediction.</span>
    5. What does a low sampling temperature do? <span class="ans">Answer: sharpens the distribution: more predictable, less diverse text.</span>

!!! interview
    - *"Why do LSTMs handle long-term dependencies better than RNNs?"* Additive cell-state updates with gates create a near-constant gradient path.
    - *"LSTM vs GRU?"* Three gates + cell state vs two gates + one state; GRU is lighter; performance usually similar.
    - *"What problem did attention solve in seq2seq models?"* The fixed-length context-vector bottleneck for long inputs.

!!! source
    Based on Géron's published 2nd edition, Chapter 15 (recurrent neurons and layers, memory cells, input/output sequences, training RNNs, forecasting time series, handling long sequences, LSTM and GRU cells, 1-D convolutions, WaveNet) and Chapter 16 (char-RNN, stateful RNNs, sentiment analysis, masking, encoder–decoder networks, bidirectional RNNs, beam search); CampusX *100 Days of Deep Learning* (RNN intuition, forward propagation, types of RNNs, backpropagation in RNNs, problems with RNNs, LSTM architecture with gates, GRU, deep and bidirectional RNNs, encoder–decoder, next-word prediction); and Alammar & Grootendorst Chapter 1 (the history from RNNs to attention).
