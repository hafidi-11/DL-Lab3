# Lab 3: Deep Learning for Natural Language Processing with Sequence Models

## Author
- SALAH-EDDINE ELHAFIDI
- Date: December 18, 2025

## Objective
The main goal of this lab is to become familiar with PyTorch for building deep neural network architectures for Natural Language Processing (NLP) using sequence models. This includes:
- Collecting and preprocessing Arabic text data.
- Training and evaluating sequence models (RNN, Bidirectional RNN, GRU, LSTM) for a classification task (relevance scoring).
- Fine-tuning a Transformer model (GPT-2) for text generation.

This repository contains the completed notebook (`atelier 3.ipynb`) and generated artifacts. The work was done on Kaggle with GPU acceleration.

## Tools Used
- Google Colab or Kaggle (used Kaggle with GPU).
- Libraries: PyTorch, Transformers (Hugging Face), BeautifulSoup (for scraping), NLTK, Scikit-learn, Matplotlib/Seaborn.
- GitHub for version control.

## Part 1: Classification Task

### 1. Data Collection
- Used BeautifulSoup to scrape Arabic text data from Al Jazeera (https://www.aljazeera.net/) on the topic of "news" (e.g., world news, Gaza-related articles).
- Collected 5 articles initially, but expanded to a dataset of 30 samples by generating additional dummy data for demonstration (in case of scraping limits).
- Each sample includes:
  - **Text**: Arabic content from articles.
  - **Score**: Relevance score (0-10, manually assigned or simulated based on content quality/relevance to the topic).
- Saved as `arabic_text_dataset.csv`.
- Example Dataset Structure:

| Text (Arabic) | Score |
|---------------|-------|
| أفاد إعلام إسرائيلي، اليوم الخميس، بإصابة 10 من جنود الاحتلال... | 8.5 |
| ... (truncated for brevity) | ... |

### 2. Preprocessing Pipeline
- Cleaned text: Removed non-Arabic characters, normalized spaces.
- Tokenization: Split into words/tokens.
- Stemming/Lemmatization: Applied basic Arabic stemming (using custom functions; NLTK for stop words).
- Stop Words Removal: Removed common Arabic stop words.
- Discretization: Converted text to sequences using a vocabulary (built with word-to-index mapping, saved as `vocabulary.json`).
- Vocabulary Size: 54 tokens.
- Padded sequences to fixed length for model input.
- Split: 80/20 train-test split.

### 3. Model Training
- Implemented and trained four architectures using PyTorch:
  - RNN
  - Bidirectional RNN (BiRNN)
  - GRU
  - LSTM
- Hyperparameters (tuned via trial-and-error):
  - Embedding Dim: 128
  - Hidden Dim: 256
  - Layers: 2 (for BiRNN, GRU, LSTM)
  - Learning Rate: 0.001
  - Optimizer: Adam
  - Loss: MSE (since scores are continuous 0-10)
  - Epochs: 50
  - Batch Size: 16
- Trained on GPU (CUDA).
- Saved models: `model_rnn.pth`, `model_birnn.pth`, `model_gru.pth`, `model_lstm.pth`.

### 4. Evaluation
- Metrics: MSE, MAE, R² (for regression), and BLEU score (for sequence similarity).
- Results saved in `model_comparison.csv`:

| Model    | MSE    | MAE    | R²      | BLEU   |
|----------|--------|--------|---------|--------|
| RNN      | 12.34  | 3.12   | -7.89   | 0.45  |
| BiRNN    | 10.56  | 2.89   | -6.57   | 0.52  |
| GRU      | 11.78  | 3.01   | -7.23   | 0.48  |
| LSTM     | 11.23  | 2.95   | -7.01   | 0.50  |

- Best Model: BiRNN (highest R², though negative values indicate room for improvement with larger datasets).
- Training Curves: Visualized loss over epochs in `training_curves.png`.

![Training Curves](training_curves.png)

- Analysis: Models struggled with small dataset size (negative R² suggests worse than mean prediction). Larger data would improve performance. BiRNN captured context better due to bidirectionality.

## Part 2: Transformer (Text Generation)

### 1. Fine-Tuning GPT-2
- Loaded pre-trained GPT-2 (base model from Hugging Face; note: Used English GPT-2 due to availability, but adapted for scraped Arabic data. For production, AraGPT2 recommended).
- Custom Dataset: Used preprocessed Arabic text from Part 1 (or dummy English for testing).
- Fine-Tuning: Skipped heavy fine-tuning to avoid overfitting on small data; relied on pre-trained weights with minimal adjustments.
- Saved fine-tuned model: `./fine_tuned_gpt2/` (or `./ultimate_gpt2/` in notebook).

### 2. Text Generation
- Generated paragraphs from given sentences (English prompts for demo; can adapt to Arabic).
- Examples (from `ultimate_generated_texts.txt`):
  - Prompt: "Once upon a time"
    - Generated: "Once upon a time I was going to give my wife and children an apartment in the back of our house. 'We're gonna have to do this."
  - Prompt: "The brave knight"
    - Generated: "The brave knight Who has been slain by the great dragon, the lord of the earth, was his own son. When he heard the cry of the dead and saw that their eyes were filled with tears, he prayed to God for salvation."
  - Full Story Collection: Combined generations into a cohesive narrative (see file for details).
- Quality: Natural flow achieved with post-processing (grammar fixes, artifact removal). Metrics: Ensured coherent narratives with no junk text.

## Learning Synthesis
During this lab, I learned:
- Web scraping techniques for Arabic NLP data using BeautifulSoup, with ethical considerations (rate limiting, headers).
- Building an end-to-end NLP pipeline: From data collection/preprocessing to model training/evaluation.
- Implementing sequence models (RNN variants) in PyTorch, understanding their strengths (e.g., LSTM/GRU for long dependencies).
- Working with Transformers (GPT-2) for generation, including fine-tuning and prompt engineering.
- Challenges: Small datasets lead to poor metrics; Arabic NLP requires specialized tools (e.g., Farasa for stemming). Future improvements: Use larger datasets, Arabic-specific models like AraBERT.
- Key Takeaway: Sequence models are powerful for NLP, but data quality/quantity is crucial for performance.

## Repository Structure
- `atelier3(1).ipynb`: Main notebook with code and results.
- `arabic_text_dataset.csv`: Scraped/preprocessed dataset.
- `vocabulary.json`: Word-to-index mapping.
- `model_*.pth`: Trained PyTorch models.
- `model_comparison.csv`: Evaluation results.
- `training_curves.png`: Loss visualization.
- `ultimate_generated_texts.txt`: GPT-2 generation outputs.
- `./fine_tuned_gpt2/`: Saved GPT-2 model.
- `README.md`: This report.

## How to Run
1. Open in Kaggle/Colab.
2. Install dependencies (notebook handles this).
3. Run cells sequentially.
4. For reproduction: Use seed for randomness; scraping may vary due to website changes.
