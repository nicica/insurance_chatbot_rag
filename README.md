# Insurance RAG Chatbot

## Setup and Overview

This assignment represents a complete end-to-end chatbot application.
Users can ask questions through a Streamlit-based interface, and the system
retrieves relevant document passages and generates answers strictly based on
the provided documents.

If the requested information is not explicitly stated in the documents,
the system abstains from answering.

---

## How to Run

### 1. Install Ollama

The system uses a locally running Ollama server.

Follow the official installation instructions for your operating system:
https://ollama.com/download

After installation, pull the required model:
```bash
ollama pull llama3.1
```
Make sure the Ollama server is running:
```bash
ollama serve
```
---

### 2. Install Python Requirements
```bash
pip install -r requirements.txt
```
---

### 3. Run the Application
```bash
streamlit run app.py
```
The chatbot UI will open in your browser.

---

## Demonstration of Correct Answers

Below are example queries demonstrating correct system behavior on
document-specific questions.

### Example 1: Customer Service Location

Question:  
Where is the central customer service of the Insurer located?

Answer:  
The central customer service of the Insurer is located in Budapest, Alkotás u. 50 [4].

Source:  
[4] user_terms_conditions_filtered.pdf, Section 1.  A SZEMÉLYES ADATOK ADATKEZELŐJE

---

### Example 2: Call Recording Retention

Question:  
Do you record the Insurer's telephone customer service conversations, and for how long?

Answer:  
Yes, the insurer records telephone customer service conversations, which are retained for 5 years [1].
 
Source:  
[1] mtpl_regulations.pdf, Section 5. Telefonon történő panaszkezelés esetén a biztosító és az

---

### Example 3: Unanswerable In-Domain Question

Question:  
What internal criteria does the insurer use to calculate individual insurance premiums based on customer risk profiles?

Answer:  
Not found in the provided documents.

Reason:  
Although the question is in-domain, the documents do not explicitly describe
the internal criteria used for calculating individual insurance premiums.

---

## Evaluation Proposal

The system can be evaluated using a predefined set of questions with known
ground truth, as well as the document sections (chunks) that contain the
relevant information for each question.

If a larger, non-local model were to be used, an established evaluation
framework such as **RAGAS** could be integrated. This would however also
require a larger and more diverse evaluation dataset.

### Answer Accuracy

Automating answer accuracy evaluation can be challenging in this setting,
as the documents and retrieved contexts are in Hungarian while the questions and the final
answers are generated in English.

As a first step, accuracy can be approximated using:
- **Citation coverage**, ensuring that factual answers are supported by at
  least one retrieved document passage.
- **Abstention correctness**, verifying that the system correctly returns
  *"Not found in the provided documents"* for unanswerable in-domain queries
  and *"Out of scope for the provided documents"* for out-of-domain queries.
- **Verification**, an external jugde model could be used to verify if the claims in the generated answer are correct.

However, in case of larger test set and model, the **RAGAS** framework is better suited, as answer accuracy
could be directly evaluated using the *RAGAS Faithfulness* metric, and that would be my choice.

### Answer Relevance

This can be evaluated using an LLM-as-a-judge approach or, if possible,
by leveraging the *RAGAS Answer Relevancy* metric, which assesses how directly
and completely the answer responds to the user query.

### Latency

Latency should be measured independently as wall-clock time.

Given the current pipeline, the LLM is invoked twice:
1. once for translating the user question,
2. once for generating the final answer.

Measuring these two components separately, in addition to reporting their
combined end-to-end response time, would provide more detailed insights into
system performance.
---

## Architecture

Project structure:

insurance_chatbot_rag/
- src/
  - agent/            Orchestrates retrieval, guardrails, and LLM calls
  - document_loader/  Generates chunks from raw documents
  - embedder/         Embedding generation using SBERT
  - retriever/        Document retrieval logic
  - utils/            LLM invocation and helper functions
- data/
  - documents_raw/    Original PDF documents
  - processed/        Generated chunks and metadata
- app.py              Streamlit UI
- test_queries.json   Evaluation queries
- requirements.txt
- README.md

Design choices:

- Embeddings are generated using SBERT and stored in a FAISS searchable index.
  This choice was made due to limited resources and the availability of a free,
  efficient embedding model.

- A hybrid retrieval mechanism with reranking is used, as it provided the most
  consistent retrieval results during testing.

Request flow:

User -> UI -> Agent
     -> (Translate English to Hungarian)
     -> Retriever
     -> Evidence + Question
     -> LLM (Ollama)
     -> Answer (translated back to English)
     -> UI

Because the documents are written in Hungarian and the UI is English-only,
the LLM is invoked twice:
1. English to Hungarian for question translation
2. Hungarian to English for answer generation

This increases response latency but improves retrieval accuracy.

---

## Guardrails

Multiple guardrail layers are implemented to reduce hallucinations and ensure
reliable behavior.

Default responses:
- Out of scope for the provided documents.
- Not found in the provided documents.

Out-of-domain handling:
If a question contains none of the predefined domain-specific keywords
(DOMAIN_KW in agent.py), it is treated as out-of-domain.

Example:
What is the best restaurant in Budapest?
Answer: Out of scope for the provided documents.

Not-found handling:
The system returns "Not found in the provided documents" if:
- No relevant document passages are retrieved
- The LLM attempts to infer information not explicitly stated
- Required citations are missing
- The answer contains speculative language such as "can be assumed" or "likely"

These checks are implemented to guard against hallucinations.

---

## Limitations

- The system relies on a local lightweight LLM, which can be slower and less
  robust than larger hosted models.
- Keyword-based domain detection may occasionally misclassify valid in-domain
  questions.
- Chunking is heuristic-based; long sections may result in large chunks, while
  formatting artifacts can sometimes create unintended splits.
- Due to limited resources, the retriever is optimized for precision over recall.
- Moreover, if the explicit answer can be found only in a large chunk (~4000 characters), the system could regard that the answer cant be found in the provided documents due to hallucination guardrails


---

