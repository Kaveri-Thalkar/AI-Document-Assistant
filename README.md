# 📄 AI Document Assistant – RAG Based Chatbot

An intelligent AI-powered document assistant that allows users to upload PDF, DOCX, and TXT files and ask questions based on their document content.

This project uses **Retrieval-Augmented Generation (RAG)** to retrieve relevant information from uploaded documents and generate accurate, context-based answers using a locally running Large Language Model (LLM).

## 🚀 Features

- **Multiple File Upload:** Upload PDF, DOCX, and TXT documents.
- **RAG-Based Question Answering:** Ask questions about uploaded documents.
- **Semantic Search:** Retrieve relevant document chunks using FAISS.
- **AI-Powered Responses:** Generate answers using Gemma 2B through Ollama.
- **Document Summarization:** Generate summaries with key points.
- **Source References:** View the documents and relevant chunks used to answer questions.
- **Chat History:** Maintain conversation context during a session.
- **Document Management:** Select, process, and delete uploaded documents.
- **Local Execution:** Run the application locally without depending on a hosted LLM API.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Streamlit | Web application interface |
| LangChain | RAG application framework |
| FAISS | Vector database |
| HuggingFace | Text embeddings |
| Sentence Transformers | Embedding model |
| Ollama | Run LLM locally |
| Gemma 2B | Language model |
| PyPDF | PDF document loading |
| Docx2txt | DOCX document loading |

## 🧠 How It Works

The application follows the Retrieval-Augmented Generation (RAG) architecture.

1. **Document Upload:** User uploads PDF, DOCX, or TXT files.
2. **Text Extraction:** LangChain document loaders extract text from uploaded files.
3. **Text Chunking:** Documents are divided into smaller chunks using RecursiveCharacterTextSplitter.
4. **Embedding Generation:** HuggingFace converts text chunks into numerical vectors.
5. **Vector Storage:** FAISS stores the embeddings for efficient similarity search.
6. **Question Retrieval:** When a user asks a question, FAISS retrieves relevant document chunks.
7. **LLM Processing:** Retrieved context and the question are passed to Gemma 2B through Ollama.
8. **Answer Generation:** The AI generates a response based on the retrieved document content.

## 📂 Project Structure

```text
AI-Document-Assistant/
│
├── app.py                  # Main Streamlit application
│
├── data/                   # Uploaded documents
│   ├── sample.pdf
│   ├── notes.docx
│   └── information.txt
│
├── faiss_index/            # FAISS vector database
│
├── myenv/                  # Python virtual environment
│
└── README.md               # Project documentation
```

The `data/` and `faiss_index/` folders are created automatically by the application when required.

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Navigate to the project folder:

```bash
cd AI-Document-Assistant
```

### 2. Create a Virtual Environment

```bash
python -m venv myenv
```

Activate the environment on Windows:

```powershell
myenv\Scripts\activate
```

### 3. Install Required Libraries

```bash
pip install streamlit langchain-community langchain-text-splitters langchain-huggingface langchain-ollama sentence-transformers faiss-cpu pypdf docx2txt
```

### 4. Install Ollama

Download and install Ollama:

https://ollama.com/download

### 5. Download Gemma 2B Model

Open the terminal and execute:

```bash
ollama pull gemma2:2b
```

Make sure Ollama is running before using the chatbot.

### 6. Run the Application

```bash
streamlit run app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

## 💬 How to Use

1. Start the application.
2. Open the sidebar.
3. Upload a PDF, DOCX, or TXT document.
4. Click **Process Uploaded Files**.
5. Wait for document indexing to complete.
6. Select the documents you want to search.
7. Enter a question related to the uploaded documents.
8. Get AI-generated answers with source references.

You can also select **Summarize** mode to generate a document summary.

## ⚙️ Configuration

You can customize the following settings in `app.py`:

| Parameter | Default Value | Description |
|---|---|---|
| EMBED_MODEL | all-MiniLM-L6-v2 | HuggingFace embedding model |
| DEFAULT_LLM | gemma2:2b | Ollama language model |
| CHUNK_SIZE | 800 | Number of characters per chunk |
| CHUNK_OVERLAP | 100 | Overlapping characters |
| DEFAULT_TOP_K | 4 | Number of retrieved chunks |
| HISTORY_TURNS | 4 | Conversation history turns |
| SUMMARY_MAX_CHARS | 6000 | Maximum summary input characters |

## 🔍 Example Questions

After uploading a document, you can ask:

- What is this document about?
- Explain the main concepts.
- What are the important points?
- Summarize this document.
- Explain a specific topic mentioned in the document.
- What are the advantages and disadvantages discussed in the document?

## 🔐 Privacy

This application is designed to run locally using Ollama and a local FAISS index.

Uploaded documents and generated vector indexes are stored in the project directory. The embedding model may need to be downloaded from HuggingFace on its first use.

Do not upload confidential documents to repositories or share your local data and index folders publicly.

## 🎯 Future Enhancements

- Support for Excel and PowerPoint documents.
- Chat with multiple documents.
- Improved conversation memory.
- Advanced document search.
- User authentication.
- Better document preview.
- Support for additional local LLM models.
- Export chat responses as PDF.

## 👩‍💻 Author

**Kaveri Thalkar**

B.Tech Computer Science & Engineering Student

## ⭐ Acknowledgements

- Streamlit
- LangChain
- HuggingFace
- FAISS
- Ollama
- Google Gemma

---

**If you find this project useful, consider giving it a ⭐ on GitHub!**
