# 🍳 Asistente Experto en Cocina Española Tradicional

Proyecto del módulo de IA Generativa del Máster en Data Science & Desarrollo de IA.

Asistente conversacional que combina **RAG (Retrieval Augmented Generation)** con **memoria de conversación** para responder preguntas sobre recetas tradicionales españolas usando una base de conocimiento vectorial.

---

## 📋 Descripción del dominio

El asistente, llamado **ChefBot**, es un experto en **cocina española tradicional**. Su base de conocimiento contiene 4 documentos PDF (20 páginas en total) con 15 recetas organizadas en cuatro categorías:

- **Arroces tradicionales:** paella valenciana, arroz negro, arroz a banda
- **Tapas y entrantes:** tortilla española, gazpacho andaluz, croquetas de jamón, patatas bravas
- **Guisos tradicionales:** cocido madrileño, fabada asturiana, lentejas, marmitako vasco
- **Postres tradicionales:** crema catalana, torrijas, arroz con leche, tarta de Santiago

Cada receta incluye ingredientes con cantidades exactas, tiempos de cocción precisos, técnicas y trucos transmitidos generacionalmente.

### ¿Por qué este dominio?

- **Demuestra el valor del RAG:** las recetas requieren respuestas precisas (cantidades, tiempos), donde un LLM sin RAG tiende a inventar o dar respuestas genéricas.
- **Fácil de validar:** las preguntas y respuestas son concretas, lo que facilita la evaluación cualitativa.
- **Permite ejemplos variados:** preguntas directas, comparaciones entre recetas, técnicas específicas y casos fuera de dominio.
- **Cobertura geográfica:** incluye recetas de Valencia, Cataluña, Madrid, Andalucía, Asturias, Galicia, País Vasco y zonas de tradición común, ofreciendo una representación amplia de la gastronomía española.

---

## 🛠️ Stack técnico

| Componente | Tecnología |
|---|---|
| **LLM** | Gemini 2.5 Flash Lite (Google) |
| **Embeddings** | Google Generative AI Embeddings (`models/gemini-embedding-001`) |
| **Base vectorial** | ChromaDB (persistente en disco) |
| **Framework de agentes** | LangGraph con `MemorySaver` |
| **Loader de PDFs** | PyPDFLoader (langchain-community) |
| **Chunking** | RecursiveCharacterTextSplitter (chunk_size=1500, overlap=200) |
| **Entorno** | Visual Studio Code |

---

## 📦 Instalación

### Requisitos previos

- Python 3.11
- Conda (Anaconda o Miniconda)
- API Key de Gemini (obtenible en [Google AI Studio](https://aistudio.google.com/apikey))

### Pasos

1. **Clonar el repositorio:**

```bash
git clone <url-del-repo>
cd proyecto-final-iagen
```

2. **Crear el entorno conda:**

```bash
conda create -n proyecto-iagen python=3.11 -y
conda activate proyecto-iagen
```

3. **Instalar las dependencias:**

```bash
pip install -r requirements.txt
```

4. **Configurar la API Key:**

Crear un archivo `.env` en la raíz del proyecto con el siguiente contenido:

```
GEMINI_API_KEY=tu_clave_aqui
```

Cargar la API:

```bash
from dotenv import load_dotenv
import os

load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")
```

5. **Verificar que los PDFs están en `data/`:**

```
data/
├── 01_arroces_tradicionales.pdf
├── 02_tapas_y_entrantes.pdf
├── 03_guisos_tradicionales.pdf
└── 04_postres_tradicionales.pdf
```

---

## 🎯 Justificación del system prompt

El system prompt del agente está diseñado con las siguientes decisiones:

### 1. Rol claro y nombre propio (`ChefBot`)

Asignar un nombre y rol específico ayuda al LLM a mantener una identidad coherente a lo largo de la conversación. 

### 2. Anclaje al contexto recuperado

El prompt obliga al modelo a basarse **siempre** en el contexto recuperado de los documentos. Esto reduce las alucinaciones (respuestas inventadas) y aumenta la fidelidad al conocimiento de la base. La regla cubre no solo ingredientes y cantidades, sino también datos históricos, orígenes y curiosidades.

### 3. Honestidad sobre los límites

Se instruye explícitamente al modelo a admitir cuando no tiene información en lugar de inventar. Esto es crítico en un asistente experto: una receta inventada podría ser peligrosa en cocina (cantidades incorrectas, tiempos erróneos).

### 4. Énfasis en la precisión numérica

Las recetas requieren cantidades exactas. El prompt fuerza al modelo a copiar literalmente las cifras del contexto y a identificar primero a qué receta pertenece cada cantidad antes de mencionarla, para evitar mezclar datos entre recetas.

### 5. Completitud

Cuando se pide una receta, el modelo debe listar TODOS los ingredientes y pasos, sin omitir los que parezcan obvios (sal, pimienta, aceite para freír, etc.).

### 6. Tono cercano y didáctico

Se busca una experiencia de usuario amable, como un cocinero amigo que enseña. Esto mejora la percepción de calidad sin afectar a la precisión.

### 7. Coherencia con la memoria

El prompt menciona explícitamente el uso del historial de la conversación para resolver referencias anafóricas (por ejemplo, "esa misma receta", "esa salsa").

---

## 🧠 Arquitectura del grafo (LangGraph)

El agente está implementado como un grafo de LangGraph con un único nodo conectado a un checkpointer de memoria.

```
        ┌─────────┐
        │  START  │
        └────┬────┘
             │
             ▼
    ┌──────────────────────────┐
    │      nodo_chatbot        │
    │ ──────────────────────── │
    │ 1. Recibe la pregunta    │
    │ 2. RAG (Chroma, k=5)     │
    │ 3. Construye prompt      │
    │    (system + ctx +       │
    │     historial)           │
    │ 4. Llama a Gemini        │
    └────────┬─────────────────┘
             │
             ▼
        ┌─────────┐         ┌────────────────┐
        │   END   │ ◄────── │  MemorySaver   │
        └─────────┘         │  (checkpointer)│
                            └────────────────┘
```

---

## 📂 Estructura del proyecto

```
proyecto-final-iagen/
├── data/                              # PDFs con las recetas
│   ├── 01_arroces_tradicionales.pdf
│   ├── 02_tapas_y_entrantes.pdf
│   ├── 03_guisos_tradicionales.pdf
│   └── 04_postres_tradicionales.pdf
├── chroma_db/                         # Base vectorial (se genera al ejecutar)
├── proyecto_iagen.ipynb         # Notebook principal
├── requirements.txt                   # Dependencias
├── .env                               # API Key (NO se sube a Git)
├── .gitignore
└── README.md
```

---

## 📝 Dependencias

Listadas en `requirements.txt`:

- `langchain-google-genai` — conexión con Gemini (LLM y embeddings)
- `langchain-community` — `PyPDFLoader` para cargar los PDFs
- `langchain-chroma` — conector entre LangChain y ChromaDB
- `langchain-text-splitters` — `RecursiveCharacterTextSplitter` para el chunking
- `langgraph` — framework para construir el grafo del agente y gestionar la memoria
- `chromadb` — base de datos vectorial
- `pypdf` — dependencia interna utilizada por `PyPDFLoader`
- `python-dotenv` — carga de la API key desde el archivo `.env`
- `jupyter` e `ipykernel` — ejecución del notebook `.ipynb`


---

## 👤 Autora

Elizabeth Carmona — Máster en Data Science & Desarrollo de IA