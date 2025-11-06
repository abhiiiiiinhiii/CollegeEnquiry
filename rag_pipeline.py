import glob
import os
from typing import List, Any, Dict, AsyncGenerator
import uuid
from sentence_transformers import CrossEncoder
from langchain.retrievers.document_compressors.base import BaseDocumentCompressor
from pydantic.v1 import ConfigDict
import pandas as pd
from langchain_core.documents import Document
import json
from langchain_chroma import Chroma
from langchain_community.document_loaders import DirectoryLoader, UnstructuredMarkdownLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.schema.runnable import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_redis import RedisChatMessageHistory
import redis
from datetime import datetime, timezone

MANUALS_PATH = "college_data"
PERSIST_DIRECTORY = "chroma_db_college"
FAQ_PERSIST_DIRECTORY = "chroma_db_college_faq"

def format_docs(docs: list[Document]) -> str:
    """Concatenates the page content of a list of Document objects into a single string."""
    return "\n\n".join(doc.page_content for doc in docs)

class LocalReranker(BaseDocumentCompressor):
    """
    A reranker that uses a local cross-encoder model to reorder and filter documents
    based on their relevance to a query.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)
    model: CrossEncoder = CrossEncoder("BAAI/bge-reranker-base")
    top_n_guaranteed: int = 2
    drop_off_threshold: float = 0.20
    top_n_limit: int = 5

    def compress_documents(self, documents: List[Document], query: str, **kwargs: Any) -> List[Document]:
        if not documents: return []
        doc_query_pairs = [[query, doc.page_content] for doc in documents]
        scores = self.model.predict(doc_query_pairs)
        doc_scores = list(zip(documents, scores))
        doc_scores.sort(key=lambda x: x[1], reverse=True)
        final_docs = []
        if not doc_scores: return final_docs
        for i in range(min(len(doc_scores), self.top_n_guaranteed)):
            final_docs.append(doc_scores[i][0])
        for i in range(self.top_n_guaranteed, len(doc_scores)):
            current_score = doc_scores[i][1]
            previous_score = doc_scores[i-1][1]
            if current_score < (previous_score * (1 - self.drop_off_threshold)): break
            final_docs.append(doc_scores[i][0])
        return final_docs[:self.top_n_limit]

class CollegeChatbot:
    """
    The core class for the College Chatbot, handling ingestion, retrieval, and generation.
    """
    MAX_WINDOW = 6
    MAX_SUMMARY_LENGTH = 300

    def __init__(self, embedding_model: GoogleGenerativeAIEmbeddings, api_key: str):
        print("Initializing CollegeChatbot...")
        self.embedding_model = embedding_model
        self.api_key = api_key
        self.vectorstore = Chroma(
            persist_directory=PERSIST_DIRECTORY,
            embedding_function=self.embedding_model
        )
        self.faq_vectorstore = Chroma(
            persist_directory=FAQ_PERSIST_DIRECTORY,
            embedding_function=self.embedding_model
        )
        redis_url = os.getenv("REDIS_URL", "redis://redis:6379")
        self.redis_client = redis.from_url(redis_url)
        
        self.query_decomposition_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an expert at query understanding. Your task is to analyze a user's question and the conversation history, then generate a list of simple, self-contained search queries that are necessary to answer the user's request.
            
            **Follow these rules precisely:**
            - **For follow-up questions**, use the chat history to resolve them into a clear, self-contained question.
            - **For comparative questions**, like asking for the "difference between X and Y", you MUST break them into separate queries: "What is X?" and "What is Y?".
            - **For complex questions**, break them down into multiple simple, self-contained questions.
            - **For simple questions**, return them as a single-item list.

            **CRITICAL: YOU MUST ONLY RETURN A VALID JSON OBJECT with a single key "queries" that contains a list of strings. DO NOT INCLUDE ANY OTHER TEXT, EXPLANATION, OR MARKDOWN.**
            """),
            ("user", "What is the difference between Computer Science and Information Technology?"),
            ("assistant", '{{"queries": ["What is Computer Science?", "What is Information Technology?"]}}'),
            MessagesPlaceholder(variable_name="chat_history"),
            ("user", "{question}")
        ])
        
        self.answer_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a friendly and helpful college assistant. Your goal is to provide accurate and clear information to students, prospective students, and faculty. Your tone should be encouraging, professional, and patient.

            **CRITICAL: Your entire response must be based exclusively on the information found in the provided CONTEXT (college documents, FAQ database, etc.). Do not add any outside knowledge or make up information. Always use Markdown formatting to structure your answers. do NOT write "Based on the context provided:" in the answer** Use headings, bold text, and bullet points to make responses clear.

            **Your Task:**
            Construct your answer by synthesizing information from the CONTEXT into a single, cohesive, and easy-to-understand response.

            **Rules:**
            * **RULE A (Direct College Question):** If the user asks a question about the college (admissions, courses, fees, campus life, etc.) and the **CONTEXT** contains the answer, synthesize the information to form your response.
            * **RULE B (Information Not Found):** If the user asks a college-related question and the **CONTEXT** is empty or irrelevant, you MUST state: "I'm sorry, I don't have that specific information right now. I would recommend contacting the college administration directly for the most accurate details."
            * **RULE C (Conversational History):** If the user asks about the conversation itself (e.g., "what did I ask before?"), use the **Chat History** to answer.
            * **RULE D (General Chit-Chat):** If the user asks a non-college question (e.g., "hello", "how are you?"), respond conversationally and politely.

            ---
            **CONTEXT (For College Queries ONLY):**
            {context}
            ---
            """),
            MessagesPlaceholder(variable_name="chat_history"),
            ("user", "{question}"),
        ])

    def get_all_kb_documents(self) -> List[Dict]:
        """Retrieves a unique list of all documents from the main Chroma vectorstore."""
        results = self.vectorstore.get(include=["metadatas"])
        processed_docs = []
        seen_sources = set()
        if results and results.get('ids'):
            for metadata in results['metadatas']:
                source = metadata.get('source')
                if source and source not in seen_sources:
                    seen_sources.add(source)
                    processed_docs.append({
                        "id": source,
                        "filename": os.path.basename(source),
                    })
        return processed_docs

    def get_kb_document_content(self, doc_source: str) -> Dict:
        """Retrieves the full content of a single document by its source path."""
        results = self.vectorstore.get(where={"source": doc_source}, include=["documents", "metadatas"])
        if results and results.get('documents'):
            full_content = "\n\n".join(doc for doc in results['documents'])
            return {
                "id": doc_source,
                "content": full_content,
                "metadata": results['metadatas'][0]
            }
        return {}

    def update_kb_document(self, doc_source: str, new_content: str):
        """Updates a document by deleting its old chunks and ingesting new ones."""
        existing_doc_info = self.get_kb_document_content(doc_source)
        if not existing_doc_info:
            raise ValueError("Document not found")
        
        self.vectorstore.delete(where={"source": doc_source})
        
        # Re-use metadata from the original document
        doc_metadata = existing_doc_info.get('metadata', {"source": doc_source})
        doc_metadata["source"] = doc_source # Ensure source is correct
        
        doc = Document(page_content=new_content, metadata=doc_metadata)
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
        chunks = text_splitter.split_documents([doc])
        
        ids_to_add = [f"{doc_source}-chunk-{i}" for i, _ in enumerate(chunks)]
        self.vectorstore.add_documents(documents=chunks, ids=ids_to_add)

    def delete_kb_document(self, doc_source: str):
        """Deletes all chunks of a document from the vectorstore by its source path."""
        self.vectorstore.delete(where={"source": doc_source})

    def get_all_faqs(self) -> List[Dict]:
        """Retrieves all FAQs from the FAQ vectorstore."""
        results = self.faq_vectorstore.get(include=["metadatas", "documents"])
        processed_faqs = []
        if results and results.get('ids'):
            for i, doc_id in enumerate(results['ids']):
                processed_faqs.append({
                    "id": doc_id,
                    "question": results['documents'][i],
                    "answer": results['metadatas'][i].get('faq_answer', '')
                })
        return processed_faqs

    def _update_user_history(self, session_id: str, user_id: str):
            """
            Updates the user's history list by moving the current session_id to the top
            and updating its "last modified" timestamp.
            """
            try:
                user_history_list_key = f"user_sessions:{user_id}"
                self.redis_client.lrem(user_history_list_key, 0, session_id)
                self.redis_client.lpush(user_history_list_key, session_id)
                self.redis_client.ltrim(user_history_list_key, 0, 49) # Keep only the 50 most recent
                self.redis_client.hset("sessions:last_updated", session_id, datetime.now(timezone.utc).isoformat())

            except Exception as e:
                print(f"Error updating user history in Redis: {e}")
                
    def add_single_faq(self, question: str, answer: str) -> Dict[str, Any]:
        """Adds a single new FAQ to the vector store."""
        doc_id = f"faq_{uuid.uuid4()}"
        doc = Document(
            page_content=question,
            metadata={
                "faq_answer": answer,
                "type": "faq",
                "question_metatag": question # For exact match checks
            }
        )
        self.faq_vectorstore.add_documents([doc], ids=[doc_id])
        return {"id": doc_id, "question": question, "answer": answer}

    def update_faq(self, faq_id: str, question: str, answer: str):
        """Updates an existing FAQ by overwriting it."""
        doc = Document(
            page_content=question, 
            metadata={
                "faq_answer": answer, 
                "type": "faq",
                "question_metatag": question
            }
        )
        self.faq_vectorstore.add_documents(documents=[doc], ids=[faq_id])

    def delete_faq(self, faq_id: str):
        """Deletes an FAQ by its ID."""
        self.faq_vectorstore.delete(ids=[faq_id])

    def faq_question_exists(self, question: str) -> bool:
        """Checks if an FAQ with the exact question already exists."""
        if not self.faq_vectorstore:
            return False
        results = self.faq_vectorstore.get(where={"question_metatag": question})
        return len(results['ids']) > 0

    def ingest_faqs_from_csv(self, faq_directory: str) -> Dict[str, int]:
        if not os.path.isdir(faq_directory):
            print(f"Error: Directory '{faq_directory}' not found.")
            return {"added_count": 0}

        csv_files = glob.glob(os.path.join(faq_directory, "*.csv"))
        if not csv_files:
            print(f"No CSV files found in '{faq_directory}'.")
            return {"added_count": 0}

        faq_docs = []
        doc_ids = []
        added_count = 0
        for file_path in csv_files:
            try:
                df = pd.read_csv(file_path)
                for index, row in df.iterrows():
                    question = row.get('question')
                    answer = row.get('answer')
                    if question and answer and not self.faq_question_exists(question):
                        doc_id = f"faq_csv_{uuid.uuid4()}"
                        doc = Document(
                            page_content=question,
                            metadata={
                                "faq_answer": answer, 
                                "type": "faq", 
                                "source_file": os.path.basename(file_path),
                                "question_metatag": question
                            }
                        )
                        faq_docs.append(doc)
                        doc_ids.append(doc_id)
                        added_count += 1
            except Exception as e:
                print(f"Error reading file {file_path}: {e}")
                continue

        if faq_docs:
            print(f"Ingesting {len(faq_docs)} new FAQs...")
            self.faq_vectorstore.add_documents(documents=faq_docs, ids=doc_ids)
            print("FAQ ingestion complete.")
        else:
            print("No new valid FAQ data found in the CSV files.")
        
        return {"added_count": added_count}

    def _get_llms(self):
        """Helper to initialize LLMs with the stored API key."""
        llm = ChatGoogleGenerativeAI(
            model="gemini-1.5-flash-latest",
            temperature=0,
            google_api_key=self.api_key
        )
        decomposition_llm = ChatGoogleGenerativeAI(
            model="gemini-1.5-flash-latest",
            temperature=0,
            google_api_key=self.api_key
        )
        return llm, decomposition_llm

    def local_summarize(self, old_messages: list[str]) -> str:
        summary_lines = []
        for msg in old_messages:
            first_line = msg.split('\n')[0]
            if len(" ".join(summary_lines + [first_line])) > self.MAX_SUMMARY_LENGTH:
                break
            summary_lines.append(first_line)
        return "Summary of previous conversation:\n" + "\n".join(summary_lines)

    def get_session_history(self, session_id: str) -> RedisChatMessageHistory:
        redis_url = os.getenv("REDIS_URL", "redis://redis:6379")
        return RedisChatMessageHistory(session_id=session_id, redis_url=redis_url)

    def ingest_documents(self, source_folder: str) -> Dict[str, int]:
        ingestion_path = os.path.join(MANUALS_PATH, source_folder)
        
        if not os.path.isdir(ingestion_path):
            raise FileNotFoundError(f"Source folder '{ingestion_path}' not found.")

        loader = DirectoryLoader(ingestion_path, glob="**/*.md", loader_cls=UnstructuredMarkdownLoader, show_progress=True)
        documents = loader.load()

        new_chunks_with_ids = {}
        if documents:
            for doc in documents:
                # Add the subfolder as metadata
                doc.metadata["category"] = source_folder
            
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
            chunks = text_splitter.split_documents(documents)
            
            for i, chunk in enumerate(chunks):
                source_path = chunk.metadata.get("source", "unknown_source")
                unique_id = f"{source_path}-chunk-{i}"
                new_chunks_with_ids[unique_id] = chunk
        
        # Get existing docs *only* for this category to avoid deleting others
        existing_docs = self.vectorstore.get(where={"category": source_folder})
        existing_ids = set(existing_docs.get('ids', []))
        new_ids = set(new_chunks_with_ids.keys())

        chunks_to_add = list(new_chunks_with_ids.values())
        ids_to_add = list(new_chunks_with_ids.keys())
        
        if chunks_to_add:
            self.vectorstore.add_documents(documents=chunks_to_add, ids=ids_to_add)

        ids_to_delete = list(existing_ids - new_ids)
        
        if ids_to_delete:
            self.vectorstore.delete(ids=ids_to_delete)
            
        return {"added_or_updated": len(ids_to_add), "deleted": len(ids_to_delete)}

    async def ask_stream(self, query: str, session_id: str, user_id: str, is_welcome_suggestion: bool = False) -> AsyncGenerator[str, None]:
        
        # 1. Initialize LLMs for this request
        llm, decomposition_llm = self._get_llms()
        
        # 2. Check for matching FAQ
        faq_retriever = self.faq_vectorstore.as_retriever(search_kwargs={'k': 4})
        candidate_faqs = faq_retriever.invoke(query)
        suggestion_questions = [doc.page_content for doc in candidate_faqs]

        if candidate_faqs:
            reranker = LocalReranker()
            doc_query_pairs = [[query, doc.page_content] for doc in candidate_faqs]
            scores = reranker.model.predict(doc_query_pairs)
            doc_scores = list(zip(candidate_faqs, scores))
            doc_scores.sort(key=lambda x: x[1], reverse=True)
            best_doc, best_score = doc_scores[0]
            
            RERANKER_THRESHOLD = 0.99 
            if best_score > RERANKER_THRESHOLD:
                faq_answer = best_doc.metadata.get("faq_answer", "Sorry, the cached answer is missing.")
                
                if not is_welcome_suggestion:
                    history = self.get_session_history(session_id)
                    history.add_user_message(query)
                    history.add_ai_message(faq_answer)
                    self._update_user_history(session_id, user_id)

                yield faq_answer
                
                final_suggestions = [q for q in suggestion_questions if q != best_doc.page_content]
                if final_suggestions:
                    yield f"SUGGESTIONS::{json.dumps(final_suggestions)}"
                return

        # 3. If no FAQ, proceed with RAG on main documents
        base_retriever = self.vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={'k': 5} 
        )
        reranker = LocalReranker()
        decomposition_chain = self.query_decomposition_prompt | decomposition_llm | JsonOutputParser()

        def retrieve_and_rerank_docs(input_dict: dict) -> str:
            sub_queries = input_dict.get("decomposed_queries", {}).get("queries", [input_dict["question"]])
            final_docs = []
            for q in sub_queries:
                retrieved_docs = base_retriever.invoke(q)
                reranked_docs = reranker.compress_documents(documents=retrieved_docs, query=q)
                final_docs.extend(reranked_docs)
            unique_docs = list({doc.page_content: doc for doc in final_docs}.values())
            return format_docs(unique_docs)

        conversational_rag_chain = (
            RunnablePassthrough.assign(decomposed_queries=decomposition_chain)
            | RunnablePassthrough.assign(context=retrieve_and_rerank_docs)
            | self.answer_prompt
            | llm
            | StrOutputParser()
        )
        final_chain = RunnableWithMessageHistory(
            conversational_rag_chain, self.get_session_history,
            input_messages_key="question", history_messages_key="chat_history",
        )
        
        async for chunk in final_chain.astream(
            {"question": query},
            config={"configurable": {"session_id": session_id}}
        ):
            yield chunk
        
        if suggestion_questions:
            yield f"SUGGESTIONS::{json.dumps(suggestion_questions)}"

        if not is_welcome_suggestion:
            self._update_user_history(session_id, user_id)

