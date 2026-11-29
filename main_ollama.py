
import os
from operator import itemgetter

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_pinecone import PineconeVectorStore

load_dotenv()

print("Initializing components...")

# 1. Initialize Ollama embeddings
DIMENSION = 1024
embeddings = OllamaEmbeddings(
    model="qwen3-embedding",
    dimensions=DIMENSION,
)

# 2. Initialize Ollama LLM
llm = ChatOllama(
    model="qwen3:1.7b",
    temperature=0,
)

# 3. Initialize Pinecone vector store
vectorstore = PineconeVectorStore(
    index_name=os.environ["INDEX_NAME"],
    embedding=embeddings,
)

# 4. Create retriever
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)

# 5. Create prompt template
prompt_template = ChatPromptTemplate.from_template(
    """Answer the question based only on the following context:

{context}

Question: {question}

Provide a detailed answer:"""
)


def format_docs(docs):
    """Format retrieved documents into a single string."""
    return "\n\n".join(doc.page_content for doc in docs)


# ============================================================================
# IMPLEMENTATION 1: Without LCEL
# ============================================================================

def retrieval_chain_without_lcel(query: str):

    # Step 1: Retrieve relevant documents
    docs = retriever.invoke(query)

    # Step 2: Format documents into context
    context = format_docs(docs)

    # Step 3: Format prompt
    messages = prompt_template.format_messages(
        context=context,
        question=query
    )

    # Step 4: Invoke Ollama LLM
    response = llm.invoke(messages)

    # Step 5: Return response
    return response.content


# ============================================================================
# IMPLEMENTATION 2: With LCEL
# ============================================================================

def create_retrieval_chain_with_lcel():

    retrieval_chain = (
        RunnablePassthrough.assign(
            context=itemgetter("question") | retriever | format_docs
        )
        | prompt_template
        | llm
        | StrOutputParser()
    )

    return retrieval_chain


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":

    print("Retrieving...")

    query = "What is Pinecone in machine learning?"

    # ------------------------------------------------------------------------
    # IMPLEMENTATION 0: Raw LLM invocation (No RAG)
    # ------------------------------------------------------------------------

    print("\n" + "=" * 70)
    print("IMPLEMENTATION 0: Raw LLM Invocation (No RAG)")
    print("=" * 70)

    result_raw = llm.invoke(
        [HumanMessage(content=query)]
    )

    print("\nAnswer:")
    print(result_raw.content)

    # ------------------------------------------------------------------------
    # IMPLEMENTATION 1: Without LCEL
    # ------------------------------------------------------------------------

    print("\n" + "=" * 70)
    print("IMPLEMENTATION 1: Without LCEL")
    print("=" * 70)

    result_without_lcel = retrieval_chain_without_lcel(query)

    print("\nAnswer:")
    print(result_without_lcel)

    # ------------------------------------------------------------------------
    # IMPLEMENTATION 2: With LCEL
    # ------------------------------------------------------------------------

    print("\n" + "=" * 70)
    print("IMPLEMENTATION 2: With LCEL")
    print("=" * 70)

    chain_with_lcel = create_retrieval_chain_with_lcel()

    result_with_lcel = chain_with_lcel.invoke(
        {"question": query}
    )

    print("\nAnswer:")
    print(result_with_lcel)
