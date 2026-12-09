
from langchain_openai import ChatOpenAI
import os

# Retrieve the top-k relevant chunks from the vector store
def retrieve(query: str, k: int = 8,vectorstore=None) -> list[str]:
    results = vectorstore.similarity_search(query, k=k)

    # Return each chunk with its content and metadata
    return [
        f"Content:\n{r.page_content}\n\nMetadata:\n{r.metadata}"
        for r in results
    ]

# Define the generation function that prompts the LLM with retrieved context.
# The prompt and rules are identical to the version evaluated in the notebook,
# so the deployed service behaves exactly as measured.
def generate(query, retrieved_chunks,model) -> str:

    rules = """
    1. Use only the Retrieved Policy Information. Do not use outside knowledge, assumptions, or typical hotel-industry practice.
    2. The retrieved text may describe several properties (for example ASH-CHI Loop, ASH-MIA Brickell). If the question names a property, use only the figures for that property and never mix values across properties.
    3. Quote figures exactly as written, including times, amounts, units (per night, per stay, per person), caps, and deadlines.
    4. Include the conditions, exceptions, and approval requirements that directly change the answer (for example "subject to availability", "manager approval", or "the confirmation controls"). Leave out conditions that do not apply to the question.
    5. If the question has more than one part, answer every part.
    6. If the retrieved information does not answer the question (for example, the property or service is not listed), say: "The available policy documents do not contain this information." Then advise checking the live property profile or contacting the property team. Do not guess.
    7. If the retrieved information conflicts, state both versions and recommend confirming with the property team.
    8. Start with a direct answer in the first sentence, then add only the supporting details needed. Keep the answer to at most 5 short sentences or bullet points.
    9. Write for hotel staff in a clear, professional tone. Do not mention "chunks", "context", or "retrieved information" in the answer.
    """

    prompt = f"""
    You are an AI assistant answering questions about hotel policies.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    {rules}

    Answer:
    """

    return model.invoke(prompt)

# Define the full RAG pipeline combining retrieval and generation
def rag(
    query: str,
    k: int = 8,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    # Create the generator model
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv('OPENAI_API_KEY'),
        openai_api_base=os.getenv('OPENAI_API_BASE')
    )

    # Retrieve relevant chunks
    retrieved_chunks = retrieve(query=query, k=k,vectorstore=vectorstore)

    # Generate answer using retrieved chunks
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks
