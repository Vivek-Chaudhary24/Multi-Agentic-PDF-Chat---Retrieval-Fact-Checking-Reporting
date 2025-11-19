
import os
from openai import OpenAI
import pdfplumber
import numpy as np
import requests
from bs4 import BeautifulSoup
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st

# --- LangChain imports (new structure for v1.x) ---
from langchain_core.tools import tool
from langchain_core.runnables import RunnableSequence
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI


os.environ["OPENAI_API_KEY"] = ""
def create_tool_calling_agent(llm: ChatOpenAI, tools: list):
    """
    Compatibility helper for LangChain ≤1.0.5.
    Since ChatOpenAI.bind_tools() is not available yet,
    this function simply wraps the LLM and tool manually.
    """
    class SimpleToolAgent:
        def __init__(self, llm, tools):
            self.llm = llm
            self.tools = tools

        def invoke(self, inputs):
            # Get the model’s text reasoning output first
            reasoning = self.llm.invoke(
                f"Use the following tools if helpful:\n{[t.name for t in self.tools]}\n\nUser query:\n{inputs['input']}"
            )
            # Run each tool sequentially if relevant
            tool_outputs = []
            for tool in self.tools:
                try:
                    tool_result = tool.func(inputs['input'])
                    tool_outputs.append(f"Tool: {tool.name}\nResult:\n{tool_result}\n")
                except Exception as e:
                    tool_outputs.append(f"Tool {tool.name} failed: {e}\n")
            return reasoning + "\n\n".join(tool_outputs)

    return SimpleToolAgent(llm, tools)


client = OpenAI(api_key="")

def read_pdf(file_path,chunk_size=1000):
    text=""
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            text +=page.extract_text() + "/n"
    words=text.split()
    chunks=[" ".join(words[i:i + chunk_size]) for i in range (0,len(words),chunk_size)]
    return chunks

def create_embeddings(chunks):
    embeddings=[]
    for chunk in chunks:
        emb = client.embeddings.create(model="text-embedding-3-small", input=chunk)
        embeddings.append(np.array(emb.data[0].embedding))
    return embeddings

def retrieve_chunks(query,chunks, embeddings,threshold=0.5,top_k=3):
    q_emb = client.embeddings.create(model="text-embedding-3-small",input=query)
    q_vec = np.array(q_emb.data[0].embedding)
    sims = [cosine_similarity([q_vec],[emb])[0][0] for emb in embeddings]
    top_indices = np.argsort(sims)[::-1]
    selected = [ chunks[i] for i in top_indices[:top_k] if sims[i] >=threshold]
    return selected

def pdf_agent(query,chunks,embeddings):

    if "summary" in query.lower() or "summarize" in query.lower():
        context = "\n\n".join(chunks[:3])  # Use first 5 chunks or all if small doc
        prompt = f"""
        Provide a concise and factual summary of the following document content:
        {context}
        """
        response = client.chat.completions.create(
            model="gpt-5-nano",
            messages=[{"role": "user", "content": prompt}]
        )
        return response.choices[0].message.content.strip()

    relevant_chunks = retrieve_chunks(query, chunks, embeddings)
    if not relevant_chunks:
        return "The answer is not found in the provided document"

    context = "\n\n".join(relevant_chunks)
    prompt = PromptTemplate(
        input_variables = ["context","query"],
        template=(f"""
     You are a document questions answering agent.
     Use only the text below to answer the question.
     If the answer is missing ,say exactly:" The answer is not found in the provided document"
    

    --- Document Context  ---
    {context}
    --- End of Context ---

    Question:{query}
    """
                  ),
    )

    chain=RunnableSequence(prompt | ChatOpenAI (model="gpt-5-nano") | StrOutputParser())
    return chain.invoke({"context": context , "query":query}).strip()

@tool("web_fact_checker", return_direct=True)
def web_fact_checker_tool(claim:str) ->str:
    """Verify the claim using web search and summarize results"""
    try:
        query = requests.util.quote(claim + "site:gov.in OR site:wikipedia.org")
        resp =requests.get(
            f"https://www.bing.com/search?q={query}",
            headers={"User-agent":"Mozilla/5.0"},
            timeout=10,
        )
        soup=BeautifulSoup(resp.text,"html.parser")
        links=[a["href"] for a in soup.select("li.b_algo h2 a")][:3]
        if not links:
            return "Not supported sources found"
        scored=[]
        for link in  links:
            if ".gov" in link or ".nic" in link:
                score ="High"
            elif ".org" in link or "wikipedia" in link:
                score = "Medium"
            else:
                score = "Low"
            scored.append(f"{link} - Credibility:{score}")
            return "Sources:\n" + "\n".join(scored)
    except Exception as e:
        return f"Error during fact-check: {e}"

def run_multi_agent_pipeline(query,chunks,embeddings):

        pdf_answer= pdf_agent(query, chunks, embeddings)

        llm=ChatOpenAI(model="gpt-5-nano")
        fact_checker=create_tool_calling_agent(llm,[web_fact_checker_tool])
        fact_result=fact_checker.invoke({"input":pdf_answer})

        report_Prompt=PromptTemplate(
            input_variable=["answer,fact_check"],
            template=(
                "Write a verification report based on these: \n\n"
                "---PDF Agent Answer ----\n{answer}\n\n"
                "--- Web Fact Check ----\n{fact_check}\n\n"
                "Include:\n 1.Summary \n 2.Verification Outcome \n  3.Credibility Assessment\n 4.Final"
            ),
        )
        report_chain =RunnableSequence(report_Prompt | llm | StrOutputParser())
        return report_chain.invoke({"answer":pdf_answer,"fact_check":fact_result})

#--StreamLit UI ---

st.set_page_config(page_title="Multi-Agentic Pdf Chat", layout = "wide")
st.title("Multi Agentic PDF Chat - Retrieval+Fact-Checking+Reporting ")

uploaded_pdf = st.file_uploader("Upload your document", type=["pdf"])

if uploaded_pdf:
    st.info("Processing your pdf .. This may take a few seconds")

    if "pdf_chunks" not in st.session_state:
        chunks =read_pdf(uploaded_pdf)
        st.session_state.pdf_chunks = chunks
        st.session_state.embeddings = create_embeddings(chunks)
        st.success(f"PDF Processed into {len(chunks)} chunks")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    query = st.chat_input("Ask a question about this document ...")

    if query:
        with st.chat_message("user"):
            st.markdown(query)
        st.session_state.messages.append({"role" : "user", "content" :query})

        with st.chat_message("assistant"):
            with st.spinner("Agent analyzing your document ..."):
                answer=pdf_agent(query,st.session_state.pdf_chunks,st.session_state.embeddings)
                st.markdown(answer)


            # if st.toggle("Fact-Check and Draft Report?"):
            with st.spinner("Performing fact-checking and drafting report ..."):
                   report = run_multi_agent_pipeline(query,st.session_state.pdf_chunks,st.session_state.embeddings)
                   st.markdown(report)
                   st.session_state.messages.append({"role":"assistant", "content":report})

        st.session_state.messages.append({"role":"assistant", "content":report})
# # filename: pdf_reasoning_agent.py
#
# import os
# from openai import OpenAI
# import pdfplumber
#
# # ✅ Step 1: Load your OpenAI API key (make sure to set it in your environment)
# # e.g. in terminal: export OPENAI_API_KEY="your_api_key_here"
# client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
#
# # ✅ Step 2: Function to read PDF and extract text
# def read_pdf(file_path):
#     text = ""
#     with pdfplumber.open(file_path) as pdf:
#         for page in pdf.pages:
#             text += page.extract_text() + "\n"
#     return text
#
# # ✅ Step 3: Function to reason over PDF content
# def analyze_pdf_content(pdf_text, user_query):
#     """
#     pdf_text: extracted text from PDF
#     user_query: what user wants to do (e.g. summarize, answer question, etc.)
#     """
#     prompt = f"""
#     You are an intelligent assistant.
#     The following is a PDF document's content:
#     ---
#     {pdf_text[:10000]}  # truncating to first 10K chars to avoid token limit
#     ---
#     Task: {user_query}
#     Provide a clear, concise, and factual answer.
#     """
#
#     response = client.chat.completions.create(
#         model="gpt-4o-mini",  # cost-efficient reasoning model
#         messages=[{"role": "user", "content": prompt}],
#         temperature=0.2
#     )
#
#     return response.choices[0].message.content.strip()
#
# # ✅ Step 4: Run the agent
# if __name__ == "__main__":
#     pdf_path = "sample.pdf"  # path to your PDF file
#     query = "Summarize this document in 5 bullet points."
#
#     print("Reading PDF...")
#     pdf_content = read_pdf(pdf_path)
#
#     print("Analyzing with OpenAI...")
#     result = analyze_pdf_content(pdf_content, query)
#
#     print("\n🔍 RESULT:\n")
#     print(result)






