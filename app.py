import os
from dotenv import load_dotenv
import streamlit as st
from datetime import datetime
# --- New Imports for Multilingual ---
from deep_translator import GoogleTranslator
from langdetect import detect
# -----------------------------------
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import initialize_agent, Tool, AgentType
from langchain.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai.embeddings import GoogleGenerativeAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.chains import RetrievalQA

# Load environment variables
load_dotenv()

# --- Configuration and Initialization ---
if "GOOGLE_API_KEY" not in os.environ:
    st.error("GOOGLE_API_KEY not found. Please ensure it is set in your .env file.")
    st.stop()

# --- 1. RAG Setup (Project 2 base) ---

@st.cache_resource
def setup_rag():
    """Initializes embeddings, loads documents, and creates the vector store."""
    try:
        # Assumes knowledge_base.txt is in the same directory
        loader = TextLoader("knowledge_base.txt") 
        documents = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        texts = text_splitter.split_documents(documents)
        embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
        vectorstore = FAISS.from_documents(texts, embeddings)
        return vectorstore
    except FileNotFoundError:
        st.error("Error: knowledge_base.txt not found. Please ensure it is in the same directory.")
        return None
    except Exception as e:
        st.error(f"Error setting up RAG: {e}")
        return None

vectorstore = setup_rag()

# --- 2. Data/Tool Functions (Project 1 base) ---

books_db = {
    "Atomic Habits": {"author": "James Clear", "available": True, "location": {"floor": 1, "row": 3, "column": 5}, "tags": ["self-help", "productivity"]},
    "Deep Work": {"author": "Cal Newport", "available": True, "location": {"floor": 2, "row": 1, "column": 2}, "tags": ["focus", "career", "productivity"]},
    "Sapiens": {"author": "Yuval Noah Harari", "available": False, "location": {"floor": 1, "row": 2, "column": 4}, "tags": ["history", "anthropology"]}
}
user_loans = {
    "alekhya": [{"title": "Sapiens", "due_date": "2025-07-20"}, {"title": "Atomic Habits", "due_date": "2025-07-25"}],
    "suresh": [{"title": "Deep Work", "due_date": "2025-07-28"}]
}
user_interests = {"alekhya": ["history", "self-help"], "suresh": ["focus", "career"]}

def search_books(title: str) -> str:
    for book_title, book_info in books_db.items():
        if book_title.lower() == title.lower():
            if book_info["available"]:
                loc = book_info["location"]
                return f"📖 The book '{book_title}' is available.\n📍 Location → Floor {loc['floor']}, Row {loc['row']}, Column {loc['column']}."
            else:
                return f"❌ The book '{book_title}' is currently unavailable."
    return f"🔍 No book titled '{title}' was found in the library."

def get_recommendations(username: str) -> str:
    interests = user_interests.get(username.lower())
    if not interests: return f"🙁 No preference data found for user '{username}'."
    recs = []
    for title, info in books_db.items():
        if any(tag in interests for tag in info.get("tags", [])):
            recs.append(f"- {title} by {info['author']}")
    if not recs: return f"📚 No recommendations available for {username}."
    return f"📌 Recommended books for {username}:\n" + "\n".join(recs)

def calculate_fine(username: str) -> str:
    today = datetime.today().date()
    total_fine = 0
    fines = []
    for loan in user_loans.get(username.lower(), []):
        try:
            due = datetime.strptime(loan["due_date"], "%Y-%m-%d").date()
            if today > due:
                days_overdue = (today - due).days
                fine = days_overdue * 5
                total_fine += fine
                fines.append(f"🔻 {loan['title']} is overdue by {days_overdue} days → ₹{fine}")
        except ValueError: continue
    if not fines: return f"✅ No overdue books for {username}."
    return f"⚠ Overdue books for {username}:\n" + "\n".join(fines) + f"\n\n💰 Total Fine: ₹{total_fine}"

def get_due_reminders(username: str) -> str:
    today = datetime.today().date()
    reminders = []
    for loan in user_loans.get(username.lower(), []):
        try:
            due = datetime.strptime(loan["due_date"], "%Y-%m-%d").date()
            days_left = (due - today).days
            if 0 <= days_left <= 3:
                reminders.append(f"⏰ {loan['title']} is due in {days_left} day(s) on {due}")
        except ValueError: continue
    if not reminders: return f"✅ No upcoming due dates for {username}."
    return f"🔔 Due date reminders for {username}:\n" + "\n".join(reminders)


# --- 3. RAG Tool & Agent Setup (Combined) ---

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.3,
)

if vectorstore:
    rag_chain = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=vectorstore.as_retriever())

    def library_policy_search(query: str) -> str:
        """
        Use this tool to answer general library policy questions,
        such as fines, renewal rules, special collection access, quiet zones, or library hours.
        """
        return rag_chain.run(query)

    rag_tool = Tool(
        name="LibraryPolicySearch", 
        func=library_policy_search, 
        description="Use to answer general library policy questions (e.g., fines, hours, rules)."
    )
    
    tools = [
        Tool(name="SearchBooksTool", func=search_books, description="Use to check book availability and location by title."),
        Tool(name="GetRecommendations", func=get_recommendations, description="Use to get book suggestions based on user interests. Input is username."),
        Tool(name="CalculateFine", func=calculate_fine, description="Use to calculate overdue fine for a user. Input is username."),
        Tool(name="GetDueReminders", func=get_due_reminders, description="Use to get reminders for books due soon. Input is username."),
        rag_tool 
    ]

    agent = initialize_agent(
        tools=tools,
        llm=llm,
        agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
        verbose=True,
        agent_kwargs={
            "prefix": '''
    You are an advanced Library Agent. You must first check if a dedicated tool (like fine calculator or book search) is relevant. If the question is about library rules, policy, or general information, use the LibraryPolicySearch tool.
    
    Always use the appropriate tool. Follow this reasoning structure:
    Question: <user's question>
    Thought: What tool should I use?
    Action: <tool name>
    Action Input: <input like book title or username>
    Observation: <tool output>
    Final Answer: <copy tool output exactly>
    
    Begin!
    '''
        }
    )

# --- 4. Streamlit UI (Project 3 Multilingual Logic) ---

st.set_page_config(page_title="Multilingual RAG Assistant", page_icon="🌐")
st.title("🌐 Multilingual Libroginei - Library Assistant (Project 3)")
st.markdown("This version translates your question before processing and translates the answer back to your language.")
st.markdown("Try asking in **Hindi, Spanish, French,** or any other major language!")


query = st.text_input("Ask a question to LibroGenie:", key="user_query")

if query and vectorstore:
    with st.spinner("Translating and thinking..."):
        try:
            # --- Project 3 Logic: Translation ---
            
            # 1. Detect language of the input query
            input_lang = detect(query)
            
            # 2. Translate the query to English (for better RAG retrieval and tool usage)
            if input_lang != 'en':
                processed_query = GoogleTranslator(source='auto', target='en').translate(query)
            else:
                processed_query = query
                
            # 3. Run the agent with the English query
            response = agent.run(processed_query)
            
            # 4. Translate the final answer back to the user's language
            if input_lang != 'en':
                final_answer = GoogleTranslator(source='auto', target=input_lang).translate(response)
            else:
                final_answer = response
            
            # --- End Translation Logic ---
            
            st.success(final_answer)
            if input_lang != 'en':
                st.info(f"Original Language Detected: {input_lang}. Translated and responded in your language.")

        except Exception as e:
            st.error(f"❌ Error during agent execution: {str(e)}")
elif not vectorstore:
    st.warning("RAG system is not initialized. Please ensure 'knowledge_base.txt' exists.")
