import streamlit as st
from openai import OpenAI
import os
from typing import List, Dict
import time

# Page configuration
st.set_page_config(
    page_title="Chat with Your Document",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI
st.markdown("""
    <style>
    .main {
        padding: 1rem;
    }
    .stTextInput > div > div > input {
        border-radius: 10px;
    }
    .chat-message {
        padding: 1.5rem;
        border-radius: 10px;
        margin-bottom: 1rem;
        display: flex;
        flex-direction: column;
    }
    .user-message {
        background-color: #e3f2fd;
    }
    .assistant-message {
        background-color: #f5f5f5;
    }
    .stButton > button {
        border-radius: 10px;
        width: 100%;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'messages' not in st.session_state:
    st.session_state.messages = []
if 'document_content' not in st.session_state:
    st.session_state.document_content = None
if 'conversation_history' not in st.session_state:
    st.session_state.conversation_history = []
if 'openai_api_key' not in st.session_state:
    st.session_state.openai_api_key = None

@st.cache_data(show_spinner=False)
def load_document(file_content: bytes, filename: str) -> str:
    """Cache document loading to avoid re-reading"""
    try:
        content = file_content.decode('utf-8')
        return content
    except UnicodeDecodeError:
        try:
            content = file_content.decode('latin-1')
            return content
        except Exception as e:
            st.error(f"Error reading file: {str(e)}")
            return None

def chunk_text(text: str, chunk_size: int = 2000, overlap: int = 200) -> List[str]:
    """Split text into overlapping chunks for better context"""
    chunks = []
    start = 0
    text_len = len(text)
    
    while start < text_len:
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - overlap
    
    return chunks

@st.cache_data(show_spinner=False)
def process_document(_content: str) -> List[str]:
    """Cache document processing"""
    return chunk_text(_content)

def get_relevant_context(query: str, chunks: List[str], max_chunks: int = 3) -> str:
    """Simple keyword-based context retrieval (fast approach)"""
    query_words = set(query.lower().split())
    
    # Score chunks based on keyword overlap
    scored_chunks = []
    for chunk in chunks:
        chunk_words = set(chunk.lower().split())
        score = len(query_words.intersection(chunk_words))
        scored_chunks.append((score, chunk))
    
    # Sort by score and get top chunks
    scored_chunks.sort(reverse=True, key=lambda x: x[0])
    relevant_chunks = [chunk for _, chunk in scored_chunks[:max_chunks]]
    
    return "\n\n".join(relevant_chunks)

def chat_with_document(query: str, api_key: str, document_chunks: List[str]) -> str:
    """Send query to OpenAI with relevant document context"""
    try:
        client = OpenAI(api_key=api_key)
        
        # Get relevant context
        relevant_context = get_relevant_context(query, document_chunks)
        
        # Build conversation with system prompt
        messages = [
            {
                "role": "system",
                "content": f"""You are a helpful assistant that answers questions based on the provided document.
                
Document Context:
{relevant_context}

Answer questions accurately based on this context. If the answer is not in the document, say so."""
            }
        ]
        
        # Add conversation history (last 5 exchanges for context)
        for msg in st.session_state.messages[-10:]:
            messages.append({"role": msg["role"], "content": msg["content"]})
        
        # Add current query
        messages.append({"role": "user", "content": query})
        
        # Call OpenAI API
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",  # Using faster model for speed
            messages=messages,
            temperature=0.7,
            max_tokens=500,
            stream=False
        )
        
        return response.choices[0].message.content
    
    except Exception as e:
        return f"Error: {str(e)}"

# Sidebar
with st.sidebar:
    st.title("⚙️ Configuration")
    
    # API Key input
    api_key = st.text_input(
        "OpenAI API Key",
        type="password",
        value=st.session_state.openai_api_key or "",
        help="Enter your OpenAI API key"
    )
    
    if api_key:
        st.session_state.openai_api_key = api_key
        st.success("✓ API Key set")
    
    st.divider()
    
    # File upload
    st.subheader("📁 Upload Document")
    uploaded_file = st.file_uploader(
        "Choose a text file",
        type=['txt'],
        help="Upload a .txt file to chat with"
    )
    
    if uploaded_file is not None:
        with st.spinner("Loading document..."):
            content = load_document(uploaded_file.getvalue(), uploaded_file.name)
            if content:
                st.session_state.document_content = content
                st.success(f"✓ Loaded: {uploaded_file.name}")
                st.info(f"📊 Document size: {len(content)} characters")
    
    st.divider()
    
    # Conversation management
    st.subheader("💬 Conversation")
    
    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.rerun()
    
    if st.button("💾 Save Conversation"):
        if st.session_state.messages:
            timestamp = time.strftime("%Y%m%d-%H%M%S")
            filename = f"conversation_{timestamp}.txt"
            conversation_text = "\n\n".join([
                f"{msg['role'].upper()}: {msg['content']}"
                for msg in st.session_state.messages
            ])
            st.download_button(
                label="📥 Download",
                data=conversation_text,
                file_name=filename,
                mime="text/plain"
            )
    
    if len(st.session_state.messages) > 0:
        st.metric("Messages", len(st.session_state.messages))

# Main content
st.title("📄 Chat with Your Document using Codanics application")
st.markdown("Upload a text document and ask questions about its content using AI.")

# Check prerequisites
if not st.session_state.openai_api_key:
    st.warning("⚠️ Please enter your OpenAI API key in the sidebar to continue.")
    st.stop()

if st.session_state.document_content is None:
    st.info("📤 Please upload a document in the sidebar to start chatting.")
    st.stop()

# Process document into chunks (cached)
document_chunks = process_document(st.session_state.document_content)

# Display chat messages
for message in st.session_state.messages:
    css_class = "user-message" if message["role"] == "user" else "assistant-message"
    with st.container():
        st.markdown(f"""
            <div class="chat-message {css_class}">
                <strong>{'🧑 You' if message["role"] == "user" else '🤖 Assistant'}:</strong><br>
                {message["content"]}
            </div>
        """, unsafe_allow_html=True)

# Chat input
if prompt := st.chat_input("Ask a question about your document..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # Display user message
    with st.container():
        st.markdown(f"""
            <div class="chat-message user-message">
                <strong>🧑 You:</strong><br>
                {prompt}
            </div>
        """, unsafe_allow_html=True)
    
    # Get AI response
    with st.spinner("🤔 Thinking..."):
        response = chat_with_document(
            prompt,
            st.session_state.openai_api_key,
            document_chunks
        )
    
    # Add assistant message
    st.session_state.messages.append({"role": "assistant", "content": response})
    
    # Display assistant message
    with st.container():
        st.markdown(f"""
            <div class="chat-message assistant-message">
                <strong>🤖 Assistant:</strong><br>
                {response}
            </div>
        """, unsafe_allow_html=True)
    
    st.rerun()

# Footer
st.divider()
st.markdown("""
    <div style='text-align: center; color: #666; font-size: 0.8rem;'>
        Built with Streamlit & OpenAI | Keep your API key secure
    </div>
""", unsafe_allow_html=True)
