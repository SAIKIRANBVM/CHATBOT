import os
import streamlit as st
import tempfile
import logging
import uuid
from pathlib import Path
from typing import List, Optional
from dotenv import load_dotenv
from langchain.schema import Document

# Updated imports for enhanced system
from src.document_chatbot.core.enhanced_session_rag_pipeline import EnhancedSessionRAGPipeline, create_enhanced_pipeline
from src.document_chatbot.utils.enhanced_document_loader import EnhancedDocumentLoader
from src.document_chatbot.utils.text_splitter import DocumentSplitter
from src.document_chatbot.core.tracing import tracing
from src.document_chatbot.core.connection_manager import connection_manager

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('app.log')
    ]
)

logger = logging.getLogger(__name__)

# Initialize LangSmith tracing
tracing_enabled = tracing.enabled
logger.info(f"LangSmith tracing {'enabled' if tracing_enabled else 'disabled'}")

# Set page config
st.set_page_config(
    page_title="Enhanced Document Chatbot",
    page_icon="🤖",
    layout="wide"
)

# Custom CSS for better UI
st.markdown("""
<style>
.session-info {
    background-color: #f0f2f6;
    padding: 10px;
    border-radius: 5px;
    margin-bottom: 10px;
}
.domain-badge {
    background-color: #e1f5fe;
    color: #01579b;
    padding: 2px 8px;
    border-radius: 12px;
    font-size: 12px;
    font-weight: bold;
}
.error-box {
    background-color: #ffebee;
    border-left: 4px solid #f44336;
    padding: 12px;
    margin: 10px 0;
}
.success-box {
    background-color: #e8f5e8;
    border-left: 4px solid #4caf50;
    padding: 12px;
    margin: 10px 0;
}
</style>
""", unsafe_allow_html=True)

def initialize_session_state():
    """Initialize session state with enhanced features."""
    if 'session_id' not in st.session_state:
        st.session_state.session_id = generate_session_id()
    
    if 'tab_id' not in st.session_state:
        st.session_state.tab_id = generate_tab_id()
    
if 'messages' not in st.session_state:
    st.session_state.messages = []
    
    if 'documents_loaded' not in st.session_state:
        st.session_state.documents_loaded = False
    
    if 'rag_pipeline' not in st.session_state:
        st.session_state.rag_pipeline = None

    if 'connection_status' not in st.session_state:
        st.session_state.connection_status = {}
    
    if 'user_name' not in st.session_state:
        st.session_state.user_name = "User"
    
    if 'selected_domain' not in st.session_state:
        st.session_state.selected_domain = "default"

def generate_session_id() -> str:
    """Generate a unique session ID."""
    import time
    timestamp = str(int(time.time() * 1000))
    random_part = str(uuid.uuid4()).replace('-', '')[:8]
    return f"sess_{timestamp}_{random_part}"

def generate_tab_id() -> str:
    """Generate a unique tab ID."""
    import time
    return f"tab_{int(time.time())}_{uuid.uuid4().hex[:6]}"

def check_connection_health():
    """Check health of all connections."""
    status = {}
    
    try:
        # Check Redis health
        status['redis'] = connection_manager.is_service_healthy("redis")
    except Exception as e:
        logger.error(f"Redis health check failed: {e}")
        status['redis'] = False
    
    try:
        # Check Milvus health
        status['milvus'] = connection_manager.is_service_healthy("milvus")
    except Exception as e:
        logger.error(f"Milvus health check failed: {e}")
        status['milvus'] = False
    
    st.session_state.connection_status = status
    return status

def initialize_enhanced_pipeline():
    """Initialize the enhanced RAG pipeline with error handling."""
    try:
        # Check connections first
        connection_status = check_connection_health()
        
        # Initialize pipeline
        st.session_state.rag_pipeline = create_enhanced_pipeline(
            llm_model="gpt-4.1-mini",
            temperature=0.7,
            enable_hybrid_retrieval=True,
            default_domain=st.session_state.selected_domain
        )
        
        # Create session and tab
        session_id = st.session_state.rag_pipeline.create_session(
            session_id=st.session_state.session_id,
            metadata={'user_name': st.session_state.user_name}
        )
        
        tab_id = st.session_state.rag_pipeline.create_tab(
            session_id=session_id,
            tab_id=st.session_state.tab_id
        )
        
        logger.info(f"Initialized enhanced pipeline with session {session_id}, tab {tab_id}")
        return True
        
    except Exception as e:
        logger.error(f"Failed to initialize enhanced pipeline: {e}")
        st.error(f"❌ Failed to initialize the enhanced chatbot: {str(e)}")
        
        # Show connection status
        if st.session_state.connection_status:
            with st.expander("🔍 Connection Status"):
                for service, healthy in st.session_state.connection_status.items():
                    status_icon = "✅" if healthy else "❌"
                    st.write(f"{status_icon} {service.title()}: {'Healthy' if healthy else 'Unhealthy'}")
        
        return False

def process_documents(uploaded_files):
    """Process uploaded documents with enhanced error handling."""
    try:
        loader = EnhancedDocumentLoader()
        splitter = DocumentSplitter()
        
        all_docs = []
        processing_results = []
        
        for uploaded_file in uploaded_files:
            file_extension = Path(uploaded_file.name).suffix.lower()
            
            try:
                # Create temporary file
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=file_extension,
                    prefix=f"uploaded_{uploaded_file.name}_"
                ) as temp_file:
                    temp_file.write(uploaded_file.getbuffer())
                    temp_file_path = temp_file.name
                
                # Load and split document
                logger.info(f"Processing: {uploaded_file.name}")
                docs, file_metadata = loader.load_document(temp_file_path)
                
                if docs:
                    split_docs = splitter.split_documents(docs)
                    all_docs.extend(split_docs)
                    
                    processing_results.append({
                        'file': uploaded_file.name,
                        'status': 'success',
                        'chunks': len(split_docs)
                    })
                    
                    st.success(f"✅ {uploaded_file.name}: {len(split_docs)} chunks")
                else:
                    processing_results.append({
                        'file': uploaded_file.name,
                        'status': 'warning',
                        'message': 'No content extracted'
                    })
                    st.warning(f"⚠️ {uploaded_file.name}: No content extracted")
                
            except Exception as e:
                error_msg = f"Error processing {uploaded_file.name}: {str(e)}"
                processing_results.append({
                    'file': uploaded_file.name,
                    'status': 'error',
                    'message': str(e)
                })
                st.error(f"❌ {error_msg}")
                logger.error(error_msg, exc_info=True)
            
            finally:
                # Clean up temp file
                try:
                    if 'temp_file_path' in locals() and os.path.exists(temp_file_path):
                        os.remove(temp_file_path)
                except Exception as e:
                    logger.warning(f"Failed to remove temp file: {e}")
        
        # Add documents to enhanced pipeline
        if all_docs:
            try:
                result = st.session_state.rag_pipeline.add_documents(
                    session_id=st.session_state.session_id,
                    tab_id=st.session_state.tab_id,
                    documents=all_docs
                )
                
                if result.get('success'):
                    st.session_state.documents_loaded = True
                    
                    # Show processing summary
                    st.markdown(f"""
                    <div class="success-box">
                    <strong>✅ Processing Complete!</strong><br>
                    • Total documents: {len(uploaded_files)}<br>
                    • Total chunks: {len(all_docs)}<br>
                    • Processing method: {result.get('chunking_method', 'unknown')}<br>
                    • Processing time: {result.get('processing_time', 0):.2f}s<br>
                    • Hybrid retriever: {result.get('hybrid_retriever', 'not built')}
                    </div>
                    """, unsafe_allow_html=True)
                    
                    logger.info(f"Successfully processed {len(all_docs)} document chunks")
                    
                else:
                    st.error("❌ Failed to add documents to the knowledge base")
                    
            except Exception as e:
                st.error(f"❌ Error adding documents to pipeline: {str(e)}")
                logger.error(f"Pipeline error: {str(e)}", exc_info=True)
        
        # Show detailed results if debug enabled
        if st.session_state.get('show_debug') and processing_results:
            with st.expander("🔍 Processing Details"):
                for result in processing_results:
                    status_icon = {"success": "✅", "warning": "⚠️", "error": "❌"}[result['status']]
                    st.write(f"{status_icon} **{result['file']}**")
                    
                    if result['status'] == 'success':
                        st.write(f"   Chunks created: {result['chunks']}")
                    elif 'message' in result:
                        st.write(f"   {result['message']}")
                
    except Exception as e:
        st.error(f"❌ Unexpected error during processing: {str(e)}")
        logger.error(f"Unexpected processing error: {str(e)}", exc_info=True)

# Initialize session state
initialize_session_state()

# Initialize enhanced RAG pipeline
if st.session_state.rag_pipeline is None:
    with st.spinner("🚀 Initializing enhanced document chatbot..."):
        pipeline_initialized = initialize_enhanced_pipeline()
        
        if not pipeline_initialized:
            st.error("Failed to initialize the chatbot. Please check the logs and connection status.")
        st.stop()

# Sidebar configuration
with st.sidebar:
    st.title("⚙️ Enhanced Settings")
    
    # Session Information
    st.header("📊 Session Info")
    with st.container():
        st.markdown(f"""
        <div class="session-info">
        <strong>Session ID:</strong> {st.session_state.session_id[-12:]}<br>
        <strong>Tab ID:</strong> {st.session_state.tab_id}<br>
        <strong>Domain:</strong> <span class="domain-badge">{st.session_state.selected_domain}</span>
        </div>
        """, unsafe_allow_html=True)
    
    # User Configuration
    st.header("👤 User Settings")
    new_user_name = st.text_input(
        "Your Name",
        value=st.session_state.user_name,
        help="Used for personalized responses"
    )
    
    if new_user_name != st.session_state.user_name:
        st.session_state.user_name = new_user_name
    
    # Prompt Domain Selection
    st.header("🎯 Prompt Domain")
    if st.session_state.rag_pipeline:
        available_domains = st.session_state.rag_pipeline.get_available_domains()
        
        selected_domain = st.selectbox(
            "Select Prompt Domain",
            options=available_domains,
            index=available_domains.index(st.session_state.selected_domain) if st.session_state.selected_domain in available_domains else 0,
            help="Choose the conversational tone and style"
        )
        
        if selected_domain != st.session_state.selected_domain:
            st.session_state.selected_domain = selected_domain
        
        # Show domain info
        with st.expander("ℹ️ Domain Information"):
            domain_info = st.session_state.rag_pipeline.get_domain_info(selected_domain)
            if domain_info:
                st.json(domain_info)
    
    # Model Configuration
    st.header("🤖 Model Settings")
    model_name = st.selectbox(
        "Select Model",
        ["gpt-4.1-mini", "gpt-3.5-turbo"],
        index=0
    )
    
    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=2.0,
        value=0.7,
        step=0.1,
        help="Higher values make output more random"
    )
    
    # Retrieval Settings
    st.header("🔍 Retrieval Settings")
    enable_hybrid = st.checkbox(
        "🔀 Hybrid Retrieval",
        value=True,
        help="Combine dense and sparse retrieval methods"
    )
    
    top_k = st.slider(
        "Documents to Retrieve",
        min_value=3,
        max_value=20,
        value=5,
        help="Number of documents to retrieve initially"
    )
    
    rerank_top_k = st.slider(
        "Final Documents",
        min_value=1,
        max_value=10,
        value=3,
        help="Number of documents after reranking"
    )
    
    # Document Upload
    st.header("📂 Document Upload")
    uploaded_files = st.file_uploader(
        "Upload Documents",
        type=["txt", "pdf", "docx", "xlsx", "xls"],
        accept_multiple_files=True,
        help="Supported: PDF, Word, Excel, Text files"
    )
    
    # Process Documents Button
    if st.button("🚀 Process Documents", type="primary") and uploaded_files:
        with st.spinner("🔄 Processing documents..."):
            process_documents(uploaded_files)
                    
    # Connection Status
    st.header("🔗 Connection Status")
    connection_status = st.session_state.connection_status
    
    for service, healthy in connection_status.items():
        status_icon = "✅" if healthy else "❌"
        status_text = "Healthy" if healthy else "Unhealthy"
        color = "#4caf50" if healthy else "#f44336"
        
        st.markdown(f"""
        <div style="display: flex; align-items: center; margin: 5px 0;">
        <span style="color: {color}; margin-right: 8px;">{status_icon}</span>
        <strong>{service.title()}:</strong> {status_text}
        </div>
        """, unsafe_allow_html=True)
    
    # Debug Options
    st.header("🐛 Debug Options")
    show_debug = st.checkbox(
        "Show Debug Info",
        value=st.session_state.get('show_debug', False),
        help="Show retrieval and processing information"
    )
    st.session_state.show_debug = show_debug
    
    show_raw_response = st.checkbox(
        "Show Raw Response",
        value=st.session_state.get('show_raw_response', False),
        help="Show unenhanced LLM response"
    )
    st.session_state.show_raw_response = show_raw_response
    
    # Session Actions
    st.header("🔄 Session Actions")
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("🗑️ Clear Chat"):
            st.session_state.messages = []
            st.rerun()
    
    with col2:
        if st.button("🔄 New Session"):
            # Create new session
            st.session_state.session_id = generate_session_id()
            st.session_state.tab_id = generate_tab_id()
            st.session_state.messages = []
            st.session_state.documents_loaded = False
            st.session_state.rag_pipeline = None
        st.rerun()

# Main chat interface
st.title("🤖 Enhanced Document Chatbot")
st.markdown("Upload documents and chat with your knowledge base using flexible prompts and hybrid retrieval!")

# Display current configuration
if st.session_state.rag_pipeline:
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Domain", st.session_state.selected_domain)
    
    with col2:
        retrieval_method = "Hybrid" if enable_hybrid else "Dense"
        st.metric("Retrieval", retrieval_method)
    
    with col3:
        connection_health = "✅" if all(st.session_state.connection_status.values()) else "⚠️"
        st.metric("Connections", connection_health)

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Ask a question about your documents..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Generate response
    with st.chat_message("assistant"):
        if not st.session_state.documents_loaded:
            # Show enhanced no-documents response based on domain
            domain_info = st.session_state.rag_pipeline.get_domain_info(st.session_state.selected_domain)
            tone = domain_info.get('tone', 'professional')
            
            if tone in ['witty', 'casual']:
                response = (
                    "I don't have any documents to search through yet! 📚 "
                    "Upload some documents first, and I'll be ready to dive into your questions. "
                    "Once you've added your materials, I can provide detailed answers! 🚀"
                )
            else:
                response = (
                    "No documents are currently available for search. "
                    "Please upload documents to enable question answering based on your content."
                )
        else:
            try:
                with st.spinner("🔍 Searching documents with enhanced pipeline..."):
                    # Query enhanced pipeline
                    result = st.session_state.rag_pipeline.query(
                        session_id=st.session_state.session_id,
                        tab_id=st.session_state.tab_id,
                        query=prompt,
                        domain=st.session_state.selected_domain,
                        user_name=st.session_state.user_name,
                        top_k=top_k,
                        rerank_top_k=rerank_top_k
                    )
                    
                    response = result['answer']
                    
                    # Show debug information
                    if st.session_state.show_debug:
                        with st.expander("🔍 Enhanced Debug Information"):
                            col1, col2 = st.columns(2)
                            
                            with col1:
                                st.write("**Query Information:**")
                                st.write(f"- Processing time: {result.get('processing_time', 0):.3f}s")
                                st.write(f"- Confidence: {result.get('confidence', 0)}%")
                                st.write(f"- Sources: {len(result.get('sources', []))}")
                                
                                if 'prompt_info' in result:
                                    st.write("**Prompt Information:**")
                                    st.write(f"- Domain: {result['prompt_info']['domain']}")
                                    st.write(f"- Tone: {result['prompt_info']['tone']}")
                            
                            with col2:
                                if 'retrieval_info' in result:
                                    st.write("**Retrieval Information:**")
                                    retrieval_info = result['retrieval_info']
                                    st.write(f"- Method: {retrieval_info['method']}")
                                    st.write(f"- Documents retrieved: {retrieval_info['documents_retrieved']}")
                                    
                                    if 'hybrid_stats' in retrieval_info:
                                        st.write("**Hybrid Stats:**")
                                        st.json(retrieval_info['hybrid_stats'])
                    
                    # Show raw response if enabled
                    if st.session_state.show_raw_response and 'raw_answer' in result:
                        with st.expander("🤖 Raw LLM Response"):
                            st.text(result['raw_answer'])
                    
                    # Show sources
                if result.get('sources'):
                        with st.expander(f"📚 Sources ({len(result['sources'])})"):
                            for i, source in enumerate(result['sources'], 1):
                                st.write(f"**Source {i}:**")
                                
                                # Show scores
                                metadata = source.metadata
                                if 'score' in metadata:
                                    st.write(f"*Similarity Score:* {metadata['score']:.4f}")
                                if 'rerank_score' in metadata:
                                    st.write(f"*Rerank Score:* {metadata['rerank_score']:.4f}")
                                
                                # Show content
                                content = source.page_content[:300]
                                if len(source.page_content) > 300:
                                    content += "..."
                                st.write(f"*Content:* {content}")
                                
                                st.divider()
                
            except Exception as e:
                error_msg = f"I encountered an error while processing your question: {str(e)}"
                response = error_msg
                logger.error(f"Query error: {str(e)}", exc_info=True)
        
                # Show detailed error in debug mode
                if st.session_state.show_debug:
                    with st.expander("❌ Error Details"):
                        st.error(str(e))
                        
                        # Show connection status
                        st.write("**Connection Status:**")
                        for service, healthy in st.session_state.connection_status.items():
                            status = "✅ Healthy" if healthy else "❌ Unhealthy"
                            st.write(f"- {service.title()}: {status}")
        
        # Display response
        st.markdown(response)
        st.session_state.messages.append({"role": "assistant", "content": response})

# Footer with instructions
with st.expander("ℹ️ Enhanced Features Guide"):
    st.markdown("""
    ### 🚀 Enhanced Features
    
    **🎯 Flexible Prompts:**
    - Choose different conversational domains (default, education, technical)
    - Each domain has its own tone and style
    - Automatic seriousness detection for appropriate responses
    
    **🔀 Hybrid Retrieval:**
    - Combines dense (semantic) and sparse (keyword) search
    - BM25 and TF-IDF integration for better document matching
    - Intelligent query analysis for optimal retrieval strategy
    
    **🧠 Session Management:**
    - Isolated sessions with unique IDs
    - Redis-backed chat history and document storage
    - Proper connection health monitoring
    
    **💬 Enhanced Responses:**
    - Personalized with your name
    - Engaging openers and closers based on selected domain
    - Witty touches for casual queries (suppressed for serious topics)
    
    ### 📝 How to Use:
    1. **Set Your Name:** Enter your name in the sidebar for personalized responses
    2. **Choose Domain:** Select the conversational style you prefer
    3. **Upload Documents:** Use the sidebar to upload your files
    4. **Start Chatting:** Ask questions and enjoy enhanced responses!
    5. **Debug Mode:** Enable debug options to see detailed processing information
    
    ### 🔧 Technical Features:
    - **Connection Monitoring:** Real-time health checks for Redis and Milvus
    - **Error Handling:** Graceful fallbacks when services are unavailable
    - **Performance Metrics:** Processing times and confidence scores
    - **Advanced Retrieval:** Hybrid search with reranking and semantic chunking
    """)

# Session statistics (only show in debug mode)
if st.session_state.show_debug and st.session_state.rag_pipeline:
    with st.expander("📊 Session Statistics"):
        try:
            stats = st.session_state.rag_pipeline.get_session_stats(st.session_state.session_id)
            st.json(stats)
        except Exception as e:
            st.error(f"Error loading session stats: {e}")
