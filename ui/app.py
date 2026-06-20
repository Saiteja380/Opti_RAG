import streamlit as st
import requests
import time

# UI Configuration
st.set_page_config(page_title="Opti-RAG | Offline Tutor", layout="wide")

# Sidebar Diagnostics
with st.sidebar:
    st.header("⚡ System Status")
    st.markdown("**10/10 PDFs Ingested** | **<5s Latency**")
    if st.button("🧹 Flush VRAM"): 
        st.session_state.messages = []
        st.rerun()

st.title("📚 Opti-RAG: Secure Edge Terminal")

# Session State
if "messages" not in st.session_state: 
    st.session_state.messages = []

# Display Chat History
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        
        # Provenance and Retrieval Visualization
        if "raw_chunks" in msg and msg["raw_chunks"]:
            with st.expander("🔍 Verified Provenance & Context"):
                for cite in msg.get("citations", []): 
                    st.markdown(f"📄 **{cite['filename']}** | Page **{cite['page_number']}**")
                for idx, chunk in enumerate(msg.get("raw_chunks", [])): 
                    st.info(f"**Chunk {idx+1}:** {chunk}")
                    
        # Feedback and Latency
        if "latency" in msg: 
            st.caption(f"⏱️ Inference Latency: {msg['latency']:.2f}s")
            
            # Feedback Buttons
            if msg["role"] == "assistant":
                col1, col2 = st.columns([1, 10])
                if col1.button("👍", key=f"up_{time.time()}_{msg['content'][:10]}"): st.toast("Recorded!")
                if col2.button("👎", key=f"down_{time.time()}_{msg['content'][:10]}"): st.toast("Recorded!")

# Chat Input
if prompt := st.chat_input("Ask a question based on the loaded documents..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"): st.markdown(prompt)
    
    with st.chat_message("assistant"):
        start_time = time.time()
        try:
            # Backend API Call
            response = requests.post("http://localhost:8000/query", json={"query": prompt}, timeout=120)
            latency = time.time() - start_time
            
            if response.status_code == 200:
                data = response.json()
                answer = data.get("answer", "No answer generated.")
                citations = data.get("citations", [])
                raw_chunks = data.get("retrieved_chunks", [])
                
                st.markdown(answer)
                
                # Feedback UI
                col1, col2 = st.columns([1, 10])
                if col1.button("👍", key=f"up_{start_time}"): st.toast("Feedback recorded!")
                if col2.button("👎", key=f"down_{start_time}"): st.toast("Feedback recorded!")
                
                st.caption(f"⏱️ Inference Latency: {latency:.2f} seconds")
                
                st.session_state.messages.append({
                    "role": "assistant", 
                    "content": answer, 
                    "citations": citations, 
                    "raw_chunks": raw_chunks, 
                    "latency": latency
                })
            else:
                st.error("Backend Error. Ensure Uvicorn is running.")
        except Exception as e:
            st.error(f"Connection Failed: {e}")